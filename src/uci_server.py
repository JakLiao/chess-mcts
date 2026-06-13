# Copyright 2026 JakLiao
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#!/usr/bin/env python3
"""
UCI 远程桥接服务器 (uci_server.py)

提供 HTTP/WebSocket 桥接，让 Nibbler (iOS) 等远程客户端可以连接到本地 UCI 引擎。

启动方式：
    # 方式1: 手动启动引擎 + 服务器
    python3 uci_engine.py --model models/model_latest.pt --server --port 9876

    # 方式2: 服务器自动启动引擎子进程
    python3 uci_server.py --model models/model_latest.pt --engine-sims 400

    # 方式3: 连接已有引擎（通过 stdin/stdout）
    python3 uci_server.py --connect localhost:9876

架构：
    [Nibbler iOS] --WebSocket--> [uci_server.py] --stdin/stdout--> [uci_engine.py subprocess]
                                        |
                                    [HTTP API]
                                        |
                                    [浏览器/调试工具]

API 端点：
    GET  /status              - 服务器状态
    GET  /engine/options     - 获取引擎选项
    POST /engine/setoption   - 设置引擎选项
    POST /engine/position    - 设置局面 (body: fen=... 或 startpos)
    POST /engine/go          - 开始搜索 (body: depth=X 或 movetime=X 或 infinite=true)
    POST /engine/stop        - 停止搜索
    WS   /ws                 - WebSocket 交互模式
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from aiohttp import web
import aiohttp
from aiohttp import WSMsgType

# ============================================================================
# UCI Engine Subprocess Manager
# ============================================================================

class UCISubprocess:
    """管理 UCI 引擎子进程"""

    def __init__(self, engine_cmd: list):
        self.cmd = engine_cmd
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self._pending: Dict[str, asyncio.Future] = {}
        self._reader_task: Optional[asyncio.Task] = None
        self._out_buffer = b''
        self._stop_event = threading.Event()

    async def start(self):
        """启动引擎子进程"""
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0
        )
        print(f"Engine started: {' '.join(self.cmd)}", file=sys.stderr)
        # Start reader in asyncio
        self._reader_task = asyncio.create_task(self._read_output())

    async def _read_output(self):
        """异步读取引擎输出"""
        loop = asyncio.get_event_loop()
        while not self._stop_event.is_set():
            if self.proc is None or self.proc.stdout is None:
                break
            try:
                chunk = await asyncio.wait_for(
                    loop.run_in_executor(None, self.proc.stdout.read, 4096),
                    timeout=0.5
                )
                if not chunk:
                    break
                self._out_buffer += chunk
                # Process complete lines
                while b'\n' in self._out_buffer:
                    line, self._out_buffer = self._out_buffer.split(b'\n', 1)
                    line_str = line.decode('utf-8', errors='replace').strip()
                    if line_str:
                        await self._dispatch_line(line_str)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                print(f"Reader error: {e}", file=sys.stderr)
                break

    async def _dispatch_line(self, line: str):
        """分发引擎输出行"""
        # Check for bestmove - resolve any pending future
        if line.startswith('bestmove '):
            # Find and resolve pending bestmove futures
            for key, fut in list(self._pending.items()):
                if not fut.done():
                    fut.set_result(line)
        # Also check for 'readyok' etc with matching id
        for key, fut in list(self._pending.items()):
            if not fut.done():
                fut.set_result(line)

    async def send(self, cmd: str, timeout: float = 10.0) -> Optional[str]:
        """发送命令并等待响应 (异步)"""
        if self.proc is None or self.proc.stdin is None:
            return None
        fut = asyncio.Future()
        req_id = str(uuid.uuid4())
        self._pending[req_id] = fut

        try:
            self.proc.stdin.write((cmd + '\n').encode())
            self.proc.stdin.flush()

            # Wait for response with timeout
            result = await asyncio.wait_for(fut, timeout=timeout)
            return result
        except asyncio.TimeoutError:
            del self._pending[req_id]
            return None
        except Exception as e:
            print(f"Send error: {e}", file=sys.stderr)
            del self._pending[req_id]
            return None

    async def send_raw(self, cmd: str):
        """发送命令不等待响应"""
        if self.proc and self.proc.stdin:
            self.proc.stdin.write((cmd + '\n').encode())
            self.proc.stdin.flush()

    async def get_all_output(self, timeout: float = 0.5) -> str:
        """获取当前缓冲的所有输出"""
        # Process any pending output in buffer
        await asyncio.sleep(timeout)  # Let buffer fill
        if self._out_buffer:
            result = self._out_buffer.decode('utf-8', errors='replace')
            self._out_buffer = b''
            return result
        return ''

    async def stop(self):
        """停止引擎"""
        self._stop_event.set()
        if self._reader_task:
            try:
                self._reader_task.cancel()
                await asyncio.wait_for(self._reader_task, timeout=2)
            except:
                pass
        if self.proc:
            try:
                self.proc.stdin.write(b'quit\n')
                self.proc.stdin.flush()
            except:
                pass
            self.proc.wait(timeout=5)


# ============================================================================
# WebSocket Handler
# ============================================================================

class UCIWebSocket:
    """WebSocket UCI 会话"""

    def __init__(self, ws: web.WebSocketResponse, engine: UCISubprocess):
        self.ws = ws
        self.engine = engine
        self.session_id = str(uuid.uuid4())[:8]

    async def handle(self):
        """处理 WebSocket 会话"""
        print(f"WS session {self.session_id} connected", file=sys.stderr)

        # Initialize UCI
        await self.engine.send('uci')
        # Read all output until uciok
        output = []
        deadline = time.time() + 5
        while time.time() < deadline:
            chunk = await self.engine.get_all_output(timeout=0.3)
            if chunk:
                output.append(chunk)
                if 'uciok' in chunk:
                    break
        uci_output = ''.join(output)
        await self.ws.send_str(json.dumps({'type': 'output', 'data': uci_output}))

        # Main message loop
        async for msg in self.ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    obj = json.loads(msg.data)
                    cmd = obj.get('cmd', '')
                    if cmd == 'send':
                        uci_cmd = obj.get('uci', '')
                        print(f"WS {self.session_id}: {uci_cmd}", file=sys.stderr)
                        await self.engine.send_raw(uci_cmd)
                        # Read response
                        resp_lines = []
                        deadline = time.time() + 10
                        while time.time() < deadline:
                            await asyncio.sleep(0.1)
                            chunk = (await self.engine.get_all_output(0.05)).strip()
                            if chunk:
                                resp_lines.append(chunk)
                                if 'bestmove' in chunk or 'readyok' in chunk:
                                    break
                        if resp_lines:
                            await self.ws.send_str(json.dumps({
                                'type': 'output', 'data': '\n'.join(resp_lines)
                            }))
                    elif cmd == 'quit':
                        await self.engine.send_raw('quit')
                        break
                except json.JSONDecodeError:
                    await self.ws.send_str(json.dumps({'type': 'error', 'msg': 'Invalid JSON'}))
            elif msg.type == WSMsgType.ERROR:
                print(f"WS error: {msg.data}", file=sys.stderr)
                break

        print(f"WS session {self.session_id} disconnected", file=sys.stderr)


# ============================================================================
# HTTP Handlers
# ============================================================================

async def handle_status(request: web.Request) -> web.Response:
    """GET /status"""
    engine = request.app['engine']
    return web.json_response({
        'status': 'running' if engine.proc and engine.proc.poll() is None else 'stopped',
        'engine': ' '.join(engine.cmd) if engine else None
    })


async def handle_engine_options(request: web.Request) -> web.Response:
    """GET /engine/options"""
    engine: UCISubprocess = request.app['engine']
    await engine.send_raw('uci')
    await asyncio.sleep(0.3)
    output = await engine.get_all_output(0.5)
    return web.json_response({'output': output})


async def handle_engine_setoption(request: web.Request) -> web.Response:
    """POST /engine/setoption"""
    engine: UCISubprocess = request.app['engine']
    data = await request.json()
    name = data.get('name', '')
    value = data.get('value', '')
    await engine.send_raw(f'setoption name {name} value {value}')
    return web.json_response({'ok': True})


async def handle_engine_position(request: web.Request) -> web.Response:
    """POST /engine/position"""
    engine: UCISubprocess = request.app['engine']
    data = await request.json()
    fen = data.get('fen', '')
    moves = data.get('moves', [])
    if fen:
        cmd = f'position fen {fen}'
    else:
        cmd = 'position startpos'
    if moves:
        cmd += ' moves ' + ' '.join(moves)
    await engine.send_raw(cmd)
    return web.json_response({'ok': True})


async def handle_engine_go(request: web.Request) -> web.Response:
    """POST /engine/go"""
    engine: UCISubprocess = request.app['engine']
    data = await request.json()
    depth = data.get('depth')
    movetime = data.get('movetime')
    infinite = data.get('infinite', False)

    if infinite:
        cmd = 'go infinite'
    elif depth:
        cmd = f'go depth {depth}'
    elif movetime:
        cmd = f'go movetime {movetime}'
    else:
        cmd = 'go depth 10'

    print(f"GO: {cmd}", file=sys.stderr)
    await engine.send_raw(cmd)
    return web.json_response({'ok': True, 'cmd': cmd})


async def handle_engine_stop(request: web.Request) -> web.Response:
    """POST /engine/stop"""
    engine: UCISubprocess = request.app['engine']
    await engine.send_raw('stop')
    return web.json_response({'ok': True})


async def handle_engine_bestmove(request: web.Request) -> web.Response:
    """GET /engine/bestmove - blocking poll for bestmove"""
    engine: UCISubprocess = request.app['engine']
    # Poll until bestmove is received
    deadline = time.time() + 30
    while time.time() < deadline:
        output = await engine.get_all_output(0.1)
        if 'bestmove' in output:
            lines = [l for l in output.split('\n') if 'bestmove' in l]
            return web.json_response({'bestmove': lines[0] if lines else None})
        await asyncio.sleep(0.1)
    return web.json_response({'error': 'timeout'}, status=504)


async def handle_engine_output(request: web.Request) -> web.Response:
    """GET /engine/output - 非阻塞获取当前所有输出"""
    engine: UCISubprocess = request.app['engine']
    output = await engine.get_all_output(0.05)
    return web.json_response({'output': output})


async def handle_ws(request: web.Request) -> web.WebSocketResponse:
    """WebSocket endpoint"""
    engine: UCISubprocess = request.app['engine']
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    handler = UCIWebSocket(ws, engine)
    await handler.handle()
    return ws


# ============================================================================
# Main
# ============================================================================

async def create_app(engine_cmd: list) -> web.Application:
    """创建 aiohttp 应用"""
    app = web.Application()

    # 启动引擎子进程
    engine = UCISubprocess(engine_cmd)
    await engine.start()
    app['engine'] = engine
    app['cleanup_done'] = False

    # 注册路由
    app.router.add_get('/status', handle_status)
    app.router.add_get('/engine/options', handle_engine_options)
    app.router.add_post('/engine/setoption', handle_engine_setoption)
    app.router.add_post('/engine/position', handle_engine_position)
    app.router.add_post('/engine/go', handle_engine_go)
    app.router.add_post('/engine/stop', handle_engine_stop)
    app.router.add_get('/engine/bestmove', handle_engine_bestmove)
    app.router.add_get('/engine/output', handle_engine_output)
    app.router.add_get('/ws', handle_ws)
    app.router.add_get('/', handle_index)

    # Cleanup
    async def cleanup(app):
        if not app['cleanup_done']:
            app['cleanup_done'] = True
            await app['engine'].stop()

    app.on_cleanup.append(cleanup)

    return app


async def handle_index(request: web.Request) -> web.Response:
    """首页 - API 文档"""
    html = """<!DOCTYPE html>
<html><head><title>ChessMCTS UCI Bridge</title></head>
<body>
<h1>ChessMCTS UCI Bridge</h1>
<h2>WebSocket</h2>
<p>Connect to <code>ws://host:port/ws</code></p>
<h2>HTTP API</h2>
<ul>
<li><code>GET /status</code> - Server status</li>
<li><code>GET /engine/options</code> - UCI engine options</li>
<li><code>POST /engine/setoption</code> - Set option (body: {"name":"MultiPV","value":"3"})</li>
<li><code>POST /engine/position</code> - Set position (body: {"fen":"..."} or {"startpos":true,"moves":["e2e4"]})</li>
<li><code>POST /engine/go</code> - Start search (body: {"depth":10} or {"movetime":5000} or {"infinite":true})</li>
<li><code>POST /engine/stop</code> - Stop search</li>
<li><code>GET /engine/bestmove</code> - Poll for bestmove result</li>
<li><code>GET /engine/output</code> - Non-blocking output poll</li>
</ul>
</body></html>"""
    return web.Response(text=html, content_type='text/html')


def main():
    parser = argparse.ArgumentParser(description='ChessMCTS UCI Bridge Server')
    parser.add_argument('--model', type=str, default='models/model_latest.pt',
                        help='PyTorch model path')
    parser.add_argument('--engine-sims', type=int, default=100,
                        help='MCTS simulations per move')
    parser.add_argument('--port', type=int, default=8080,
                        help='HTTP server port')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                        help='HTTP server bind address')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = args.model
    if not os.path.exists(model_path):
        alt = os.path.join(script_dir, model_path)
        if os.path.exists(alt):
            model_path = alt

    # Engine command (will be started as subprocess by UCISubprocess)
    engine_cmd = [
        sys.executable,
        os.path.join(script_dir, 'uci_engine.py'),
        '--model', model_path,
        '--sims', str(args.engine_sims)
    ]

    print(f"Starting UCI Bridge Server...", file=sys.stderr)
    print(f"Engine cmd: {' '.join(engine_cmd)}", file=sys.stderr)
    print(f"HTTP server: http://{args.host}:{args.port}", file=sys.stderr)
    print(f"WebSocket: ws://{args.host}:{args.port}/ws", file=sys.stderr)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = loop.run_until_complete(create_app(engine_cmd))
    web.run_app(app, host=args.host, port=args.port,
                print=None, access_log=None,
                loop=loop)


if __name__ == '__main__':
    main()
