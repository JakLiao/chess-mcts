#!/usr/bin/env python3
"""
tcp_bridge.py - UCI TCP Bridge

TCP 服务器：接收 GUI 的 UCI 命令，转发给子进程引擎的 stdin，
引擎的 stdout 通过 TCP 返回给 GUI。

架构：
  [Nibbler/任何UCI GUI] --TCP--> [tcp_bridge.py] --stdin/stdout--> [uci_engine.py 子进程]

用法：
    python3 tcp_bridge.py --port 9876 -- python3 uci_engine.py --model models/model_latest.pt
    python3 tcp_bridge.py --port 9876 -- python3 uci_engine.py --model models/model_latest.pt --sims 400
"""
import argparse
import asyncio
import sys


async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, engine_cmd: list):
    addr = writer.get_extra_info('peername')
    print(f"Connection from {addr}", file=sys.stderr)

    try:
        proc = await asyncio.create_subprocess_exec(
            *engine_cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=sys.stderr
        )
    except Exception as e:
        print(f"Failed to start engine: {e}", file=sys.stderr)
        writer.close()
        await writer.wait_closed()
        return

    async def gui_to_engine():
        try:
            while True:
                data = await reader.read(4096)
                if not data:
                    break
                proc.stdin.write(data)
                await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            proc.stdin.close()

    async def engine_to_gui():
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                writer.write(line)
                await writer.drain()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    try:
        await asyncio.gather(gui_to_engine(), engine_to_gui())
    except Exception as e:
        print(f"Bridge error: {e}", file=sys.stderr)
    finally:
        try:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        except ProcessLookupError:
            pass
        writer.close()
        await writer.wait_closed()
        print(f"Client {addr} disconnected", file=sys.stderr)


async def main():
    # 用 -- 作为分隔符，之后的都是引擎命令
    # 位置参数：engine_command ...
    parser = argparse.ArgumentParser(
        description='UCI TCP Bridge',
        usage='%(prog)s --port PORT -- engine_cmd [args...]'
    )
    parser.add_argument('--port', type=int, default=9876, help='TCP port to listen on')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind')
    parser.add_argument('engine_cmd', nargs='+', help='Engine command and arguments')
    args = parser.parse_args()

    server = await asyncio.start_server(
        lambda r, w: handle_client(r, w, args.engine_cmd),
        args.host, args.port
    )

    addr = server.sockets[0].getsockname()
    print(f"UCI TCP Bridge listening on {addr}", file=sys.stderr)
    print(f"Engine: {' '.join(args.engine_cmd)}", file=sys.stderr)

    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
