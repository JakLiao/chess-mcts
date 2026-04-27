# UCI_DEBUG_LOG_REPORT.md

## 任务概述

为 `uci_engine.py` 的 TCP 服务器循环添加详细异常日志，方便排查 Nibbler 连接后崩溃的问题。

## 修改文件

- `~/.openclaw/workspace-coding/chess-mcts-prototype/uci_engine.py`

## 修改内容

### 1. 新增 import

```python
import traceback
```

### 2. `tcp_server_loop()` 修改

#### Accept 循环保护
- 外层 `while True` 的 `accept()` 调用包装在 `try/except Exception` 中，打印完整 traceback
- 一个客户端崩溃不会导致整个服务退出

#### 日志前缀

| 场景 | 日志格式 |
|------|---------|
| 新连接 | `[conn] New connection from {addr}` |
| 收到命令 | `[recv] {line}` |
| 发送响应 | `[send] {response_line}` |
| 客户端断开 | `[conn] Client {addr} disconnected` |
| accept 异常 | `[conn] ERROR in accept loop:` + traceback |
| recv 异常 | `[recv] ERROR in sock.recv:` + traceback |
| send 异常 | `[send] ERROR sending {data!r}:` + traceback |
| 命令处理异常 | `[cmd] ERROR handling command {cmd!r}:` + traceback |
| handle_client 异常 | `[conn] ERROR in handle_client for {addr}:` + traceback |
| conn.close 异常 | `[conn] ERROR closing connection {addr}:` + traceback |

### 3. `handle_client()` 函数重写

关键改进：
- **recv_line()** 内部 `sock.recv(1)` 包装在 try/except 中，异常时打印 traceback 并返回 None
- **send_data()**（原 `send()`）打印 `[send] {data}` 并在异常时 raise，触发上层捕获
- **命令处理**（if/elif 链）每条命令都用 try/except 包装，异常打印 traceback 不吞掉
- **最外层 try/except** 捕获 handle_client 内的任何未处理异常
- **finally** 块确保 `[conn] Client {addr} disconnected` 一定打印
- **conn.close()** 本身也包装在 try/except 中

### 4. 关键代码位置

```
tcp_server_loop()
├── accept loop (外层 try/except)
│   └── handle_client(conn)
│       ├── recv_line() → try/except in sock.recv
│       ├── [recv] logging
│       ├── 命令处理 try/except (每个 UCI cmd)
│       │   ├── send_data() → try/except + [send] logging
│       │   └── engine.on_*() 调用
│       ├── finally: [conn] Client disconnected
│       └── conn.close() → try/except
```

## 测试结果

```bash
$ python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0
$ echo -e "uci\nisready\nquit" | nc localhost 9876

# 实际输出日志（stderr）：
UCI server listening on 0.0.0.0:9876
[conn] New connection from ('127.0.0.1', 33770)
[recv] uci
[send] id name ChessMCTS
[send] id author ChessMCTS
[send] option name MultiPV type spin default 1 min 1 max 256
[send] option name Threads type spin default 1 min 1 max 64
[send] option name Ponder type check default false
[send] uciok
[recv] isready
[send] readyok
[recv] quit
[conn] Client ('127.0.0.1', 33770) disconnected
```

## 使用方式

下次 Nibbler 连接后崩溃时，查看 stderr 输出中的：

1. `[recv] ...` — Nibbler 发来了什么命令
2. `[cmd] ERROR handling command ...` — 崩溃发生在哪条命令
3. 完整 traceback — 定位具体文件和行号
4. `[conn] ERROR in handle_client` — 如果异常没被内层捕获，外层会兜底

## 注意事项

- 日志全部输出到 **stderr**，不影响 stdout（UCI 协议的输出）
- `sys.exit(0)` 在 `on_quit()` 中被调用，进程会正常退出
- 异常不会导致服务静默崩溃，所有异常都有 traceback 打印
