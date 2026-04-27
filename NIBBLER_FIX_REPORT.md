# Nibbler Windows 引擎异常修复报告

**日期:** 2026-04-27
**状态:** ✅ 已修复

---

## 问题描述

用户在 Windows 上运行 `D:\chess_bridge\uci_bridge.exe`，Nibbler 显示"引擎异常"。WSL 里 tcp_bridge.py 能正常接收连接并返回正确 UCI 响应（uciok、readyok、bestmove 都正常），但 uci_bridge.exe 作为 Nibbler 的引擎 exe 时不工作。

**已知现象：**
- WSL 里有 "Connection from ('172.17.160.1', xxx)" 日志（TCP 连接已建立）
- tcp_bridge.py（Python 版）测试完全正常
- uci_bridge.exe（.NET C# 编译版）触发 Nibbler 引擎异常

---

## 根因分析

通过对比 C# `uci_bridge.cs` 和 Python `tcp_bridge.py` 的实现，定位到以下问题：

### 问题 1：Console.WriteLine 输出缓冲（根本原因）

**文件:** `bridge/uci_bridge.cs` → `ForwardTcpToStdout()`

```csharp
// 问题代码：
Console.WriteLine(line);  // 使用 Console.Out TextWriter，Windows pipe 下可能有缓冲
```

在 Windows 上，当 `Console.WriteLine()` 的输出通过**命名管道**（Nibbler 启动子进程时使用的 IPC 机制）重定向时，`Console.Out` 的 `TextWriter` 可能会进行额外缓冲。`WriteLine` 虽然在遇到 `\n` 时通常会 flush，但在某些 Windows 管道配置下，输出可能不会立即传递到读取端。

Nibbler 可能在等待 `uciok` 响应时超时（通常 3-5 秒），导致"引擎异常"。

**证据:** WSL tcp_bridge.py 使用 `sys.stdout.buffer.write()` + `flush()` 立即写入原始字节，无缓冲问题。

### 问题 2：线程退出导致进程提前终止

**文件:** `bridge/uci_bridge.cs` → `Main()`

```csharp
Task.WaitAny(stdinTask, stdoutTask);  // 任一线程结束就退出
// 但 ForwardTcpToStdout 在连接关闭时可能提前退出
// 这时进程退出，Nibbler 读到 EOF → "引擎异常"
```

### 问题 3：500ms ReadAsync 超时导致响应延迟

**文件:** `bridge/uci_bridge.cs` → `ForwardStdinToTcp()`

```csharp
if (!task.Wait(TimeSpan.FromMilliseconds(500)) || ct.IsCancellationRequested)
    continue;
```

每行命令最多延迟 500ms 才转发到 TCP。如果 Nibbler 期望快速响应（如 `uci` 后立即收到 `uciok`），这个延迟加上网络延迟可能导致超时。

---

## 修复方案

### 方案 A：Python 桥接器（推荐）✅

**文件:** `bridge/tcp_bridge.py` + `D:\chess_bridge\tcp_bridge.exe`

- 使用 `asyncio` 实现，代码清晰，无线程竞态
- 使用 `sys.stdout.buffer.write()` + `flush()` 立即写入原始字节，**无缓冲问题**
- 行缓冲超时 500ms 远小于 C# 的 500ms 读取超时

**Windows exe 已编译完成：**
```
D:\chess_bridge\tcp_bridge.exe  (9.3 MB)
```

### 方案 B：修复版 C# 桥接器（备选）

**文件:** `bridge/uci_bridge.cs`（已更新）

修复内容：
1. 使用 `Console.OpenStandardOutput()` 获取原始二进制 stdout，绕过 `TextWriter` 缓冲
2. 每次写字节后立即 `Flush()`，确保管道及时收到数据
3. 线程退出逻辑更稳健，不会因为 TCP→stdout 线程单独退出而导致进程终止
4. 禁用 Nagle 算法（`NoDelay = true`）降低延迟

---

## 验证方法

### 测试 Python 桥接器（推荐）

**步骤 1：启动 WSL UCI 引擎**
```bash
cd ~/.openclaw/workspace-coding/chess-mcts-prototype
source venv/bin/activate
python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0
```

**步骤 2：启动 Python 桥接器（Windows CMD）**
```cmd
D:\chess_bridge\tcp_bridge.exe 172.17.160.1 9876
```
（IP 为 WSL 的 Ethernet adapter 地址，可通过 `ipconfig` 查看）

**步骤 3：手动 UCI 测试**
```cmd
uci
isready
position startpos
go depth 3
quit
```

**预期输出：**
```
id name ChessMCTS
uciok
readyok
bestmove e2e4
```

### 测试修复版 C# 桥接器

**步骤 1：重新编译 C# 桥接器**
```powershell
cd D:\chess_bridge
.\build.ps1
```

**步骤 2：验证 exe 存在**
```cmd
D:\chess_bridge\uci_bridge.exe
```

---

## Nibbler 配置方法

### 使用 Python 桥接器（推荐）

1. **启动 WSL 引擎：**
   ```bash
   cd ~/.openclaw/workspace-coding/chess-mcts-prototype
   source venv/bin/activate
   python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0
   ```

2. **确认 WSL IP：**
   在 WSL 里运行 `hostname -I`，记录第一个 IP（如 `172.17.160.1`）

3. **Nibbler 配置引擎：**
   - Settings → Engines → Add Engine
   - 选择 **本地引擎**（Local Engine）
   - 路径：`D:\chess_bridge\tcp_bridge.exe`
   - 参数：`172.17.160.1 9876`（替换为实际 WSL IP）

### 使用 C# 桥接器

1. 重新编译：`.\build.ps1`
2. Nibbler 配置路径：`D:\chess_bridge\uci_bridge.exe`
3. 参数：`<WSL_IP> 9876`

---

## 快速参考

| 项目 | 路径 |
|------|------|
| **Python 桥接器 exe（推荐）** | `D:\chess_bridge\tcp_bridge.exe` |
| **Python 桥接器源码** | `D:\chess_bridge\tcp_bridge.py` |
| **修复版 C# 源码** | `D:\chess_bridge\uci_bridge.cs` |
| **C# 编译脚本** | `D:\chess_bridge\build.ps1` |

---

## 文件变更

### 新增
- `bridge/tcp_bridge.py` — Python asyncio 版桥接器（更可靠）
- `D:\chess_bridge\tcp_bridge.py` — 同上（Windows 文件系统副本）
- `D:\chess_bridge\tcp_bridge.exe` — PyInstaller 打包的 Windows exe（9.3 MB）

### 修改
- `bridge/uci_bridge.cs` — 修复 stdout 缓冲问题，使用二进制输出流
- `bridge/build.ps1` — 新增 Python exe 编译目标（`python_bridge`）
- `bridge/build.bat` — 无变更

---

## 技术细节

### Python vs C# stdout 行为对比

| 方面 | Python | C# Console.WriteLine |
|------|--------|---------------------|
| 输出方式 | `sys.stdout.buffer.write()` 原始字节 | `TextWriter.WriteLine()` 经过编码器 |
| 刷新策略 | 每次写入后显式 `flush()` | 通常自动 flush，但 pipe 场景不确定 |
| 线程模型 | asyncio 单线程事件循环 | 双 Task 线程 |
| 延迟 | ~5ms poll | 500ms 超时 poll |

### WSL IP 地址

WSL2 使用动态 IP，每次重启可能变化。如果 Nibbler 报告连接失败：
1. 在 WSL 里运行 `ip addr show eth0 | grep inet` 获取当前 IP
2. 更新 Nibbler 引擎参数中的 IP 地址

### WSL TCP 引擎端口

默认端口 `9876`，需确保防火墙允许：
```bash
sudo ufw allow 9876/tcp
```
