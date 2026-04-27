# Bridge Report - Windows UCI TCP Proxy

**Date:** 2026-04-27
**Author:** 码灵 (subagent)

## 任务概述

为 `chess-mcts-prototype` 项目创建 Windows UCI TCP 代理工具 `uci_bridge.exe`，使 Windows 版 Nibbler 能通过本地 exe 连接到 WSL 中运行的远程 UCI 引擎。

## 架构

```
[Nibbler Windows] --stdin/stdout UCI--> [uci_bridge.exe] --TCP--> [uci_engine.py :9876 (WSL)]
```

## 交付物

### 1. `bridge/uci_bridge.cs`

C# 控制台程序，核心逻辑：

- **命令行参数解析**：`uci_bridge.exe <remote_ip> <port>`
- **TCP 连接**：使用 `TcpClient` 连接远程引擎
- **双向转发**（双线程模型）：
  - `ForwardStdinToTcp`：从 stdin 读取 UCI 命令 → 写入 TCP socket；检测到 `quit` 后优雅退出
  - `ForwardTcpToStdout`：从 TCP socket 读取响应 → `Console.WriteLine` 输出到 stdout
- **编码处理**：显式设置 `Console.InputEncoding = Console.OutputEncoding = Encoding.UTF8`
- **连接失败提示**：连接异常时输出错误信息到 stderr 并返回 exit code 1
- **UTF-8 行缓冲**：按行处理，避免 UCI 多行响应（如 `info ... pv ...`）的粘包问题

**编译要求**：
- 纯 C# 7.0+ 语法，无最新版特性依赖
- 无 NuGet 引用，纯 .NET Framework 4.7.2+ 兼容
- 编译后单 exe，无 DLL 依赖

### 2. `bridge/build.bat`

Windows cmd 编译脚本：
- 自动搜索 `.NET Framework v4.0.30319` 等路径下的 `csc.exe`
- 使用 `/optimize` 编译参数
- 失败时给出友好的错误提示

### 3. `bridge/build.ps1`

PowerShell 编译脚本（更可靠）：
- 优先使用 .NET SDK（`dotnet build`）编译为单文件 exe
- 备选 .NET Framework CSC
- 自动创建临时项目文件
- 输出彩色成功/失败提示

### 4. `README.md` 更新

在 "Nibbler 连接方式" 章节后新增 **"Windows Nibbler 连接（uci_bridge.exe）"** 章节，包含：
- 架构说明
- WSL IP 查询方法
- 引擎启动命令
- 编译步骤（PowerShell + cmd）
- Nibbler 配置步骤
- 工作原理
- 常见问题表

## 技术细节

### stdin 读取策略

由于 `Console.In.ReadAsync` 不支持取消（`CancellationToken` 在 .NET Framework 中无效），采用 **超时轮询** 方式：

```csharp
var task = reader.ReadAsync(buffer, 0, buffer.Length);
if (!task.Wait(TimeSpan.FromMilliseconds(500)) || ct.IsCancellationRequested)
    continue;
```

每 500ms 检查一次是否收到 `quit` 或外部取消信号。

### TCP → stdout 行处理

使用 `StringBuilder` 累积接收字节，找到 `\n` 后按行输出到 `Console.WriteLine`。这样保证多行 UCI 响应（如 `info depth 1 seldepth 1 nodes 1 nps 1000 pv e2e4`）能够完整且及时地转发。

### 优雅退出

- `ForwardStdinToTcp` 收到 `quit` 后等待 200ms 再返回，给引擎处理时间
- `Main` 函数收到任一线程结束后取消另一个线程
- 使用 `finally` 确保 `stream.Close()` 和 `client.Close()` 被调用

## 测试计划

| 步骤 | 操作 | 预期结果 |
|------|------|---------|
| 1 | WSL 启动引擎 `python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0` | 引擎监听 9876 |
| 2 | Windows PowerShell 运行 `.\build.ps1` | 编译成功，生成 `uci_bridge.exe` |
| 3 | Windows cmd 运行 `uci_bridge.exe <WSL_IP> 9876` | stderr 输出 "Connected." |
| 4 | 手动发送 UCI 命令 `uci\nisready\nquit\n` | 收到 `uciok\nreadyok\n` |
| 5 | Nibbler 中配置引擎，执一步棋 | Nibbler 显示引擎思考并返回着法 |

> ⚠️ 编译和实际运行需要用户在 Windows 机器上执行。

## 文件清单

```
chess-mcts-prototype/
├── bridge/
│   ├── uci_bridge.cs     # C# 源代码 (6534 bytes)
│   ├── build.bat         # Windows cmd 编译脚本
│   ├── build.ps1         # PowerShell 编译脚本 (2984 bytes)
│   └── uci_bridge.exe    # 编译产物（用户自行编译）
├── README.md              # 已更新：新增 Windows Nibbler 章节
└── BRIDGE_REPORT.md       # 本报告
```

## 参考资料

- [UCI 协议文档](http://wbec-ridderkerk.nl/html/UCIProtocol.html)
- 项目现有 `uci_engine.py --server --port` 模式
- .NET Framework `TcpClient` / `NetworkStream` 文档
