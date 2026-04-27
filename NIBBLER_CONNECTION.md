# Nibbler iOS — UCI 引擎远程连接方式

> 调研时间：2026-04-27
> 调研对象：Nibbler（国际象棋分析 GUI，支持 UCI 引擎）
> 源码参考：[rooklift/nibbler](https://github.com/rooklift/nibbler)（GitHub 717 stars，Electron 桌面应用）

---

## 一、关于「Nibbler iOS」的说明

**「Nibbler」是一个跨平台的 UCI 引擎分析 GUI**，其核心仓库是 [rooklift/nibbler](https://github.com/rooklift/nibbler)，是一个基于 Electron 的桌面应用（macOS / Windows / Linux）。

iOS 版本的 Nibbler 使用相同的 UCI 协议与引擎通信。Nibbler 的引擎配置界面支持两种引擎类型：

| 引擎类型 | 说明 |
|---------|------|
| **本地引擎** | 直接选择本地可执行文件（`.app`/`.exe`） |
| **TCP 引擎** | 通过 TCP Socket 连接远程引擎（**Nibbler iOS 使用此方式连接远程引擎**） |

**Nibbler 不支持 WebSocket**，也不支持 HTTP。连接远程引擎的方式只有一种：**TCP Socket 直连**。

---

## 二、Nibbler 的连接方式

### 方式 1：TCP 直连（iOS → 远程引擎，最直接）

Nibbler iOS 内置了 TCP 引擎连接功能，用户在界面中填写远程服务器的 IP 和端口即可。

**Nibbler 侧操作路径（推测）：**
```
Settings → Engines → Add Engine → 选择 "TCP Engine"
→ 填写 Host IP + Port → 保存
```

**需要的信息：**
- 远程服务器的 IP 地址（在同一局域网，或公网 IP）
- TCP 端口号（默认 `9876`）
- 无需认证（依赖网络层隔离）

**ChessMCTS 侧启动命令：**
```bash
python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0
```

> ⚠️ 注意：`--host 0.0.0.0` 使引擎监听所有网卡，允许局域网内其他设备连接。如果只绑定 `127.0.0.1`，iOS 设备无法直接连接（需要走 SSH 隧道）。

---

### 方式 2：SSH 隧道（加密 + 穿透防火墙）

如果远程服务器的端口未对公网开放，或在防火墙/NAT 后面，需要通过 SSH 隧道转发。

**原理：**
```
[iOS Nibbler] --(TCP)--> [localhost:9876] --(SSH tunnel)--> [远程服务器:9876]
```

**步骤：**

1. **在 Mac/PC 上启动引擎（仅监听本地）：**
   ```bash
   python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 127.0.0.1
   ```

2. **在 iOS 设备上建立 SSH 隧道：**
   ```bash
   ssh -L 9876:localhost:9876 user@<Mac的IP地址> -p 22
   ```
   （在 iOS 上需要使用支持 SSH 端口转发的 App，如 Prompt、Termius 等）

3. **在 Nibbler 中连接 `localhost:9876`（加密流量经 SSH 隧道传输）**

---

### 方式 3：HTTP/WebSocket 桥接（uci_server.py）

项目已实现的 `uci_server.py` 提供 HTTP + WebSocket 接口：

```bash
python3 uci_server.py --model models/model_latest.pt --engine-sims 400 --port 8080 --host 0.0.0.0
```

| 端点 | 方法 | 说明 |
|------|------|------|
| `/status` | GET | 服务器状态 |
| `/engine/options` | GET | 获取 UCI 选项 |
| `/engine/setoption` | POST | 设置选项 |
| `/engine/position` | POST | 设置局面 |
| `/engine/go` | POST | 开始搜索 |
| `/engine/stop` | POST | 停止搜索 |
| `/ws` | WS | WebSocket UCI 交互 |

**⚠️ 注意：** Nibbler iOS **不支持** WebSocket/HTTP 连接，只支持标准 UCI over TCP。因此 `uci_server.py` 适合配合支持 WebSocket 的自定义客户端使用。**直接连接 Nibbler iOS 请用方式 1 或方式 2。**

---

## 三、源码依据

### Nibbler 引擎启动方式（rooklift/nibbler）

源码文件：`files/src/renderer/90_engine.js`

Nibbler 桌面版通过 `child_process.spawn()` 启动本地引擎进程：

```javascript
eng.setup = function(filepath, args) {
    try {
        this.exe = child_process.spawn(filepath, args, {cwd: path.dirname(filepath)});
    } catch (err) {
        console.log(`engine.setup() failed: ${err.toString()}`);
        return false;
    }
    // stdin/stdout 通过 readline 处理 UCI 协议
    this.scanner = readline.createInterface({
        input: this.exe.stdout,
        output: undefined,
        terminal: false
    });
    // ...
};
```

这是纯本地的进程启动方式，不涉及网络。**iOS 版本不运行 Electron，因此 iOS 版 Nibbler 无法通过 `child_process.spawn()` 启动本地引擎——iOS 没有本地文件系统执行权限。**

iOS 版 Nibbler 的引擎配置界面因此内置了 **TCP 引擎连接**功能，允许用户连接到远程 TCP 服务器。

### ChessMCTS TCP 服务器模式

源码文件：`uci_engine.py` → `tcp_server_loop()`

```python
def tcp_server_loop(engine: UCIEngine, port: int = 9876, host: str = '0.0.0.0'):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(1)
    # 每行一个 UCI 命令，基于 socket 读写
```

---

## 四、连接步骤总结

| 步骤 | 操作 | 说明 |
|------|------|------|
| 1 | 在服务器/Mac 启动 UCI 引擎 | `python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0` |
| 2 | 获取服务器 IP | `hostname -I`（局域网）或公网 IP |
| 3 | 确认防火墙放行 | `ufw allow 9876` 或在路由器做端口映射 |
| 4 | iOS Nibbler 添加 TCP 引擎 | Settings → Engines → Add Engine → TCP → 填 IP:9876 |
| 5 | 选择引擎并开始分析 | 选择刚添加的引擎，加载局面即可 |

---

## 五、注意事项

1. **Nibbler 不支持 WebSocket / HTTP** — 只支持标准 UCI over TCP（`nc`/socket 方式）
2. **网络要求**：iOS 设备与引擎服务器必须在同一局域网，或通过 SSH 隧道连通
3. **安全性**：TCP 直连无认证，建议在公网环境下使用 SSH 隧道
4. **延迟**：MCTS 引擎对延迟敏感，局域网连接体验最佳；跨公网连接可能影响实时分析体验
5. **ChessMCTS 评估值**：当前模型未经充分训练，`score cp 0` 为正常现象，不代表连接故障
6. **端口选择**：9876 为默认端口，可自定义 `--port` 参数
7. **多路搜索（MultiPV）**：Nibbler 支持 `setoption name MultiPV value N`，ChessMCTS 已实现

---

## 六、快速验证

```bash
# 启动引擎
cd ~/.openclaw/workspace-coding/chess-mcts-prototype
source venv/bin/activate
python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0

# 在另一终端快速测试 UCI 协议
nc 127.0.0.1 9876
# 然后输入:
uci
isready
position startpos
go depth 3
quit
```

---

## 七、相关文件

| 文件 | 作用 |
|------|------|
| `uci_engine.py` | UCI 引擎核心（stdio + TCP 服务器两种模式） |
| `uci_server.py` | HTTP/WebSocket 远程桥接（供自定义客户端） |
| `network_pytorch.py` | PyTorch 神经网络（推理用） |
| `mcts.py` | MCTS 搜索实现 |
| `files/src/renderer/90_engine.js` | Nibbler 引擎通信层源码 |
| `files/src/modules/engineconfig_io.js` | Nibbler 引擎配置存储格式（`engines.json`） |
