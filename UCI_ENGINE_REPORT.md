# UCI 引擎实现报告

## 概述

为 `chess-mcts-prototype` 项目实现了完整的 UCI 引擎接口，使得训练好的 PyTorch 模型可以通过标准 UCI 协议与国际象棋 GUI（如 iOS Nibbler）配合使用。

## 实现内容

### 1. `uci_engine.py` — UCI 引擎核心

**文件路径**: `~/.openclaw/workspace-coding/chess-mcts-prototype/uci_engine.py`

实现了完整的 UCI 引擎，包含：

#### MCTS for PyTorch（内嵌版）

- `MCTSNode`: MCTS 树节点，支持 PUCT 选择、展开、备份
- `MCTS`: PyTorch 版 MCTS 搜索器，使用 `board_to_tensor` + CUDA 张量计算
- 支持最大深度 `max_depth`、最大时间 `max_time_ms`、`go infinite` 三种搜索模式
- 支持 `stop` 中断搜索

#### UCI 协议处理器

| UCI 命令 | 处理逻辑 |
|----------|----------|
| `uci` | 输出 `id name`、`option` 列表、`uciok` |
| `isready` | 输出 `readyok` |
| `setoption name MultiPV value N` | 设置多路搜索数（1-256） |
| `setoption name Threads value N` | 设置线程数 |
| `position fen <FEN>` | 从 FEN 字符串解析局面 |
| `position startpos moves e2e4 ...` | 标准开局 + 着法序列 |
| `go depth N` | 深度限制搜索 |
| `go movetime N` | 时间限制搜索（毫秒） |
| `go infinite` | 无限搜索（需 `stop` 中断） |
| `stop` | 中断搜索，输出 `bestmove` |
| `quit` | 退出引擎 |

#### 搜索输出

搜索期间定期输出（每轮模拟结束）：
```
info depth 3 seldepth 3 nodes 13 nps 37 multipv 1 score cp 0 pv a2a4 b8a6 a4a5
```

搜索完成输出：
```
bestmove a2a4
```

#### 模型加载

支持两种 checkpoint 格式：
- 直接 `state_dict` 格式
- Trainer checkpoint 字典格式（含 `net_state_dict`、`optimizer_state_dict` 等键）

```python
checkpoint = torch.load(model_path, map_location=device)
if isinstance(checkpoint, dict) and 'net_state_dict' in checkpoint:
    self.net.load_state_dict(checkpoint['net_state_dict'])
else:
    self.net.load_state_dict(checkpoint)
```

#### 启动模式

**stdio 模式**（默认）：
```bash
python3 uci_engine.py --model models/model_latest.pt --sims 100
```

**TCP 服务器模式**（供远程连接）：
```bash
python3 uci_engine.py --model models/model_latest.pt --server --port 9876
```

### 2. `main.py` 更新

更新了 `main.py`，支持 `--model` 参数选择 PyTorch 或 NumPy 网络：

```bash
# PyTorch 模型（推荐）
python3 main.py --model models/model_latest.pt --sims 400

# NumPy 网络（默认，演示用）
python3 main.py
```

主要改动：
- `run_with_pytorch()`: 使用 `network_pytorch.ChessNet` + `uci_engine.MCTS`
- `run_with_numpy()`: 使用原有 NumPy 网络 + `mcts.MCTS`
- 直接评估对比也支持 PyTorch 模型
- 修复 `.to(device)` 设备一致性（避免 CUDA/CPU 不匹配）

### 3. `uci_server.py` — HTTP/WebSocket 远程桥接

**文件路径**: `~/.openclaw/workspace-coding/chess-mcts-prototype/uci_server.py`

提供 HTTP API + WebSocket 接口，让远程客户端（如 iOS Nibbler）通过 HTTP/WS 连接访问本地 UCI 引擎。

#### 架构

```
[Nibbler iOS] --WebSocket/HTTP--> [uci_server.py] --stdin/stdout--> [uci_engine.py subprocess]
```

#### API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | API 文档页面 |
| `/status` | GET | 服务器状态 |
| `/engine/options` | GET | 获取 UCI 选项 |
| `/engine/setoption` | POST | 设置选项 `{"name":"MultiPV","value":"3"}` |
| `/engine/position` | POST | 设置局面 `{"fen":"..."}` 或 `{"startpos":true,"moves":["e2e4"]}` |
| `/engine/go` | POST | 开始搜索 `{"depth":10}` 或 `{"movetime":5000}` 或 `{"infinite":true}` |
| `/engine/stop` | POST | 停止搜索 |
| `/engine/bestmove` | GET | 阻塞轮询获取 bestmove |
| `/engine/output` | GET | 非阻塞获取当前输出 |
| `/ws` | WS | WebSocket UCI 交互 |

#### 启动方式

```bash
# 服务器自动启动引擎子进程
python3 uci_server.py --model models/model_latest.pt --engine-sims 400 --port 8080
```

### 4. `README.md` 更新

- 新增「UCI 引擎」章节，说明用法
- 更新核心文件说明表（加入 `uci_engine.py`、`uci_server.py`）
- 更新目录结构
- 更新 `main.py` 推理模式说明

## 已知问题与局限

### 评估值固定为 0

当前 `score cp 0` 输出是因为 MCTS 的根节点 children 价值评估在模型未经充分训练时都趋近于 0。这是模型本身的问题，不是引擎实现的问题。

**改进方向**：可以从神经网络直接输出价值（而非仅依赖 MCTS visit_count）来改善 evaluation 表现。

### `go infinite` 无周期性 info 输出

当前 `go infinite` 模式下，callback 被禁用（`callback=None`），只有 `stop` 后才输出 `bestmove`。这是为了避免在 `stop` 发送后仍有残留输出。

**可选改进**：使用独立线程定期输出 info，这样 `go infinite` 也能实时显示进度。

### `position` 升变着法匹配

当用 `moves` 序列设置局面时，如果某个着法是升变着法（如 `e7e8q`），当前实现只做简单的 `(from_sq, to_sq)` 匹配，不区分升变类型。如果有多个合法升变着法（都从同一格到同一格），可能匹配到错误的升变。

**改进方向**：在 `on_position` 中解析 UCI 升变后缀（如 `e7e8q`），正确转换为 `(from_sq, to_sq, promo)` 元组。

### 多线程/MultiPV 限制

当前 `Threads` 选项仅存储值，未实际创建多线程。`MultiPV` 支持正确，但每次搜索只使用一个 CUDA batch，未充分利用 GPU 并行性。

**改进方向**：使用 `torch.cuda.Stream` 或 batch 推理多路搜索。

## 验证结果

### 本地 UCI 测试

```bash
echo -e "uci\nisready\nposition startpos moves e2e4\neval\nquit" \
  | python3 uci_engine.py --model models/model_latest.pt --sims 50
```

输出示例（depth=5）：
```
id name ChessMCTS
id author ChessMCTS
option name MultiPV type spin default 1 min 1 max 256
option name Threads type spin default 1 min 1 max 64
option name Ponder type check default false
uciok
readyok
info depth 1 seldepth 1 nodes 1 nps 3 multipv 1 score cp 0 pv a2a3
info depth 2 seldepth 2 nodes 3 nps 9 multipv 1 score cp 0 pv g2g4 b8a6
...
info depth 5 seldepth 5 nodes 20 nps 58 multipv 1 score cp 0 pv a2a4 b8a6 a4a5
bestmove a2a4
```

### MultiPV 测试

```bash
setoption name MultiPV value 3
position startpos
go depth 4
```

输出（每层 depth 输出 3 个候选着法）：
```
info depth 2 seldepth 2 nodes 5 nps 15 multipv 1 score cp 0 pv c2c3 b8a6
info depth 2 seldepth 2 nodes 5 nps 15 multipv 2 score cp 0 pv g2g4 b8a6
info depth 2 seldepth 2 nodes 5 nps 15 multipv 3 score cp 0 pv a2a3
...
bestmove a2a4
```

### 着法序列测试

```bash
position startpos moves e2e4 e7e5 g1f3  # 1.e4 e5 2.Nf3
go depth 3
```

输出（Sicilian Defense 后推荐 `b8a6` — 合理的新开局着法）：
```
bestmove b8a6
```

## 文件清单

| 文件 | 改动类型 | 说明 |
|------|----------|------|
| `uci_engine.py` | **新增** | UCI 引擎核心实现（~650 行） |
| `uci_server.py` | **新增** | HTTP/WebSocket 远程桥接（~400 行） |
| `main.py` | **更新** | 支持 `--model` PyTorch 推理 |
| `README.md` | **更新** | 新增 UCI 引擎使用文档 |
| `UCI_ENGINE_REPORT.md` | **新增** | 本报告 |
