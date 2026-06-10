# chess-mcts-prototype

一个完整的 **AlphaZero 风格国际象棋神经网络自训练原型**，从随机权重开始，通过自对弈（MCTS）+ 神经网络，实现无需人类对局数据的自训练棋类 AI。

## 快速启动

```bash
# 训练（从 Iteration 1 开始，自动跳过 pretrain）
cd ~/.openclaw/workspace-coding/chess-mcts-prototype
PYTHONUNBUFFERED=1 nohup python3 -m entry.main_train --resume > logs/training.log 2>&1 &

# 查看进度
tail -f logs/training.log

# 运行单元测试（test_temperature.py 是独立脚本，需 model_best.pt，跳过）
PYTHONPATH=. python3 -m pytest tests/ -v --ignore=tests/test_temperature.py
```

详细脚本说明见 [docs/SCRIPTS.md](docs/SCRIPTS.md)。

## 项目描述

本项目实现了一个 AlphaZero 风格的自训练系统，包含：

- **斯坦利表示法**（Stanley Notation）：19 通道 8×8 棋盘编码（18 Stanley + 1 side-to-move）
- **ResNet 架构**：可配置残差块数（默认 8 个 block，168 通道），约 438 万参数
- **PUCT 搜索算法**：蒙特卡洛树搜索，结合神经网络先验
- **自对弈训练**：多进程并行数据生成 + PyTorch GPU 训练
- **监督预训练**：支持 Polgar 杀王题、Lichess 残局库等专家数据
- **置换表（Transposition Table）**：跨搜索路径复用评估结果

## 技术架构

### 神经网络架构（AlphaZero 风格 ResNet）

```
输入: [batch, 19, 8, 8] 斯坦利表示法（18 平面 + 1 side-to-move）
  ↓
Conv3x3 (19 → 168) + BN + ReLU
  ↓
残差块 × 8 (可配置 --blocks):
  └─ Conv3x3 (168 → 168) + BN + ReLU
  └─ Conv3x3 (168 → 168) + BN + ReLU
  └─ 跳跃连接 (+)
  └─ ReLU
  ↓
策略头:
  └─ Conv1x1 (168 → 2) + BN + ReLU
  └─ 展平 → FC(128 → 2000) → Softmax
  ↓
价值头（GAP + MaxPool 双路径，避免单一池化塌缩为常数）:
  └─ GAP:  AvgPool → FC(168 → 64) → ReLU
  └─ MaxPool: MaxPool → FC(168 → 64) → ReLU
  └─ Concat(64+64=128) → FC(128 → 1) → Tanh
  ↓
输出: policy [batch, 2000], value [batch, 1] ∈ [-1, 1]
```

### PUCT 选择公式

```
U(s,a) = c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
score = Q(s,a) + U(s,a)
```

根节点额外叠加 Dirichlet 噪声（α=0.3, ε=0.25）打破自对弈对称性。

### 斯坦利表示法（19 通道）

| 平面 | 内容 |
|------|------|
| 0-5 | 白方 兵/马/象/车/后/王 |
| 6-11 | 黑方 兵/马/象/车/后/王 |
| 12 | 所有棋子（任一方） |
| 13-16 | 易位权利 WK / WQ / BK / BQ |
| 17 | 吃过路兵目标格 |
| 18 | 当前走棋方（白=1, 黑=0） |

### 着法编码（2000 维 canonical 字典）

| 类型 | 数量 | 说明 |
|------|------|------|
| 普通着法 | 1792 | `from_sq × 64 + to_sq` 形式（实际采样的合法组合） |
| 吃过路兵 | 28 | 按 from × to 编码，extra = -1 标识 |
| 升变 | 176 | 兵升变到后/车/象/马（extra = 2/3/4/5） |
| 王车易位 | 4 | WK / WQ / BK / BQ（extra = 字符串） |
| **合计** | **2000** | 从 10000 局随机对局采样（seed=42），缓存到 `.canonical_moves_cache.json` |

非法着法 `move_to_index()` 返回 `-1`。

### 终局判定

- **三次重复**：同一局面出现 3 次 → 和棋
- **50 步规则**：100 步无吃子/兵移动 → 和棋
- **将死**：无合法着法且被将军 → 负
- **僵局**：无合法着法但未被将军 → 和棋

## 核心文件说明

| 文件 | 用途 |
|------|------|
| `src/chess_types.py` | 棋盘类型定义（Piece/BoardState/Move）、FEN 解析、着法生成 |
| `src/game_state.py` | 游戏状态封装（终局判定、重复检测、镜像翻转）、`GameState` 类 |
| `src/move_encoding.py` | 着法 ↔ 索引双向映射（支持升变、吃过路兵、王车易位）；维护 2000 canonical moves 缓存 |
| `src/network_pytorch.py` | PyTorch ResNet 网络（训练 + UCI 引擎推理用） |
| `src/network.py` | 简化 NumPy 全连接网络（仅用于 `main.py` 推理演示） |
| `src/mcts.py` | UCI 引擎版 MCTS（独立实现，使用 PUCT_C1=1.5 + PUCT_C2=19652） |
| `src/self_play.py` | 自对弈数据生成（两阶段批量 MCTS）+ 多进程并行（`generate_parallel_games`） |
| `src/transposition_table.py` | 置换表（开放寻址 + 线性探测，避免重复评估相同局面） |
| `src/trainer.py` | 训练器（`Trainer` 类、`train()` 主循环、监督预训练、学习率调度） |
| `src/pretrain_data.py` | 预训练数据加载（Polgar 习题集、Lichess、残局库） |
| `src/uci_engine.py` | UCI 引擎接口（stdio/TCP 服务器模式） |
| `src/uci_server.py` | UCI 远程桥接服务器（HTTP/WebSocket，供 iOS 等远程客户端连接） |
| `entry/main.py` | 推理入口（给定 FEN，用 MCTS 搜索最佳着法） |
| `entry/main_train.py` | 训练主入口（整合自对弈 + 训练 + 检查点保存） |
| `bridge/` | Windows Nibbler 桥接工具（C# 源码 + build 脚本 + uci_bridge_nibbler.py） |

## 训练参数

### 主训练参数（`python -m entry.main_train`）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--iterations` | 100 | 训练迭代次数 |
| `--games` | 100 | 每次迭代自对弈局数 |
| `--sims` | 800 | 每步 MCTS 模拟次数（AlphaZero 原版值） |
| `--max-moves` | 400 | 每局最大步数 |
| `--batch-size` | 512 | 训练批量大小 |
| `--lr` | 0.001 | 学习率（Adam） |
| `--workers` | 16 | 并行 self-play worker 数量（0=禁用，使用串行） |
| `--blocks` | 8 | 残差块数量 |
| `--channels` | 168 | 通道数 |
| `--pretrain` | False | 是否启用监督预训练 |
| `--pretrain-data` | `data/polgar_puzzles.json` | 预训练数据路径或 URL |
| `--pretrain-epochs` | 5 | 预训练轮数 |
| `--pretrain-games` | 100000 | 最大使用预训练数据条数 |
| `--pretrain-lr` | 0.0001 | 预训练学习率 |
| `--resume` | False | 从最新检查点恢复训练 |
| `--checkpoint-every` | 10 | 每隔几次迭代保存检查点 |
| `--test` | False | 测试模式（生成 5 局少量数据验证流程） |
| `--device` | auto | 指定设备（`cuda`/`cpu`），默认自动选择 |
| `--verbose` | False | 打印详细信息 |
| `--model-dir` | `models/` | 模型保存目录 |

### 学习率调度

`trainer.py` 实现 **warmup + cosine annealing**：
- 前 3 个 epoch：LR 线性从 0 升至 `lr`（warmup）
- 之后：按余弦曲线从 `lr` 衰减到接近 0

## 目录结构

```
chess-mcts-prototype/
├── src/                       # 核心源代码
│   ├── chess_types.py         # 棋盘类型、着法、FEN 解析
│   ├── game_state.py          # 游戏状态（终局、镜像翻转）
│   ├── move_encoding.py       # 着法编码（2000 canonical moves）
│   ├── network_pytorch.py     # PyTorch ResNet（训练 + UCI 推理）
│   ├── network.py             # NumPy 简化网络（推理演示用）
│   ├── mcts.py                # UCI 引擎版 MCTS（独立实现）
│   ├── self_play.py           # 自对弈数据生成 + 多进程并行
│   ├── transposition_table.py # 置换表
│   ├── trainer.py             # 训练器（含学习率调度）
│   ├── pretrain_data.py       # 预训练数据加载
│   ├── uci_engine.py          # UCI 引擎接口
│   ├── uci_server.py          # UCI 远程桥接服务器
│   └── requirements.txt       # Python 依赖
├── entry/                     # 入口脚本
│   ├── main.py                # 推理入口（MCTS 搜索）
│   └── main_train.py          # 训练主入口
├── bridge/                    # Windows Nibbler 桥接
│   ├── uci_bridge.cs          # C# 桥接源码
│   ├── tcp_bridge_nibbler.py  # Python 版桥接
│   ├── build.ps1 / build.bat  # Windows 编译脚本
│   └── bridge.cfg             # 桥接配置
├── tests/                     # 单元测试
│   ├── test_color_alternation.py
│   ├── test_mirror_augmentation.py
│   ├── test_uci_wdl_output.py
│   ├── test_value_perspective.py
│   ├── test_wdl_labels.py
│   └── test_temperature.py    # 独立诊断脚本（需 model_best.pt）
├── models/                    # 模型权重（.pt 文件，已 gitignore）
│   ├── model_best.pt          # 最佳模型（loss 最低）
│   ├── model_latest.pt        # 最新模型
│   ├── model_pretrain.pt      # 预训练模型
│   └── model_iter_*.pt        # 每轮检查点
├── data/                      # 预训练数据（已 gitignore）
│   ├── polgar_puzzles.json    # Polgar 4462 杀王习题集
│   ├── lichess_db_puzzle.csv.zst
│   └── syzygy/                # Syzygy 残局库（可选）
├── logs/                      # 训练输出（已 gitignore）
├── docs/                      # 详细文档
├── venv/                      # Python 虚拟环境（已 gitignore）
├── .canonical_moves_cache.json  # canonical moves 缓存（已 gitignore）
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
cd chess-mcts-prototype
python3 -m venv venv
source venv/bin/activate
pip install -r src/requirements.txt
# 或手动：pip install torch numpy python-chess pytest
```

### 2. 测试模式（验证流程）

```bash
python -m entry.main_train --test --sims 50 --workers 4
```

### 3. 监督预训练 + 自对弈训练

```bash
# 用 Polgar 杀王习题集预训练，再自对弈训练
python -m entry.main_train --pretrain --pretrain-epochs 5
```

### 4. 仅自对弈训练

```bash
# 默认参数（100 迭代，100 局/迭代，800 MCTS 模拟，16 workers）
python -m entry.main_train

# 自定义参数
python -m entry.main_train --iterations 200 --games 50 --sims 400 --batch-size 256

# 从检查点恢复
python -m entry.main_train --resume
```

### 5. 查看模型

```bash
ls -la models/
# model_best.pt   - 最佳模型
# model_latest.pt - 最新模型
# model_iter_*.pt - 每轮检查点
```

## UCI 引擎（与 Nibbler 等 GUI 配合）

ChessMCTS 支持标准 UCI 协议，可以与任何 UCI 兼容的国际象棋 GUI 配合使用（如 Nibbler、Cute Chess、Scid 等）。

### 启动引擎（stdio 模式）

```bash
# 基本用法
python3 src/uci_engine.py --model models/model_latest.pt

# 自定义模拟次数
python3 src/uci_engine.py --model models/model_latest.pt --sims 400

# 指定设备
python3 src/uci_engine.py --model models/model_latest.pt --device cpu
```

### 启动引擎（TCP 服务器模式）

```bash
# 监听 9876 端口
python3 src/uci_engine.py --model models/model_latest.pt --server --port 9876

# 监听所有网卡（供远程连接）
python3 src/uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0
```

### 启动远程桥接服务器（HTTP/WebSocket）

```bash
# 服务器自动启动引擎子进程，提供 HTTP API 和 WebSocket 接口
python3 src/uci_server.py --model models/model_latest.pt --port 8080

# 自定义 MCTS 模拟次数
python3 src/uci_server.py --model models/model_latest.pt --engine-sims 400 --port 8080
```

服务启动后可访问 `http://localhost:8080/` 查看 API 文档。

### UCI 命令示例

```bash
# 测试 UCI 协议
echo -e "uci\nisready\nposition startpos moves e2e4\ngo depth 5\nquit" \
  | python3 src/uci_engine.py --model models/model_latest.pt
```

在 UCI GUI 中支持的命令：
- `uci` / `isready` / `ucinewgame`
- `position fen <fen>` / `position startpos moves e2e4 e7e5 ...`
- `go depth <n>` / `go movetime <ms>` / `go infinite`
- `stop`（停止当前搜索）
- `setoption name MultiPV value 3`（多路搜索）
- `setoption name Threads value 1`
- `quit`

### Nibbler 连接方式

**本地连接（推荐）**：
1. 确保 Mac/PC 与 iOS 设备在同一局域网
2. 在 Mac/PC 上启动引擎：
   ```bash
   python3 src/uci_engine.py --model models/model_latest.pt --server --port 9876
   ```
3. 在 Nibbler 中：Settings → Engines → Add Engine → TCP 引擎
   - 地址：`<Mac的IP地址>:9876`
   - 名称：`ChessMCTS`

**远程连接（SSH 隧道）**：
1. 在 Mac/PC 上启动引擎（localhost）：
   ```bash
   python3 src/uci_engine.py --model models/model_latest.pt --server --port 9876 --host 127.0.0.1
   ```
2. 在 iOS 设备上建立 SSH 隧道：
   ```bash
   ssh -L 9876:localhost:9876 user@<Mac的IP地址>
   ```
3. 在 Nibbler 中连接 `localhost:9876`

---

### Windows Nibbler 连接（uci_bridge.exe）

Windows 版 Nibbler 只能选择本地 `.exe` 文件作为引擎，无法直接通过 TCP 连接远程 UCI 引擎。
`uci_bridge.exe` 作为一个本地"桥"程序，将 Nibbler 的 stdin/stdout UCI 协议转为 TCP 连接到 WSL 中运行的引擎。

```
[Nibbler Windows] --stdin/stdout UCI--> [uci_bridge.exe] --TCP--> [uci_engine.py :9876 (WSL)]
```

#### 准备工作

1. **确保 WSL IP 可达**：
   ```bash
   hostname -I | awk '{print $1}'
   ```
   记录输出的 IP 地址，例如 `172.17.173.208`。

2. **在 WSL 中启动引擎 TCP 服务器**：
   ```bash
   cd ~/chess-mcts-prototype
   python3 src/uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0
   ```

#### 编译 bridge（Windows PowerShell）

```powershell
# 1. 打开 PowerShell，进入 bridge 目录
cd bridge

# 2. 运行编译脚本（推荐）
.\build.ps1

# 或者用 .NET Framework CSC（需 Visual Studio Developer Prompt）
.\build.bat
```

> 编译产物：`bridge/uci_bridge.exe`

#### 使用 bridge

```batch
# 3. 在 Windows cmd/PowerShell 中运行 bridge
uci_bridge.exe <WSL_IP> 9876

# 例如：
uci_bridge.exe 172.17.173.208 9876
```

#### 在 Nibbler 中配置引擎

1. 打开 Nibbler → Settings → Engines → Add Engine
2. 选择 "Executable" 类型
3. 浏览并选择 `uci_bridge.exe` 的完整路径
4. 引擎名称填 `ChessMCTS`（可选）
5. 确认添加，然后在引擎列表中启用

> **注意**：首次运行时，Windows 防火墙可能会弹出提示，选择"允许访问"即可。

#### 工作原理

- bridge 接收 Nibbler 通过 stdin 发送的 UCI 命令（如 `position startpos moves e2e4`）
- 将命令通过 TCP 转发给 WSL 中的 `uci_engine.py`
- 将引擎的 UCI 响应（如 `info depth ...`、`bestmove e2e4`）从 TCP 接收后写入 stdout
- 收到 `quit` 命令后优雅退出

#### 常见问题

| 问题 | 解决方案 |
|------|---------|
| "Connection failed" | 检查 WSL IP 是否正确，确保引擎已启动并监听 0.0.0.0 |
| 防火墙阻止 | 在 Windows 防火墙中允许 `uci_bridge.exe` 的公用网络访问 |
| 连接后无响应 | 检查 WSL 防火墙 `sudo iptables -L` 或暂时关闭 `sudo iptables -F` |

---

**HTTP 远程桥接**：
1. 启动桥接服务器：
   ```bash
   python3 src/uci_server.py --model models/model_latest.pt --port 8080 --host 0.0.0.0
   ```
2. 通过 WebSocket 连接 `ws://<服务器IP>:8080/ws`

### main.py 推理模式

```bash
# 使用 PyTorch 模型（推荐）
python3 entry/main.py --model models/model_latest.pt --sims 400

# 使用 NumPy 网络（默认）
python3 entry/main.py --sims 100

# 特定局面
python3 entry/main.py "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
```

---

## 与 lc0 的差距

[lc0](https://github.com/LeelaChessZero/lc0)（Leela Chess Zero）是本项目的参照目标，但两者存在巨大差距：

| 维度 | lc0 | 本原型 |
|------|-----|--------|
| 训练数据 | 数亿局自对弈 | 数百~数千局 |
| 网络规模 | ~90M 参数（20 block × 512 通道） | ~4.38M 参数（8 block × 168 通道） |
| 训练硬件 | 数百张 GPU/TPU | 单张 GPU |
| 搜索算法 | LZ0 增强 PUCT + 动态温度 | 标准 PUCT（self-play） / PUCT_C1+PUCT_C2（UCI 引擎） |
| 特征工程 | 大量手工特征 + 最新论文改进 | 斯坦利表示法 + side-to-move（19 通道） |
| 残局库 | Syzygy 残局库（7 子以内） | 无（仅基本终局判定） |
| 强化学习 | 成熟的自对弈 + 对抗训练 | 简单迭代循环 |
| **ELO 评级** | ~3300+（顶级开源引擎） | 约 800-1200（入门水平） |

**结论**：本原型展示了 AlphaZero 风格自训练的核心流程，但因规模、训练量、算法优化等限制，棋力远不及成熟开源引擎。

## 已知局限

⚠️ **这是一个原型系统，存在以下已知局限：**

1. **棋力有限**：网络规模小（4.38M 参数）、训练数据少，棋力约 800-1200 ELO，远低于 lc0（3300+）
2. **无升变着法编码**：`network.py`（NumPy 推理版）未包含升变编码，与 `network_pytorch.py` 不一致
3. **无搜索深度限制**：MCTS 不限制搜索深度，可能在某些局面产生超长搜索
4. **过拟合风险**：小规模网络 + 少量数据容易过拟合，需要更多迭代和数据
5. **数据增强单一**：仅使用镜像翻转，未使用其他增强策略（如随机噪声）
6. **CPU-GPU 调度**：并行自对弈为 CPU-bound，多 worker 时 GPU 可能空闲等待
7. **无对抗训练**：当前仅与"自己"对弈，未与历史最佳模型对弈
8. **early stopping / 模型选择策略粗糙**：仅按 `best_loss` 选择，缺少与历史模型的盲测对比

### 已实现（不属于局限）

✅ 置换表（`transposition_table.py`）— 跨搜索路径复用 Zobrist 哈希命中的评估  
✅ 学习率调度（warmup + cosine annealing，trainer.py 内置 LambdaLR）  
✅ 多进程并行自对弈（`generate_parallel_games`，spawn 进程池 + imap_unordered）  
✅ 截断游戏 value 估计（MCTS equilibrium value，避免 0% 白胜的 value 视角 bug）  
✅ 价值头双路径设计（GAP + MaxPool 避免塌缩为常数）  
✅ 数据镜像增强（`data_augmentation=True` 默认启用）

## 扩展方向

- 实现 LZ0 增强 PUCT（动态温度、探索奖励）
- 集成 Syzygy 残局库提升残局质量
- 添加对抗训练（与历史最佳模型对弈）
- 分布式自对弈（多机多 GPU）
- OneCycleLR / 自适应学习率调度
- 完善 NumPy 网络（`network.py`）的升变着法编码
