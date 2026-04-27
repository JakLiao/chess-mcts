# chess-mcts-prototype

一个完整的 **AlphaZero 风格国际象棋神经网络自训练原型**，从随机权重开始，通过自对弈（MCTS）+ 神经网络，实现无需人类对局数据的自训练棋类 AI。

## 项目描述

本项目实现了一个 AlphaZero 风格的自训练系统，包含：

- **斯坦利表示法**（Stanley Notation）：18 通道 8×8 棋盘编码
- **ResNet 架构**：可配置残差块数（默认 8 个 block，128 通道），约 260 万参数
- **PUCT 搜索算法**：蒙特卡洛树搜索，结合神经网络先验
- **自对弈训练**：多进程并行数据生成 + PyTorch GPU 训练
- **监督预训练**：支持 Polgar 杀王题、Lichess 残局库等专家数据

## 技术架构

### 神经网络架构（AlphaZero 风格 ResNet）

```
输入: [batch, 18, 8, 8] 斯坦利表示法
  ↓
Conv3x3 (18 → 128) + BN + ReLU
  ↓
残差块 × 8 (可配置 --blocks):
  └─ Conv3x3 (128 → 128) + BN + ReLU
  └─ Conv3x3 (128 → 128) + BN + ReLU
  └─ 跳跃连接 (+)
  └─ ReLU
  ↓
策略头:
  └─ Conv1x1 (128 → 2) + BN + ReLU
  └─ 展平 → FC(128 → 1792) → Softmax
  ↓
价值头:
  └─ Conv1x1 (128 → 1) + BN + ReLU
  └─ 展平 → FC(128 → 64) → ReLU
  └─ FC(64 → 1) → Tanh
  ↓
输出: policy [batch, 2048], value [batch, 1]
```

### PUCT 选择公式

```
U(s,a) = c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
score = Q(s,a) + U(s,a)
```

### 斯坦利表示法（18 通道）

| 平面 | 内容 |
|------|------|
| 0-5 | 白方 兵/马/象/车/后/王 |
| 6-11 | 黑方 兵/马/象/车/后/王 |
| 12 | 所有棋子 |
| 13-16 | 易位权利 WK/WQ/BK/BQ |
| 17 | 吃过路兵 |

### 着法编码（2048 维）

| 范围 | 着法类型 |
|------|---------|
| 0-1791 | 普通着法 (`from_sq × 64 + to_sq`) |
| 1792-1983 | 非后升变（骑士/象/车） |
| 1984-1991 | 吃过路兵（按目标列） |
| 1992-2047 | 未使用 |

### 终局判定

- **三次重复**：同一局面出现 3 次 → 和棋
- **50 步规则**：100 步无吃子/兵移动 → 和棋
- **将死**：无合法着法且被将军 → 负
- **僵局**：无合法着法但未被将军 → 和棋

## 核心文件说明

| 文件 | 用途 |
|------|------|
| `chess_types.py` | 棋盘类型定义（Piece/BoardState/Move）、FEN 解析、着法生成 |
| `game_state.py` | 游戏状态封装（终局判定、重复检测、镜像翻转）、`GameState` 类 |
| `move_encoding.py` | 着法 ↔ 索引双向映射（支持升变、吃过路兵、王车易位） |
| `network_pytorch.py` | PyTorch ResNet 网络（训练 + UCI 引擎推理用） |
| `network.py` | 简化 NumPy 全连接网络（仅用于 `main.py` 推理演示） |
| `mcts.py` | 蒙特卡洛树搜索（PUCT 选点、批量推理） |
| `self_play.py` | 自对弈数据生成（单进程版，`SelfPlayGame` 类） |
| `self_play_parallel.py` | 多进程并行自对弈（基于 `self_play.py`，worker 进程模型） |
| `trainer.py` | 训练器（`Trainer` 类、`train()` 主循环、监督预训练） |
| `pretrain_data.py` | 预训练数据加载（Polgar 习题集、Lichess、残局库） |
| `main.py` | 推理入口（给定 FEN，用 MCTS 搜索最佳着法） |
| `main_train.py` | 训练主入口（整合自对弈 + 训练 + 检查点保存） |
| `uci_engine.py` | UCI 引擎接口（支持 python-chess 兼容 GUI，如 Nibbler） |
| `uci_server.py` | UCI 远程桥接服务器（HTTP/WebSocket，供 iOS 等远程客户端连接） |

## 训练参数

### 主训练参数（`main_train.py`）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--iterations` | 100 | 训练迭代次数 |
| `--games` | 100 | 每次迭代自对弈局数 |
| `--sims` | 200 | 每步 MCTS 模拟次数 |
| `--max-moves` | 400 | 每局最大步数 |
| `--batch-size` | 256 | 训练批量大小 |
| `--lr` | 0.001 | 学习率 |
| `--workers` | 8 | 并行 self-play worker 数量（0=禁用，使用串行） |
| `--blocks` | 8 | 残差块数量 |
| `--channels` | 128 | 通道数 |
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

## 目录结构

```
chess-mcts-prototype/
├── chess_types.py          # 棋盘类型、着法、FEN 解析
├── game_state.py           # 游戏状态（终局、镜像翻转）
├── move_encoding.py        # 着法编码（2048 维）
├── network_pytorch.py      # PyTorch ResNet（训练 + UCI 推理）
├── network.py              # NumPy 简化网络（推理演示用）
├── mcts.py                 # MCTS / PUCT 搜索
├── self_play.py            # 自对弈数据生成（串行）
├── self_play_parallel.py   # 多进程并行自对弈
├── trainer.py              # 训练器
├── pretrain_data.py        # 预训练数据加载
├── main.py                 # 推理入口（MCTS 搜索）
├── main_train.py           # 训练主入口
├── uci_engine.py           # UCI 引擎接口（stdio/TCP 服务器模式）
├── uci_server.py           # UCI HTTP/WebSocket 远程桥接服务器
├── requirements.txt         # Python 依赖
├── models/                 # 模型权重（.pt 文件）
│   ├── model_best.pt       # 最佳模型（loss 最低）
│   ├── model_latest.pt     # 最新模型
│   ├── model_pretrain.pt   # 预训练模型
│   └── model_iter_*.pt     # 每轮检查点
├── data/                   # 预训练数据（可选）
│   └── polgar_puzzles.json # Polgar 4462 杀王习题集
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
cd chess-mcts-prototype
python3 -m venv venv
source venv/bin/activate
pip install torch numpy python-chess
# 或
pip install -r requirements.txt
```

### 2. 测试模式（验证流程）

```bash
python main_train.py --test
```

### 3. 监督预训练 + 自对弈训练

```bash
# 用 Polgar 杀王习题集预训练，再自对弈训练
python main_train.py --pretrain --pretrain-epochs 5
```

### 4. 仅自对弈训练

```bash
# 默认参数（100 迭代，100 局/迭代，200 MCTS 模拟，8 workers）
python main_train.py

# 自定义参数
python main_train.py --iterations 200 --games 50 --sims 100 --batch-size 128

# 从检查点恢复
python main_train.py --resume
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
python3 uci_engine.py --model models/model_latest.pt

# 自定义模拟次数
python3 uci_engine.py --model models/model_latest.pt --sims 400

# 指定设备
python3 uci_engine.py --model models/model_latest.pt --device cpu
```

### 启动引擎（TCP 服务器模式）

```bash
# 监听 9876 端口
python3 uci_engine.py --model models/model_latest.pt --server --port 9876

# 监听所有网卡（供远程连接）
python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0
```

### 启动远程桥接服务器（HTTP/WebSocket）

```bash
# 服务器自动启动引擎子进程，提供 HTTP API 和 WebSocket 接口
python3 uci_server.py --model models/model_latest.pt --port 8080

# 自定义 MCTS 模拟次数
python3 uci_server.py --model models/model_latest.pt --engine-sims 400 --port 8080
```

服务启动后可访问 `http://localhost:8080/` 查看 API 文档。

### UCI 命令示例

```bash
# 测试 UCI 协议
echo -e "uci\nisready\nposition startpos moves e2e4\ngo depth 5\nquit" \
  | python3 uci_engine.py --model models/model_latest.pt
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
   python3 uci_engine.py --model models/model_latest.pt --server --port 9876
   ```
3. 在 Nibbler 中：Settings → Engines → Add Engine → TCP 引擎
   - 地址：`<Mac的IP地址>:9876`
   - 名称：`ChessMCTS`

**远程连接（SSH 隧道）**：
1. 在 Mac/PC 上启动引擎（localhost）：
   ```bash
   python3 uci_engine.py --model models/model_latest.pt --server --port 9876 --host 127.0.0.1
   ```
2. 在 iOS 设备上建立 SSH 隧道：
   ```bash
   ssh -L 9876:localhost:9876 user@<Mac的IP地址>
   ```
3. 在 Nibbler 中连接 `localhost:9876`

**HTTP 远程桥接**：
1. 启动桥接服务器：
   ```bash
   python3 uci_server.py --model models/model_latest.pt --port 8080 --host 0.0.0.0
   ```
2. 通过 WebSocket 连接 `ws://<服务器IP>:8080/ws`

### main.py 推理模式

```bash
# 使用 PyTorch 模型（推荐）
python3 main.py --model models/model_latest.pt --sims 400

# 使用 NumPy 网络（默认）
python3 main.py --sims 100

# 特定局面
python3 main.py "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
```

---

## 与 lc0 的差距

[lc0](https://github.com/LeelaChessZero/lc0)（Leela Chess Zero）是本项目的参照目标，但两者存在巨大差距：

| 维度 | lc0 | 本原型 |
|------|-----|--------|
| 训练数据 | 数亿局自对弈 | 数百~数千局 |
| 网络规模 | ~90M 参数（20 block × 512 通道） | ~2.6M 参数（8 block × 128 通道） |
| 训练硬件 | 数百张 GPU/TPU | 单张 GPU |
| 搜索算法 | LZ0 增强 PUCT + 动态温度 | 标准 PUCT |
| 特征工程 | 大量手工特征 + 最新论文改进 | 斯坦利表示法（基本版） |
| 残局库 | Syzygy 残局库（7 子以内） | 无（仅基本终局判定） |
| 强化学习 | 成熟的自对弈 + 对抗训练 | 简单迭代循环 |
| **ELO 评级** | ~3300+（顶级开源引擎） | 约 800-1200（入门水平） |

**结论**：本原型展示了 AlphaZero 风格自训练的核心流程，但因规模、训练量、算法优化等限制，棋力远不及成熟开源引擎。

## 已知局限

⚠️ **这是一个原型系统，存在以下已知局限：**

1. **棋力有限**：网络规模小（2.6M 参数）、训练数据少，棋力约 800-1200 ELO，远低于 lc0（3300+）
2. **无升变着法编码**：当前 `network.py`（NumPy 推理版）未包含升变编码，与 `network_pytorch.py` 不一致
3. **无置换表**：相同局面在不同搜索路径下会重复搜索，无法复用
4. **无搜索深度限制**：MCTS 不限制搜索深度，可能在某些局面产生超长搜索
5. **过拟合风险**：小规模网络 + 少量数据容易过拟合，需要更多迭代和数据
6. **数据增强单一**：仅使用镜像翻转，未使用其他增强策略（如随机噪声）
7. **CPU-GPU 调度**：并行自对弈为 CPU-bound，多 worker 时 GPU 可能空闲等待
8. **无学习率调度策略**：当前使用固定步长调度，不够精细
9. **无早停策略**：训练迭代次数需要手动指定，可能需要多次试验

## 扩展方向

- 添加置换表（Transposition Table）避免重复搜索
- 支持分布式自对弈（多机多 GPU）
- 实现 LZ0 增强 PUCT（动态温度、探索奖励）
- 添加升变着法编码到 `network.py` 推理版
- 集成 Syzygy 残局库提升残局质量
- 实现真正的 Zobrist 哈希加速局面比较
- 添加对抗训练（与历史最佳模型对弈）
- 学习率余弦退火或 OneCycleLR 调度
