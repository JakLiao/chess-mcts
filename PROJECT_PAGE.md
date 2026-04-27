# chess-mcts-prototype 产品介绍

> 本文档供 Agent 协作参考，涵盖技术架构、核心模块、当前训练状态，以及与成熟开源引擎 lc0 的诚实对比。

---

## 一、项目概述

**项目名称：** chess-mcts-prototype

**定位：** AlphaZero 风格国际象棋神经网络自训练原型

**核心目标：** 从随机权重开始，通过 self-play + MCTS + 神经网络，实现无需人类对局数据的自训练棋类 AI。

**项目路径：** `~/.openclaw/workspace-coding/chess-mcts-prototype/`

**技术栈：** Python 3 + PyTorch + multiprocessing

**训练硬件：** CUDA GPU（自动检测，可用 CPU 回退）

**网络规模：** 2,653,191 参数（8 残差块 × 128 通道）

---

## 二、系统架构

### 2.1 整体数据流

```
[初始权重] → [自对弈数据生成] → [训练集] → [神经网络训练] → [新权重]
                                      ↑                              │
                                      └──────────────────────────────┘
                                           (每轮迭代更新)
```

### 2.2 训练迭代循环

```
迭代 iteration:
  1. 自对弈 (generate_parallel_games)
     - 多进程 worker 并行跑 N 局游戏
     - 每局: MCTS 搜索 → 着法采样 → 记录 (state, policy, value)
     - 数据增强: 镜像翻转
  2. 训练 (trainer.train_epoch)
     - 策略损失: 交叉熵 (MCTS 访问分布 vs 预测分布)
     - 价值损失: MSE (终局结果 vs 预测价值)
     - 梯度裁剪: max_norm=1.0
  3. 保存检查点
     - model_latest.pt (最新)
     - model_best.pt (loss 最低)
     - model_iter_N.pt (每轮)
```

### 2.3 自对弈数据格式

每步产生的训练样本：

```python
{
    'state': np.ndarray,   # [18, 8, 8] 斯坦利表示法
    'policy': np.ndarray,  # [2048] MCTS 访问频率归一化分布
    'value': float,        # 从该方视角: +1(胜)/0(和)/-1(负)
    'mirror': bool,        # 是否为镜像增强样本
}
```

---

## 三、核心模块

### 3.1 `chess_types.py` — 棋盘状态与着法

**职责：** 棋子编码、FEN 解析、着法生成与合法性检查。

**关键类型：**

| 名称 | 说明 |
|------|------|
| `Piece(IntEnum)` | 0=空, 1-6 白方兵/马/象/车/后/王, 7-12 黑方 |
| `BoardState` | 棋盘状态：8×8 阵列、应走方、易位权利、吃过路兵、50步计时 |
| `Move = Tuple[int, int, ...]` | 着法格式：`from_sq, to_sq` 或 `from_sq, to_sq, promotion/-1` |

**核心方法：**

| 方法 | 说明 |
|------|------|
| `set_from_fen(fen)` | 从 FEN 字符串解析棋盘 |
| `generate_legal_moves()` | 生成所有合法着法（含升变、易位、吃过路兵） |
| `make_move(move)` | 执行着法，返回新 BoardState（不可变） |
| `is_in_check(is_white)` | 检查是否被将军 |
| `is_square_attacked(square, by_white)` | 检查某格是否被攻击 |

---

### 3.2 `game_state.py` — 游戏状态与终局判定

**职责：** 在 `BoardState` 基础上叠加终局判定（将死/僵局/三次重复/50步规则）。

**核心方法：**

| 方法 | 说明 |
|------|------|
| `is_game_over()` | 返回 `(is_over, result, value)` |
| `get_result()` | 从白方视角返回 +1/-1/0 |

**终局判定逻辑：**

1. **将死** — 无合法着法且被将军 → 负
2. **僵局** — 无合法着法但未被将军 → 和
3. **三次重复** — 同一 Zobrist hash 出现 3 次 → 和
4. **50 步规则** — 100 步无吃子/兵移动 → 和

**镜像增强：**
- `mirror_board_state(state)` — 翻转棋盘行 + 换边，用于数据增强
- `mirror_move(move)` — 对应镜像后的着法

---

### 3.3 `move_encoding.py` — 着法编码（2048维）

**职责：** 将 UCI 着法映射到 0-2047 索引空间。

**编码空间设计：**

| 范围 | 索引 | 着法类型 |
|------|------|---------|
| 0-1791 | 普通着法 + 后升变 | `from_sq × 64 + to_sq` |
| 1792-1983 | 非后升变 | Knight/Bishop/Rook 升变，`from_sq` 分区 |
| 1984-1991 | 吃过路兵 | 按目标列 `e4` → 列 4 |
| 1992-1995 | 王车易位 | WK/WQ/BK/BQ |

**验证：** 依赖 `python-chess` 验证覆盖所有合法着法。

---

### 3.4 `network_pytorch.py` — ResNet 神经网络（主力实现）

**职责：** AlphaZero 风格卷积网络的前向传播与张量构建。

**架构（8 残差块 × 128 通道）：**

```
输入: [batch, 18, 8, 8] 斯坦利表示法
  ↓
Conv3x3 (18→128) + BN + ReLU
  ↓
ResidualBlock × 8:
    Conv3x3 (128→128) + BN + ReLU
    Conv3x3 (128→128) + BN
    残差加法 + ReLU
  ↓
策略头:
    Conv1x1 (128→2) + BN + ReLU
    Flatten → FC(128→2048) → Softmax
  ↓
价值头:
    Conv1x1 (128→1) + BN + ReLU
    Flatten → FC(64) → ReLU → FC(1) → Tanh
  ↓
输出: policy [batch, 2048], value [batch, 1]
```

**参数量：** 2,653,191

**输入张量构建（`board_to_tensor`）：**

将 BoardState 转换为 18×8×8 斯坦利表示法（见 3.5 节）。

---

### 3.5 斯坦利表示法（Stanley Board Representation）

**18 通道 8×8 平面编码：**

| 平面索引 | 内容 | 说明 |
|---------|------|------|
| 0 | W_PAWN | 白兵 |
| 1 | W_KNIGHT | 白马 |
| 2 | W_BISHOP | 白象 |
| 3 | W_ROOK | 白车 |
| 4 | W_QUEEN | 白后 |
| 5 | W_KING | 白王 |
| 6-11 | 同上，黑方 | 黑方六种棋子 |
| 12 | All Pieces | 所有棋子（布尔） |
| 13 | CASTLING_WK | 白方短易位权 |
| 14 | CASTLING_WQ | 白方长易位权 |
| 15 | CASTLING_BK | 黑方短易位权 |
| 16 | CASTLING_BQ | 黑方长易位权 |
| 17 | En Passant | 吃过路兵目标列（归一化 0-1） |

**注：** 相比 lc0 的 112 通道输入（历史 8 步 × 14 特征），本项目仅用当前局面 18 通道，缺少历史信息和更丰富的特征。

---

### 3.6 `mcts.py` — MCTS/PUCT 算法（旧版单进程）

**职责：** 基础 MCTS 实现，供 `mcts.py` 自身调试用。

**PUCT 选择公式：**

```
U(s,a) = PUCT_C1 × P(s,a) × √(log(N_parent)) / (1 + N_child)
score = Q(s,a) + U(s,a)
```

其中 `PUCT_C1 = 1.25`。

**搜索流程：**

```
search(root_state):
  for sim in range(num_simulations):
    _run_simulation(root)

_run_simulation(node):
  if node.is_terminal: return terminal_value
  if not node.is_expanded:
    expand_and_evaluate(node)  # NN 推理 + 创建子节点
    return nn_value
  child = puct_select(node)    # 选择最优子节点
  value = _run_simulation(child)
  backup(node, value)          # 反向传播
  return value
```

---

### 3.7 `self_play.py` — 自对弈数据生成（主力版）

**职责：** 使用批量 GPU 推理优化版 MCTS 生成训练数据。

**核心优化：Interleaved Micro-Batch**

```
每 NUM_SIMS_PER_BATCH=8 次模拟后：
  1. 收集所有未展开节点（去重）
  2. 批量堆叠 → GPU 推理
  3. 一次性创建所有子节点 + prior
```

**`SelfPlayGame.play()` 流程：**

```
1. 初始化 GameState（标准开局）
2. while not game_over:
     best_move, move_probs = mcts.search(state)
     记录 (state, policy, value) 样本
     镜像增强：镜像棋盘 + 镜像着法 → 额外样本
     state = state.make_move(best_move)
3. 反向传播终局结果到所有历史样本
4. 返回样本列表 + 终局结果
```

---

### 3.8 `self_play_parallel.py` — 多进程自对弈

**职责：** 使用 `multiprocessing.Pool`（spawn 模式）并行生成多局游戏。

**架构：**

```
主进程:
  1. 将当前网络权重写入临时文件
  2. 创建 N 个 worker 进程（spawn，避免 CUDA fork 问题）
  3. imap_unordered 异步收集结果（谁先完成谁先返回）
  4. 汇总所有局数据

Worker 进程:
  1. 从权重文件加载网络（避免 pickle torch 模型）
  2. 跑一局完整游戏
  3. 返回该局所有样本
```

**WSL2/Linux CUDA 环境必须使用 `spawn` 启动方式**，否则子进程会继承父进程 CUDA 状态导致崩溃。

---

### 3.9 `trainer.py` — 训练循环

**`Trainer.train_step`：**

```python
# 前向传播
pred_policy, pred_value = net(states)

# 策略损失：交叉熵（target = MCTS 访问分布）
policy_loss = -Σ target_policy × log(pred_policy)

# 价值损失：MSE（target = 终局结果 +1/-1/0）
value_loss = mean((pred_value - target_value)²)

# 总损失
total_loss = policy_loss + value_loss

# 反向传播 + 梯度裁剪（max_norm=1.0）
```

**学习率调度：** `StepLR(step_size=100, gamma=0.9)`

---

### 3.10 `pretrain_data.py` — 预训练数据加载

**支持数据源：**

| 数据源 | 规模 | 加载方式 |
|--------|------|---------|
| Polgar 4462 杀王习题集 | 4,462 题 | 自动从 GitHub 下载 JSON |
| Lichess Puzzle DB | 588 万题 | 本地 CSV/CSV.zst |
| Syzygy Tablebase | ~500MB | 本地 .rtbw/.rtbz 二进制文件 |

**预训练流程：**

```
1. 加载专家习题（FEN + 专家着法）
2. 用当前网络推理每个局面 → prior policy
3. policy 目标 = 专家着法的 one-hot（不是 MCTS 分布）
4. value 目标 = +1.0（解题成功）
5. 低学习率监督学习（LR=0.0001，3-5 epochs）
```

**当前状态：** 已完成 Polgar 4462 题预训练（4,462 题 → 8,924 镜像样本）。

---

### 3.11 `main_train.py` — 训练主入口

**常用命令：**

```bash
# 默认训练：预训练 + 自对弈迭代
python main_train.py --pretrain

# 测试模式（少量数据验证流程）
python main_train.py --test

# 从检查点恢复
python main_train.py --resume

# 调参示例
python main_train.py --iterations 100 --games 50 --sims 100 --workers 4
```

---

## 四、技术细节

### 4.1 双网络实现

项目包含**两套**神经网络实现：

| 文件 | 类型 | 用途 |
|------|------|------|
| `network_pytorch.py` | PyTorch ResNet（主力） | 训练 + GPU 推理 |
| `network.py` | 纯 NumPy 全连接（备用） | CPU 推理、无 PyTorch 环境 |

两者接口兼容，均接受 `[batch, 18, 8, 8]` 输入，输出 `(policy, value)`。

### 4.2 双 MCTS 实现

| 文件 | 特点 |
|------|------|
| `mcts.py` | 单进程 Python，每次模拟单独 NN 推理（慢） |
| `self_play.py` | 批量 GPU 推理优化，Interleaved Micro-Batch（主力） |

### 4.3 两套着法编码

| 文件 | 特点 |
|------|------|
| `move_encoding.py` | 完整 2048 维，支持升变/吃过路兵/易位 |
| `network.py` 内嵌 | 简化版，调用 `move_encoding` |

### 4.4 模型文件

```
models/
├── model_pretrain.pt     # Polgar 预训练后权重 (~32MB)
├── model_iter_1.pt       # 第1轮迭代
├── model_iter_2.pt
├── model_iter_3.pt
├── model_iter_4.pt
├── model_iter_5.pt
├── model_latest.pt        # 最新权重
└── model_best.pt          # loss 最低的权重
```

---

## 五、当前训练状态

**训练时间：** 2026-04-27

**已完成：**

- ✅ Polgar 4462 杀王习题集预训练（3 epochs，LR=0.0001）
  - 预训练 loss: 7.2008（policy=7.1302, value=0.0706）
  - 样本量: 8,924（4,462 原题 + 4,462 镜像）
- ✅ 5 轮自对弈训练迭代（每轮 100 局 × 400 MCTS 模拟）
  - 当前最新权重: `model_iter_5.pt`
  - 最佳权重: `model_best.pt`（对应 `model_iter_2.pt`，后两轮 loss 未更优）

**当前网络水平：**
- 权重随机初始化 + 少量训练 → **极弱**，约 800-1200 Elo 水平（远低于人类初学者）
- 尚未学习开局知识，主要靠 MCTS 模拟随机探索
- 预训练提供了部分战术意识（杀王题），但无法稳定执行

**训练瓶颈：**
- MCTS 推理速度慢（Python 单线程 + 小批量 GPU）
- 自对弈数据量不足（每轮仅 100 局 × ~80 步 ≈ 8,000 样本/迭代）

---

## 六、与 lc0 全面对比

lc0（Leela Chess Zero）是当前最成熟的 AlphaZero 风格开源国际象棋 AI。以下对比基于公开数据和本项目实测，诚实呈现差距。

| 维度 | 本项目 | lc0 | 差距分析 |
|------|--------|-----|---------|
| **网络架构** | 8 残差块 × 128 通道，~265万参数 | 20 残差块 × 256 通道（tdzft-uctp），~3300万参数 | lc0 宽 2 倍、深 2.5 倍，参数多 12 倍 |
| **输入表示** | 当前局面 18 通道 | 历史 8 步 × 14 特征 = 112 通道 | lc0 利用历史信息，本项目仅当前局面 |
| **训练数据** | 自对弈（5 轮 × 100 局） + Polgar 4462 预训练 | 数十亿步自对弈 + 分布式训练 | **差距 5+ 个数量级** |
| **MCTS 引擎** | Python 单线程 + batch 推理 | C++ 多线程 + SIMD + AVX2 | lc0 快 100-500 倍 |
| **推理速度** | ~100 步/秒（GPU 小批量） | ~100,000+ 步/秒（RTX 3090） | **差距约 1000 倍** |
| **棋力(Elo)** | ~800-1200（随机权重水平） | ~3600+（标准权重） | lc0 强约 2400 Elo |
| **残局库** | 无 | Syzygy 7 子以内表（~500GB） | 本项目无残局知识 |
| **特征工程** | 斯坦利 18 通道 | 112 通道（含重复检测、循环检测等） | lc0 特征更丰富 |
| **分布式训练** | 不支持 | 支持（数千 GPU 协同） | lc0 可水平扩展 |
| **硬件利用率** | GPU 空闲严重（Python 开销大） | 95%+ GPU 利用率 | lc0 优化到位 |
| **Loss 头** | 策略 + 价值分离头 | 策略 + 价值 + 多任务 | lc0 功能更完整 |
| **推理后处理** | 无 | WDL 裁剪、DTZ 导向搜索 | lc0 有大量工程优化 |

**核心差距根源：**

1. **数据量**：lc0 有数十年分布式训练积累，self-play 游戏数超过人类历史对局总和；本项目仅数千局。
2. **工程成熟度**：lc0 是 7+ 年工程优化成果（C++、SIMD、批处理、分布式）；本项目是原型。
3. **网络规模**：lc0 参数多 12 倍，更强的表示能力来自更大网络 + 更多数据。
4. **输入信息**：lc0 使用 8 步历史，可以识别重复局面、推进阶段；本项目只看当前局面。

---

## 七、已知不足与改进方向

### 7.1 高优先级

| 问题 | 影响 | 改进方案 |
|------|------|---------|
| GPU 利用率低 | 训练慢 10-100 倍 | 将 MCTS 完全移入 CUDA kernel；增加 batch size |
| 无历史输入 | 无法识别重复/推进 | 改为 8 步历史 112 通道输入 |
| 无残局库 | 残局极弱 | 接入 Syzygy tablebase |

### 7.2 中优先级

| 问题 | 影响 | 改进方案 |
|------|------|---------|
| 着法编码不完整 | 可能丢失极端着法 | 完善非后升变编码范围 |
| 无置换表 | 同一局面重复搜索 | 添加 Zobrist hash transposition table |
| 网络太小 | 表示能力不足 | 扩到 19 块 × 256 通道（AlphaZero 标准） |

### 7.3 低优先级（未来方向）

| 方向 | 说明 |
|------|------|
| 分布式 self-play | 支持多机多 GPU 协同自对弈 |
| 对抗训练 | 与 Stockfish 等传统引擎对练 |
| 真实开局库 | 使用 lichess_big0.ply 等开局库初始化 |
| WDL/DTZ 后处理 | 参考 lc0 的结局裁剪优化 |
| 评估函数分离 | 将局面评估与搜索分离（参考 lc0 的多 PWLL） |

---

## 八、Agent 协作指南

### 8.1 代码继承关系

```
mcts.py（单进程参考）
  └── 被 main.py 调用（推理测试）

self_play.py（主力自对弈）
  ├── 导入 network_pytorch.py 的 ChessNet
  ├── 导入 move_encoding.py 的 move_to_index
  ├── 导入 game_state.py 的 GameState / mirror_board_state
  └── 被 self_play_parallel.py 调用（多进程包装）

self_play_parallel.py
  └── 被 trainer.py 的 train() 调用

trainer.py
  └── 导入 network_pytorch.py / self_play.py / self_play_parallel.py

main_train.py（入口）
  └── 协调 pretrain_data → trainer → 自对弈循环
```

### 8.2 关键常量位置

| 常量 | 值 | 定义位置 |
|------|----|---------|
| `NUM_MOVES` | 2048 | `move_encoding.py` / `network_pytorch.py` |
| `NUM_PLANES` | 18 | `chess_types.py` |
| `NUM_RESIDUAL_BLOCKS` | 8 | `network_pytorch.py` |
| `HIDDEN_CHANNELS` | 128 | `network_pytorch.py` |
| `PUCT_C1` | 1.25 | `mcts.py` / `self_play.py` |
| `DEFAULT_SIMULATIONS` | 400 | `self_play.py` |
| `NUM_SIMS_PER_BATCH` | 8 | `self_play.py` |

### 8.3 修改注意事项

**修改网络架构（`network_pytorch.py`）时：**
- 同步修改 `NUM_RESIDUAL_BLOCKS` 和 `HIDDEN_CHANNELS` 默认值
- 确保 `board_to_tensor` 输出的 18 通道顺序不变
- 检查 `model_pretrain.pt` 格式兼容性

**修改着法编码（`move_encoding.py`）时：**
- 同步更新 `network_pytorch.py` 的 `NUM_MOVES`
- 运行 `verify_encoding()` 验证覆盖完整性

**修改 MCTS 时：**
- 主力实现在 `self_play.py`（`SelfPlayMCTS` 类）
- `mcts.py` 是参考实现，两个文件可能需要同步更新 PUCT 参数

**添加新数据源时：**
- 参考 `pretrain_data.py` 中的 `PuzzleSample` 数据类
- `generate_training_samples` 需要网络推理 policy，更新 `pretrain_data.py` 中的 batch 处理逻辑

### 8.4 文件依赖图
``` Mermaid
graph TD
    %% 定义节点样式
    classDef base fill:#d4edda,stroke:#28a745,stroke-width:2px;
    classDef core fill:#cce5ff,stroke:#007bff,stroke-width:2px;
    classDef exec fill:#f8d7da,stroke:#dc3545,stroke-width:2px;

    %% 节点定义
    chess_types["chess_types.py\n(基础类型)"]:::base
    move_encoding["move_encoding.py\n(着法编码)"]:::core
    game_state["game_state.py\n(游戏状态)"]:::core
    network_pytorch["network_pytorch.py\n(神经网络)"]:::core
    self_play["self_play.py\n(自对弈)"]:::core
    trainer["trainer.py\n(训练循环)"]:::core
    pretrain_data["pretrain_data.py\n(数据加载)"]:::core
    self_play_parallel["self_play_parallel.py\n(多进程包装)"]:::exec
    main_train["main_train.py\n(入口)"]:::exec

    %% 依赖关系映射 (被谁调用/依赖)
    chess_types --> game_state
    chess_types --> move_encoding
    chess_types -- "依赖 board_to_tensor" --> network_pytorch

    move_encoding -- "依赖 NUM_MOVES" --> network_pytorch
    move_encoding --> self_play
    move_encoding --> pretrain_data

    game_state --> self_play

    network_pytorch -- "GPU 推理" --> self_play
    network_pytorch -- "模型训练" --> trainer
    network_pytorch -- "监督学习推理" --> pretrain_data

    self_play --> self_play_parallel

    trainer --> main_train
    pretrain_data --> main_train
```
