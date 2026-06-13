# Chess-MCTS

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Repo Status](https://img.shields.io/badge/status-prototype--frozen-yellow.svg)](#project-status)
[![Conventional Commits](https://img.shields.io/badge/Conventional%20Commits-1.0.0-fe5196.svg)](https://conventionalcommits.org)

一个完整的 **AlphaZero 风格国际象棋神经网络自训练原型** —— 从随机权重开始，通过自对弈（MCTS）+ 神经网络，实现无需人类对局数据的自训练棋类 AI。

> ⚠️ **项目状态：原型冻结（prototype-frozen）**
> 本项目处于「D 方案冻结」状态（2026-06-12 拍板）：核心功能集成完毕，所有测试通过（137/137），但**不再继续迭代**。代码保留供学习、研究和二次开发使用。详见 [Project Status](#project-status) 章节。

---

## ✨ 主要特性

- 🧠 **斯坦利表示法（Stanley Notation）**：19 通道 8×8 棋盘编码（18 棋盘平面 + 1 side-to-move）
- 🏗️ **ResNet 架构**：可配置残差块数（默认 8 个 block × 168 通道，约 4.38M 参数）
- 🌲 **PUCT 搜索算法**：蒙特卡洛树搜索，结合神经网络先验
- 🔁 **自对弈训练**：多进程并行数据生成 + PyTorch GPU 训练
- 📚 **监督预训练**：支持 Polgar 杀王题、Lichess 残局库等专家数据
- 🗂️ **置换表（Transposition Table）**：跨搜索路径复用 Zobrist 哈希评估
- 🎯 **UCI 引擎接口**：兼容 Nibbler / Cute Chess / Scid 等任意 UCI GUI
- 🌐 **HTTP / WebSocket 桥接服务器**：供远程客户端（iOS / Android / Web）连接
- 🔧 **Windows Nibbler 桥接工具**（C#）：把 WSL 中的引擎暴露给 Windows GUI

## 🚀 快速开始

```bash
git clone https://github.com/JakLiao/chess-mcts.git
cd chess-mcts
python3 -m venv venv
source venv/bin/activate
pip install -r src/requirements.txt   # torch / numpy / python-chess / pytest
```

### 推理演示（无需模型权重也可跑）

```bash
# NumPy 网络 demo（开箱即用，但功能简化）
python -m entry.main --sims 100

# PyTorch 模型推理（需要先训练得到 .pt 权重）
python -m entry.main --model models/model_latest.pt --sims 400
```

### 训练（监督预训练 + 自对弈）

```bash
# 测试模式（5 局验证流程，约 2 分钟）
python -m entry.main_train --test --sims 50 --workers 4

# 监督预训练（Polgar 杀王题）+ 自对弈
python -m entry.main_train --pretrain --pretrain-epochs 5

# 完整训练（默认 100 迭代 × 100 局/迭代 × 800 MCTS 模拟）
python -m entry.main_train --resume   # 从最新 checkpoint 继续
```

### UCI 引擎（与 Nibbler 等 GUI 配合）

```bash
# stdio 模式（直接管道喂 UCI 命令）
python3 src/uci_engine.py --model models/model_latest.pt --sims 100000

# TCP 服务器模式（供远程 GUI 连接，默认端口 9876）
python3 src/uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0

# HTTP / WebSocket 桥接服务器（端口 8080）
python3 src/uci_server.py --model models/model_latest.pt --port 8080
```

### Windows Nibbler 桥接

Windows 版 Nibbler 只能选择本地 `.exe` 作为引擎，无法直接 TCP 远程连接。`bridge/uci_bridge.exe` 是个本地桥程序，把 Nibbler 的 stdin/stdout UCI 协议转为 TCP 连接到 WSL 中运行的引擎。

```powershell
# 1. 在 WSL 中启动引擎
python3 src/uci_engine.py --model models/model_latest.pt --server --port 9876 --host 0.0.0.0

# 2. 在 Windows 中编译 bridge（PowerShell）
cd bridge
.\build.ps1   # 产出 uci_bridge.exe

# 3. 运行 bridge，把 Nibbler 流量转发到 WSL
.\uci_bridge.exe 172.17.173.208 9876

# 4. Nibbler → Settings → Engines → Add Engine → 选择 uci_bridge.exe
```

详见 [docs/NIBBLER_CONNECTION.md](docs/NIBBLER_CONNECTION.md) 和 [docs/REPORTS/NIBBLER_CONNECTION.md](docs/REPORTS/NIBBLER_CONNECTION.md)。

### 运行测试

```bash
PYTHONPATH=. python3 -m pytest tests/ -v --ignore=tests/test_temperature.py
# 137 passed in ~67s（test_temperature.py 是独立诊断脚本，需 model_best.pt）
```

---

## 📖 项目描述

本项目实现了一个 AlphaZero 风格的自训练系统，包含完整的神经网络架构、PUCT 搜索、自对弈数据生成、监督预训练、训练调度、UCI 引擎接口和远程桥接服务器。所有组件可独立使用，也可端到端串起完整的"自训练循环"。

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
  └─ GAP:    AvgPool → FC(168 → 64) → ReLU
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

---

## 📁 核心文件说明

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

---

## ⚙️ 训练参数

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

---

## 📂 目录结构

```
chess-mcts/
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
├── tests/                     # 单元测试（137 项）
│   ├── test_color_alternation.py
│   ├── test_mirror_augmentation.py
│   ├── test_uci_wdl_output.py
│   ├── test_value_perspective.py
│   ├── test_wdl_labels.py
│   ├── test_selfplay_determinism.py
│   ├── test_entry_correctness.py
│   ├── test_pynvml_monitor.py
│   ├── bench_batch_tuning.py
│   └── test_temperature.py    # 独立诊断脚本（需 model_best.pt）
├── models/                    # 模型权重（.pt 文件，已 gitignore）
├── data/                      # 预训练数据（已 gitignore）
├── logs/                      # 训练输出（已 gitignore）
├── docs/                      # 详细文档
│   ├── CONFIG.md              # 配置文件说明
│   ├── LEARNINGS.md           # 跨模块经验教训
│   ├── PROJECT_PAGE.md        # 产品页（中文）
│   ├── PRODUCT_PAGE.html      # 产品页（HTML）
│   ├── SCRIPTS.md             # 脚本使用文档
│   └── REPORTS/               # 技术调研报告
├── venv/                      # Python 虚拟环境（已 gitignore）
├── .canonical_moves_cache.json  # canonical moves 缓存（已 gitignore）
├── LICENSE                    # Apache License 2.0
└── README.md                  # 本文件
```

---

## 📊 与 lc0 的差距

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

---

## ⚠️ 已知局限

本原型存在以下已知局限，请在使用前了解：

1. **棋力有限**：网络规模小（4.38M 参数）、训练数据少，棋力约 800-1200 ELO，远低于 lc0（3300+）
2. **无升变着法编码**：`network.py`（NumPy 推理版）未包含升变编码，与 `network_pytorch.py` 不一致
3. **无搜索深度限制**：MCTS 不限制搜索深度，可能在某些局面产生超长搜索
4. **过拟合风险**：小规模网络 + 少量数据容易过拟合，需要更多迭代和数据
5. **数据增强单一**：仅使用镜像翻转，未使用其他增强策略（如随机噪声）
6. **CPU-GPU 调度**：并行自对弈为 CPU-bound，多 worker 时 GPU 可能空闲等待
7. **无对抗训练**：当前仅与"自己"对弈，未与历史最佳模型对弈
8. **early stopping / 模型选择策略粗糙**：仅按 `best_loss` 选择，缺少与历史模型的盲测对比
9. **NumPy baseline shape mismatch**：`entry/main.py` 的 NumPy 模式存在 `board_to_stanley` 返回 19 planes 但网络 `INPUT_SIZE=18*8*8=1152` 的 shape 不匹配 bug（pre-existing，未在冻结版修复）

### ✅ 已实现（不属于局限）

- ✅ 置换表（`transposition_table.py`）— 跨搜索路径复用 Zobrist 哈希命中的评估
- ✅ 学习率调度（warmup + cosine annealing，trainer.py 内置 LambdaLR）
- ✅ 多进程并行自对弈（`generate_parallel_games`，spawn 进程池 + imap_unordered）
- ✅ 截断游戏 value 估计（MCTS equilibrium value，避免 0% 白胜的 value 视角 bug）
- ✅ 价值头双路径设计（GAP + MaxPool 避免塌缩为常数）
- ✅ 数据镜像增强（`data_augmentation=True` 默认启用）
- ✅ 两阶段批量 MCTS（单线程 + BatchEvaluator，无锁无双重计算）—— 800 sims 从 30-60s 提速到 0.89s（34-67x 加速）
- ✅ pynvml GPU 监控（EMA 平滑）

---

## 🛣️ 扩展方向 / Roadmap

以下方向可作为二次开发起点：

- [ ] 实现 LZ0 增强 PUCT（动态温度、探索奖励）
- [ ] 集成 Syzygy 残局库提升残局质量
- [ ] 添加对抗训练（与历史最佳模型对弈）
- [ ] 分布式自对弈（多机多 GPU）
- [ ] OneCycleLR / 自适应学习率调度
- [ ] 完善 NumPy 网络（`network.py`）的升变着法编码
- [ ] 修复 `entry/main.py` NumPy baseline shape mismatch bug
- [ ] 训练流程可视化（TensorBoard / Weights & Biases 集成）

---

## 📚 文档

详细文档见 [docs/](docs/) 目录：

- [docs/CONFIG.md](docs/CONFIG.md) — 配置文件说明
- [docs/LEARNINGS.md](docs/LEARNINGS.md) — 跨模块经验教训（MCTS 架构、视角 bug、性能调优等）
- [docs/SCRIPTS.md](docs/SCRIPTS.md) — 各脚本详细使用方式
- [docs/REPORTS/](docs/REPORTS/) — 技术调研报告（Nibbler 连接、Pretrain 数据集、性能分析等）

---

## 🤝 贡献

欢迎以任何形式贡献：报告 Bug、提交 PR、改进文档、分享实验结果。

1. Fork 本仓库
2. 创建 feature 分支（`git checkout -b feature/your-feature`）
3. 提交改动（建议遵循 [Conventional Commits](https://conventionalcommits.org) 规范）
4. 推送分支（`git push origin feature/your-feature`）
5. 创建 Pull Request

提交前请运行测试套件确保不破坏现有功能：

```bash
PYTHONPATH=. python3 -m pytest tests/ -v --ignore=tests/test_temperature.py
```

---

## 📜 License

本项目采用 **Apache License 2.0** 协议开源 —— 详见 [LICENSE](LICENSE) 文件。

```
Copyright 2026 JakLiao

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
```

**为何选择 Apache 2.0？**

- ✅ **商用友好**：允许商业使用、修改、私有分发，无需开源衍生作品
- ✅ **专利授权**：明确授予专利使用权，降低企业使用顾虑
- ✅ **品牌保护**：要求保留版权声明和 LICENSE，但不强制衍生作品开源
- ✅ **OSI 认证**：被广泛认可的开源协议，与 Linux Foundation / Apache Foundation 生态兼容
- ✅ **GitHub 默认检测**：GitHub 会自动识别并展示协议徽章

如果你在本项目基础上构建商业产品，请保留原始版权和协议声明，并在显著位置标注修改。

---

## 🙏 致谢

本项目的设计与实现参考了大量公开资料与开源项目：

- 📄 **[AlphaZero](https://arxiv.org/abs/1712.01815)** 论文（DeepMind, 2017）—— 核心算法框架
- ♟️ **[lc0 / Leela Chess Zero](https://github.com/LeelaChessZero/lc0)** —— UCI 协议、训练流程、特征工程的参照实现
- 🐍 **[python-chess](https://github.com/niklasf/python-chess)** —— 棋盘规则、着法生成、FEN 解析的核心库
- 📊 **[rooklift/nibbler](https://github.com/rooklift/nibbler)** —— UCI GUI 测试客户端（PV / MultiPV 行为参考）
- 🔬 **Polgar 杀王习题集** —— 监督预训练数据源
- 🌐 **[Lichess](https://lichess.org/)** 开源残局库 / 棋谱数据 —— 监督预训练数据源

特别感谢所有为开源国际象棋 AI 生态做出贡献的研究者和开发者。

---

## 📌 Project Status

**当前状态：prototype-frozen（D 方案冻结版，2026-06-12）**

- ✅ 核心功能完整（神经网络 + MCTS + 自对弈 + 训练 + UCI 引擎）
- ✅ 所有测试通过（137/137 PASS in ~67s）
- ✅ 性能调优完成（800 sims 加速 34-67x，训练级 128k sims 88.59s）
- ⛔ **不再继续迭代** —— 项目进入冻结状态
- 🟢 欢迎二次开发（见 [扩展方向](#-扩展方向--roadmap)）

冻结决策理由（主人口述）：
> 「做到当前程度就行了，后续不再迭代。当前阶段已足以作为可演示原型存档，代码可用于学习、研究和二次开发。」

---

## ⚖️ Disclaimer

本项目仅供学习、研究和二次开发使用。作者不对以下情况负责：

- 使用本项目训练出的模型在正式对弈中的表现
- 基于本项目衍生的商业产品的合规性
- 因使用本项目导致的任何直接或间接损失

**本项目不是商业级国际象棋引擎**，其设计目标是教学演示，不要用于生产环境或重要对弈场合。