# 配置参数说明

本文档说明 chess-mcts-prototype 各参数的含义、默认值及推荐值。

---

## 系统配置要求

| 项目 | 最低要求 | 推荐配置 |
|------|---------|---------|
| CPU | 4 线程 | 16-20 线程 |
| GPU | 无（可用 CPU 推理） | NVIDIA GPU，16GB+ 显存 |
| 内存 | 8GB | 32GB+ |
| CUDA | - | 12.0+ |

---

## 推理参数（entry/main.py）

### `python -m entry.main`

| 参数 | CLI 选项 | 默认值 | 推荐值（20线程 CPU） | 说明 |
|------|---------|--------|---------------------|------|
| `num_threads` | `--threads` | 4 | **12** | 并行搜索线程数。20 线程 CPU 建议 12，保留余量给系统 |
| `num_sims` | `--sims` | 100 | **400** | 每棵树 MCTS 模拟次数。多线程后搜索效率提升，可增大此值 |
| PyTorch 线程 | 代码内设置 | 未设置 | **16** | `torch.set_num_threads(16)` 让 PyTorch 用满 CPU |

### 推理优化原理

- **多线程 MCTS**：每线程独立 MCTS 树，共享同一个 `BatchCollectorNB` 凑 batch 送 GPU
- **BatchCollectorNB max_batch**：批量收集节点，凑满后一次性送 GPU 推理
  - RTX 5070 Ti 16GB：`max_batch=256`（已调优）
  - 更大显存可尝试 512

---

## 训练参数（entry/main_train.py）

### `python -m entry.train_main`

| 参数 | CLI 选项 | 默认值 | 推荐值（20线程 CPU + 16GB GPU） | 说明 |
|------|---------|--------|--------------------------------|------|
| `batch_size` | `--batch-size` | 256 | **512** | 训练批量大小。16GB 显存可承载 512 |
| `workers` | `--workers` | 8 | **12** | 自对弈并行 worker 数。20 线程建议 12 |
| `sims` | `--sims` | 200 | **400** | 自对弈每步 MCTS 模拟次数 |
| `lr` | `--lr` | 0.001 | - | 学习率 |
| `channels` | `--channels` | 128 | - | 网络通道数 |
| `blocks` | `--blocks` | 8 | - | 残差块数量 |

---

## UCI 引擎参数（src/uci_engine.py）

| 参数 | 位置 | 默认值 | 推荐值 | 说明 |
|------|------|--------|--------|------|
| `max_batch` | `BatchCollectorNB.__init__` | 128 | **256** | GPU 批量推理大小 |
| `num_threads` | `UCIEngine` / `MCTS` | 1 | **4-12** | UCI 引擎内多线程搜索 |

---

## 不同硬件配置参考

### 高端配置（20 线程 CPU + RTX 5070 Ti 16GB）

| 场景 | `threads` | `max_batch` | `torch.set_num_threads` | `num_sims` |
|------|----------|-------------|------------------------|-----------|
| 推理 | 12 | 256 | 16 | 400-800 |
| 训练（workers） | 12 | 256（GPU） | - | 400 |
| 训练（batch_size） | - | 512 | - | - |

### 中端配置（8 线程 CPU + 8GB GPU）

| 场景 | `threads` | `max_batch` | `torch.set_num_threads` | `num_sims` |
|------|----------|-------------|------------------------|-----------|
| 推理 | 6 | 128 | 8 | 200-400 |
| 训练（workers） | 4-6 | 128（GPU） | - | 200 |
| 训练（batch_size） | - | 256 | - | - |

### CPU-only 配置

| 场景 | `threads` | `max_batch` | `torch.set_num_threads` | `num_sims` |
|------|----------|-------------|------------------------|-----------|
| 推理 | 4 | N/A（CPU） | 4 | 100-200 |
| 训练（workers） | 2-4 | N/A（CPU） | - | 100 |

---

## 验证方法

推理 NPS 测试：

```bash
cd /home/xiaoduo/.openclaw/workspace-coding/chess-mcts-prototype
timeout 30 python -m entry.main --model models/model_latest.pt 2>&1 | grep -E "nps|最佳着法"
```

预期：NPS 应随线程数 / batch_size 增加而提升。20线程+16GB GPU 目标 NPS > 50,000。
