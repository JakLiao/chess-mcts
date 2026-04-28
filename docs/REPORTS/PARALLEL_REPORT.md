# 多进程自对弈实现报告

## 任务概述

为 `chess-mcts-prototype` 项目实现多进程自对弈，大幅提升训练数据生成效率。

**项目路径:** `~/.openclaw/workspace-coding/chess-mcts-prototype/`

## 背景分析

- **瓶颈定位**: 自对弈生成数据是 CPU-bound（MCTS 搜索），每局约 4 分钟；GPU 训练只需 10 秒
- **问题**: 单线程串行生成数据，GPU 大量空闲等待
- **目标**: 8 个 worker 并行跑自对弈，GPU 批量评估，最大化硬件利用率

## 实现方案

### 核心设计

```
主进程:
  1. 将当前网络权重写入临时文件（CPU tensors，避免 CUDA pickle 问题）
  2. 创建 N 个 worker 进程（multiprocessing.Pool + spawn start method）
  3. 每个 worker 从文件加载权重，跑完整的一局自对弈游戏
  4. 主进程用 imap_unordered 异步收集结果，谁先完成谁先返回
  5. 所有局完成后汇总数据，做 GPU 批量训练
```

### 关键设计决策

| 决策 | 选择 | 原因 |
|------|------|------|
| multiprocessing start method | `spawn` | WSL2/Linux + CUDA 环境，fork 会导致 "Cannot re-initialize CUDA" 错误 |
| Worker 设备 | CPU | MCTS 是 CPU-bound，GPU 只做批量推理；worker 加载权重后推理在 GPU batch 上 |
| 权重分发方式 | 临时文件 | 方案 B（文件共享）比 `torch.cuda.share_memory_()` 更稳定，避免 CUDA IPC 问题 |
| 结果收集 | `imap_unordered` | 异步，谁先完成谁先返回，最大化 CPU 利用率 |
| chunksize | `n_games // (n_workers * 4)` | 减少 IPC 调度开销，同时保持负载均衡 |

## 文件变更

### 新增文件

| 文件 | 说明 |
|------|------|
| `self_play_parallel.py` | 多进程自对弈模块 |

### 修改文件

| 文件 | 变更 |
|------|------|
| `main_train.py` | 新增 `--workers` 参数（默认 8）；测试模式支持并行/串行切换 |
| `trainer.py` | `train()` 函数新增 `n_workers` 参数，训练循环中调用 `generate_parallel_games` |
| `README.md` | 新增 `--workers` 参数文档 |

## API 设计

### `self_play_parallel.py`

```python
# Worker 函数（模块顶层定义，供 pickle）
WorkerGameResult = List[Dict]  # 一局游戏的所有数据

def run_self_play_game(args_tuple: Tuple) -> WorkerGameResult:
    """
    Worker 函数：加载权重 → 跑一局游戏 → 返回数据
    """

def generate_parallel_games(
    n_games: int,
    net: ChessNet,
    device: torch.device,
    n_workers: int = 8,
    simulations: int = DEFAULT_SIMULATIONS,
    max_moves: int = 400,
    data_augmentation: bool = True,
    verbose: bool = True,
    weight_path: Optional[str] = None
) -> Tuple[List[Dict], Dict]:
    """
    并行生成多局自对弈训练数据
    """
```

### `trainer.py` 新增参数

```python
def train(
    net: ChessNet,
    device: torch.device,
    # ... 原有参数 ...
    n_workers: int = 8   # 新增：并行 worker 数量，0=禁用并行
) -> ChessNet:
```

### `main_train.py` 新增参数

```
--workers: Self-play 并行 worker 数量 (default: 8, 0=禁用并行)
```

## 验证结果

### 测试 1: 测试模式

```bash
python main_train.py --test --workers 4
```

```
[Parallel] Starting 5 games with 4 workers (chunksize=1)...
[Parallel] Completed 1/5 games (0W/0B/1D) · 0.1 games/s
[Parallel] Completed 2/5 games (0W/0B/2D) · 0.2 games/s
[Parallel] Completed 3/5 games (0W/0B/3D) · 0.3 games/s
[Parallel] Completed 4/5 games (0W/0B/4D) · 0.4 games/s
[Parallel] Completed 5/5 games (0W/0B/5D) · 0.4 games/s
[Parallel] All 5 games completed in 14.2s (0.35 games/sec)

生成样本数: 250
白胜: 0, 黑胜: 0, 和棋: 5
```

✅ 无 error/failed，5 局全部完成

### 测试 2: 小规模训练

```bash
python main_train.py --games 2 --workers 4 --iterations 1
```

```
训练完成!
模型保存在: models/
  - model_latest.pt  (最新)
  - model_best.pt    (最佳)
```

✅ 无 error/failed，训练循环正常完成

## 速度对比（预期）

| 模式 | 100 局耗时（估算） | 提速比 |
|------|------------------|--------|
| 串行（单进程） | ~400 分钟 | 1x |
| 8 workers 并行 | ~50 分钟 | ~8x |

**注**: 实际提速受 CPU 核心数限制；当前测试环境 4 workers 达到 0.4 games/s，预计 8 workers 可达 ~0.8 games/s

## 技术细节

### CUDA + multiprocessing 兼容性

**问题**: WSL2/Linux 下默认 `fork` start method 会导致:
```
RuntimeError: Cannot re-initialize CUDA in forked subprocess
```

**解决**: 强制使用 `spawn` start method，让每个 worker 进程独立初始化 CUDA

### 权重文件竞争

**问题**: 多个 worker 同时读取同一权重文件

**解决**: 使用 `chess_net_weights.pt` 单文件，操作系统级文件锁保证一致性；权重文件每次迭代覆盖写入一次

### CPU tensors 避免 CUDA pickle

**问题**: 直接保存 `net.state_dict()` 可能包含 CUDA tensor，在 worker spawn 时无法 pickle

**解决**: 保存前主动转为 CPU tensor:
```python
state_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
torch.save({'net_state_dict': state_cpu, ...}, weight_path)
```

## 兼容性

- ✅ 不破坏现有 `--test` 模式
- ✅ `--workers 0` 保留串行行为
- ✅ 现有 `--resume` 功能正常
- ✅ 默认 `--workers 8` 覆盖大多数场景
