# 脚本说明

## 快速启动

```bash
cd ~/.openclaw/workspace-coding/chess-mcts-prototype

# 训练（从 Iteration 1 开始，自动跳过 pretrain）
PYTHONUNBUFFERED=1 nohup python3 scripts/run_train_iter1.py > logs/training.log 2>&1 &

# 查看进度
tail -f logs/training.log

# 查看进程
ps aux | grep run_train_iter1

# 停止训练
pkill -f "python3.*run_train_iter1"
```

---

## scripts/ 目录

| 脚本 | 用途 | 说明 |
|------|------|------|
| `run_train_iter1.py` | **标准训练入口** | 从 Iteration 1 开始自对弈训练，自动跳过 pretrain |
| `train_daemon.py` | 守护进程模式 | fork 后台运行，已被 nohup 方式替代（保留参考） |

---

## 训练参数说明

`run_train_iter1.py` 的核心参数：

```python
train(
    net=net,
    device=device,
    iterations=10,           # 总迭代次数
    games_per_iteration=64,   # 每轮自对弈局数
    simulations_per_move=400, # 每步 MCTS 模拟次数
    max_moves_per_game=256,   # 每局最大步数
    lr=0.001,                 # 学习率
    batch_size=256,           # 训练 batch size
    model_dir='models',        # 模型保存目录
    checkpoint='auto',         # 'auto'=自动选择断点，None=从头训练
    n_workers=16,             # 并行自对弈 worker 数（推荐 16）
    verbose=True
)
```

---

## 断点续训逻辑

`checkpoint='auto'` 的行为：

| checkpoint 文件 | start_iteration | pretrain 是否跳过 |
|----------------|-----------------|-----------------|
| 无断点 + 无 `model_pretrain.pt` | 1 | ❌ 跑 pretrain（15 epochs 监督学习）|
| 无断点 + 有 `model_pretrain.pt` | 1 | ✅ 跳过 pretrain |
| `model_iter_N.pt` | N（下次从第 N 轮开始） | ✅ 跳过 pretrain |

---

## 模型文件说明

```
models/
├── model_pretrain.pt        # 监督预训练模型（15 epochs）
├── model_iter_1.pt          # Iteration 1 完成后保存
├── model_iter_2.pt
├── ...
├── model_latest.pt          # 最新迭代（软链接行为）
└── model_best.pt            # 历史最佳 loss 模型
```

---

## 运行模式选择

### 正常训练（推荐）
```bash
PYTHONUNBUFFERED=1 nohup python3 scripts/run_train_iter1.py > logs/training.log 2>&1 &
```

### 从头训练（包含 pretrain）
```bash
rm -f models/model_pretrain.pt models/model_iter_*.pt
python3 scripts/run_train_iter1.py
```
> ⚠️ 从头训练会重新跑 15 epochs 的监督预训练（约 15 分钟），通常不需要。

### 恢复特定断点
```python
# 修改 run_train_iter1.py 的 checkpoint 参数
checkpoint='/path/to/model_iter_5.pt'
```

### 指定迭代次数
编辑 `run_train_iter1.py`，修改 `iterations=10` 为目标值（如 `iterations=200`）。

---

## 查看和调试

```bash
# 实时查看日志
tail -f logs/training.log

# 查看 GPU 使用
nvidia-smi

# 查看 Python 进程
ps aux | grep python3 | grep chess

# 停止训练
pkill -f "python3.*run_train"

# 运行单元测试
cd ~/.openclaw/workspace-coding/chess-mcts-prototype
python3 -m pytest tests/ -v
```

---

## 常见问题

### Q: pretrain 被跳过了吗？
看日志开头：`[Resume] Skipping pretrain (model_pretrain.pt found)` ✅

### Q: 训练卡住了怎么办？
检查 GPU 进程是否还活着：`ps aux | grep run_train_iter1`。如果 GPU 进程消失但没有报错，检查 `logs/training.log` 末尾。

### Q: 想从 Iteration 3 开始？
修改 `run_train_iter1.py`，在 `train()` 调用前加：
```python
import shutil
shutil.copy('models/model_iter_2.pt', 'models/model_iter_3.pt')
```

### Q: `BrokenPipeError` / `resource_tracker` 警告？
启动阶段 worker 进程竞争的警告，通常不影响训练，可以忽略。

### Q: 想要串行运行（方便调试）？
修改 `run_train_iter1.py` 中的 `n_workers=0`（非常慢，不推荐日常使用）。
