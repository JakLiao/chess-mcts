# 预训练数据加载器实现报告

> 完成时间：2026-04-27
> 项目路径：`~/.openclaw/workspace-coding/chess-mcts-prototype/`

---

## 实现概要

### 新增文件

- **`pretrain_data.py`** — 预训练数据加载器（~22KB，670+ 行）

### 修改文件

- **`trainer.py`** — 新增 `pretrain_from_supervised_data()` 方法
- **`main_train.py`** — 新增预训练参数（`--pretrain`, `--pretrain-data`, `--pretrain-epochs`, `--pretrain-games`, `--pretrain-lr`）
- **`README.md`** — 新增预训练文档章节

---

## 实施详情

### 1. `pretrain_data.py` — 数据加载器

#### 支持的数据源

| 函数 | 数据源 | 格式 | 自动下载 |
|------|--------|------|---------|
| `load_polgar_puzzles()` | Polgar 4462 杀王习题集 | JSON | ✅ GitHub URL |
| `load_lichess_puzzles()` | Lichess 588万题库 | CSV(.zst) | ❌ 需手动下载 |
| `load_syzygy_endgames()` | Syzygy 残局库 | 二进制 .rtbw | ❌ 需本地文件 |

#### 核心接口

```python
# 加载 Polgar 习题（自动从 GitHub 下载）
puzzles = load_polgar_puzzles(
    'https://raw.githubusercontent.com/.../problems.json'
)
puzzles = load_polgar_puzzles('data/polgar_puzzles.json')  # 本地

# 加载 Lichess 题库（需提前下载）
puzzles = load_lichess_puzzles(
    'lichess_db_puzzle.csv.zst',
    max_puzzles=100000,
    min_rating=1000,
    max_rating=2000,
    themes_filter=['mate', 'tactical'],
)

# 生成训练样本（用当前网络推理 policy 分布）
samples = generate_training_samples(
    puzzle_samples=puzzles,
    net=net,
    device=device,
    batch_size=256,
    mirror_augment=True,
)
# 输出格式: [{'state': [18,8,8], 'policy': [2048], 'value': 1.0}, ...]

# 自动检查/下载数据
ensure_puzzle_data()  # -> bool
```

#### 数据格式

```python
@dataclass
class PuzzleSample:
    fen: str              # FEN 局面
    moves: List[str]      # UCI 着法序列 ["e2e4", "e7e5", ...]
    rating: int = 0       # 难度评分
    themes: List[str]     # 战术标签
    color_to_move: str    # "white" / "black"

@dataclass
class EndgameSample:
    fen: str
    wdl: int     # +1/-1/0
    dtz: int     # 距离零步数
    best_move: str
```

#### 处理细节

- **Polgar 格式兼容**: 支持两种变体（扁平 `problems.json` 和章节嵌套 `polgar.json`）
- **UCI 格式归一化**: 处理 `f6-g7`（连字符）和 `f6g7`（纯 UCI）两种格式
- **镜像数据增强**: 自动对每个局面做镜像翻转（黑方 → 白方视角），训练数据翻倍
- **断点续传下载**: 大文件支持 `Range` 头续传

---

### 2. `trainer.py` — 新增 `pretrain_from_supervised_data()`

```python
def pretrain_from_supervised_data(
    self,
    supervised_data: List[Dict],   # 同 self_play 输出格式
    epochs: int = 5,
    lr: Optional[float] = None,    # None = 使用训练器当前 lr
    verbose: bool = True,
) -> Tuple[float, float, float]:
    """
    监督学习预训练

    与自对弈训练不同：
    - policy 目标 = 专家着法的 one-hot（不是 MCTS 分布）
    - value 目标 = +1.0（解题成功）
    - 使用较低学习率（--pretrain-lr，默认 0.0001）
    """
```

**验证结果**（20 puzzles → 40 samples，2 epochs）：
```
Epoch 1/2: loss=8.1104 (policy=7.6022, value=0.5081) [3.7s]
Epoch 2/2: loss=7.0965 (policy=7.0634, value=0.0331) [0.2s]
```

---

### 3. `main_train.py` — 新增参数

```bash
--pretrain              # 启用预训练模式
--pretrain-data        # 数据路径/URL (default: data/polgar_puzzles.json)
--pretrain-epochs      # 预训练轮数 (default: 5)
--pretrain-games       # 最大使用数据条数 (default: 100000)
--pretrain-lr          # 预训练学习率 (default: 0.0001)
```

#### 预训练执行流程

```
main()
  │
  ├─ if --pretrain:
  │    ├─ ensure_puzzle_data() → 下载/检查数据
  │    ├─ load_polgar_puzzles() → 100 puzzles
  │    ├─ generate_training_samples() → 200 samples (mirror 2x)
  │    ├─ Trainer.pretrain_from_supervised_data(epochs=N)
  │    └─ 保存 model_pretrain.pt
  │
  └─ 继续自对弈训练循环
```

---

## 验证结果

### 1. 数据加载验证

```bash
$ python -c "from pretrain_data import load_polgar_puzzles; \
  puzzles = load_polgar_puzzles('https://.../problems.json'); \
  print(f'加载 {len(puzzles)} 道习题')"

[pretrain_data] Downloading: ...
[pretrain_data]   -> data/polgar_puzzles.json
加载 4462 道习题
```

### 2. 训练样本生成验证

```bash
$ python -c "from pretrain_data import load_polgar_puzzles, generate_training_samples; ..."
Device: cuda
Loaded 50 puzzles
Generated 100 training samples (mirror augment 2x)
[pretrain_data] Statistics:
  Total samples:  100
  Mirror samples: 50 (50.0%)
  Value=+1.0:      100

First sample:
  state shape: (18, 8, 8)   ✅
  policy shape: (2048,)     ✅
  policy sum: 1.0000        ✅
  value: 1.0                ✅
```

### 3. 端到端验证 (`--pretrain --pretrain-epochs 1 --pretrain-games 20`)

```
[pretrain] Loaded 20 puzzles
[pretrain] Generated 40 training samples (mirror 2x)
[pretrain] Starting 1 epochs with LR=0.0001...
Epoch 1/1: loss=8.7738 (policy=7.7772, value=0.9966) [1.5s]
[pretrain] Saved pretrain model to: models/model_pretrain.pt
============================================================
预训练完成! 接下来进入自对弈训练...
============================================================
```

---

## 数据下载命令

```bash
# Polgar 习题集（推荐首选，~1.4MB）
mkdir -p data
curl -o data/polgar_puzzles.json \
  https://raw.githubusercontent.com/joelcato/chess_puzzles2/main/scripts/data/problems.json

# Lichess 谜题库（588万题，~280MB 压缩）
curl -O https://database.lichess.org/lichess_db_puzzle.csv.zst
# 解压需要: pip install zstandard
zstd -d lichess_db_puzzle.csv.zst

# Lichess 评估数据库（3.69亿局面，~20GB）
wget https://database.lichess.org/lichess_db_eval.jsonl.zst
```

---

## 后续扩展

1. **Lichess 588万题库**: 支持 CSV 解析和 Rating/Theme 过滤
2. **Syzygy 残局库**: 完整支持 python-chess 的 `chess.syzygy` 解析
3. **Lichess Eval DB**: 支持 3.69 亿局面的 `fen + best_move + cp` 格式
4. **课程学习**: 根据 Rating 分阶段训练（简单 → 困难）

---

## 修改文件清单

| 文件 | 修改类型 | 说明 |
|------|---------|------|
| `pretrain_data.py` | **新增** | 预训练数据加载器 |
| `trainer.py` | 修改 | +60 行 `pretrain_from_supervised_data()` |
| `main_train.py` | 修改 | +50 行预训练参数和执行逻辑 |
| `README.md` | 修改 | +50 行预训练文档 |
