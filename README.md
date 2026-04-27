# 国际象棋神经网络推理 + 训练原型

一个完整的 AlphaZero 风格国际象棋神经网络实现，支持自对弈训练。

## 特性

- **斯坦利表示法**: 18 通道 8×8 棋盘编码
- **ResNet 架构**: 8 个残差块，128 通道
- **MCTS**: PUCT 算法蒙特卡洛树搜索
- **数据增强**: 镜像翻转增加训练数据
- **GPU 支持**: PyTorch + CUDA 加速

## 项目结构

```
chess-mcts-prototype/
├── chess_types.py     # 棋盘状态、着法、FEN 解析
├── game_state.py     # 游戏状态、终局判定、重复检测
├── move_encoding.py  # 着法编码
├── network_pytorch.py # PyTorch ResNet 网络
├── self_play.py     # 自对弈数据生成
├── trainer.py       # 训练器
├── main.py          # 推理入口 (随机权重测试)
├── main_train.py    # 训练入口
├── models/          # 保存的模型权重
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装 PyTorch (需要 CUDA)
pip install torch

# 或者使用 requirements.txt
pip install -r requirements.txt
```

### 2. 测试模式 (验证流程)

```bash
# 生成少量数据测试训练流程
python main_train.py --test
```

### 3. 开始训练

```bash
# 默认参数 (100 迭代, 100 局/迭代, 200 MCTS 模拟, 8 workers)
python main_train.py

# 自定义参数
python main_train.py --iterations 200 --games 50 --sims 100 --batch-size 128

# 从检查点恢复
python main_train.py --resume

# 禁用并行 self-play（串行）
python main_train.py --workers 0
```

### 4. 查看模型

```bash
ls -la models/
# model_best.pt   - 最佳模型
# model_latest.pt - 最新模型
# model_iter_*.pt - 每轮检查点
```

## 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--iterations` | 100 | 训练迭代次数 |
| `--games` | 100 | 每次迭代自对弈局数 |
| `--sims` | 200 | 每步 MCTS 模拟次数 |
| `--max-moves` | 400 | 每局最大步数 |
| `--batch-size` | 256 | 训练批量大小 |
| `--lr` | 0.001 | 学习率 |
| `--workers` | 8 | 并行 self-play worker 数量（0=禁用） |
| `--blocks` | 8 | 残差块数量 |
| `--channels` | 128 | 通道数 |
| `--pretrain` | False | 是否启用预训练 |
| `--pretrain-data` | data/polgar_puzzles.json | 预训练数据路径/URL |
| `--pretrain-epochs` | 5 | 预训练轮数 |
| `--pretrain-games` | 100000 | 最大使用预训练数据条数 |
| `--pretrain-lr` | 0.0001 | 预训练学习率 |

## 预训练 (监督学习)

在自对弈训练之前，先用专家对局数据进行监督学习预训练，可以加速收敛。

### 支持的数据源

| 数据源 | 规模 | 说明 |
|--------|------|------|
| Polgar 4462 杀王习题集 | 4,462 题 | 自动下载（JSON） |
| Lichess Puzzle DB | 588 万题 | 需手动下载 CSV.zst |
| Syzygy Tablebase | ~500MB | 需本地残局库文件 |

### 使用方法

```bash
# 使用 Polgar 杀王习题集预训练（自动下载）
python main_train.py --pretrain --pretrain-epochs 5

# 使用本地数据文件
python main_train.py --pretrain --pretrain-data data/my_puzzles.json --pretrain-epochs 3

# 控制数据量（用于快速测试）
python main_train.py --pretrain --pretrain-games 1000 --pretrain-epochs 1

# 跳过预训练，直接自对弈训练
python main_train.py
```

### 预训练流程

```
1. 加载专家习题数据（FEN + 专家着法）
2. 用当前网络推理每个局面 → 得到 prior policy
3. policy 目标 = 专家着法的 one-hot 分布
4. value 目标 = +1.0（解题成功）
5. 执行监督学习训练（低学习率）
6. 保存预训练模型 → model_pretrain.pt
7. 继续自对弈 MCTS 训练
```

### 数据文件格式

训练数据格式与自对弈数据格式一致（`pretrain_data.py` 输出）：

```python
{
    'state': np.ndarray,  # [18, 8, 8] 斯坦利表示法
    'policy': np.ndarray,  # [NUM_MOVES] 专家着法 one-hot
    'value': float,       # +1.0 (解题成功)
}
```


## AlphaZero 架构

### 神经网络

```
输入: [batch, 18, 8, 8] 斯坦利表示法
  ↓
Conv3x3 (18 → 128) + BN + ReLU
  ↓
残差块 × 8:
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
输出: policy [batch, 1792], value [batch, 1]
```

### 训练流程

```
迭代循环:
  1. 自对弈生成数据
     - 使用当前网络
     - MCTS 搜索 (PUCT 算法)
     - 记录每步的 (state, policy, value)
     - 数据增强: 镜像翻转
  
  2. 训练网络
     - 策略损失: 交叉熵
     - 价值损失: MSE
     - 梯度裁剪: max_norm=1.0
  
  3. 保存检查点
     - model_latest.pt
     - model_best.pt (如果 loss 下降)
```

## 斯坦利表示法

| 平面 | 内容 |
|------|------|
| 0-5 | 白方 兵/马/象/车/后/王 |
| 6-11 | 黑方 兵/马/象/车/后/王 |
| 12 | 所有棋子 |
| 13-16 | 易位权利 WK/WQ/BK/BQ |
| 17 | 吃过路兵 |

## 终局判定

- **三次重复**: 同一局面出现 3 次 → 和棋
- **50 步规则**: 100 步无吃子/兵移动 → 和棋
- **将死**: 无合法着法且被将军 → 负
- **僵局**: 无合法着法但未被将军 → 和棋

## 硬件要求

- **GPU**: 推荐 NVIDIA GPU，8GB+ 显存
- **内存**: 16GB+ (自对弈需要大量内存)
- **存储**: ~1GB (保存多个检查点)

## 局限性

⚠️ **这是一个原型系统:**

1. **简化着法编码**: 使用 from_sq×64+to_sq，未完全覆盖所有特殊着法
2. **无搜索深度限制**: 可能产生超长搜索链
3. **训练数据有限**: 默认 100 局/迭代，需要大量迭代才能学到好棋

## 扩展方向

- 添加升变着法编码
- 实现置换表 (Transposition Table)
- 支持分布式自对弈
- 添加对抗训练
- 实现真正的 Zobrist 哈希

## 许可证

MIT License
