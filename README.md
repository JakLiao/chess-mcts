# 国际象棋神经网络推理原型

一个轻量级的国际象棋神经网络推理演示，使用纯 NumPy 实现。

## 特性

- **棋盘表示**: 斯坦利表示法 (18 个 8x8 平面)
- **神经网络**: 全连接网络 (3 层隐藏层，每层 256 单元)
- **MCTS**: 使用 PUCT 算法的蒙特卡洛树搜索
- **纯 Python**: 仅依赖 NumPy，无需 GPU

## 安装

```bash
# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# 或: venv\Scripts\activate  # Windows

# 安装依赖
pip install numpy

# 或者使用 requirements.txt
pip install -r requirements.txt
```

## 运行

```bash
# 标准开局 (100 次模拟)
python main.py

# 特定局面
python main.py "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"

# 调整模拟次数
python main.py --sims 200

# 连续走棋演示
python main.py --demo
```

## 项目结构

```
chess-mcts-prototype/
├── chess_types.py    # 棋盘状态、着法定义、常量
├── move_encoding.py  # 着法到索引的映射
├── network.py        # 神经网络 (全连接网络 + Policy/Value Head)
├── mcts.py           # 蒙特卡洛树搜索 (PUCT 算法)
├── main.py           # 主程序入口
├── requirements.txt
└── README.md
```

## 技术细节

### 斯坦利表示法 (Stanley Encoding)

棋盘用 18 个 8×8 二值平面表示:

| 平面 | 内容 |
|------|------|
| 0-5 | 白方 兵/马/象/车/后/王 |
| 6-11 | 黑方 兵/马/象/车/后/王 |
| 12 | 所有棋子 (用于检测重复) |
| 13-16 | 易位权利 WK/WQ/BK/BQ |
| 17 | 吃过路兵目标列 |

### 神经网络架构

```
输入: [batch, 18, 8, 8]
  ↓
展平: [batch, 1152]
  ↓
FC(1152 → 256) + ReLU
  ↓
FC(256 → 256) + ReLU
  ↓
FC(256 → 256) + ReLU
  ↓
┌─→ 策略头: FC(256 → 1792) → Softmax
└─→ 价值头: FC(256 → 1) → Tanh
  ↓
输出: policy [batch, 1792], value [batch, 1]
```

### PUCT 选点算法

```
score(a) = Q(s,a) + U(s,a)

其中:
- Q(s,a) = W(s,a) / N(s,a)  (平均动作价值)
- U(s,a) = c_puct × P(s,a) × √(ΣN) / (1 + N(s,a))  (探索项)

参数:
- c_puct = 1.25  (探索常数)
```

### 着法编码

使用 from_square × 64 + to_square 的映射编码着法，有效着法约 1792 个。

## 性能

- CPU 运行: 约 1000-2000 模拟/秒
- 默认 100 次模拟: 约 0.1 秒出一着
- 内存占用: < 50MB

## 局限性

⚠️ **这是一个原型系统，存在以下限制:**

1. **随机权重**: 网络权重为随机初始化，未经过训练
2. **简化架构**: 使用全连接层代替卷积，可能不如卷积网络有效
3. **不检测重复局面**: 无三次重复检测

**本项目仅用于学习和演示目的，不能作为真正的国际象棋引擎使用。**

## 扩展方向

如需进一步完善，可考虑:

1. 使用 PyTorch/TensorFlow 实现以支持 GPU 和卷积层
2. 实现真正的 AlphaZero 训练流程
3. 添加更完善的着法编码 (升变、易位等)
4. 实现局面哈希表 (Transposition Table)
5. 添加 AB 剪枝或神经网络的并行评估

## 许可证

MIT License
