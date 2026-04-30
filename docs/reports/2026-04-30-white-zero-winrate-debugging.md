# 调试报告：国际象棋 MCTS 白零胜问题

**日期：** 2026-04-30
**问题：** 自对弈训练中白方胜率 = 0%（黑必胜），纯随机基准显示白方能赢 4%
**结论：** 发现致命 BUG，以下按可能性排序

---

## 🔴 P0 — 方向3：训练数据增强标签分配 BUG（致命）

### 位置
`src/self_play.py`，`SelfPlayGame.play()` 方法

### 问题描述

**`states` 列表构建顺序：**
```
states[0] = step0原始, states[1] = step0镜像
states[2] = step1原始, states[3] = step1镜像
states[4] = step2原始, states[5] = step2镜像
...
```

**原代码（错误）：**
```python
for i in range(len(self.states)):
    if i % 2 == 0:
        self.values[i] = game_result
    else:
        self.values[i] = -game_result
```

**错误原因：** `i % 2` 的奇偶性和步的颜色（`step % 2`）不一致。`mirror_flags` 打乱了原始样本的索引，导致偶数索引 i 不一定对应白走步。

**网络视角假设：** `board_to_tensor` 输出"白方视角"——value=+1 表示白棋子赢了

**正确逻辑：**
- **原始样本**：根据该步的实际颜色（`step % 2`）
  - 偶数步（白走，`step%2==0`）：`value = game_result`
  - 奇数步（黑走，`step%2==1`）：`value = -game_result`（因为标签是白棋子视角，黑走步时白棋子在输）
- **镜像样本**：`mirror_board_state` 翻转了棋子颜色，原黑棋子变成新白棋子，结果取反
  - `value = -game_result`

**修复后代码：**
```python
step_idx = 0
for i in range(len(self.states)):
    if self.mirror_flags[i]:  # 镜像样本: 棋子颜色已翻转
        self.values[i] = -game_result
    else:  # 原始样本: 根据该步的颜色
        if step_idx % 2 == 0:
            self.values[i] = game_result     # 白走步
        else:
            self.values[i] = -game_result    # 黑走步
        step_idx += 1
```

### 标签验证表（白胜=+1.0）

| i | step | mirror | 颜色 | 标签 | 正确 |
|---|---|---|---|---|---|
| 0 | 0 | ✗ | 白 | +1.0 | ✓ |
| 1 | 0 | ✓ | — | -1.0 | ✓ |
| 2 | 1 | ✗ | 黑 | -1.0 | ✓ |
| 3 | 1 | ✓ | — | -1.0 | ✓ |
| 4 | 2 | ✗ | 白 | +1.0 | ✓ |
| 5 | 2 | ✓ | — | -1.0 | ✓ |
| 6 | 3 | ✗ | 黑 | -1.0 | ✓ |
| 7 | 3 | ✓ | — | -1.0 | ✓ |

### 标签验证表（黑胜=-1.0）

| i | step | mirror | 颜色 | 标签 | 正确 |
|---|---|---|---|---|---|
| 0 | 0 | ✗ | 白 | -1.0 | ✓ |
| 1 | 0 | ✓ | — | +1.0 | ✓ |
| 2 | 1 | ✗ | 黑 | +1.0 | ✓ |
| 3 | 1 | ✓ | — | +1.0 | ✓ |
| 4 | 2 | ✗ | 白 | -1.0 | ✓ |
| 5 | 2 | ✓ | — | +1.0 | ✓ |
| 6 | 3 | ✗ | 黑 | +1.0 | ✓ |
| 7 | 3 | ✓ | — | +1.0 | ✓ |

### `mirror_board_state` 本身 ✅
- 行镜像：`new[r][c] = old[7-r][c]` ✅
- 颜色翻转：white→black, black→white ✅
- `side_to_move` 取反 ✅
- 易位权利正确翻转 ✅

---

## ✅ 方向1：棋盘视角 / 价值标签（结构正确）

### `network_pytorch.py:board_to_tensor`
- 包含第 19 个 channel (plane 18)：`side-to-move` (1.0=白走, 0.0=黑走)
- 网络可以区分白先/黑先局面
- **待训练后验证**：用已知局面测试网络输出的符号是否正确

### 测试代码
```python
gs = GameState()                    # 白先
gs2 = gs.make_move(uci='e2e4')     # 黑先
gs3 = gs2.make_move(uci='e7e5')    # 白先
# 测试网络对三者的 value 输出
# 如果网络输出"当前玩家视角"：v和v3同号，v2相反
# 如果网络输出"白方视角"：所有值接近（随机权重无法判断）
```

---

## ✅ 方向2：MCTS 玩家处理（正确）

### `_get_terminal_value`
```python
def _get_terminal_value(self, state: GameState) -> float:
    _, result, value = state.is_game_over()
    if result == "checkmate":
        return value   # 正确：返回当前走子方视角
    return 0.0
```

### `_backup_simulation`
```python
return -value if node.parent is not None else value  # ✅ 正确反转
```

### Dirichlet 噪声
- 只加在根节点子节点先验上 ✅
- AlphaZero 标准做法 ✅

---

## ✅ 方向4：Value / Policy 恶性循环（未发现问题）

### `trainer.py:train_step`
- Label smoothing：`1.0→0.95, -1.0→-0.95, 0.0→0.05` ✅
- Policy loss 和 value loss 权重相等 ✅

---

## ✅ 方向5：网络结构（无问题）

- `board_to_tensor` 19 个 channel 构成正确 ✅
- ResNet backbone 对称，策略头/价值头无不对称处理 ✅

---

## 其他待验证项

1. **方向1 网络视角**：训练后用简单局面验证网络输出符号
2. **训练胜率曲线**：观察修复后白方胜率是否回升
3. **数据分布**：检查自对弈数据中 value=+1/-1/0 的分布比例
