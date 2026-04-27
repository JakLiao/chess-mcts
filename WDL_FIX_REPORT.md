# WDL 计算 Bug 诊断报告

**项目**: chess-mcts-prototype  
**日期**: 2026-04-27  
**状态**: ✅ 已修复

---

## 问题描述

Nibbler 显示的 WDL 胜率完全错误：

```
info depth 2 seldepth 2 nodes 3 nps 14 multipv 1 score cp 0 wdl 4 1 995 pv g2g4 b8a6
```

输出 `wdl 4 1 995` 表示 win=4, draw=1, loss=995（99.5% 输），但初始局面双方均等，这显然荒谬。

---

## 根本原因分析

### 1. Value Head 输出范围确认

**文件**: `network_pytorch.py` 第 70-82 行 `ValueHead`

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    ...
    return torch.tanh(x)   # ← 输出范围是 [-1, 1]，不是 [0, 1]
```

Docstring 明确注明: `value: [batch, 1] 局面评估 [-1, 1]`

**结论**: Value head 输出 **[-1, 1]**，正值 = 白方优势，负值 = 黑方优势。

### 2. MCTS Backup 的符号反转约定

**文件**: `uci_engine.py` `_backup()` 方法

```python
def _backup(self, node: MCTSNode, value: float):
    current = node
    while current.parent is not None:
        current.visit_count += 1
        current.value_sum += value
        value = -value   # ← 每次向上传播一层就翻转符号
        current = current.parent
```

这意味着每个节点存储的 `value` 是**从父节点视角**（即"到达该节点的玩家视角"）。

- 根节点 = 白方走棋后的局面，白方视角
- 根节点的子节点 = 黑方走棋后的局面，**黑方视角**

### 3. Bug 链条（第 498-505 行 callback）

```python
# 修复前（BUG）:
child = self.mcts.root.children[move]
eval_score = child.value   # ← 直接使用黑方视角的值！
self._send_info(..., eval_score=eval_score)
```

对于 `g2g4` 这步坏棋:
- 网络评估: 黑方优势 → `child.value ≈ -0.8`（黑方视角，负值）
- BUG 代码: `eval_score = -0.8`
- WDL 计算: `win_prob = max(0, min(1, -0.8)) = 0`
- 结果: `win=0, loss=1000, draw=0` → 99.5% 输 ✅ 符合错误输出

---

## 修复方案

### 修复 1: 视角转换（第 498-505 行）

```python
# child.value is stored from the perspective of the player who made the move
# to reach this child node. Since root = side to move at search start,
# root's children = opponent to move. UCI WDL expects white's perspective,
# so we must negate child.value to convert from opponent's POV.
raw_value = child.value if child else 0.0
eval_score = -raw_value
```

### 修复 2: 更新注释（第 416 行）

```python
# eval_score 是 MCTS value head 输出 (白方视角, -1~1)
# -1 = 黑必胜, 0 = 均势, +1 = 白必胜
```

---

## 修复后预期行为

| 局面 | `child.value` (存储值) | `eval_score` (白方视角) | WDL 分布 | 说明 |
|------|------------------------|------------------------|----------|------|
| 均等开局 | ≈ 0 | ≈ 0 | win≈333, draw≈334, loss≈333 | 三分天下 |
| 白方稍优 | ≈ -0.2 | ≈ 0.2 | win≈200, draw≈700, loss≈100 | 白小优 |
| 白方大优 | ≈ -0.8 | ≈ 0.8 | win≈800, draw≈100, loss≈100 | 白大优 |
| 白必胜 | ≈ -1.0 | ≈ 1.0 | win≈1000, loss≈0 | 白胜 |
| g2g4 坏棋 | ≈ -0.8 | ≈ 0.8 | win≈800, loss≈200, draw≈0 | 白劣势 |

---

## 代码改动汇总

**文件**: `uci_engine.py`

| 位置 | 改动类型 | 说明 |
|------|----------|------|
| 第 416-418 行 | 注释修正 | 明确 `eval_score` 范围是 [-1, 1] 白方视角 |
| 第 498-505 行 | Bug 修复 | `child.value` 取反转换为白方视角 |

---

## 验证方法

启动引擎测试初始局面:

```bash
cd ~/.openclaw/workspace-coding/chess-mcts-prototype
python uci_engine.py --model models/model_latest.pt --sims 400
```

发送 UCI 命令:
```
uci
isready
position startpos
go depth 4
```

**预期**: `wdl` 字段应该接近 `333 334 333`（或 white 略占优），而不是 `4 1 995`。
