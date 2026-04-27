# 着法完备性对比报告

## 1. 当前 move_encoding.py 的着法编码方式

### 1.1 Move 类型定义
```python
Move = Tuple[int, int]  # (from_square, to_square)
```
**问题**：Move 类型仅包含起点和终点，没有任何附加信息。

### 1.2 编码结构（索引 0-1791，共 1792 种编码）

| 索引范围 | 着法类型 | 说明 |
|---------|---------|------|
| 0-3 | 易位 | WK(4,6), WQ(4,2), BK(60,62), BQ(60,58) |
| 4-1791 | 其他着法 | 混合编码：兵、马、象、车、后、王 |

### 1.3 当前编码方式的问题

1. **兵升变（Promotion）完全缺失**：Move 类型没有 promotion 字段，无法区分升变为后/车/象/马
2. **吃过路兵（En Passant）无法区分**：只能通过 (from_sq, to_sq) 无法判断是否是吃过路兵（需要棋盘状态配合）
3. **易位编码脆弱**：只硬编码了标准 chess 的 4 种易位，Chess960 下易位着法完全不同
4. **兵的吃子与升变混淆**：兵的斜线吃子（如 e7xd8）和升变（如 e7xd8Q）用相同的 (5, 51) 编码

---

## 2. 成熟实现（python-chess）的着法分类

### 2.1 Move 类的完整定义
```python
class Move:
    from_square: Square      # 起点 (0-63)
    to_square: Square        # 终点 (0-63)
    promotion: Optional[PieceType] = None  # 升变目标（1=KNIGHT, 2=BISHOP, 3=ROOK, 4=QUEEN）
    drop: Optional[PieceType] = None       # 投放（用于毒兵等特殊规则）
```

### 2.2 python-chess 的着法分类体系

python-chess 将所有着法分为以下几类：

#### A. 普通着法（All piece types）
- 马、象、车、后、王的标准移动

#### B. 兵着法（Pawn moves）
- **前进一格**：`from_sq ± 8`（白向上 -8，黑向下 +8）
- **前进两格**（起始位置）：`from_sq ± 16`
- **吃子**（斜线）：`from_sq ± (7 or 9)` 且目标格有敌方棋子
- **升变**（Promotion）：到达对方底线时，生成 4 种着法：
  ```python
  Move(from_sq, to_sq, QUEEN)   # 升后
  Move(from_sq, to_sq, ROOK)    # 升车
  Move(from_sq, to_sq, BISHOP)  # 升象
  Move(from_sq, to_sq, KNIGHT)  # 升马
  ```

#### C. 吃过路兵（En Passant）
- **条件**：当前局面有 `ep_square`（吃过路兵目标格）
- **着法**：`Move(capturer_from, ep_square)` — 起点是攻击方兵的格子，终点是对方兵刚通过的格子
- **关键**：终点格是空的（不是被吃棋子的位置）
- **python-chess 源码**（第 1886-1896 行）：
  ```python
  def generate_pseudo_legal_ep(self, from_mask=BB_ALL, to_mask=BB_ALL):
      if not self.ep_square or not BB_SQUARES[self.ep_square] & to_mask:
          return
      if BB_SQUARES[self.ep_square] & self.occupied:  # 终点格必须为空
          return
      capturers = (
          self.pawns & self.occupied_co[self.turn] & from_mask &
          BB_PAWN_ATTACKS[not self.turn][self.ep_square] &
          BB_RANKS[4 if self.turn else 3])  # 白方在第4横排，黑方在第5横排
      for capturer in scan_reversed(capturers):
          yield Move(capturer, self.ep_square)
  ```

#### D. 王车易位（Castling）
- **短易位（Kingside）**：王从 e1/g1（或 e8/g8）走到 g1/g8，车从 h1/f1（或 h8/f8）走到 f1/f1
- **长易位（Queenside）**：王从 e1/c1（或 e8/c8）走到 c1/c8，车从 a1/d1（或 a8/d8）走到 d1/d1
- **合法性检查**：
  - 王和车之间不能有棋子
  - 王不能被将军
  - 王经过的格子不能被攻击
  - 王最终位置不能被攻击
- **Chess960 支持**：`_from_chess960()` 方法将任意 (king_from, rook_from) 映射为标准易位着法

#### E. 投放着法（Drops）
- 仅在毒兵等特殊规则中使用，标准 chess 不支持

---

## 3. 缺失的着法类型

### 3.1 完全缺失

| 着法类型 | 缺失程度 | 说明 |
|---------|---------|------|
| **升变（Promotion）** | 🔴 严重 | Move 类型无 promotion 字段，所有升变着法无法区分 |
| **吃过路兵（En Passant）** | 🟡 中等 | 无法从 (from, to) 单独判断，需配合棋盘状态 |

### 3.2 详细分析

#### 升变缺失（最严重）

当前编码：`Move = (52, 60)` — 这可能指：
- 白方 e7 兵升变到 e8 的 4 种情况之一

python-chess 中的实际着法：
- `Move(E2, E1, QUEEN)` — 升后
- `Move(E2, E1, ROOK)` — 升车
- `Move(E2, E1, BISHOP)` — 升象
- `Move(E2, E1, KNIGHT)` — 升马

**当前编码把 4 种升变混为 1 种**，导致 MCTS 搜索时无法区分升变质量。

**数量影响**：
- 白方可能升变位置：row 1 上的 8 个兵 × 最多 3 个目标格（前行 + 左吃 + 右吃）= 最多 24 种
- 黑方同样 = 最多 24 种
- 每种升变有 4 种升变目标
- 合计缺失编码数：约 48 × 3 = **至少 96 种 promotion-aware 编码**

#### 吃过路兵缺失（中等）

当前编码：注释声称索引 4-7 是 en passant，但实际 4-7 是：
- idx 4: (0, 10) — 兵 a2 前进到 a4
- idx 5: (0, 17) — 兵 a2 斜吃 b3
- idx 6: (b2, c3) — 兵 b2 斜吃到 c3
- idx 7: (1, 16) — 兵 b2 前进到 b3

**这些都是普通兵着法，不是 en passant**。

**en passant 无法仅凭 (from, to) 识别**：
- `b4c3` — 可能是普通吃子（c3 有敌方兵）
- `b4c3` — 也可能是 en passant（c3 是空格子，但 b3 有敌方兵刚双步通过）

要判断是否是 en passant，**必须知道当前局面的 `ep_square`**。

#### 易位编码脆弱

当前硬编码：
- WK: (4, 6) — 白王 e1→g1
- WQ: (4, 2) — 白王 e1→c1
- BK: (60, 62) — 黑王 e8→g8
- BQ: (60, 58) — 黑王 e8→c8

**问题**：
1. 不支持 Chess960（960 种不同开局，易位目的格不同）
2. 易位时车也移动，但编码中完全没有记录车的轨迹
3. 没有验证易位合法性（王被将军、格受攻击等）

---

## 4. 修复建议

### 4.1 扩展 Move 类型（必须）

```python
# 方案 A：Tuple 扩展
Move = Tuple[int, int, Optional[int]]  # (from_sq, to_sq, promotion)
# promotion: None=无升变, 2=BISHOP, 3=ROOK, 4=QUEEN, 1=KNIGHT

# 方案 B： dataclass（推荐，更清晰）
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class Move:
    from_sq: int      # 0-63
    to_sq: int        # 0-63
    promotion: Optional[int] = None  # None, 1=KNIGHT, 2=BISHOP, 3=ROOK, 4=QUEEN
```

### 4.2 升变编码（必须）

扩展编码空间，增加 promotion 维度：

| 基础着法 | promotion=None | promotion=KNIGHT | promotion=BISHOP | promotion=ROOK | promotion=QUEEN |
|---------|----------------|------------------|-----------------|---------------|----------------|
| (1, 0) 白兵前行 | ✅ | ✅ | ✅ | ✅ | ✅ |
| (1, 1) 白兵左吃 | ✅ | ✅ | ✅ | ✅ | ✅ |
| (6, 7) 黑兵前行 | ✅ | ✅ | ✅ | ✅ | ✅ |

python-chess 的生成逻辑（伪代码）：
```python
if square_rank(to_square) in [0, 7]:  # 升变格
    yield Move(from_sq, to_sq, QUEEN)
    yield Move(from_sq, to_sq, ROOK)
    yield Move(from_sq, to_sq, BISHOP)
    yield Move(from_sq, to_sq, KNIGHT)
else:
    yield Move(from_sq, to_sq)
```

### 4.3 En Passant 处理

**En passant 无法从 Move 单独判断**，需要在 BoardState 层面处理：

```python
def is_en_passant(move: Move, board: BoardState) -> bool:
    """判断一个着法是否是吃过路兵"""
    from_sq, to_sq = move
    piece = board.board[from_sq // 8][from_sq % 8]
    
    # 条件1：必须是兵
    if piece not in (Piece.W_PAWN, Piece.B_PAWN):
        return False
    
    # 条件2：目标格必须是当前的 en_passant_square
    if board.en_passant_square != to_sq:
        return False
    
    # 条件3：吃子方向正确（斜走）
    is_white = piece <= Piece.W_PAWN
    direction = -1 if is_white else 1
    expected_from_col = (to_sq % 8) + direction  # 反向斜线
    if from_sq % 8 != expected_from_col:
        return False
    
    # 条件4：目标格是空的
    if board.board[to_sq // 8][to_sq % 8] != Piece.EMPTY:
        return False
    
    return True
```

### 4.4 易位编码改进

```python
# 当前编码只记录王的位置，需要改为记录完整易位信息
@dataclass(frozen=True)
class Move:
    from_sq: int
    to_sq: int
    promotion: Optional[int] = None
    # 或者用单独的标志
    is_castling_kingside: Optional[bool] = None  # True=短易位, False=长易位, None=普通着法
```

Chess960 兼容的编码方式：
```python
def encode_castling(king_from: int, rook_from: int, board: BoardState) -> Move:
    """编码易位着法（兼容 Chess960）"""
    if rook_from > king_from:  # 短易位
        return Move(king_from, king_from + 2)  # 王走到 rook 左侧第2格
    else:  # 长易位
        return Move(king_from, king_from - 2)  # 王走到 rook 右侧第2格
```

### 4.5 编码空间估算

| 着法类型 | 标准 Chess 最大数量 | Chess960 最大数量 |
|---------|------------------|----------------|
| 普通着法（马/象/车/后/王） | ~1600 | ~1600 |
| 兵前进/吃子 | ~840 | ~840 |
| 升变（4种/格） | ~96 | ~96 |
| 吃过路兵 | ~1（取决于局面）| ~1 |
| 易位 | 4 | 36（rook可从不同格出发）|
| **总计** | ~2500+ | ~2600+ |

**建议**：将编码空间扩展到 **4096**（2^12），使用 `(from_sq << 6) | to_sq` 作为基础编码，promotion 通过额外维度编码。

---

## 5. 总结

| 问题 | 严重程度 | 修复难度 | 备注 |
|------|---------|---------|------|
| 升变缺失 | 🔴 严重 | 中 | 必须扩展 Move 类型 |
| En Passant 无法区分 | 🟡 中等 | 低 | 需配合 BoardState 的 ep_square |
| 易位编码脆弱 | 🟡 中等 | 低 | Chess960 需额外处理 |

**最优先修复**：扩展 Move 类型增加 promotion 字段，这直接影响 MCTS 搜索的正确性。
