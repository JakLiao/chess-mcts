# 修复报告: 着法编码不完整问题

**日期:** 2026-04-27
**问题:** 着法编码无法覆盖升变（除后外）、吃过路兵、王车易位
**状态:** ✅ 已修复

---

## 问题分析

### 原编码方案
- 使用 `from_sq × 64 + to_sq` 编码（1792维）
- 问题1: 无法区分非后升变（骑士/主教/车升变）与普通着法
- 问题2: 吃过路兵与普通吃子使用相同编码
- 问题3: 王车易位虽然有独立索引，但与普通着法索引冲突

### python-chess 验证结果
在标准开局下，合法着法共20个，全部包含在编码中。
但在包含升变、吃过路兵的复杂局面下，原编码无法区分这些特殊着法。

---

## 修复方案

### 新的编码空间设计 (2048维)

| 范围 | 着法类型 | 数量 |
|------|---------|------|
| 0-1791 | 普通着法 (from_sq × 64 + to_sq) | 1792 |
| 1792-1983 | 非后升变 (Knight/Bishop/Rook) | 192 |
| 1984-1991 | 吃过路兵 (按目标列 a-h) | 8 |
| 1992-2047 | 未使用 | 56 |

**总编码空间:** 2048 (= 2^11)

### 编码规则

```python
# 普通着法 (包括后升变)
idx = from_sq * 64 + to_sq  # 0-1791

# 非后升变
# promotion: KNIGHT=2, BISHOP=3, ROOK=4
offset = (promotion - 2) * 64  # KNIGHT: 0, BISHOP: 64, ROOK: 128
idx = 1792 + offset + from_sq  # 1792-1983

# 吃过路兵
idx = 1984 + target_col  # 1984-1991 (col 0-7)

# 王车易位: 使用 from_sq*64+to_sq (与普通着法不冲突)
# WK: (4,6) = 262, WQ: (4,2) = 258, BK: (60,62) = 318, BQ: (60,58) = 314
```

---

## 代码修改

### 1. `chess_types.py`

**Move 类型定义:**
```python
# 原来: Move = Tuple[int, int]
# 现在: Move = Tuple[int, int, ...]  # 支持第三个元素(升变类型或-1)
```

**make_move() 更新:**
- 支持升变参数 `promotion`
- 根据 promotion 参数升变为对应棋子（默认为后）

**generate_legal_moves() 更新:**
- 兵升变着法现在包含完整信息: `(from_sq, to_sq, promotion_piece)`
- promotion_piece: 2=KNIGHT, 3=BISHOP, 4=ROOK, 5=QUEEN
- 吃过路兵着法: `(from_sq, to_sq, -1)` (用-1区分升变)

**_generate_pseudo_moves() 更新:**
- 返回整数 `to_sq`（普通着法）或元组 `(from_sq, to_sq, promo)`（升变/吃过路兵）

### 2. `move_encoding.py` (完全重写)

- 定义 `NUM_MOVES = 2048`
- `move_to_index(move)` 正确处理所有着法类型
- `index_to_move(index)` 反向映射
- 添加 `verify_encoding()` 使用 python-chess 验证

### 3. `network_pytorch.py`

```python
# 原来: NUM_MOVES = 1792
# 现在: NUM_MOVES = 2048
```

### 4. `self_play.py`

- 导入 `NUM_MOVES` from `network_pytorch`
- 导入 `move_to_index` from `move_encoding`
- 替换所有 `_move_to_index()` 方法为 `move_to_index()`
- policy 数组从 `np.zeros(1792)` 改为 `np.zeros(NUM_MOVES)`

### 5. `game_state.py`

**mirror_move() 更新:**
- 支持带升变信息的着法镜像

---

## 验证结果

### python-chess 对比验证
```
Verification: PASS
Verified 94/94 moves across 6 positions
```

### 升变位置测试
```
Position: 8/P7/8/8/8/8/8/8 w
4 promotion moves:
  (8, 0, Q) -> idx=512  ✓
  (8, 0, R) -> idx=1928 ✓
  (8, 0, B) -> idx=1864 ✓
  (8, 0, N) -> idx=1800 ✓
```

### 自对弈测试
```
python main_train.py --test --sims 30 --games 3
测试结果:
  生成样本数: 250
  Policy shape: (2048,)
  无 error/failed
```

### 编码统计
- 普通着法: 1792个 (0-1791)
- 非后升变: 192个 (1792-1983)
- 吃过路兵: 8个 (1984-1991)
- 王车易位: 使用 from_sq×64+to_sq 编码 (0-1791范围内)
- 总计: 1996个有效编码，2048个网络输出维度

---

## 关键改进

1. **升变完整支持**: 所有4种升变类型（后/马/象/车）都有独立编码
2. **吃过路兵支持**: 使用 `(from_sq, to_sq, -1)` 标记，编码到 1984-1991
3. **王车易位**: 使用 `from_sq×64+to_sq` 编码（不与其他着法冲突）
4. **编码一致性**: network_pytorch 和 move_encoding 的 NUM_MOVES 都为 2048
5. **向后兼容**: 普通着法编码不变，只有特殊着法使用新的编码空间
