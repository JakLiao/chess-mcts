"""
着法编码模块
将着法映射到 0-196 的索引空间
"""
from typing import List, Tuple, Dict, Optional
from chess_types import Move

# 着法类型
MOVE_TYPE_PAWN = 0
MOVE_TYPE_KNIGHT = 1
MOVE_TYPE_BISHOP = 2
MOVE_TYPE_ROOK = 3
MOVE_TYPE_QUEEN = 4
MOVE_TYPE_KING = 5

# 编码规则:
# 0-3: 易位 (WK, WQ, BK, BQ)
# 4-7: 吃过路兵 (4 种目标列)
# 8-71: 兵 (8 起点 × 8 终点，但实际只编码部分)
# 72-83: 马 (8×2 = 16 种可能 offset)
# 84-117: 象 (8×4 = 32 可能)
# 118-145: 车 (8×4 = 32 可能)
# 146-171: 后 (8×8 = 64 可能)
# 172-191: 王 (8×8 = 64 可能)
# 192-196: 升变

# 简化的着法编码: from_sq * 64 + to_sq，然后映射到 0-196
# 这是因为 64*64 = 4096，但我们只需要考虑实际可能的着法

# 创建全局着法映射
_move_to_idx: Dict[Tuple[int, int], int] = {}
_idx_to_move: Dict[int, Tuple[int, int]] = {}
_next_idx = 0

def _generate_all_moves() -> int:
    """生成所有可能的着法编码"""
    global _next_idx
    
    # 易位 (简化处理)
    # WK短易位: e1-g1 -> 4*64+6 = 262
    # WQ长易位: e1-c1 -> 4*64+2 = 258
    # BK短易位: e8-g8 -> 60*64+62 = 3902
    # BQ长易位: e8-c8 -> 60*64+58 = 3898
    castling_moves = [
        (4, 6),   # WK
        (4, 2),   # WQ
        (60, 62), # BK
        (60, 58), # BQ
    ]
    for m in castling_moves:
        _move_to_idx[m] = _next_idx
        _idx_to_move[_next_idx] = m
        _next_idx += 1
    
    # 兵的着法 (前进一步、吃子、升变等)
    # 兵的着法需要特殊处理，因为它涉及方向
    # 我们将在运行时动态计算
    # 暂时预留 8-71 范围给兵 (8 方向 × 8 起始位置)
    
    # 马的着法: 从每个格子出发的 8 种可能
    knight_offsets = [
        (-2, -1), (-2, 1), (-1, -2), (-1, 2),
        (1, -2), (1, 2), (2, -1), (2, 1)
    ]
    for from_sq in range(64):
        fr, fc = from_sq // 8, from_sq % 8
        for offset in knight_offsets:
            dr, dc = offset
            to_r, to_c = fr + dr, fc + dc
            if 0 <= to_r < 8 and 0 <= to_c < 8:
                to_sq = to_r * 8 + to_c
                m = (from_sq, to_sq)
                if m not in _move_to_idx:
                    _move_to_idx[m] = _next_idx
                    _idx_to_move[_next_idx] = m
                    _next_idx += 1
                    
    # 象的斜线移动
    for from_sq in range(64):
        fr, fc = from_sq // 8, from_sq % 8
        for dr, dc in [(-1,-1), (-1,1), (1,-1), (1,1)]:
            nr, nc = fr + dr, fc + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                to_sq = nr * 8 + nc
                m = (from_sq, to_sq)
                if m not in _move_to_idx:
                    _move_to_idx[m] = _next_idx
                    _idx_to_move[_next_idx] = m
                    _next_idx += 1
                nr += dr
                nc += dc
                
    # 车的直线移动
    for from_sq in range(64):
        fr, fc = from_sq // 8, from_sq % 8
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
            nr, nc = fr + dr, fc + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                to_sq = nr * 8 + nc
                m = (from_sq, to_sq)
                if m not in _move_to_idx:
                    _move_to_idx[m] = _next_idx
                    _idx_to_move[_next_idx] = m
                    _next_idx += 1
                nr += dr
                nc += dc
                
    # 后的移动 (使用上面的直斜线组合)
    # 已经包含了大部分后的着法
    
    # 王的移动 (8 个方向)
    for from_sq in range(64):
        fr, fc = from_sq // 8, from_sq % 8
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = fr + dr, fc + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    to_sq = nr * 8 + nc
                    m = (from_sq, to_sq)
                    if m not in _move_to_idx:
                        _move_to_idx[m] = _next_idx
                        _idx_to_move[_next_idx] = m
                        _next_idx += 1
                        
    return _next_idx

# 初始化着法映射
_generate_all_moves()

# 获取有效着法数量
NUM_LEGAL_MOVES = _next_idx

def move_to_index(move: Move) -> int:
    """将着法转换为索引"""
    if move in _move_to_idx:
        return _move_to_idx[move]
    # 如果着法不在映射中，返回 -1
    return -1

def index_to_move(index: int) -> Optional[Move]:
    """将索引转换为着法"""
    return _idx_to_move.get(index, None)

def get_num_moves() -> int:
    """获取着法空间大小"""
    return NUM_LEGAL_MOVES
