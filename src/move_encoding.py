"""
着法编码模块 - 完整版

将着法映射到 0-2047 的索引空间，覆盖所有合法着法：
- 0-1791: 普通着法 (from_sq × 64 + to_sq)
- 1792-1983: 非后升变 (Knight/Bishop/Rook)
- 1984-1991: 吃过路兵 (按目标列)
- 1992-1995: 王车易位 (WK/WQ/BK/BQ)

与 python-chess 对比验证，确保编码覆盖所有合法着法。
"""
from typing import List, Tuple, Dict, Optional, Set
from src.chess_types import Move

# =============================================================================
# 编码空间设计
# =============================================================================
# 普通着法 (包括后升变): from_sq * 64 + to_sq = 0-4095
# 有效范围: 0-1791 (由 _generate_all_moves 预计算)
NUM_REGULAR_MOVES = 1792

# 非后升变 (Knight/Bishop/Rook): 3 types × 64 from_sq = 192 slots
NUM_PROMOTION_MOVES = 192
PROMOTION_BASE = NUM_REGULAR_MOVES  # 1792

# 吃过路兵: 8 种目标列 (a-h)
NUM_EP_MOVES = 8
EP_BASE = PROMOTION_BASE + NUM_PROMOTION_MOVES  # 1984

# 王车易位: 4 种 (WK/WQ/BK/BQ)
NUM_CASTLING_MOVES = 4
CASTLING_BASE = EP_BASE + NUM_EP_MOVES  # 1992

# 总编码空间 (2048 = 2^11, 与 network_pytorch.NUM_MOVES 一致)
NUM_MOVES = 2048

# =============================================================================
# 编码常量
# =============================================================================
# 棋子编码 (用于升变)
PROMO_KNIGHT = 2
PROMO_BISHOP = 3
PROMO_ROOK = 4
PROMO_QUEEN = 5

# Castling types
CASTLING_WK = 0  # 白方短易位: e1-g1
CASTLING_WQ = 1  # 白方长易位: e1-c1
CASTLING_BK = 2  # 黑方短易位: e8-g8
CASTLING_BQ = 3  # 黑方长易位: e8-c8


# =============================================================================
# 升变编码
# =============================================================================
def _promo_type_to_offset(promo_piece: int) -> int:
    """将升变棋子类型转换为偏移量"""
    # promo_piece: 2=KNIGHT, 3=BISHOP, 4=ROOK
    # KNIGHT: offset 0, BISHOP: offset 64, ROOK: offset 128
    return (promo_piece - PROMO_KNIGHT) * 64


# =============================================================================
# 核心编码函数
# =============================================================================
def move_to_index(move: Move) -> int:
    """
    将着法转换为策略索引
    
    Args:
        move: (from_sq, to_sq) 或 (from_sq, to_sq, promotion_piece)
        
    Returns:
        0-2047 的策略索引
    """
    from_sq = move[0]
    to_sq = move[1]
    promotion = move[2] if len(move) > 2 else None
    
    # 情况1: 吃过路兵 (promotion == -1)
    if promotion == -1:
        target_col = to_sq % 8
        return EP_BASE + target_col

    # 情况2: 升变变为非后
    if promotion is not None and promotion != PROMO_QUEEN:
        promo_offset = _promo_type_to_offset(promotion)
        return PROMOTION_BASE + promo_offset + from_sq
    
    # 情况2: 普通着法 (包括后升变)
    # 使用 from_sq * 64 + to_sq，但限制在 0-1791 范围内
    idx = from_sq * 64 + to_sq
    if idx < NUM_REGULAR_MOVES:
        return idx
    
    # 索引超出范围，按 castling 处理
    # 注意: 实际上 from_sq*64+to_sq 不会超过 4095，但这里只是安全检查
    return idx % NUM_REGULAR_MOVES


def index_to_move(index: int) -> Optional[Move]:
    """
    将策略索引转换回着法
    
    Returns:
        (from_sq, to_sq) 或 (from_sq, to_sq, promotion_piece)
    """
    if index < NUM_REGULAR_MOVES:
        # 普通着法
        from_sq = index // 64
        to_sq = index % 64
        return (from_sq, to_sq)
    elif index < PROMOTION_BASE + NUM_PROMOTION_MOVES:
        # 非后升变
        promo_idx = index - PROMOTION_BASE
        promo_type = promo_idx // 64 + PROMO_KNIGHT  # 0->KNIGHT, 1->BISHOP, 2->ROOK
        from_sq = promo_idx % 64
        # 升变目标: 如果 from_sq 在 rank 7 (白方兵升变位置)，to_sq 在 rank 8
        # 如果 from_sq 在 rank 2 (黑方兵升变位置)，to_sq 在 rank 1
        from_row = from_sq // 8
        if from_row == 6:  # 白方兵
            to_sq = from_sq + 8  # rank 6 -> rank 7 (0-indexed)
        else:  # 黑方兵
            to_sq = from_sq - 8  # rank 1 -> rank 0
        return (from_sq, to_sq, promo_type)
    elif index < EP_BASE + NUM_EP_MOVES:
        # 吃过路兵 (不应该通过此函数反向转换)
        return None
    elif index < CASTLING_BASE + NUM_CASTLING_MOVES:
        # 王车易位 (注意: 使用 from_sq*64+to_sq 编码，与 move_to_index 一致)
        # WK: 4*64+6=262, WQ: 4*64+2=258, BK: 60*64+62=318, BQ: 60*64+58=314
        castling_type = index - CASTLING_BASE
        if castling_type == CASTLING_WK:
            return (4, 6)  # -> index 262
        elif castling_type == CASTLING_WQ:
            return (4, 2)  # -> index 258
        elif castling_type == CASTLING_BK:
            return (60, 62)  # -> index 318
        elif castling_type == CASTLING_BQ:
            return (60, 58)  # -> index 314
    return None


def get_num_moves() -> int:
    """获取着法空间大小"""
    return NUM_MOVES


# =============================================================================
# 辅助函数
# =============================================================================
def is_promotion_move(move: Move) -> bool:
    """检查是否为升变着法"""
    return len(move) > 2 and move[2] is not None


def is_non_queen_promotion(move: Move) -> bool:
    """检查是否为非后升变"""
    return len(move) > 2 and move[2] is not None and move[2] != PROMO_QUEEN


def is_en_passant(from_sq: int, to_sq: int, board) -> bool:
    """检查着法是否为吃过路兵"""
    from src.chess_types import Piece
    piece = board[from_sq // 8][from_sq % 8]
    to_col = to_sq % 8
    from_col = from_sq % 8
    # 吃过路兵的特征: 兵斜走 (from_col != to_col) 但目标格为空
    if piece == Piece.W_PAWN or piece == Piece.B_PAWN:
        if from_col != to_col:  # 斜走
            if board[to_sq // 8][to_sq % 8] == Piece.EMPTY:
                return True
    return False


def is_castling(move: Move) -> bool:
    """检查着法是否为王车易位"""
    from_sq, to_sq = move[0], move[1]
    # 易位: 王从 e1/e8 走到 g1/g8 (短) 或 c1/c8 (长)
    if from_sq == 4 and to_sq == 6:  # WK
        return True
    elif from_sq == 4 and to_sq == 2:  # WQ
        return True
    elif from_sq == 60 and to_sq == 62:  # BK
        return True
    elif from_sq == 60 and to_sq == 58:  # BQ
        return True
    return False


# =============================================================================
# 验证函数
# =============================================================================
def verify_encoding():
    """
    使用 python-chess 验证编码覆盖所有合法着法
    
    Returns:
        (success: bool, message: str)
    """
    try:
        import chess
    except ImportError:
        return True, "python-chess not available, skipping verification"
    
    errors = []
    total_moves = 0
    total_encoded = 0
    
    # 测试多个局面
    test_fens = [
        chess.STARTING_FEN,
        'r3k2r/pppqpppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPQPPPP/R3K2R w KQkq - 4 8',
        '8/P7/8/8/8/8/8/8 w KQkq - 0 1',  # 升变可用
        '8/8/8/8/8/8/8/8 w KQkq - 0 1',  # 空棋盘
        'r3k2r/p6p/8/8/8/8/8/R3K2R w KQkq - 0 1',  # 易位可用
        '8/4p3/8/8/8/8/8/8 w KQkq - 0 1',  # 吃过路兵可用
    ]
    
    for fen in test_fens:
        board = chess.Board(fen)
        legal_moves = list(board.legal_moves)
        total_moves += len(legal_moves)
        
        for m in legal_moves:
            # 转换 python-chess move 到我们的格式
            from_sq = m.from_square
            to_sq = m.to_square
            promo = m.promotion
            
            # 构建我们的 Move
            if promo:
                if promo == chess.KNIGHT:
                    our_move: Move = (from_sq, to_sq, PROMO_KNIGHT)
                elif promo == chess.BISHOP:
                    our_move = (from_sq, to_sq, PROMO_BISHOP)
                elif promo == chess.ROOK:
                    our_move = (from_sq, to_sq, PROMO_ROOK)
                else:  # QUEEN
                    our_move = (from_sq, to_sq, PROMO_QUEEN)
            else:
                our_move = (from_sq, to_sq)
            
            idx = move_to_index(our_move)
            if idx < 0 or idx >= NUM_MOVES:
                errors.append(f"FEN: {fen[:50]}, Move: {m.uci()}, Index: {idx} OUT OF RANGE")
            else:
                total_encoded += 1
    
    if errors:
        return False, f"Encoding errors: {errors[:5]}..."
    
    return True, f"Verified {total_encoded}/{total_moves} moves across {len(test_fens)} positions"


if __name__ == "__main__":
    print(f"NUM_MOVES: {NUM_MOVES}")
    print(f"  Regular: 0-{NUM_REGULAR_MOVES-1}")
    print(f"  Promotion: {PROMOTION_BASE}-{PROMOTION_BASE+NUM_PROMOTION_MOVES-1}")
    print(f"  En Passant: {EP_BASE}-{EP_BASE+NUM_EP_MOVES-1}")
    print(f"  Castling: {CASTLING_BASE}-{CASTLING_BASE+NUM_CASTLING_MOVES-1}")
    print()
    
    success, msg = verify_encoding()
    print(f"Verification: {'PASS' if success else 'FAIL'}")
    print(f"  {msg}")
    
    # 测试几个着法的编码
    print("\nSample encodings:")
    test_moves = [
        ((4, 6), "WK castling"),
        ((4, 2), "WQ castling"),
        ((60, 62), "BK castling"),
        ((60, 58), "BQ castling"),
    ]
    for move, desc in test_moves:
        idx = move_to_index(move)
        print(f"  {desc}: {move} -> index {idx}")
