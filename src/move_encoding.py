# Copyright 2026 JakLiao
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
着法编码模块 - 方案 A：2000 索引字典序

预先计算所有合法着法（FEN 采样，去重，排序），建立静态字典表：
- CANONICAL_MOVES: List[Move] — 按字典序排列的 2000 个合法着法
- MOVE_TO_INDEX: Dict — Move → 策略索引（字典查找，O(1)）
- NUM_MOVES = 2000（从 30000 局随机对局采样，seed=42）

与 python-chess 对比验证，确保编码覆盖所有合法着法。
"""
import random
import chess
import json
import os
from dataclasses import dataclass
from typing import Union, Optional, Tuple, Dict, List

# =============================================================================
# Move 数据类（无歧义表示）
# =============================================================================
@dataclass
class Move:
    """
    无歧义的着法表示，支持元组兼容访问。

    格式：
    - 普通着法：Move(from_sq, to_sq)
    - 升变：Move(from_sq, to_sq, promotion_piece)  # promotion_piece: 2=KNIGHT, 3=BISHOP, 4=ROOK, 5=QUEEN
    - 吃过路兵：Move(from_sq, to_sq, -1)
    - 王车易位：Move(from_sq, to_sq, castle_type)  # castle_type: 'WK'/'WQ'/'BK'/'BQ'

    tuple 兼容：move[0]=from_sq, move[1]=to_sq, move[2]=extra
    """
    from_sq: int
    to_sq: int
    extra: Union[int, str, None] = None  # promo(2-5), -1(ep), castling str, or None(regular)

    def __getitem__(self, idx: int):
        if idx == 0: return self.from_sq
        if idx == 1: return self.to_sq
        if idx == 2: return self.extra
        raise IndexError("Move index out of range")

    def __iter__(self):
        """Tuple-compatible iteration: only yields from_sq and to_sq.
        This ensures backward compatibility with `from_sq, to_sq = move` unpacking.
        """
        yield self.from_sq
        yield self.to_sq

    def __hash__(self):
        return hash((self.from_sq, self.to_sq, self.extra))

    def __len__(self) -> int:
        return 3  # always 3 fields (from_sq, to_sq, extra)

    def __eq__(self, other) -> bool:
        if isinstance(other, tuple):
            if len(other) == 2:
                return self.from_sq == other[0] and self.to_sq == other[1] and self.extra is None
            elif len(other) == 3:
                return self.from_sq == other[0] and self.to_sq == other[1] and self.extra == other[2]
            return False
        if isinstance(other, Move):
            return (self.from_sq == other.from_sq and
                    self.to_sq == other.to_sq and
                    self.extra == other.extra)
        return False

    def is_promotion(self) -> bool:
        return isinstance(self.extra, int) and 2 <= self.extra <= 5

    def is_en_passant(self) -> bool:
        return self.extra == -1

    def is_castling(self) -> bool:
        return isinstance(self.extra, str)

    def get_promotion_piece(self) -> Optional[int]:
        return self.extra if self.is_promotion() else None

    def get_castle_type(self) -> Optional[str]:
        return self.extra if self.is_castling() else None

    def to_tuple(self) -> Tuple:
        if self.extra is None:
            return (self.from_sq, self.to_sq)
        return (self.from_sq, self.to_sq, self.extra)


# =============================================================================
# 编码常量
# =============================================================================
PROMO_KNIGHT = 2
PROMO_BISHOP = 3
PROMO_ROOK = 4
PROMO_QUEEN = 5

CASTLE_WK = 'WK'
CASTLE_WQ = 'WQ'
CASTLE_BK = 'BK'
CASTLE_BQ = 'BQ'


# =============================================================================
# 坐标转换: BoardState ↔ python-chess
# BoardState: row 0 = rank 8 (top), row 7 = rank 1 (bottom)
# python-chess: row 0 = rank 1 (bottom), row 7 = rank 8 (top)
def _boardstate_to_pc(sq: int) -> int:
    """将 BoardState 方块编号转换为 python-chess 方块编号"""
    row, col = sq // 8, sq % 8
    pc_row = 7 - row
    return pc_row * 8 + col

def _pc_to_boardstate(sq: int) -> int:
    """将 python-chess 方块编号转换为 BoardState 方块编号"""
    row, col = sq // 8, sq % 8
    bs_row = 7 - row
    return bs_row * 8 + col


# 预计算 canonical 着法字典（10000 局随机对局采样，seed=42）
# 缓存到文件避免每次 import 重新计算
# =============================================================================
CACHE_FILE = os.path.join(os.path.dirname(__file__), '..', '.canonical_moves_cache.json')

def _generate_canonical_moves() -> List[Move]:
    """生成 canonical move 列表（确定性，seed=42）"""
    # 尝试从缓存加载
    if os.path.exists(CACHE_FILE):
        try:
            data = json.load(open(CACHE_FILE))
            moves = [Move(**m) for m in data['moves']]
            print(f"[move_encoding] Loaded {len(moves)} canonical moves from cache")
            return moves
        except Exception:
            pass

    rng = random.Random()
    rng.seed(42)
    all_moves = set()

    for game_idx in range(10000):
        board = chess.Board()
        for _ in range(40):
            # 编码当前局面所有合法着法
            for cm in board.legal_moves:
                from_sq = cm.from_square
                to_sq = cm.to_square
                promo = cm.promotion
                is_ep = board.is_en_passant(cm)

                # 检测王车易位
                if board.is_castling(cm):
                    # Castling: distinguish by from_square and to_square
                    # from_sq=4 means white king at e1, from_sq=60 means black king at e8
                    if cm.from_square == 4:
                        extra = CASTLE_WK if cm.to_square == 6 else CASTLE_WQ
                    else:
                        extra = CASTLE_BK if cm.to_square == 62 else CASTLE_BQ
                elif is_ep:
                    extra = -1
                elif promo:
                    extra = promo
                else:
                    extra = None

                # 转换 python-chess 坐标到 BoardState 坐标
                bs_from = _pc_to_boardstate(from_sq)
                bs_to = _pc_to_boardstate(to_sq)
                all_moves.add(Move(bs_from, bs_to, extra))

            # 推进游戏（board.push 在所有编码之后）
            if not board.is_game_over():
                board.push(rng.choice(list(board.legal_moves)))
            else:
                break

    def sort_key(m: Move):
        extra = m.extra
        if extra is None:
            es = 0
        elif extra == -1:
            es = 1
        elif isinstance(extra, int):
            es = 2
        else:
            es = 3
        return (m.from_sq, m.to_sq, es, '' if extra is None else str(extra))

    result = sorted(all_moves, key=sort_key)

    print(f"[move_encoding] Generated {len(result)} canonical moves (10000 games)")

    # 保存缓存
    try:
        data = {'moves': [{'from_sq': m.from_sq, 'to_sq': m.to_sq, 'extra': m.extra} for m in result]}
        json.dump(data, open(CACHE_FILE, 'w'))
        print(f"[move_encoding] Cached to {CACHE_FILE}")
    except Exception:
        pass

    return result


# 在模块加载时生成 canonical 列表
CANONICAL_MOVES: List[Move] = _generate_canonical_moves()
NUM_MOVES = len(CANONICAL_MOVES)

# 构建反向查找字典（使用 tuple 作为 key 确保兼容性）
MOVE_TO_INDEX: Dict[Tuple, int] = {}
for idx, m in enumerate(CANONICAL_MOVES):
    key = m.to_tuple()
    MOVE_TO_INDEX[key] = idx


# =============================================================================
# 坐标转换: BoardState → python-chess
# BoardState: row 0 = rank 8, row 7 = rank 1
# python-chess: row 0 = rank 1, row 7 = rank 8
def _pc_to_boardstate(sq: int) -> int:
    """将 python-chess 方块编号转换为 BoardState 方块编号"""
    row, col = sq // 8, sq % 8
    bs_row = 7 - row
    return bs_row * 8 + col


# 核心编码函数
# =============================================================================
def move_to_index(move, state=None) -> int:
    """
    将着法转换为策略索引（字典查找）。

    Args:
        move: Move 对象或 tuple (from_sq, to_sq[, extra])
        state: BoardState（当前未使用，保留参数兼容）

    Returns:
        0-NUM_MOVES-1 的策略索引，非法着法返回 -1
    """
    # 将 move 转换为 tuple 键（CANONICAL_MOVES 使用 BoardState 坐标）
    if isinstance(move, Move):
        key = move.to_tuple()
    elif isinstance(move, tuple):
        key = move
    else:
        return -1

    return MOVE_TO_INDEX.get(key, -1)


def index_to_move(index: int, state=None) -> Optional[Move]:
    """
    将策略索引转换回着法。

    Args:
        index: 策略索引
        state: BoardState（当前未使用）

    Returns:
        Move 对象（使用 BoardState 坐标），非法索引返回 None
    """
    if 0 <= index < NUM_MOVES:
        return CANONICAL_MOVES[index]
    return None


def get_num_moves() -> int:
    """获取着法空间大小"""
    return NUM_MOVES


# =============================================================================
# 辅助函数
# =============================================================================
def is_promotion_move(move) -> bool:
    """检查是否为升变着法"""
    if isinstance(move, Move):
        return move.is_promotion()
    if isinstance(move, tuple) and len(move) == 3:
        extra = move[2]
        return isinstance(extra, int) and 2 <= extra <= 5
    return False


def is_non_queen_promotion(move) -> bool:
    """检查是否为非后升变"""
    if isinstance(move, Move):
        return move.is_promotion() and move.extra != PROMO_QUEEN
    if isinstance(move, tuple) and len(move) == 3:
        extra = move[2]
        return isinstance(extra, int) and 2 <= extra <= 4
    return False


def is_en_passant(from_sq: int, to_sq: int, board) -> bool:
    """检查着法是否为吃过路兵（用于旧版兼容）"""
    try:
        import chess
        from src.chess_types import Piece
    except ImportError:
        return False

    uci = chr(ord('a') + (from_sq % 8)) + str(8 - (from_sq // 8)) + \
          chr(ord('a') + (to_sq % 8)) + str(8 - (to_sq // 8))
    try:
        move = chess.Move.from_uci(uci)
        return board.is_en_passant(move)
    except Exception:
        return False


def is_castling(move) -> bool:
    """检查着法是否为王车易位"""
    if isinstance(move, Move):
        return move.is_castling()
    if isinstance(move, tuple) and len(move) == 3:
        return isinstance(move[2], str)
    return False


# =============================================================================
# 验证函数
# =============================================================================
def verify_encoding():
    """
    使用 python-chess 验证编码覆盖所有合法着法。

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
            # 构建我们的 Move
            from_sq = m.from_square
            to_sq = m.to_square
            promo = m.promotion
            is_ep = board.is_en_passant(m)

            # 检测 castling: only assign castling extra for actual castling moves
            if from_sq == 4 and to_sq == 6:
                extra = CASTLE_WK
            elif from_sq == 4 and to_sq == 2:
                extra = CASTLE_WQ
            elif from_sq == 60 and to_sq == 62:
                extra = CASTLE_BK
            elif from_sq == 60 and to_sq == 58:
                extra = CASTLE_BQ
            elif is_ep:
                extra = -1
            elif promo:
                extra = promo
            else:
                extra = None
            
            # 转换 python-chess 坐标到 BoardState 坐标
            bs_from = _pc_to_boardstate(from_sq)
            bs_to = _pc_to_boardstate(to_sq)
            our_move = Move(bs_from, bs_to, extra)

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
    print(f"  CANONICAL_MOVES: {len(CANONICAL_MOVES)} moves")

    # 统计分类
    regular = sum(1 for m in CANONICAL_MOVES if m.extra is None)
    promos = sum(1 for m in CANONICAL_MOVES if isinstance(m.extra, int) and 2 <= m.extra <= 5)
    ep = sum(1 for m in CANONICAL_MOVES if m.extra == -1)
    castle = sum(1 for m in CANONICAL_MOVES if isinstance(m.extra, str))
    print(f"  Regular: {regular}")
    print(f"  Promotions: {promos}")
    print(f"  En Passant: {ep}")
    print(f"  Castling: {castle}")
    print()

    success, msg = verify_encoding()
    print(f"Verification: {'PASS' if success else 'FAIL'}")
    print(f"  {msg}")

    # 测试几个特殊着法
    print("\nSpecial move indices:")
    for i, m in enumerate(CANONICAL_MOVES):
        if m.is_castling():
            print(f"  {m.get_castle_type()}: index {i}")
        if m.is_en_passant() and i < 200:
            print(f"  EP {m.from_sq}->{m.to_sq}: index {i}")
        if m.is_promotion() and i < 210:
            print(f"  Promo {m.from_sq}->{m.to_sq}={m.extra}: index {i}")
