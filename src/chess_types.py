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
类型定义和常量
"""
import random
from typing import List, Tuple, Optional
from enum import IntEnum

# =============================================================================
# Zobrist 哈希表（固定 seed 保证可复现）
# =============================================================================
random.seed(42)

# Zobrist 表：64格 × 13种棋子 (piece index 0-12)
# ZOBRIST_PIECE[square][piece_value]
ZOBRIST_PIECE = [[random.getrandbits(64) for _ in range(13)] for _ in range(64)]
# 换边哈希
ZOBRIST_SIDE = random.getrandbits(64)
# 易位权限哈希（4个）：WK, WQ, BK, BQ
ZOBRIST_CASTLING = [random.getrandbits(64) for _ in range(4)]
# 吃过路兵列哈希（8列 a-h）
ZOBRIST_EN_PASSANT = [random.getrandbits(64) for _ in range(8)]


# 棋子编码 (斯坦利表示法使用 6 种棋子 × 2 方)
class Piece(IntEnum):
    EMPTY = 0
    W_PAWN = 1
    W_KNIGHT = 2
    W_BISHOP = 3
    W_ROOK = 4
    W_QUEEN = 5
    W_KING = 6
    B_PAWN = 7
    B_KNIGHT = 8
    B_BISHOP = 9
    B_ROOK = 10
    B_QUEEN = 11
    B_KING = 12

# 特殊状态编码 (在斯坦利表示法的额外平面上)
CASTLING_WK = 0  # 白方短易位权利
CASTLING_WQ = 1  # 白方长易位权利
CASTLING_BK = 2  # 黑方短易位权利
CASTLING_BQ = 3  # 黑方长易位权利
EN_PASSANT = 4   # 吃过路兵目标列 (0-7)
HALF_MOVE = 5    # 半移动局数 (0-99，归一化)

# 棋盘尺寸
BOARD_SIZE = 8
NUM_SQUARES = 64

# 斯坦利表示法的平面数
NUM_PLANES = 18  # 12 棋子平面 + 4 易位平面 + 1 吃过路兵 + 1 半移动局数

# 着法相关
NUM_MOVE_TYPES = 6  # 吃子、吃过路兵、短易位、长易兵、升变、等着

# UCI 着法格式的列和行标识
FILE_TO_COL = {'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4, 'f': 5, 'g': 6, 'h': 7}
COL_TO_FILE = {v: k for k, v in FILE_TO_COL.items()}
RANK_TO_ROW = {'1': 7, '2': 6, '3': 5, '4': 4, '5': 3, '6': 2, '7': 1, '8': 0}
ROW_TO_RANK = {v: k for k, v in RANK_TO_ROW.items()}

# 着法 (UCI 格式: e2e4)
# 对于升变着法，使用 (from_square, to_square, promotion_piece)
# promotion_piece: None 表示无升变，整数表示升变类型 (2=KNIGHT, 3=BISHOP, 4=ROOK, 5=QUEEN)
Move = Tuple[int, int, ...]  # (from_square, to_square) or (from_square, to_square, promotion_piece)

# 棋盘状态
class BoardState:
    def __init__(self):
        # 8x8 棋盘，值为 Piece 枚举
        self.board = [[Piece.EMPTY for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
        self.side_to_move = True  # True = 白方, False = 黑方
        self.castling_rights = [True, True, True, True]  # WK, WQ, BK, BQ
        self.en_passant_square = None  # 吃过路兵目标方格 (0-63 或 None)
        self.half_move_clock = 0  # 半移动局数 (50 步规则)
        self.full_move_number = 1
        self.zobrist_key: int = 0  # Zobrist 哈希值（初始0，由 recompute_zobrist 或 update_zobrist_on_move 维护）

    def copy(self) -> 'BoardState':
        s = BoardState()
        s.board = [row[:] for row in self.board]
        s.side_to_move = self.side_to_move
        s.castling_rights = self.castling_rights[:]
        s.en_passant_square = self.en_passant_square
        s.half_move_clock = self.half_move_clock
        s.full_move_number = self.full_move_number
        s.zobrist_key = self.zobrist_key
        return s
    
    def set_from_fen(self, fen: str) -> bool:
        """
        从 FEN 字符串设置棋盘状态
        FEN 格式: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
        """
        try:
            parts = fen.split()
            if len(parts) < 1:
                return False
                
            # 解析棋盘
            rows = parts[0].split('/')
            if len(rows) != 8:
                return False
                
            for r, row in enumerate(rows):
                c = 0
                for ch in row:
                    if ch.isdigit():
                        c += int(ch)
                    else:
                        self.board[r][c] = self._char_to_piece(ch)
                        c += 1
                        
            # 解析走子方
            self.side_to_move = parts[1] == 'w'
            
            # 解析易位权利
            if len(parts) > 2:
                cr = parts[2]
                self.castling_rights = [
                    'K' in cr,
                    'Q' in cr,
                    'k' in cr,
                    'q' in cr
                ]
                
            # 解析吃过路兵目标
            if len(parts) > 3:
                if parts[3] == '-':
                    self.en_passant_square = None
                else:
                    self.en_passant_square = self._uci_to_square(parts[3])
                    
            # 解析半移动局数
            if len(parts) > 4:
                self.half_move_clock = int(parts[4])
                
            # 解析全回合数
            if len(parts) > 5:
                self.full_move_number = int(parts[5])

            # 计算初始 Zobrist 哈希
            self.zobrist_key = self.recompute_zobrist()

            return True
        except Exception:
            return False

    def _char_to_piece(self, ch: str) -> Piece:
        """将 FEN 字符转换为棋子编码"""
        char_map = {
            'P': Piece.W_PAWN, 'N': Piece.W_KNIGHT, 'B': Piece.W_BISHOP,
            'R': Piece.W_ROOK, 'Q': Piece.W_QUEEN, 'K': Piece.W_KING,
            'p': Piece.B_PAWN, 'n': Piece.B_KNIGHT, 'b': Piece.B_BISHOP,
            'r': Piece.B_ROOK, 'q': Piece.B_QUEEN, 'k': Piece.B_KING
        }
        return char_map.get(ch, Piece.EMPTY)
        
    def _uci_to_square(self, uci: str) -> int:
        """将 UCI 坐标 (如 e4) 转换为方格编号 (0-63)"""
        if len(uci) < 2:
            return 0
        col = FILE_TO_COL.get(uci[0], 0)
        row = RANK_TO_ROW.get(uci[1], 0)
        return row * 8 + col
        
    def _square_to_uci(self, sq: int) -> str:
        """将方格编号转换为 UCI 坐标"""
        row = sq // 8
        col = sq % 8
        return COL_TO_FILE[col] + ROW_TO_RANK[row]
        
    def make_move(self, move: Move) -> 'BoardState':
        """执行着法，返回新的棋盘状态"""
        new_state = self.copy()
        
        # 解析着法 (可能包含升变信息)
        from_sq = move[0]
        to_sq = move[1]
        promotion = move[2] if len(move) > 2 else None
        
        from_row, from_col = from_sq // 8, from_sq % 8
        to_row, to_col = to_sq // 8, to_sq % 8
        
        piece = new_state.board[from_row][from_col]
        captured = new_state.board[to_row][to_col]
        
        # 移动棋子
        new_state.board[from_row][from_col] = Piece.EMPTY
        new_state.board[to_row][to_col] = piece
        
        # 吃过路兵
        if piece == Piece.W_PAWN and to_col != from_col and captured == Piece.EMPTY:
            # 白方吃过路兵，吃掉黑方兵
            new_state.board[from_row][to_col] = Piece.EMPTY
        elif piece == Piece.B_PAWN and to_col != from_col and captured == Piece.EMPTY:
            # 黑方吃过路兵，吃掉白方兵
            new_state.board[from_row][to_col] = Piece.EMPTY
            
        # 易位
        if piece == Piece.W_KING and abs(to_col - from_col) == 2:
            if to_col == 6:  # 短易位
                new_state.board[7][5] = Piece.W_ROOK
                new_state.board[7][7] = Piece.EMPTY
            elif to_col == 2:  # 长易位
                new_state.board[7][3] = Piece.W_ROOK
                new_state.board[7][0] = Piece.EMPTY
        elif piece == Piece.B_KING and abs(to_col - from_col) == 2:
            if to_col == 6:
                new_state.board[0][5] = Piece.B_ROOK
                new_state.board[0][7] = Piece.EMPTY
            elif to_col == 2:
                new_state.board[0][3] = Piece.B_ROOK
                new_state.board[0][0] = Piece.EMPTY
                
        # 兵升变 (根据 promotion 参数或默认为后)
        if piece == Piece.W_PAWN and to_row == 0:
            promo_map = {Piece.W_KNIGHT: Piece.W_KNIGHT, Piece.W_BISHOP: Piece.W_BISHOP,
                         Piece.W_ROOK: Piece.W_ROOK, Piece.W_QUEEN: Piece.W_QUEEN}
            new_state.board[to_row][to_col] = promo_map.get(promotion, Piece.W_QUEEN)
        elif piece == Piece.B_PAWN and to_row == 7:
            promo_map = {Piece.B_KNIGHT: Piece.B_KNIGHT, Piece.B_BISHOP: Piece.B_BISHOP,
                         Piece.B_ROOK: Piece.B_ROOK, Piece.B_QUEEN: Piece.B_QUEEN}
            new_state.board[to_row][to_col] = promo_map.get(promotion, Piece.B_QUEEN)
            
        # 更新易位权利
        if piece == Piece.W_KING:
            new_state.castling_rights[0] = False
            new_state.castling_rights[1] = False
        elif piece == Piece.B_KING:
            new_state.castling_rights[2] = False
            new_state.castling_rights[3] = False
        elif piece == Piece.W_ROOK:
            if from_sq == 63: new_state.castling_rights[0] = False
            if from_sq == 56: new_state.castling_rights[1] = False
        elif piece == Piece.B_ROOK:
            if from_sq == 7: new_state.castling_rights[2] = False
            if from_sq == 0: new_state.castling_rights[3] = False
            
        # 更新吃过路兵标记
        if piece == Piece.W_PAWN and from_row == 6 and to_row == 4:
            new_state.en_passant_square = from_sq - 8
        elif piece == Piece.B_PAWN and from_row == 1 and to_row == 3:
            new_state.en_passant_square = from_sq + 8
        else:
            new_state.en_passant_square = None
            
        # 更新半移动局数
        if piece in (Piece.W_PAWN, Piece.B_PAWN) or captured != Piece.EMPTY:
            new_state.half_move_clock = 0
        else:
            new_state.half_move_clock += 1
            
        # 更新 Zobrist 哈希（增量计算）
        # 保存旧值（make_move 会修改 new_state 的 en_passant 和 castling）
        # 注意：piece 是在 board 修改前捕获的，需要传给 update_zobrist_on_move
        old_en_passant = self.en_passant_square
        old_castling = self.castling_rights[:]
        from_sq = move[0]
        to_sq = move[1]
        promotion = move[2] if len(move) > 2 else None
        new_state.update_zobrist_on_move(move, piece, captured, from_sq, to_sq, promotion,
                                          old_en_passant, old_castling)

        # 换边（必须在 update_zobrist_on_move 之后）
        new_state.side_to_move = not new_state.side_to_move

        return new_state

    def recompute_zobrist(self) -> int:
        """
        从零开始重新计算当前局面的 Zobrist 哈希。
        用于初始化（set_from_fen）和调试验证。
        """
        key = 0
        for sq in range(64):
            r, c = sq // 8, sq % 8
            piece_val = int(self.board[r][c])
            if piece_val != 0:
                key ^= ZOBRIST_PIECE[sq][piece_val]
        # 换边
        if not self.side_to_move:
            key ^= ZOBRIST_SIDE
        # 易位权限
        for i, has_right in enumerate(self.castling_rights):
            if has_right:
                key ^= ZOBRIST_CASTLING[i]
        # 吃过路兵
        if self.en_passant_square is not None:
            col = self.en_passant_square % 8
            key ^= ZOBRIST_EN_PASSANT[col]
        return key

    def update_zobrist_on_move(self, move: Move, piece_val: int, captured: int,
                                from_sq: int, to_sq: int,
                                promotion=None, old_en_passant=None, old_castling=None):
        """
        着法执行后增量更新 Zobrist 哈希（XOR 原理）。
        piece_val 和 captured 都是在 board 修改前的值（在 make_move 中捕获）。
        self 是 make_move 后的新状态（castling/en_passant 已更新）。
        old_en_passant/old_castling 是移动前的旧值（用于 XOR 出旧哈希）。
        调用时 side_to_move 尚未翻转。
        """
        from_row, from_col = from_sq // 8, from_sq % 8
        to_row, to_col = to_sq // 8, to_sq % 8
        is_white = piece_val <= 6

        # 1. 移除原始位置棋子哈希
        self.zobrist_key ^= ZOBRIST_PIECE[from_sq][piece_val]

        # 2. 移除目标位置棋子哈希（如果有吃子）
        # captured 是在 make_move 中 board 修改前捕获的值
        if captured != 0:
            self.zobrist_key ^= ZOBRIST_PIECE[to_sq][captured]

        # 3. 添加新位置棋子哈希（可能是升变后棋子）
        new_piece_val = piece_val
        if promotion is not None and promotion != -1:
            # 升变
            if is_white:
                promo_map = {2: Piece.W_KNIGHT, 3: Piece.W_BISHOP,
                             4: Piece.W_ROOK, 5: Piece.W_QUEEN}
            else:
                promo_map = {2: Piece.B_KNIGHT, 3: Piece.B_BISHOP,
                             4: Piece.B_ROOK, 5: Piece.B_QUEEN}
            new_piece_val = promo_map.get(promotion, new_piece_val)
        elif piece_val == Piece.W_PAWN and to_row == 0:
            new_piece_val = Piece.W_QUEEN
        elif piece_val == Piece.B_PAWN and to_row == 7:
            new_piece_val = Piece.B_QUEEN
        self.zobrist_key ^= ZOBRIST_PIECE[to_sq][new_piece_val]

        # 4. 吃过路兵：移除被吃的对方兵
        if piece_val in (Piece.W_PAWN, Piece.B_PAWN) and from_col != to_col and captured == Piece.EMPTY:
            ep_sq = from_sq + (-8 if is_white else 8)
            captured_pawn = Piece.B_PAWN if is_white else Piece.W_PAWN
            self.zobrist_key ^= ZOBRIST_PIECE[ep_sq][captured_pawn]

        # 5. 易位：移动车
        if piece_val in (Piece.W_KING, Piece.B_KING) and abs(to_col - from_col) == 2:
            rook_piece = Piece.W_ROOK if is_white else Piece.B_ROOK
            if is_white:
                if to_col == 6:  # 短易位
                    self.zobrist_key ^= ZOBRIST_PIECE[63][rook_piece]
                    self.zobrist_key ^= ZOBRIST_PIECE[61][rook_piece]
                else:  # 长易位
                    self.zobrist_key ^= ZOBRIST_PIECE[56][rook_piece]
                    self.zobrist_key ^= ZOBRIST_PIECE[59][rook_piece]
            else:
                if to_col == 6:  # 短易位
                    self.zobrist_key ^= ZOBRIST_PIECE[7][rook_piece]
                    self.zobrist_key ^= ZOBRIST_PIECE[5][rook_piece]
                else:  # 长易位
                    self.zobrist_key ^= ZOBRIST_PIECE[0][rook_piece]
                    self.zobrist_key ^= ZOBRIST_PIECE[3][rook_piece]

        # 6. 更新易位权限哈希
        # 取消（XOR 出）已经被移除的权限
        if old_castling is not None:
            for i in range(4):
                if old_castling[i] and not self.castling_rights[i]:
                    self.zobrist_key ^= ZOBRIST_CASTLING[i]

        # 7. 更新吃过路兵列哈希
        # XOR 出旧 EP 哈希
        if old_en_passant is not None:
            self.zobrist_key ^= ZOBRIST_EN_PASSANT[old_en_passant % 8]
        # XOR 入新 EP 哈希（pawn 双步进情况）
        if piece_val in (Piece.W_PAWN, Piece.B_PAWN):
            if from_row == 6 and to_row == 4 and is_white:
                new_ep = from_sq - 8
                self.zobrist_key ^= ZOBRIST_EN_PASSANT[new_ep % 8]
            elif from_row == 1 and to_row == 3 and not is_white:
                new_ep = from_sq + 8
                self.zobrist_key ^= ZOBRIST_EN_PASSANT[new_ep % 8]

        # 8. 换边哈希（每步着法后换边，必 XOR）
        self.zobrist_key ^= ZOBRIST_SIDE

    def copy_with_zobrist(self) -> 'BoardState':
        """深拷贝（包含 zobrist_key）"""
        s = self.copy()
        s.zobrist_key = self.zobrist_key
        return s

    def get_king_square(self, is_white: bool) -> int:
        """获取王的方格编号"""
        king = Piece.W_KING if is_white else Piece.B_KING
        for r in range(8):
            for c in range(8):
                if self.board[r][c] == king:
                    return r * 8 + c
        return -1
        
    def is_square_attacked(self, square: int, by_white: bool) -> bool:
        """检查某方格是否被对方攻击"""
        r, c = square // 8, square % 8
        # by_white=True → 检查白方棋子是否攻击目标格
        # by_white=False → 检查黑方棋子是否攻击目标格
        enemy_pawn   = Piece.W_PAWN   if by_white else Piece.B_PAWN
        enemy_knight = Piece.W_KNIGHT if by_white else Piece.B_KNIGHT
        enemy_bishop = Piece.W_BISHOP if by_white else Piece.B_BISHOP
        enemy_rook   = Piece.W_ROOK   if by_white else Piece.B_ROOK
        enemy_queen  = Piece.W_QUEEN  if by_white else Piece.B_QUEEN
        enemy_king   = Piece.W_KING   if by_white else Piece.B_KING

        # 兵攻击方向：白兵向 rank 减小方向（棋盘上行），黑兵向 rank 增大方向（棋盘下行）
        # 例如：白兵在 rank-6 能攻击 rank-5 的格，黑兵在 rank-2 能攻击 rank-3 的格
        pawn_dir = -1 if by_white else 1
        for dc in [-1, 1]:
            nr, nc = r + pawn_dir, c + dc
            if 0 <= nr < 8 and 0 <= nc < 8:
                if self.board[nr][nc] == enemy_pawn:
                    return True
                    
        # 检查马攻击
        knight_moves = [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]
        for dr, dc in knight_moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 8:
                if self.board[nr][nc] == enemy_knight:
                    return True
                    
        # 检查对角线 (象/后)
        diagonals = [(-1,-1),(-1,1),(1,-1),(1,1)]
        for dr, dc in diagonals:
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                piece = self.board[nr][nc]
                if piece != Piece.EMPTY:
                    if piece == enemy_bishop or piece == enemy_queen:
                        return True
                    break
                nr += dr
                nc += dc
                
        # 检查直线 (车/后)
        straights = [(-1,0),(1,0),(0,-1),(0,1)]
        for dr, dc in straights:
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                piece = self.board[nr][nc]
                if piece != Piece.EMPTY:
                    if piece == enemy_rook or piece == enemy_queen:
                        return True
                    break
                nr += dr
                nc += dc
                
        # 检查王攻击
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    if self.board[nr][nc] == enemy_king:
                        return True
                        
        return False
        
    def is_in_check(self, is_white: bool) -> bool:
        """检查是否被将"""
        king_sq = self.get_king_square(is_white)
        if king_sq < 0:
            return False
        # 检查是否被对方 (not is_white) 攻击
        return self.is_square_attacked(king_sq, not is_white)
        
    def is_legal_move(self, move: Move) -> bool:
        """检查着法是否合法"""
        from_sq = move[0]
        to_sq = move[1]
        from_row, from_col = from_sq // 8, from_sq % 8
        to_row, to_col = to_sq // 8, to_sq % 8
        
        piece = self.board[from_row][from_col]
        if piece == Piece.EMPTY:
            return False
            
        is_white = piece <= 6
        
        # 检查是否是自己的棋子
        if is_white != self.side_to_move:
            return False
            
        # 生成该棋子的合法着法
        legal_moves = self.generate_legal_moves()
        return move in legal_moves
        
    def generate_legal_moves(self) -> List[Move]:
        """生成所有合法着法"""
        legal = []
        for from_sq in range(64):
            from_row, from_col = from_sq // 8, from_sq % 8
            piece = self.board[from_row][from_col]
            if piece == Piece.EMPTY:
                continue
            if (piece <= 6) != self.side_to_move:
                continue
                
            # 获取该棋子的伪合法着法
            pseudo_moves = self._generate_pseudo_moves(from_sq, piece)
            
            for to_sq in pseudo_moves:
                # 解析着法 (_generate_pseudo_moves 返回 int 或元组)
                if isinstance(to_sq, tuple):
                    # 元组: (from_sq, to_sq, promo) 其中 promo 为正数=升变, -1=吃过路兵
                    move = to_sq
                else:
                    # 普通着法: (from_sq, to_sq)
                    move = (from_sq, to_sq)
                
                to_sq_val = move[1]
                to_row, to_col = to_sq_val // 8, to_sq_val % 8
                target = self.board[to_row][to_col]
                if target != Piece.EMPTY and ((target <= 6) == (piece <= 6)):
                    continue
                    
                # 特殊检查：不能把王送进被将军状态
                if piece == Piece.W_KING or piece == Piece.B_KING:
                    # 模拟着法
                    new_state = self.make_move(move)
                    if new_state.is_in_check(piece <= 6):
                        continue
                else:
                    # 模拟着法检查是否送王
                    # 先保存当前方的王位置 (make_move 会翻转 side_to_move)
                    is_white = piece <= 6
                    king_sq = self.get_king_square(is_white)
                    new_state = self.make_move(move)
                    if king_sq >= 0 and new_state.is_square_attacked(king_sq, not is_white):
                        continue
                        
                legal.append(move)
                
        return legal
        
    def _generate_pseudo_moves(self, from_sq: int, piece: Piece) -> List[int]:
        """生成伪合法着法（不检查将军状态）"""
        moves = []
        r, c = from_sq // 8, from_sq % 8
        is_white = piece <= 6
        
        if piece == Piece.W_PAWN or piece == Piece.B_PAWN:
            direction = -1 if is_white else 1
            start_row = 6 if is_white else 1
            
            # 前进一格
            if 0 <= r + direction < 8:
                if self.board[r + direction][c] == Piece.EMPTY:
                    to_sq = (r + direction) * 8 + c
                    to_row = r + direction
                    # 升变检测
                    if to_row == 0 or to_row == 7:
                        for promo in [Piece.W_QUEEN if is_white else Piece.B_QUEEN,
                                       Piece.W_ROOK if is_white else Piece.B_ROOK,
                                       Piece.W_BISHOP if is_white else Piece.B_BISHOP,
                                       Piece.W_KNIGHT if is_white else Piece.B_KNIGHT]:
                            moves.append((from_sq, to_sq, promo))
                    else:
                        moves.append(to_sq)
                    # 起始位置可以走两格
                    if r == start_row and self.board[r + 2 * direction][c] == Piece.EMPTY:
                        moves.append((r + 2 * direction) * 8 + c)
                        
            # 吃子
            for dc in [-1, 1]:
                nc = c + dc
                nr = r + direction
                if 0 <= nr < 8 and 0 <= nc < 8:
                    target = self.board[nr][nc]
                    if target != Piece.EMPTY and (target <= 6) != is_white:
                        to_sq = nr * 8 + nc
                        # 升变检测
                        if nr == 0 or nr == 7:
                            # 兵走到最后一格，需要升变
                            for promo in [Piece.W_QUEEN if is_white else Piece.B_QUEEN,
                                           Piece.W_ROOK if is_white else Piece.B_ROOK,
                                           Piece.W_BISHOP if is_white else Piece.B_BISHOP,
                                           Piece.W_KNIGHT if is_white else Piece.B_KNIGHT]:
                                moves.append((from_sq, to_sq, promo))
                        else:
                            moves.append(to_sq)
                    # 吃过路兵
                    if self.en_passant_square == nr * 8 + nc:
                        # 标记为吃过路兵: (from_sq, to_sq, -1)
                        # -1 是 en passant 的 sentinel，与 promotion 的正值区分
                        moves.append((from_sq, nr * 8 + nc, -1))
                        
        elif piece == Piece.W_KNIGHT or piece == Piece.B_KNIGHT:
            for dr, dc in [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    moves.append(nr * 8 + nc)
                    
        elif piece == Piece.W_BISHOP or piece == Piece.B_BISHOP:
            for dr, dc in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                nr, nc = r + dr, c + dc
                while 0 <= nr < 8 and 0 <= nc < 8:
                    moves.append(nr * 8 + nc)
                    if self.board[nr][nc] != Piece.EMPTY:
                        break
                    nr += dr
                    nc += dc
                    
        elif piece == Piece.W_ROOK or piece == Piece.B_ROOK:
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r + dr, c + dc
                while 0 <= nr < 8 and 0 <= nc < 8:
                    moves.append(nr * 8 + nc)
                    if self.board[nr][nc] != Piece.EMPTY:
                        break
                    nr += dr
                    nc += dc
                    
        elif piece == Piece.W_QUEEN or piece == Piece.B_QUEEN:
            for dr, dc in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                nr, nc = r + dr, c + dc
                while 0 <= nr < 8 and 0 <= nc < 8:
                    moves.append(nr * 8 + nc)
                    if self.board[nr][nc] != Piece.EMPTY:
                        break
                    nr += dr
                    nc += dc
                    
        elif piece == Piece.W_KING or piece == Piece.B_KING:
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        moves.append(nr * 8 + nc)
            # 易位
            if self.castling_rights[0] if is_white else self.castling_rights[2]:  # 短易位
                if self.board[r][5] == Piece.EMPTY and self.board[r][6] == Piece.EMPTY:
                    if not self.is_square_attacked(r * 8 + 4, not is_white) and \
                       not self.is_square_attacked(r * 8 + 5, not is_white) and \
                       not self.is_square_attacked(r * 8 + 6, not is_white):
                        moves.append((r * 8 + 4, r * 8 + 6, 'WK' if is_white else 'BK'))
            if self.castling_rights[1] if is_white else self.castling_rights[3]:  # 长易位
                if self.board[r][3] == Piece.EMPTY and self.board[r][2] == Piece.EMPTY and self.board[r][1] == Piece.EMPTY:
                    if not self.is_square_attacked(r * 8 + 4, not is_white) and \
                       not self.is_square_attacked(r * 8 + 3, not is_white) and \
                       not self.is_square_attacked(r * 8 + 2, not is_white):
                        moves.append((r * 8 + 4, r * 8 + 2, 'WQ' if is_white else 'BQ'))
                        
        return moves
        
    def move_to_uci(self, move: Move) -> str:
        """将着法转换为 UCI 格式

        Move 格式：
        - (from_sq, to_sq)              : 普通着法
        - (from_sq, to_sq, promo)      : 升变着法，promo 为 Piece 值（5/4/3/2 或 11/10/9/8）
        - (from_sq, to_sq, -1)         : 吃过路兵
        - (from_sq, to_sq, str)        : 王车易位（如 'WK'）
        """
        from_sq, to_sq = move[0], move[1]
        uci = self._square_to_uci(from_sq) + self._square_to_uci(to_sq)
        if len(move) >= 3:
            promo = move[2]
            if promo == -1:
                # 吃过路兵：UCI 格式不加后缀，就是标准走法
                pass
            elif isinstance(promo, str):
                # 王车易位：UCI 格式不加后缀
                pass
            else:
                # 升变：promo 是 Piece 值，映射到 UCI 字母
                promo_map = {
                    Piece.W_QUEEN: 'q', Piece.W_ROOK: 'r',
                    Piece.W_BISHOP: 'b', Piece.W_KNIGHT: 'n',
                    Piece.B_QUEEN: 'q', Piece.B_ROOK: 'r',
                    Piece.B_BISHOP: 'b', Piece.B_KNIGHT: 'n',
                }
                uci += promo_map.get(promo, 'q')
        return uci
        
    def uci_to_move(self, uci: str) -> Optional[Move]:
        """将 UCI 格式转换为着法"""
        if len(uci) < 4:
            return None
        try:
            from_sq = self._uci_to_square(uci[:2])
            to_sq = self._uci_to_square(uci[2:4])
            return (from_sq, to_sq)
        except:
            return None

# 标准开局 FEN
STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
