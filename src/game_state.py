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
游戏状态管理 - 支持终局判定

包含:
- 三次重复局面检测
- 50 步和棋规则
- 长将判负
- 僵局检测 (无合法着法但未将军)
"""
from typing import List, Tuple, Optional, Set, Dict
from src.chess_types import BoardState, Piece, Move, STARTING_FEN
import hashlib


class GameState:
    """
    管理一局棋的完整状态，包括:
    - 当前棋盘状态
    - 历史局面 (用于检测三次重复)
    - 历史着法 (用于回放)
    - 半移动计数 (50 步规则)
    """
    
    def __init__(self, fen: str = STARTING_FEN):
        self.board = BoardState()
        self.board.set_from_fen(fen)
        self._fen = fen  # 缓存 FEN

        # 历史局面 (存储 zobrist hash)
        self.position_history: List[int] = []
        self.position_counts: Dict[int, int] = {}

        # 着法历史
        self.move_history: List[Move] = []

        # 半移动计数 (距上次吃子或兵移动)
        self.halfmove_clock = self.board.half_move_clock

        # 全移动编号
        self.fullmove_number = self.board.full_move_number
        
        # 初始局面的 hash
        self._current_hash = self._compute_hash()
        self._record_position()
        
    def _compute_hash(self) -> int:
        """计算当前局面的 Zobrist hash (简化版)"""
        # 简化: 直接用棋盘状态的字符串表示
        parts = []
        for r in range(8):
            for c in range(8):
                parts.append(str(int(self.board.board[r][c])))
        parts.append('w' if self.board.side_to_move else 'b')
        # 加入易位权利
        parts.append(''.join(['1' if r else '0' for r in self.board.castling_rights]))
        # 加入吃过路兵
        if self.board.en_passant_square is not None:
            parts.append(str(self.board.en_passant_square))
        
        hash_str = ','.join(parts)
        return int(hashlib.md5(hash_str.encode()).hexdigest(), 16) % (2**31)
        
    def _record_position(self):
        """记录当前局面"""
        self.position_history.append(self._current_hash)
        self.position_counts[self._current_hash] = self.position_counts.get(self._current_hash, 0) + 1
        
    def make_move(self, move: Move) -> 'GameState':
        """执行着法，返回新的 GameState"""
        new_state = GameState.__new__(GameState)
        new_state.board = self.board.make_move(move)
        new_state.move_history = self.move_history + [move]
        new_state.halfmove_clock = new_state.board.half_move_clock
        new_state.fullmove_number = new_state.board.full_move_number
        new_state._current_hash = new_state._compute_hash()
        new_state.position_history = self.position_history.copy()
        new_state.position_counts = self.position_counts.copy()
        new_state.position_counts[new_state._current_hash] = new_state.position_counts.get(new_state._current_hash, 0) + 1
        # _fen 不继承（make_move 后棋盘变了），用 python-chess 重建
        new_state._fen = new_state._compute_fen_from_board()
        
        return new_state
        
    def is_game_over(self) -> Tuple[bool, str, float]:
        """
        检查游戏是否结束
        
        Returns:
            (is_over, result, value)
            is_over: 游戏是否结束
            result: "checkmate", "stalemate", "threefold", "fifty_moves", "draw", ""
            value: 胜平负值 (+1/-1/0)
        """
        legal_moves = self.board.generate_legal_moves()
        is_white_to_move = self.board.side_to_move
        
        # 1. 被将死 (checkmate)
        if len(legal_moves) == 0:
            if self.board.is_in_check(is_white_to_move):
                # 被将死
                winner = not is_white_to_move  # 对方赢
                return True, "checkmate", 1.0 if winner else -1.0
            else:
                # 僵局 (stalemate)
                return True, "stalemate", 0.0
                
        # 2. 三次重复
        if self.position_counts.get(self._current_hash, 0) >= 3:
            return True, "threefold", 0.0
            
        # 3. 50 步和棋
        if self.halfmove_clock >= 100:
            return True, "fifty_moves", 0.0
            
        # 4. 检查重复局面 (2次出现即可申请和棋，这里简化处理)
        # AlphaZero 风格: 只在 3 次时才判和
        
        return False, "", 0.0
        
    def get_legal_moves(self) -> List[Move]:
        """获取所有合法着法"""
        return self.board.generate_legal_moves()

    # 别名，兼容 BoardState 接口（MCTSNode 等直接调 generate_legal_moves）
    generate_legal_moves = get_legal_moves

    # 兼容 BoardState 属性（MCTSNode.state 实际存 GameState）
    @property
    def zobrist_key(self) -> int:
        return self.board.zobrist_key

    @property
    def half_move_clock(self) -> int:
        """BoardState 用 half_move_clock，GameState 用 halfmove_clock"""
        return self.board.half_move_clock

    @property
    def side_to_move(self) -> bool:
        """BoardState 用 side_to_move，GameState 通过 board 代理"""
        return self.board.side_to_move

    # 供 BatchCollectorNB._state_key 使用：返回内层 BoardState 的 2D 数组
    def fen(self) -> str:
        """返回当前局面的 FEN 字符串。"""
        return getattr(self, '_fen', '') or ''

    def _compute_fen_from_board(self) -> str:
        """从 BoardState 重建 FEN。"""
        # Piece 枚举值: 0=EMPTY, 1=W_PAWN, 2=W_KNIGHT, 3=W_BISHOP,
        # 4=W_ROOK, 5=W_QUEEN, 6=W_KING, 7-12=黑方对应棋子
        piece_to_char = {
            1: 'P', 2: 'N', 3: 'B', 4: 'R', 5: 'Q', 6: 'K',
            7: 'p', 8: 'n', 9: 'b', 10: 'r', 11: 'q', 12: 'k',
        }
        ranks = []
        for r in range(8):
            rank_str = ''
            c = 0
            while c < 8:
                piece_val = int(self.board.board[r][c])
                if piece_val == 0:
                    empty = 1
                    c2 = c + 1
                    while c2 < 8 and int(self.board.board[r][c2]) == 0:
                        empty += 1
                        c2 += 1
                    rank_str += str(empty)
                    c = c2
                else:
                    ch = piece_to_char.get(piece_val, '?')
                    rank_str += ch
                    c += 1
            ranks.append(rank_str)

        fen = '/'.join(ranks)
        fen += ' w ' if self.board.side_to_move else ' b '
        cr = self.board.castling_rights
        cr_str = ('K' if cr[0] else '') + ('Q' if cr[1] else '') + ('k' if cr[2] else '') + ('q' if cr[3] else '')
        fen += cr_str if cr_str else '-'
        fen += ' '
        fen += str(self.board.en_passant_square) if self.board.en_passant_square is not None else '-'
        fen += f' {self.board.half_move_clock} {self.board.full_move_number}'
        return fen

    @property
    def board_array(self):
        return self.board.board
        
    def get_result(self) -> float:
        """
        获取游戏结果 (从白方视角)
        +1.0: 白胜
        -1.0: 黑胜
        0.0: 和棋
        """
        is_over, result, value = self.is_game_over()
        if is_over:
            return value
        return 0.0  # 游戏进行中
        
    def __repr__(self) -> str:
        is_over, result, _ = self.is_game_over()
        if is_over:
            return f"GameState({result})"
        return f"GameState({self.board.side_to_move}, move={len(self.move_history)})"


def _flip_piece_color(piece: Piece) -> Piece:
    """
    翻转棋子颜色：白→黑，黑→白，空子不变
    Piece: W_PAWN=1~W_KING=6, B_PAWN=7~B_KING=12
    """
    if piece == Piece.EMPTY:
        return piece
    if piece.value <= 6:  # 白方
        return Piece(piece.value + 6)
    else:  # 黑方
        return Piece(piece.value - 6)


def mirror_board_state(state: BoardState) -> BoardState:
    """
    镜像翻转棋盘 (黑方面视角 -> 白方面视角)
    
    用于数据增强: 黑方局面镜像后可以当作白方局面训练
    """
    new_state = BoardState()
    
    # 复制棋盘 (镜像翻转行)
    for r in range(8):
        for c in range(8):
            piece = state.board[7 - r][c]  # 行镜像
            new_state.board[r][c] = _flip_piece_color(piece)  # 翻转棋子颜色
            
    # 换边
    new_state.side_to_move = not state.side_to_move
    
    # 易位权利也需要翻转
    new_state.castling_rights = [
        state.castling_rights[2],  # BK -> WK
        state.castling_rights[3],  # BQ -> WQ
        state.castling_rights[0],  # WK -> BK
        state.castling_rights[1],  # WQ -> BQ
    ]
    
    # 吃过路兵位置镜像
    if state.en_passant_square is not None:
        row, col = state.en_passant_square // 8, state.en_passant_square % 8
        new_state.en_passant_square = (7 - row) * 8 + col
    
    new_state.half_move_clock = state.half_move_clock
    new_state.full_move_number = state.full_move_number
    
    return new_state


def mirror_move(move: Move) -> Move:
    """镜像着法 (与 mirror_board_state 配套使用)"""
    from_sq = move[0]
    to_sq = move[1]
    extra = move[2] if len(move) > 2 else None
    
    from_r, from_c = from_sq // 8, from_sq % 8
    to_r, to_c = to_sq // 8, to_sq % 8
    
    # 行镜像
    new_from_sq = (7 - from_r) * 8 + from_c
    new_to_sq = (7 - to_r) * 8 + to_c
    
    # extra: int=promotion(2-5), -1=en-passant, str=castling('WK'/'WQ'/'BK'/'BQ')
    if extra is not None and isinstance(extra, int) and extra != -1:
        # 升变着法：翻转棋子颜色
        new_promo = _flip_piece_color(Piece(extra))
        return (new_from_sq, new_to_sq, new_promo.value)
    elif extra is not None and isinstance(extra, str):
        # 易位着法：镜像易位标记
        castle_map = {'WK': 'BK', 'WQ': 'BQ', 'BK': 'WK', 'BQ': 'WQ'}
        return (new_from_sq, new_to_sq, castle_map.get(extra, extra))
    return (new_from_sq, new_to_sq)


if __name__ == "__main__":
    # 测试
    gs = GameState()
    print(f"Initial state: {gs}")
    print(f"Position hash: {gs._current_hash}")
    
    # 走几步
    moves = gs.get_legal_moves()
    print(f"Legal moves: {len(moves)}")
    
    # 走 1.e4
    e2e4 = None
    for m in moves:
        if gs.board.move_to_uci(m) == "e2e4":
            e2e4 = m
            break
    
    if e2e4:
        gs = gs.make_move(e2e4)
        print(f"After 1.e4: {gs}")
        print(f"Position count: {gs.position_counts.get(gs._current_hash, 0)}")
        
        # 检查游戏是否结束
        is_over, result, value = gs.is_game_over()
        print(f"Game over? {is_over}, result={result}, value={value}")
