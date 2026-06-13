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
神经网络模块 - 简化版全连接网络
使用纯 NumPy 实现，纯 CPU 运行
注意：这是原型，使用简化架构代替卷积以确保性能
"""
import numpy as np
from typing import Tuple, Dict

from src.chess_types import Piece, BoardState
from src.move_encoding import move_to_index as _move_to_idx, index_to_move as _index_to_move, get_num_moves, Move

# 网络超参数
BATCH_SIZE = 1
INPUT_SIZE = 18 * 8 * 8  # 斯坦利表示法展平后的尺寸
NUM_MOVES = get_num_moves()  # 着法空间大小

# 隐藏层大小
HIDDEN_SIZE = 256


def _init_weights(shape: Tuple[int, ...], scale: float = 1.0) -> np.ndarray:
    """使用 He 正态初始化权重"""
    fan_in = shape[0] if len(shape) > 1 else shape[0]
    std = scale * np.sqrt(2.0 / fan_in)
    return np.random.randn(*shape).astype(np.float32) * std


def _init_bias(shape: Tuple[int, ...]) -> np.ndarray:
    """初始化偏置为零"""
    return np.zeros(shape, dtype=np.float32)


class ChessNet:
    """
    简化版国际象棋神经网络
    
    使用全连接层代替卷积以加快 CPU 执行速度。
    
    输入: [batch, 18, 8, 8] 斯坦利表示法
    输出1: 策略 [batch, NUM_MOVES]
    输出2: 价值 [batch, 1]
    """
    
    def __init__(self):
        # 输入层 -> 隐藏层
        self.W1 = _init_weights((INPUT_SIZE, HIDDEN_SIZE), scale=1.0)
        self.b1 = _init_bias((HIDDEN_SIZE,))
        
        # 隐藏层 1 -> 隐藏层 2
        self.W2 = _init_weights((HIDDEN_SIZE, HIDDEN_SIZE), scale=1.0)
        self.b2 = _init_bias((HIDDEN_SIZE,))
        
        # 隐藏层 2 -> 隐藏层 3
        self.W3 = _init_weights((HIDDEN_SIZE, HIDDEN_SIZE), scale=1.0)
        self.b3 = _init_bias((HIDDEN_SIZE,))
        
        # 策略头: 隐藏层 -> 策略
        self.W_policy = _init_weights((HIDDEN_SIZE, NUM_MOVES), scale=1.0)
        self.b_policy = _init_bias((NUM_MOVES,))
        
        # 价值头: 隐藏层 -> 价值
        self.W_value = _init_weights((HIDDEN_SIZE, 1), scale=1.0)
        self.b_value = np.array([0.0], dtype=np.float32)
        
    def __call__(self, x: np.ndarray, training: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        前向传播
        
        x: [batch, 18, 8, 8] 斯坦利表示法棋盘
        返回: (policy, value)
            policy: [batch, NUM_MOVES] 每个着法的概率
            value: [batch, 1] 局面评估 [-1, 1]
        """
        batch = x.shape[0]
        
        # 展平输入: [batch, 18, 8, 8] -> [batch, INPUT_SIZE]
        x_flat = x.reshape(batch, -1)
        
        # 第一层
        h1 = np.dot(x_flat, self.W1) + self.b1
        h1 = np.maximum(0, h1)  # ReLU
        
        # 第二层
        h2 = np.dot(h1, self.W2) + self.b2
        h2 = np.maximum(0, h2)  # ReLU
        
        # 第三层
        h3 = np.dot(h2, self.W3) + self.b3
        h3 = np.maximum(0, h3)  # ReLU
        
        # 策略输出
        policy_logits = np.dot(h3, self.W_policy) + self.b_policy
        # Softmax
        policy_exp = np.exp(policy_logits - np.max(policy_logits, axis=1, keepdims=True))
        policy = policy_exp / np.sum(policy_exp, axis=1, keepdims=True)
        
        # 价值输出
        value = np.dot(h3, self.W_value) + self.b_value
        value = np.tanh(value)  # 限制在 [-1, 1]
        
        return policy, value


def board_to_stanley(state: BoardState) -> np.ndarray:
    """
    将棋盘状态转换为斯坦利表示法
    斯坦利表示法使用 18 个平面:
    - 平面 0-5: 白方 兵/马/象/车/后/王 (存在为1)
    - 平面 6-11: 黑方 兵/马/象/车/后/王
    - 平面 12: 所有棋子 (用于检测重复)
    - 平面 13-16: 易位权利 WK/WQ/BK/BQ
    - 平面 17: 吃过路兵 (目标列)
    
    state: BoardState 对象
    返回: [18, 8, 8] numpy 数组
    """
    planes = np.zeros((18, 8, 8), dtype=np.float32)
    
    for r in range(8):
        for c in range(8):
            piece = state.board[r][c]
            if piece == Piece.EMPTY:
                continue
                
            # 白方棋子
            if piece == Piece.W_PAWN:
                planes[0, r, c] = 1
            elif piece == Piece.W_KNIGHT:
                planes[1, r, c] = 1
            elif piece == Piece.W_BISHOP:
                planes[2, r, c] = 1
            elif piece == Piece.W_ROOK:
                planes[3, r, c] = 1
            elif piece == Piece.W_QUEEN:
                planes[4, r, c] = 1
            elif piece == Piece.W_KING:
                planes[5, r, c] = 1
            # 黑方棋子
            elif piece == Piece.B_PAWN:
                planes[6, r, c] = 1
            elif piece == Piece.B_KNIGHT:
                planes[7, r, c] = 1
            elif piece == Piece.B_BISHOP:
                planes[8, r, c] = 1
            elif piece == Piece.B_ROOK:
                planes[9, r, c] = 1
            elif piece == Piece.B_QUEEN:
                planes[10, r, c] = 1
            elif piece == Piece.B_KING:
                planes[11, r, c] = 1
                
    # 平面 12: 所有棋子
    planes[12] = (np.sum(planes[:12], axis=0) > 0).astype(np.float32)
    
    # 平面 13-16: 易位权利
    if state.castling_rights[0]:  # WK
        planes[13] = 1.0
    if state.castling_rights[1]:  # WQ
        planes[14] = 1.0
    if state.castling_rights[2]:  # BK
        planes[15] = 1.0
    if state.castling_rights[3]:  # BQ
        planes[16] = 1.0
        
    # 平面 17: 吃过路兵 (列)
    if state.en_passant_square is not None:
        col = state.en_passant_square % 8
        planes[17] = float(col) / 7.0  # 归一化到 [0, 1]

    # 平面 18: 轮到哪方走棋 (白先=1.0, 黑先=0.0)
    # 注意: 镜像augmentation会翻转side_to_move，所以这里必须编码
    # 这样MCTS才能区分"白方走棋的棋盘"和"黑方走棋的棋盘"
    planes = np.zeros((19, 8, 8), dtype=np.float32)
    # 重新构建所有平面（数组大小变了）
    for r in range(8):
        for c in range(8):
            piece = state.board[r][c]
            if piece == Piece.EMPTY:
                continue
            if piece == Piece.W_PAWN: planes[0, r, c] = 1
            elif piece == Piece.W_KNIGHT: planes[1, r, c] = 1
            elif piece == Piece.W_BISHOP: planes[2, r, c] = 1
            elif piece == Piece.W_ROOK: planes[3, r, c] = 1
            elif piece == Piece.W_QUEEN: planes[4, r, c] = 1
            elif piece == Piece.W_KING: planes[5, r, c] = 1
            elif piece == Piece.B_PAWN: planes[6, r, c] = 1
            elif piece == Piece.B_KNIGHT: planes[7, r, c] = 1
            elif piece == Piece.B_BISHOP: planes[8, r, c] = 1
            elif piece == Piece.B_ROOK: planes[9, r, c] = 1
            elif piece == Piece.B_QUEEN: planes[10, r, c] = 1
            elif piece == Piece.B_KING: planes[11, r, c] = 1
    planes[12] = (np.sum(planes[:12], axis=0) > 0).astype(np.float32)
    if state.castling_rights[0]: planes[13] = 1.0
    if state.castling_rights[1]: planes[14] = 1.0
    if state.castling_rights[2]: planes[15] = 1.0
    if state.castling_rights[3]: planes[16] = 1.0
    if state.en_passant_square is not None:
        col = state.en_passant_square % 8
        planes[17] = float(col) / 7.0
    planes[18] = 1.0 if state.side_to_move else 0.0

    return planes


def move_to_index(move: Tuple[int, int], state: BoardState = None) -> int:
    """将着法转换为策略索引"""
    idx = _move_to_idx(move)
    if idx < 0:
        # 降级使用简单的 hash
        return hash(move) % NUM_MOVES
    return idx


def index_to_move(index: int) -> Tuple[int, int]:
    """将策略索引转换回着法"""
    return _index_to_move(index)
