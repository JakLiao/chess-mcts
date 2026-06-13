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
PyTorch 版国际象棋神经网络 - AlphaZero 风格 ResNet

使用真正的卷积网络架构:
- 输入: [batch, 18, 8, 8] 斯坦利表示法
- 初始卷积 + BatchNorm + ReLU
- 多个残差块 (每个: Conv3x3 + BN + ReLU + Conv3x3 + BN + 残差连接 + ReLU)
- 策略头: GlobalAvgPool -> FC -> Softmax
- 价值头: GlobalAvgPool -> FC -> Tanh
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from src.move_encoding import NUM_MOVES

# 超参数
INPUT_CHANNELS = 19   # 18 Stanley planes + 1 side-to-move plane

# 残差块数 (AlphaZero 使用 19 个，这里用 8 个作为平衡)
NUM_RESIDUAL_BLOCKS = 8
HIDDEN_CHANNELS = 168


class ConvBlock(nn.Module):
    """卷积块: Conv3x3 + BatchNorm + ReLU"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        return x


class ResidualBlock(nn.Module):
    """残差块: 2 层卷积 + 跳跃连接 (AlphaZero 风格)"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + residual  # 残差连接
        x = F.relu(x)
        return x


class PolicyHead(nn.Module):
    """策略头: 输出每个着法的概率分布"""
    
    def __init__(self, channels: int, num_moves: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(2)
        self.fc = nn.Linear(2 * 8 * 8, num_moves)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.fc(x)
        return F.softmax(x, dim=1)


class ValueHead(nn.Module):
    """价值头: 评估局面，输出 [-1, 1]
    
    Uses TWO pathways:
    1. Global average pooling (smooth, low variance) - provides stable baseline
    2. Max pooling (highlights discriminative features) - provides learning signal
    
    This ensures that even if GAP features are similar across positions,
    the max-pool features provide enough variance for learning.
    """
    
    def __init__(self, channels: int):
        super().__init__()
        # GAP path: stable baseline
        self.fc_gap = nn.Linear(channels, 64)
        # Max-pool path: highlights differences
        self.fc_max = nn.Linear(channels, 64)
        # Combined head
        self.fc_out = nn.Linear(128, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GAP: [B, channels, 8, 8] -> [B, channels]
        gap = x.mean(dim=[2, 3])
        v_gap = self.fc_gap(gap)  # [B, 64]
        v_gap = F.relu(v_gap)
        
        # Max pool: highlights peak activations
        v_max = x.max(dim=2)[0].max(dim=2)[0]  # [B, channels] - max over H and W
        v_max = self.fc_max(v_max)  # [B, 64]
        v_max = F.relu(v_max)
        
        # Combine both pathways
        v = torch.cat([v_gap, v_max], dim=1)  # [B, 128]
        v = self.fc_out(v)  # [B, 1]
        return torch.tanh(v)


class ChessNet(nn.Module):
    """
    AlphaZero 风格国际象棋神经网络
    
    架构:
    输入 [batch, 18, 8, 8]
    -> 初始卷积 [batch, 256, 8, 8]
    -> 残差块 × 19 [batch, 256, 8, 8]
    -> 策略头 [batch, NUM_MOVES]
    -> 价值头 [batch, 1]
    """
    
    def __init__(self, num_moves: int = NUM_MOVES, channels: int = HIDDEN_CHANNELS, 
                 num_blocks: int = NUM_RESIDUAL_BLOCKS):
        super().__init__()
        
        self.num_moves = num_moves
        
        # 初始卷积层
        self.input_conv = ConvBlock(INPUT_CHANNELS, channels)
        
        # 残差块
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(channels) for _ in range(num_blocks)
        ])
        
        # 策略头和价值头
        self.policy_head = PolicyHead(channels, num_moves)
        self.value_head = ValueHead(channels)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: [batch, 19, 8, 8] 斯坦利表示法棋盘 (含side-to-move平面)
            
        Returns:
            policy: [batch, num_moves] 着法概率分布
            value: [batch, 1] 局面评估 [-1, 1]
        """
        # 初始卷积
        x = self.input_conv(x)
        
        # 残差块
        for block in self.residual_blocks:
            x = block(x)
            
        # 策略和价值输出
        policy = self.policy_head(x)
        value = self.value_head(x)
        
        return policy, value
    
    def save(self, path: str):
        """保存模型权重"""
        torch.save(self.state_dict(), path)
        
    def load(self, path: str):
        """加载模型权重"""
        self.load_state_dict(torch.load(path))


def board_to_tensor(state) -> torch.Tensor:
    """
    将棋盘状态转换为 PyTorch 张量 (Stanley格式 + side-to-move)
    
    Args:
        state: BoardState 对象
        
    Returns:
        torch.Tensor: [19, 8, 8] 张量 (planes 0-17: Stanley, plane 18: side-to-move)
    """
    import numpy as np
    from src.chess_types import Piece
    
    planes = np.zeros((19, 8, 8), dtype=np.float32)
    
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
    
    # 平面 18: side-to-move (1.0=白方走棋, 0.0=黑方走棋)
    # 这是关键修复：没有这层，board_to_tensor无法区分白先/黑先局面
    # 导致镜像增强时同一tensor对应两个相反的value标签
    planes[18] = 1.0 if state.side_to_move else 0.0
    
    return torch.from_numpy(planes)


if __name__ == "__main__":
    # 快速测试
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    net = ChessNet().to(device)
    
    # 测试前向传播
    x = torch.randn(2, 19, 8, 8).to(device)
    policy, value = net(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Policy shape: {policy.shape}")
    print(f"Value shape: {value.shape}")
    print(f"Policy sum: {policy.sum(dim=1)}")
    print(f"Value range: [{value.min():.3f}, {value.max():.3f}]")
    
    # 性能测试
    import time
    net.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = net(x)
            
    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = net(x)
    elapsed = time.time() - start
    print(f"\n100 forward passes: {elapsed:.2f}s ({100/elapsed:.1f} passes/sec)")
