#!/usr/bin/env python3
"""启动训练脚本"""
import sys
sys.path.insert(0, '/home/xiaoduo/.openclaw/workspace-coding/chess-mcts-prototype')

from src.trainer import train
from src.network_pytorch import ChessNet
import torch

device = torch.device('cuda')
net = ChessNet().to(device)
print('Starting training from pretrain, skipping to Iteration 1...')
train(net, device,
      iterations=10,
      games_per_iteration=64,
      simulations_per_move=400,
      max_moves_per_game=256,
      lr=0.001,
      batch_size=256,
      model_dir='models',
      checkpoint='auto',
      n_workers=16,
      verbose=True)
