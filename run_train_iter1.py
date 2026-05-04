#!/usr/bin/env python3
"""从 Iteration 1 开始训练（pretrain 已完成）"""
import sys, os, glob
sys.path.insert(0, '/home/xiaoduo/.openclaw/workspace-coding/chess-mcts-prototype')

from src.trainer import train
from src.network_pytorch import ChessNet
import torch

device = torch.device('cuda')
net = ChessNet().to(device)

model_dir = 'models'
pretrain_path = os.path.join(model_dir, 'model_pretrain.pt')

print(f'Using checkpoint: auto (model_iter_1.pt = pretrain copy)')
print(f'Starting from Iteration 1 (self-play)...')

train(net, device,
      iterations=10,
      games_per_iteration=64,
      simulations_per_move=400,
      max_moves_per_game=256,
      lr=0.001,
      batch_size=256,
      model_dir=model_dir,
      checkpoint='auto',   # 找到 model_iter_1.pt，start_iteration=2，跳过 pretrain，从 iter 2 开始
      n_workers=16,
      verbose=True)
