#!/bin/bash
cd ~/.openclaw/workspace-coding/chess-mcts-prototype

python3 << 'PYEOF'
from src.trainer import train
from src.network_pytorch import ChessNet
import torch

device = torch.device('cuda')
net = ChessNet().to(device)
print('Starting fresh training from pretrain...')
train(net, device,
      iterations=10,
      games_per_iteration=64,
      simulations_per_move=400,
      max_moves_per_game=256,
      lr=0.001,
      batch_size=256,
      n_workers=16,
      verbose=True)
PYEOF
