#!/bin/bash
cd ~/.openclaw/workspace-coding/chess-mcts-prototype
export PYTHONPATH=~/.openclaw/workspace-coding/chess-mcts-prototype
exec python3 -c "
import os, sys
os.environ['PYTHONPATH'] = '/home/xiaoduo/.openclaw/workspace-coding/chess-mcts-prototype'
sys.path.insert(0, '/home/xiaoduo/.openclaw/workspace-coding/chess-mcts-prototype')
import torch
from src.network_pytorch import ChessNet
from src.trainer import train

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

net = ChessNet().to(device)
train(
    net=net,
    device=device,
    iterations=200,
    games_per_iteration=50,
    simulations_per_move=400,
    n_workers=16,
    verbose=True
)
"
