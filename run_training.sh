#!/bin/bash
cd ~/.openclaw/workspace-coding/chess-mcts-prototype
export PYTHONPATH=.
python3 -c "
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
    checkpoint="auto",  # 自动从最新 checkpoint 恢复
    verbose=True
)
"
