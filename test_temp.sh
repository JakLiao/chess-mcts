#!/bin/bash
cd ~/.openclaw/workspace-coding/chess-mcts-prototype
export PYTHONPATH=.
python3 -c "
import sys, os, torch
from src.network_pytorch import ChessNet
from src.self_play import generate_parallel_games

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

net = ChessNet().to(device)
if os.path.exists('models/model_best.pt'):
    cp = torch.load('models/model_best.pt', map_location=device, weights_only=False)
    net.load_state_dict(cp['net_state_dict'])
    print(f'Loaded model, loss={cp.get(\"best_loss\", \"?\")}')
else:
    print('No model found!')
    sys.exit(1)

net.eval()
print()

print('=== 20 games with temperature schedule (first 10 plies=1.0, then 0) ===')
games_data, stats = generate_parallel_games(
    n_games=20,
    net=net,
    device=device,
    n_workers=4,
    simulations=400,
    max_moves=40,
    verbose=False
)
print(f'Results: W={stats[\"white_wins\"]}, B={stats[\"black_wins\"]}, D={stats[\"draws\"]}')
print(f'White win rate: {stats[\"white_wins\"]/20*100:.0f}%')
"
