#!/bin/bash
# Quick temperature test: run 10 games serial (no multiprocessing) to verify temperature works
cd ~/.openclaw/workspace-coding/chess-mcts-prototype
export PYTHONPATH=.
python3 -c "
import sys, os, torch
from src.network_pytorch import ChessNet
from src.self_play import SelfPlayGame

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = ChessNet().to(device)
cp = torch.load('models/model_best.pt', map_location=device, weights_only=False)
net.load_state_dict(cp['net_state_dict'])
net.eval()
print(f'Loaded model, loss={cp.get(\"best_loss\", \"?\")}')

results = {'W': 0, 'B': 0, 'D': 0}

# Run 10 games with temperature=1.0 (exploration)
print('\\nRunning 10 games with temperature=1.0...')
for i in range(10):
    game = SelfPlayGame(net=net, device=device, simulations=400, max_moves=40)
    best_move = None
    while not game.state.is_game_over()[0] and len(game.states) < 40:
        num_moves = len(game.states)
        temperature = 1.0 if num_moves < 10 else 0.0
        _, move_probs = game.mcts.search(game.state, temperature=temperature)
        best_move = max(move_probs, key=lambda x: x[1])[0]
        game.state = game.state.make_move(best_move)
    
    result = game.state.get_result()
    if result > 0: results['W'] += 1
    elif result < 0: results['B'] += 1
    else: results['D'] += 1
    print(f'  Game {i+1}: {\"W\" if result>0 else \"B\" if result<0 else \"D\"}', end='  ')
    sys.stdout.flush()

print(f'\\nResults: W={results[\"W\"]}, B={results[\"B\"]}, D={results[\"D\"]}')
print(f'White win rate: {results[\"W\"]/10*100:.0f}%')
"
