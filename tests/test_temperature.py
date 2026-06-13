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

#!/usr/bin/env python3
"""Temperature test: compare temperature=0 vs temperature=1.0 schedule"""
import sys, os, torch
sys.path.insert(0, os.path.dirname(__file__))
from src.network_pytorch import ChessNet
from src.self_play import generate_parallel_games

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

net = ChessNet().to(device)
if os.path.exists('models/model_best.pt'):
    cp = torch.load('models/model_best.pt', map_location=device, weights_only=False)
    net.load_state_dict(cp['net_state_dict'])
    print(f"Loaded model, loss={cp.get('best_loss', '?')}")
else:
    print("No model found, using random weights!")
    sys.exit(1)

net.eval()

print("\n=== Test 1: 20 games with temperature=0 (argmax, baseline) ===")
# Note: with current code, temp=0 is default
games_data, stats = generate_parallel_games(
    n_games=20, net=net, device=device,
    n_workers=4, simulations=400,
    max_moves=40, verbose=False
)
print(f"Results: W={stats['white_wins']}, B={stats['black_wins']}, D={stats['draws']}")

print("\nDone.")
