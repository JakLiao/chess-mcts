"""
最小验证：SelfPlayMCTS 能否独立跑通 entry 的需求
- 1 棵 + N 次 simulation
- BatchEvaluator 动态 64 凑批
- 零锁竞争
"""
import time
import torch
from src.network_pytorch import ChessNet
from src.game_state import GameState
from src.self_play import SelfPlayMCTS
from src.chess_types import STARTING_FEN

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

# 加载模型
print("Loading model...")
net = ChessNet().to(device)
ckpt = torch.load('models/model_iter_32.pt', map_location=device)
if isinstance(ckpt, dict) and 'net_state_dict' in ckpt:
    net.load_state_dict(ckpt['net_state_dict'])
else:
    net.load_state_dict(ckpt)
net.eval()
print("Model loaded.")

# 准备状态
state = GameState(STARTING_FEN)
print(f"FEN: {state._fen}")

# 跑 10 sims 微测
print("\n=== Micro test: 10 sims ===")
mcts = SelfPlayMCTS(net, device, simulations=10, use_tt=False)
t0 = time.time()
best_move, move_probs = mcts.search(state)
elapsed = time.time() - t0
value = mcts.get_equilibrium_value()
print(f"Time: {elapsed:.3f}s")
print(f"Best move: {state.board.move_to_uci(best_move)}")
print(f"Value: {value:+.4f}")
print(f"Move probs: {len(move_probs)} entries")
if move_probs:
    for i, (m, p) in enumerate(move_probs[:5]):
        print(f"  {i+1}. {state.board.move_to_uci(m)}: {p:.2%}")

print("\n=== 200 sims 测试 ===")
mcts2 = SelfPlayMCTS(net, device, simulations=200, use_tt=False)
t0 = time.time()
best_move, move_probs = mcts2.search(state)
elapsed = time.time() - t0
value = mcts2.get_equilibrium_value()
print(f"Time: {elapsed:.3f}s")
print(f"Best move: {state.board.move_to_uci(best_move)}")
print(f"Value: {value:+.4f}")
print(f"Visits: {mcts2.root.visit_count if mcts2.root else 0}")
print(f"Root children: {len(mcts2.root.children) if mcts2.root else 0}")
