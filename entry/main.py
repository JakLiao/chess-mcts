#!/usr/bin/env python3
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
国际象棋神经网络推理原型 - 主程序

演示如何:
1. 从 FEN 字符串初始化棋盘
2. 使用神经网络评估局面
3. 使用 MCTS 搜索最佳着法
4. 输出 UCI 格式的着法建议

运行:
    python -m entry.main                          # 标准开局 + NumPy 网络
    python -m entry.main --model models/model_latest.pt   # PyTorch 模型
    python -m entry.main "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"  # 特定局面

架构说明 (2026-06-12 重构):
- PyTorch 模式使用 self_play 的两阶段批量 MCTS 架构 (SelfPlayMCTS)
- 1 棵 MCTS 树 + N 次 simulation，BatchEvaluator 内部动态 64 凑批
- 零锁竞争、零双重 sims 计算 (旧版的 BatchCollectorNB + 多线程设计有 bug)
"""
import numpy as np
import time
import sys
import os

from src.chess_types import BoardState, STARTING_FEN
from src.move_encoding import move_to_index
from src.network import ChessNet as ChessNetNumpy, board_to_stanley, NUM_MOVES
from src.mcts import MCTS, DEFAULT_NUM_SIMULATIONS


def print_board(state: BoardState):
    """打印棋盘"""
    piece_symbols = {
        0: '.', 1: 'P', 2: 'N', 3: 'B', 4: 'R', 5: 'Q', 6: 'K',
        7: 'p', 8: 'n', 9: 'b', 10: 'r', 11: 'q', 12: 'k'
    }
    print("\n  +-----------------+")
    for r in range(8):
        row_str = f"{8-r} | "
        for c in range(8):
            piece = state.board[r][c]
            row_str += piece_symbols[int(piece)] + ' '
        print(row_str + "|")
    print("  +-----------------+")
    print("    a b c d e f g h")
    print(f"\n{'白方' if state.side_to_move else '黑方'}走棋")


def print_move_probs(move_probs, state: BoardState, top_k: int = 10):
    """打印着法概率分布"""
    if not move_probs:
        print("无可用着法")
        return

    sorted_moves = sorted(move_probs, key=lambda x: x[1], reverse=True)[:top_k]

    print(f"\n着法概率分布 (Top {top_k}):")
    print("-" * 35)
    for i, (move, prob) in enumerate(sorted_moves, 1):
        uci = state.move_to_uci(move)
        print(f"  {i:2d}. {uci:6s}  {prob:.2%}")


def run_with_numpy(state: BoardState, fen: str, num_sims: int):
    """使用 NumPy 网络运行"""
    print("\n[使用 NumPy 网络]")
    print("正在初始化神经网络...")
    net = ChessNetNumpy()
    print("正在运行 MCTS 搜索...")
    mcts = MCTS(net, num_simulations=num_sims)
    start_time = time.time()
    best_move, value, move_probs = mcts.search(state)
    elapsed = time.time() - start_time
    return best_move, value, move_probs, elapsed, mcts


def run_with_pytorch(state: BoardState, fen: str, model_path: str, num_sims: int):
    """使用 PyTorch 网络 + 两阶段批量 MCTS 搜索（兼容 self_play 架构）

    架构：
    - 1 棵 MCTS 树 + N 次 simulation（无双重计算）
    - BatchEvaluator 内部动态 64 凑批 GPU 推理（无锁竞争）
    - Phase 1 纯 CPU 收集，Phase 2 批量 GPU 评估，Phase 3 用 cached value backup

    替代了 2026-06-12 之前的"12 棵独立树 + 共享 BatchCollectorNB + 同步 wait_result"设计
    （该设计有锁竞争 + 双重 sims 计算 bug）。
    """
    print("\n[使用 PyTorch 网络 + 两阶段批量 GPU 推理]")
    import torch
    # 用满 CPU 线程（CPU Phase 1 模拟用）
    torch.set_num_threads(16)
    from src.network_pytorch import ChessNet as ChessNetPT

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Loading model: {model_path}")
    net = ChessNetPT().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'net_state_dict' in checkpoint:
        net.load_state_dict(checkpoint['net_state_dict'])
    else:
        net.load_state_dict(checkpoint)
    net.eval()
    print("Model loaded.")

    # 包装 BoardState 为 GameState（self_play 需要）
    from src.game_state import GameState
    from src.self_play import SelfPlayMCTS

    game_state = GameState(fen)
    print(f"SelfPlayMCTS starting (simulations={num_sims}, two-phase batch evaluator)")

    # 创建 MCTS（单线程 + 内置 BatchEvaluator，零锁竞争）
    mcts = SelfPlayMCTS(net, device, simulations=num_sims, use_tt=True)

    start_time = time.time()
    best_move, move_probs = mcts.search(game_state)
    elapsed = time.time() - start_time

    # 拿根节点的均衡值
    value = mcts.get_equilibrium_value()
    total_visits = mcts.root.visit_count if mcts.root else 0
    num_children = len(mcts.root.children) if mcts.root else 0

    # 输出统计
    nps = int(num_sims / max(elapsed, 0.001))
    print(f"\n  [两阶段汇总] 总访问={total_visits}  根子节点={num_children}  "
          f"NPS={nps} sims/s  wall={elapsed:.3f}s")

    # best_move 转为 UCI（GameState.board 是 BoardState）
    return best_move, value, move_probs, elapsed, mcts


def main():
    print("=" * 60)
    print("国际象棋神经网络推理原型 (Chess-MCTS Prototype)")
    print("=" * 60)

    fen = STARTING_FEN
    if args.fen:
        fen = args.fen

    # 初始化棋盘
    state = BoardState()
    if not state.set_from_fen(fen):
        print(f"错误: 无效的 FEN 字符串: {fen}")
        sys.exit(1)

    print(f"\nFEN: {fen}")
    print_board(state)

    num_sims = args.sims
    if args.model:
        model_path = args.model
        if not os.path.exists(model_path):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            alt_path = os.path.join(script_dir, model_path)
            if os.path.exists(alt_path):
                model_path = alt_path
        if not os.path.exists(model_path):
            print(f"错误: 模型文件不存在: {model_path}")
            sys.exit(1)
        best_move, value, move_probs, elapsed, mcts = run_with_pytorch(
            state, fen, model_path, num_sims)
    else:
        best_move, value, move_probs, elapsed, mcts = run_with_numpy(state, fen, num_sims)

    # 输出结果
    print("\n" + "=" * 60)
    print("搜索结果")
    print("=" * 60)
    uci_str = state.move_to_uci(best_move) if best_move != (0, 0) else "N/A"
    print(f"\n最佳着法: {uci_str}")
    print(f"评估价值: {value:+.4f} ({'白优' if value > 0 else '黑优' if value < 0 else '均势'})")
    print(f"搜索用时: {elapsed:.2f} 秒")
    # 总访问次数 = 根节点所有子节点的 visit_count 之和
    # (move_probs 是归一化概率，sum=1.0，不能直接用)
    total_visits = sum(c.visit_count for c in mcts.root.children.values()) if mcts.root else 0
    print(f"总访问次数: {total_visits}")
    if elapsed > 0:
        print(f"NPS: {int(total_visits / elapsed)} 节点/秒")

    print_move_probs(move_probs, state, top_k=10)

    # 神经网络直接评估对比
    print("\n" + "-" * 35)
    print("神经网络直接评估:")
    if args.model:
        import torch
        from src.network_pytorch import ChessNet as ChessNetPT, board_to_tensor
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        net = ChessNetPT().to(device)
        ckpt = torch.load(args.model, map_location=device)
        if isinstance(ckpt, dict) and 'net_state_dict' in ckpt:
            net.load_state_dict(ckpt['net_state_dict'])
        else:
            net.load_state_dict(ckpt)
        net.eval()
        x = board_to_tensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            _, nn_value = net(x)
        nn_value = float(nn_value[0, 0].item())
    else:
        planes = board_to_stanley(state)[np.newaxis, ...]
        net = ChessNetNumpy()
        _, nn_value = net(planes, training=False)
        nn_value = float(nn_value[0, 0]) if hasattr(nn_value, '__getitem__') else float(nn_value)

    print(f"  神经网络价值评估: {nn_value:+.4f}")
    print(f"  MCTS 搜索后评估:  {value:+.4f}")


def demo_sequence():
    """演示连续走棋"""
    print("\n" + "=" * 60)
    print("连续走棋演示")
    print("=" * 60)

    state = BoardState()
    state.set_from_fen(STARTING_FEN)

    net = ChessNetNumpy()
    mcts = MCTS(net, num_simulations=50)

    moves_to_make = 4
    for i in range(moves_to_make):
        print(f"\n{'='*60}")
        print(f"第 {i+1} 步 ({'白方' if state.side_to_move else '黑方'}走棋)")
        print(f"{'='*60}")

        print_board(state)

        best_move, value, _ = mcts.search(state)
        print(f"\n最佳着法: {state.move_to_uci(best_move)}")
        print(f"评估: {value:+.4f}")

        state = state.make_move(best_move)
        mcts.reset()
        mcts.root = None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='国际象棋神经网络推理原型')
    parser.add_argument('fen', nargs='?', default=None,
                        help='FEN 格式的棋盘状态 (默认为标准开局)')
    parser.add_argument('--model', type=str, default=None,
                        help='PyTorch 模型路径 (.pt)，指定则使用 PyTorch 版本')
    parser.add_argument('--demo', action='store_true',
                        help='运行连续走棋演示')
    parser.add_argument('--sims', type=int, default=400,
                        help='MCTS 模拟次数 (默认: 400, 一次 search 跑 N 次 simulation)')
    args = parser.parse_args()

    if args.demo:
        demo_sequence()
    else:
        main()
