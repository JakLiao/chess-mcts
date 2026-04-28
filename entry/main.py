#!/usr/bin/env python3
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
"""
import numpy as np
import time
import sys
import os
import threading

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
    return best_move, value, move_probs, elapsed


def run_with_pytorch(state: BoardState, fen: str, model_path: str, num_sims: int, num_threads: int = 12):
    """使用 PyTorch 网络 + 多线程并行 MCTS 搜索

    每线程独立 MCTS 实例，共用同一个 BatchCollectorNB 凑 batch 送 GPU。
    主线程控制总时长（默认 60 秒），超时后统一停止并汇总结果。
    """
    print("\n[使用 PyTorch 网络]")
    import torch
    # 用满 CPU 线程
    torch.set_num_threads(16)
    from src.network_pytorch import ChessNet as ChessNetPT, board_to_tensor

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

    # 创建共享的置换表和批量收集器
    from src.uci_engine import BatchCollectorNB, MCTS as MCTS_PT
    from src.transposition_table import TranspositionTable
    
    # 共享置换表（256MB, 约 4M entries）
    tt = TranspositionTable(size_mb=256)
    # 共享批量收集器（非阻塞 GPU 评估）
    collector = BatchCollectorNB(net, device, max_batch=256)
    collector.start()

    # 每线程的 MCTS 实例
    thread_mcts = []
    threads = []
    # 共享计数器：记录每棵树已完成的 search() 轮数，到达 num_sims 则退出
    remaining = [num_sims]  # 用 list 作为可变容器跨线程共享
    remaining_lock = threading.Lock()

    def search_worker(mcts_instance):
        """反复调用 search 直到该树的轮数用完"""
        while True:
            with remaining_lock:
                if remaining[0] <= 0:
                    break
                remaining[0] -= 1
            mcts_instance.search(state)
        mcts_instance.stop()

    # 启动 N 个搜索线程，每线程独立 MCTS，共享 collector + TT
    print(f"启动 {num_threads} 个并行搜索线程 (共享 BatchCollectorNB + TT, 每树 {num_sims} 次模拟)...")
    for i in range(num_threads):
        mcts = MCTS_PT(net, num_simulations=num_sims, device=device,
                        batch_collector=collector, tt=tt)
        thread_mcts.append(mcts)
        t = threading.Thread(target=search_worker, args=(mcts,), daemon=True)
        threads.append(t)
        t.start()

    # 主线程：汇总进度
    start_time = time.time()

    def progress_monitor():
        """定期汇总所有树的节点数并打印 NPS 进度"""
        while True:
            time.sleep(0.5)
            if all(not t.is_alive() for t in threads):
                break
            total_nodes = sum(
                sum(c.visit_count for c in mcts.root.children.values()) + (1 if mcts.root else 0)
                for mcts in thread_mcts if mcts.root
            )
            elapsed = time.time() - start_time
            nps = int(total_nodes / max(elapsed, 0.001))
            print(f"\r  [{elapsed:.1f}s] nodes={total_nodes} nps={nps}   ", end='', flush=True)

    monitor = threading.Thread(target=progress_monitor, daemon=True)
    monitor.start()

    # 等待所有搜索线程结束（主线程超时后统一叫停）
    for t in threads:
        t.join()

    elapsed = time.time() - start_time
    collector.stop()

    # 汇总所有树的着法访问次数
    move_visits = {}  # move -> total_visit_count
    for mcts in thread_mcts:
        if mcts.root and mcts.root.children:
            for move, child in mcts.root.children.items():
                move_visits[move] = move_visits.get(move, 0) + child.visit_count

    if not move_visits:
        print("\n警告: 所有树均无展开着法，fallback...")
        return (0, 0), 0.0, [], elapsed

    # 取访问次数最多的着法
    best_move = max(move_visits, key=lambda m: move_visits[m])
    best_visits = move_visits[best_move]
    total_visits = sum(move_visits.values())

    # 概率分布基于总访问次数
    move_probs = [(m, v / total_visits) for m, v in move_visits.items()]
    move_probs.sort(key=lambda x: x[1], reverse=True)

    # best_move 的价值
    best_value = 0.0
    for mcts in thread_mcts:
        if mcts.root and best_move in mcts.root.children:
            best_value = mcts.root.children[best_move].value
            break

    print(f"\n  [多树汇总] 总访问={total_visits}  最佳={state.move_to_uci(best_move)}({best_visits})")
    return best_move, best_value, move_probs, elapsed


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
        best_move, value, move_probs, elapsed = run_with_pytorch(
            state, fen, model_path, num_sims, num_threads=args.threads)
    else:
        best_move, value, move_probs, elapsed = run_with_numpy(state, fen, num_sims)

    # 输出结果
    print("\n" + "=" * 60)
    print("搜索结果")
    print("=" * 60)
    uci_str = state.move_to_uci(best_move) if best_move != (0, 0) else "N/A"
    print(f"\n最佳着法: {uci_str}")
    print(f"评估价值: {value:+.4f} ({'白优' if value > 0 else '黑优' if value < 0 else '均势'})")
    print(f"搜索用时: {elapsed:.2f} 秒")
    total_visits = sum(v for _, v in move_probs) if move_probs else 0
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
                        help='MCTS 模拟次数 (默认: 400)')
    parser.add_argument('--threads', type=int, default=12,
                        help='并行搜索线程数 (默认: 12)')
    args = parser.parse_args()

    if args.demo:
        demo_sequence()
    else:
        main()
