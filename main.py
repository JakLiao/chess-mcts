#!/usr/bin/env python3
"""
国际象棋神经网络推理原型 - 主程序

演示如何:
1. 从 FEN 字符串初始化棋盘
2. 使用神经网络评估局面
3. 使用 MCTS 搜索最佳着法
4. 输出 UCI 格式的着法建议

运行:
    python main.py                    # 标准开局
    python main.py "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"  # 特定局面
"""
import numpy as np
import time
import sys

from chess_types import BoardState, STARTING_FEN
from network import ChessNet, board_to_stanley, NUM_MOVES
from mcts import MCTS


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
        
    # 按概率排序
    sorted_moves = sorted(move_probs, key=lambda x: x[1], reverse=True)[:top_k]
    
    print(f"\n着法概率分布 (Top {top_k}):")
    print("-" * 35)
    for i, (move, prob) in enumerate(sorted_moves, 1):
        uci = state.move_to_uci(move)
        print(f"  {i:2d}. {uci:6s}  {prob:.2%}")


def main():
    """主函数"""
    print("=" * 60)
    print("国际象棋神经网络推理原型 (Chess-MCTS Prototype)")
    print("=" * 60)
    
    # 解析命令行参数
    if args.fen is not None:
        fen = args.fen
    else:
        fen = STARTING_FEN
        
    # 初始化棋盘
    state = BoardState()
    if not state.set_from_fen(fen):
        print(f"错误: 无效的 FEN 字符串: {fen}")
        sys.exit(1)
        
    print(f"\nFEN: {fen}")
    print_board(state)
    
    # 初始化神经网络
    print("\n正在初始化神经网络...")
    net = ChessNet()
    
    # 初始化 MCTS
    num_simulations = 100
    print(f"正在运行 MCTS 搜索 ({num_simulations} 次模拟)...")
    mcts = MCTS(net, num_simulations=num_simulations)
    
    # 记录时间
    start_time = time.time()
    
    # 执行搜索
    best_move, value, move_probs = mcts.search(state)
    
    elapsed = time.time() - start_time
    
    # 输出结果
    print("\n" + "=" * 60)
    print("搜索结果")
    print("=" * 60)
    print(f"\n最佳着法: {state.move_to_uci(best_move)}")
    print(f"评估价值: {value:+.4f} ({'白优' if value > 0 else '黑优' if value < 0 else '均势'})")
    print(f"搜索用时: {elapsed:.2f} 秒")
    print(f"模拟速度: {num_simulations / elapsed:.1f} 模拟/秒")
    
    # 打印着法概率
    print_move_probs(move_probs, state, top_k=10)
    
    # 神经网络评估对比
    print("\n" + "-" * 35)
    print("神经网络直接评估:")
    planes = board_to_stanley(state)[np.newaxis, ...]
    policy, nn_value = net(planes, training=False)
    nn_value = nn_value[0, 0] if hasattr(nn_value, '__getitem__') else float(nn_value)
    print(f"  神经网络价值评估: {nn_value:+.4f}")
    print(f"  MCTS 搜索后评估:  {value:+.4f}")


def demo_sequence():
    """演示连续走棋"""
    print("\n" + "=" * 60)
    print("连续走棋演示")
    print("=" * 60)
    
    state = BoardState()
    state.set_from_fen(STARTING_FEN)
    
    net = ChessNet()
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
        
        # 执行着法
        state = state.make_move(best_move)
        
        # 重置 MCTS (以新状态为根)
        mcts.reset()
        mcts.root = None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='国际象棋神经网络推理原型')
    parser.add_argument('fen', nargs='?', default=None,
                        help='FEN 格式的棋盘状态 (默认为标准开局)')
    parser.add_argument('--demo', action='store_true',
                        help='运行连续走棋演示')
    parser.add_argument('--sims', type=int, default=100,
                        help='MCTS 模拟次数 (默认: 100)')
    parser.add_argument('--time', action='store_true',
                        help='显示时间统计')
    args = parser.parse_args()
    
    if args.demo:
        demo_sequence()
    else:
        # 修改模拟次数
        if args.sims != 100:
            import mcts
            mcts.DEFAULT_NUM_SIMULATIONS = args.sims
            
        main()
