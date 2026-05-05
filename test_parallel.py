#!/usr/bin/env python3
"""
5000+ sims/s 并行基准测试 - 使用 SelfPlayMCTS（两阶段批量评估）

核心优化：
1. SelfPlayMCTS 的两阶段批量评估：所有模拟运行完后再批量 GPU 评估
   - Phase 1: 运行所有 sims 次模拟，收集未评估节点（不反向传播）
   - Phase 2: 一次性批量 GPU 评估所有节点（batch 效率高）
   - Phase 3: 重新运行所有模拟并反向传播
2. multiprocessing.Pool (spawn) 绕过 GIL
3. 每个 worker 从共享权重文件加载，独立运行 SelfPlayMCTS
"""
import sys
sys.path.insert(0, '.')

import os
import time
import tempfile
import multiprocessing as mp
from multiprocessing import Pool
from typing import List, Tuple, Dict, Any

import torch
import numpy as np

from src.chess_types import BoardState, STARTING_FEN
from src.game_state import GameState
from src.network_pytorch import ChessNet
from src.self_play import SelfPlayMCTS


# ============================================================================
# PV 深度计算
# ============================================================================

def _calc_pv_depth(node, max_depth=50) -> int:
    """沿访问次数最多的路径计算 PV 深度"""
    if node is None or not node.children:
        return 0

    depth = 0
    current = node

    for _ in range(max_depth):
        if not current.children:
            break
        # 选择访问次数最多的子节点
        best_child = max(current.children.values(), key=lambda n: n.visit_count)
        current = best_child
        depth += 1

    return depth


def _get_pv_line(node, max_depth=30) -> List[str]:
    """获取 PV 线的着法列表"""
    pv = []
    current = node

    for _ in range(max_depth):
        if not current.children:
            break
        best_child = max(current.children.values(), key=lambda n: n.visit_count)
        # GameState 没有 move_to_uci，需要用 board.move_to_uci
        board_state = current.state.board if hasattr(current.state, 'board') else current.state
        pv.append(board_state.move_to_uci(best_child.move) if best_child.move else "?")
        current = best_child

    return pv


# ============================================================================
# Worker 函数（使用 SelfPlayMCTS 两阶段批量评估）
# ============================================================================

def _worker_selfplay(args: Tuple[int, str, str, int, str]) -> Dict[str, Any]:
    """
    Worker 进程：运行 SelfPlayMCTS 搜索

    SelfPlayMCTS 使用两阶段批量评估：
    - Phase 1: 收集模式（不评估，不反向传播）
    - Phase 2: 批量 GPU 评估
    - Phase 3: 备份模式（带真实 value）

    Args:
        args: (worker_id, weight_path, device_str, num_sims, start_fen)

    Returns:
        dict with worker results
    """
    worker_id, weight_path, device_str, num_sims, start_fen = args

    device = torch.device(device_str)

    # 加载网络
    net = ChessNet().to(device)
    checkpoint = torch.load(weight_path, map_location=device)
    net.load_state_dict(checkpoint['net_state_dict'])
    net.eval()

    # 创建游戏状态
    game_state = GameState(start_fen)

    # 随机种子
    np.random.seed(42 + worker_id)
    import random
    random.seed(42 + worker_id)

    # 创建 SelfPlayMCTS（不使用 evaluator，即用内置的 BatchEvaluator）
    mcts = SelfPlayMCTS(net, device, simulations=num_sims)

    # 运行搜索
    start = time.time()
    best_move, move_probs = mcts.search(game_state, temperature=0.0)
    elapsed = time.time() - start

    # 计算速度
    sims_per_sec = num_sims / elapsed if elapsed > 0 else 0

    # 提取结果
    best_move_uci = game_state.board.move_to_uci(best_move) if best_move else "none"

    # Top moves
    top_moves = sorted(move_probs, key=lambda x: x[1], reverse=True)[:5]
    top_moves_serialized = []
    for mv, prob in top_moves:
        mv_uci = game_state.board.move_to_uci(mv) if mv else "none"
        top_moves_serialized.append((mv_uci, float(prob)))

    # PV 深度
    pv_depth = _calc_pv_depth(mcts.root) if mcts.root else 0
    pv_line = _get_pv_line(mcts.root, max_depth=20) if mcts.root else []

    return {
        'worker_id': worker_id,
        'elapsed': elapsed,
        'num_sims': num_sims,
        'sims_per_sec': sims_per_sec,
        'best_move_uci': best_move_uci,
        'move_probs': top_moves_serialized,
        'root_visits': mcts.root.visit_count if mcts.root else 0,
        'root_children': len(mcts.root.children) if mcts.root else 0,
        'pv_depth': pv_depth,
        'pv_line': pv_line,
    }


# ============================================================================
# 主测试
# ============================================================================

def run_selfplay_benchmark(
    num_workers: int = 20,
    sims_per_worker: int = 6400,  # 20×6400=128000 total
    verbose: bool = True
) -> Dict[str, Any]:
    """
    使用 SelfPlayMCTS 的并行基准测试
    """
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available")

    total_sims = num_workers * sims_per_worker

    if verbose:
        print(f"\n{'='*60}")
        print(f"SelfPlayMCTS 并行基准测试（两阶段批量评估）")
        print(f"{'='*60}")
        print(f"设备: {device_str}")
        print(f"Worker 数量: {num_workers}")
        print(f"每 Worker 模拟: {sims_per_worker}")
        print(f"总模拟: {total_sims}")
        print()

    # 加载网络
    if verbose:
        print("加载 ChessNet...")

    net = ChessNet().to(device)
    net.eval()

    # 保存权重
    temp_dir = tempfile.gettempdir()
    weight_path = os.path.join(temp_dir, f"chess_net_selfplay_{os.getpid()}.pt")
    state_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
    torch.save({'net_state_dict': state_cpu}, weight_path)
    os.sync()

    if verbose:
        print(f"权重已保存: {weight_path}")

    # Spawn 上下文
    try:
        ctx = mp.get_context('spawn')
        pool_class = ctx.Pool
    except ValueError:
        pool_class = Pool

    # 构建任务
    tasks = [
        (worker_id, weight_path, device_str, sims_per_worker, STARTING_FEN)
        for worker_id in range(num_workers)
    ]

    # 运行
    if verbose:
        print(f"\n启动 {num_workers} workers × {sims_per_worker} sims...")

    start_time = time.time()

    with pool_class(processes=num_workers) as pool:
        results = list(pool.imap_unordered(_worker_selfplay, tasks))

    wall_time = time.time() - start_time

    # 清理
    try:
        os.remove(weight_path)
    except OSError:
        pass

    # 汇总
    total_elapsed = sum(r['elapsed'] for r in results)
    avg_speed = total_sims / wall_time if wall_time > 0 else 0
    best_worker = max(results, key=lambda r: r['sims_per_sec'])

    if verbose:
        print(f"\n{'='*60}")
        print(f"结果")
        print(f"{'='*60}")
        print(f"墙钟时间: {wall_time:.2f}s")
        print(f"总模拟: {total_sims}")
        print(f"平均速度: {avg_speed:.1f} sims/s")
        print(f"最佳 Worker #{best_worker['worker_id']}: {best_worker['sims_per_sec']:.1f} sims/s")
        print()

        print("各 Worker:")
        for r in sorted(results, key=lambda x: x['worker_id']):
            pv_str = " -> ".join(r.get('pv_line', [])[:5]) if r.get('pv_line') else "N/A"
            print(f"  #{r['worker_id']}: {r['sims_per_sec']:.1f} sims/s | "
                  f"最佳着法: {r['best_move_uci']} | "
                  f"PV深度: {r.get('pv_depth', 0)} | "
                  f"PV: {pv_str}")

    return {
        'wall_time': wall_time,
        'total_sims': total_sims,
        'avg_sims_per_sec': avg_speed,
        'best_worker_sims_per_sec': best_worker['sims_per_sec'],
        'num_workers': num_workers,
        'sims_per_worker': sims_per_worker,
        'results': results,
    }


# ============================================================================
# 入口
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", "-w", type=int, default=4)
    parser.add_argument("--sims", "-s", type=int, default=2000)
    parser.add_argument("--quiet", "-q", action="store_true")
    args = parser.parse_args()

    result = run_selfplay_benchmark(
        num_workers=args.workers,
        sims_per_worker=args.sims,
        verbose=not args.quiet,
    )

    # 验证
    print("=" * 60)
    print("验证标准检查")
    print("=" * 60)

    passed = True

    if result['total_sims'] >= 10000:
        print(f"✓ 总 sims: {result['total_sims']} >= 10000")
    else:
        print(f"✗ 总 sims: {result['total_sims']} < 10000")
        passed = False

    speed = result['avg_sims_per_sec']
    if speed >= 5000:
        print(f"✓ 速度: {speed:.1f} sims/s >= 5000 sims/s")
    else:
        print(f"✗ 速度: {speed:.1f} sims/s < 5000 sims/s")
        passed = False

    # PV 深度验证
    max_pv_depth = max((r.get('pv_depth', 0) for r in result['results']), default=0)
    if max_pv_depth >= 20:
        print(f"✓ PV深度: {max_pv_depth} >= 20")
    else:
        print(f"⚠ PV深度: {max_pv_depth} < 20 (目标参考)")

    if passed:
        print("\n✅ 所有验证通过！")
    else:
        print("\n⚠️ 未达到目标...")
