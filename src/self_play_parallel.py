"""
多进程自对弈 - 批量 MCTS 推理优化版

利用多核 CPU 并行生成自对弈数据，最大化硬件利用率:
- 主进程创建 N 个 worker 进程
- 每个 worker 跑完整的一局自对弈游戏
- 主进程收集所有游戏数据，汇总后做 GPU 批量训练

使用 multiprocessing.Pool + imap_unordered 异步收集结果
"""
import torch
import numpy as np
from typing import List, Tuple, Dict, Optional, Set
import random
import os
import tempfile
import time

from src.chess_types import BoardState, STARTING_FEN, Move
from src.game_state import GameState, mirror_board_state, mirror_move
from src.network_pytorch import ChessNet, board_to_tensor, NUM_MOVES
from src.move_encoding import move_to_index

# 导入原有的 MCTS 组件（worker 中重新导入避免 pickle 问题）
from src.self_play import SelfPlayGame, DEFAULT_SIMULATIONS


# =============================================================================
# Worker 函数（必须在模块顶层定义，供 multiprocessing pickle）
# =============================================================================

WorkerGameResult = List[Dict]


def run_self_play_game(args_tuple: Tuple) -> WorkerGameResult:
    """
    Worker 函数：在一局自对弈游戏中生成训练数据

    每个 worker 进程:
    1. 从权重文件加载当前网络权重
    2. 跑一局完整的自对弈
    3. 返回该局的 (states, policies, values) 列表

    Args:
        args_tuple: (game_id, weight_path, device_str, simulations, max_moves, data_augmentation)

    Returns:
        List[Dict]: 该局所有样本数据
    """
    (game_id, weight_path, device_str, simulations, max_moves,
     data_augmentation) = args_tuple

    # 每个 worker 创建自己的 net 实例并从文件加载权重
    device = torch.device(device_str)
    net = ChessNet()
    net = net.to(device)

    # 加载最新权重
    checkpoint = torch.load(weight_path, map_location=device)
    net.load_state_dict(checkpoint['net_state_dict'])
    net.eval()

    # 跑一局游戏
    game = SelfPlayGame(
        net=net,
        device=device,
        simulations=simulations,
        max_moves=max_moves,
        data_augmentation=data_augmentation
    )
    game_data, result = game.play()

    return game_data


# =============================================================================
# 主进程：并行生成多局游戏
# =============================================================================

def _set_mp_start_method():
    """设置 multiprocessing start method 为 spawn（WSL2/Linux CUDA 环境必须）"""
    import multiprocessing
    try:
        ctx = multiprocessing.get_context('spawn')
    except ValueError:
        ctx = multiprocessing  # fallback
    return ctx


def generate_parallel_games(
    n_games: int,
    net: ChessNet,
    device: torch.device,
    n_workers: int = 8,
    simulations: int = DEFAULT_SIMULATIONS,
    max_moves: int = 400,
    data_augmentation: bool = True,
    verbose: bool = True,
    weight_path: Optional[str] = None
) -> Tuple[List[Dict], Dict]:
    """
    并行生成多局自对弈训练数据

    主进程:
    1. 将当前网络权重写入临时文件
    2. 创建 n_workers 个 worker 进程
    3. 用 imap_unordered 异步收集结果
    4. 所有局完成后汇总数据

    Args:
        n_games: 总局数
        net: 当前神经网络
        device: CUDA 设备
        n_workers: 并行 worker 数量（默认 8）
        simulations: 每步的 MCTS 模拟次数
        max_moves: 每局最大步数
        data_augmentation: 是否做数据增强（镜像）
        verbose: 是否打印进度
        weight_path: 权重文件路径（用于 workers 加载）

    Returns:
        (all_game_data, stats): 所有游戏数据 + 统计信息
    """
    from multiprocessing import Pool, cpu_count
    import multiprocessing

    # 限制 worker 数量不超过 CPU 核心数
    actual_workers = min(n_workers, cpu_count())
    if verbose and n_workers > cpu_count():
        print(f"  [Parallel] Requested {n_workers} workers, using {actual_workers} (CPU cores)")

    # 动态选择 weight_path（避免 temp 文件竞争）
    if weight_path is None:
        # 写入临时文件（每个进程用唯一名字避免竞争）
        # 注意: state_dict 可能还在 GPU，先移到 CPU 再保存
        temp_dir = tempfile.gettempdir()
        weight_path = os.path.join(temp_dir, "chess_net_weights.pt")
        # 主动移到 CPU 避免 CUDA 状态在 worker 加载时出问题
        state_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
        torch.save({
            'net_state_dict': state_cpu,
            'optimizer_state_dict': {},  # 不需要
            'scheduler_state_dict': {},
            'best_loss': float('inf')
        }, weight_path)

    # 构建任务参数：每局游戏一个任务
    # 均匀分配到 workers（可能最后一轮分配不均匀，但总比串行快）
    tasks: List[Tuple] = []
    for game_id in range(n_games):
        tasks.append((
            game_id,
            weight_path,
            str(device),
            simulations,
            max_moves,
            data_augmentation
        ))

    all_game_data: List[Dict] = []
    stats = {
        'total_games': 0,
        'white_wins': 0,
        'black_wins': 0,
        'draws': 0,
        'total_steps': 0
    }

    start_time = time.time()

    # WSL2/Linux + CUDA: 必须使用 spawn 避免 CUDA 在 fork 子进程中重新初始化
    try:
        ctx = multiprocessing.get_context('spawn')
        pool_class = ctx.Pool
    except ValueError:
        pool_class = Pool

    # 使用 imap_unordered：谁先完成谁先返回，最大化 CPU 利用
    with pool_class(processes=actual_workers) as pool:
        # chunksize: 每次给 worker 一大块任务，减少 IPC 开销
        chunksize = max(1, n_games // (actual_workers * 4))

        if verbose:
            print(f"  [Parallel] Starting {n_games} games with {actual_workers} workers "
                  f"(chunksize={chunksize})...")

        for i, game_data in enumerate(pool.imap_unordered(run_self_play_game, tasks,
                                                            chunksize=chunksize)):
            all_game_data.extend(game_data)
            stats['total_games'] += 1
            stats['total_steps'] += len(game_data)

            # 从 game_data 最后一个样本推断该局结果
            if game_data:
                last_value = game_data[-1]['value']
                # 最后一局的 value 是从白方视角，0=和棋, 1=白胜, -1=黑胜
                if last_value > 0:
                    stats['white_wins'] += 1
                elif last_value < 0:
                    stats['black_wins'] += 1
                else:
                    stats['draws'] += 1

            # 进度报告：每完成 10% 或每 2 秒打印一次
            if verbose and (i + 1) % max(1, n_games // 10) == 0:
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                print(f"  [Parallel] Completed {i + 1}/{n_games} games "
                      f"({stats['white_wins']}W/{stats['black_wins']}B/{stats['draws']}D) "
                      f"· {rate:.1f} games/s")

    elapsed = time.time() - start_time
    if verbose:
        print(f"  [Parallel] All {n_games} games completed in {elapsed:.1f}s "
              f"({n_games / elapsed:.2f} games/sec)")

    return all_game_data, stats


# =============================================================================
# 兼容性：generate_self_play_data 仍然可以从 self_play.py 导入
# =============================================================================

# 导入原有函数供兼容（避免改动过大）
from src.self_play import generate_self_play_data
