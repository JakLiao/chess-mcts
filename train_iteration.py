#!/usr/bin/env python3
"""
自对弈训练迭代脚本

每轮迭代：
1. 加载当前最佳模型 (model_latest.pt 或 model_iter_N.pt)
2. 并行生成 N 局自对弈棋谱
3. 用这些数据训练模型几个 epoch
4. 保存新模型为 model_iter_{N+1}.pt，更新 model_latest.pt

用法：
    # 单轮快速验证（500 局，2 个 epoch）
    python train_iteration.py --games 500 --epochs 2 --sims 2000

    # 正式训练（2000 局，3 个 epoch）
    python train_iteration.py --games 2000 --epochs 3 --sims 4000

    # 多轮迭代
    python train_iteration.py --games 2000 --epochs 3 --sims 4000 --iterations 5

    # 从指定 iteration 继续
    python train_iteration.py --games 2000 --epochs 3 --sims 4000 --start-iter 10

验证（每轮训练后）：
    PYTHONPATH=. python3 test_parallel.py --workers 20 --sims 6400

目标：PV 深度从 2 步 → 3 步 → 5+ 步
"""
import sys
sys.path.insert(0, '.')

import os
import glob
import time
import tempfile
import argparse
import multiprocessing as mp
from typing import List, Dict, Tuple, Optional

import torch
import numpy as np

from src.network_pytorch import ChessNet
from src.self_play import generate_parallel_games, run_self_play_game, SelfPlayGame
from src.trainer import Trainer, ChessDataset


# =============================================================================
# 超参数配置
# =============================================================================

# 默认值（快速验证用小规模，正式训练调大）
DEFAULT_CONFIG = {
    'num_games': 500,         # 每轮生成多少局
    'sims_per_move': 2000,    # 每步 MCTS 模拟次数
    'num_epochs': 2,          # 每轮训练几个 epoch
    'batch_size': 256,        # 批量大小（16GB 显存够用）
    'learning_rate': 1e-4,    # 学习率
    'num_workers': 20,        # 并行生成游戏的 worker 数量
    'max_moves': 400,        # 每局最大步数
    'data_augmentation': True,
    'train_value': True,      # 是否训练 value head（预训练后开启）
}

# 正式训练配置（更大规模）
正式_CONFIG = {
    'num_games': 2000,
    'sims_per_move': 4000,
    'num_epochs': 3,
    'batch_size': 256,
    'learning_rate': 1e-4,
    'num_workers': 20,
    'max_moves': 400,
    'data_augmentation': True,
    'train_value': True,
}


# =============================================================================
# 辅助函数
# =============================================================================

def find_latest_iter(model_dir: str = "models") -> int:
    """
    查找当前最大的 model_iter_N.pt 的迭代编号。

    Returns:
        最新的迭代编号，如果没有找到则返回 0
    """
    pattern = os.path.join(model_dir, "model_iter_*.pt")
    iter_files = glob.glob(pattern)

    if not iter_files:
        return 0

    # 提取迭代编号
    iter_nums = []
    for f in iter_files:
        basename = os.path.basename(f)
        try:
            # model_iter_10.pt -> 10
            num = int(basename.replace("model_iter_", "").replace(".pt", ""))
            iter_nums.append(num)
        except ValueError:
            continue

    return max(iter_nums) if iter_nums else 0


def get_model_path(iteration: int, model_dir: str = "models") -> str:
    """获取指定迭代的模型路径"""
    return os.path.join(model_dir, f"model_iter_{iteration}.pt")


def get_latest_model_path(model_dir: str = "models") -> str:
    """获取最新模型的路径（model_latest.pt 或最高的 model_iter_N.pt）"""
    latest = os.path.join(model_dir, "model_latest.pt")
    if os.path.exists(latest):
        return latest

    latest_iter = find_latest_iter(model_dir)
    if latest_iter > 0:
        return get_model_path(latest_iter, model_dir)

    # 尝试 model_pretrain.pt
    pretrain = os.path.join(model_dir, "model_pretrain.pt")
    if os.path.exists(pretrain):
        return pretrain

    raise FileNotFoundError(f"No model found in {model_dir}. "
                             "Please ensure model_latest.pt, model_iter_*.pt, "
                             "or model_pretrain.pt exists.")


def load_model_for_iteration(
    iteration: int,
    net: ChessNet,
    device: torch.device,
    model_dir: str = "models"
) -> str:
    """
    加载指定迭代的模型。

    如果 iteration == 0，加载 model_latest.pt 或最高的 model_iter_N.pt
    否则加载 model_iter_{iteration}.pt

    Returns:
        被加载的模型路径
    """
    if iteration <= 0:
        # 自动选择最新模型
        model_path = get_latest_model_path(model_dir)
    else:
        model_path = get_model_path(iteration, model_dir)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    net.load_state_dict(checkpoint['net_state_dict'])
    print(f"  [加载] {model_path}")
    return model_path


# =============================================================================
# 核心：单轮训练迭代
# =============================================================================

def run_iteration(
    net: ChessNet,
    device: torch.device,
    iteration: int,
    *,
    num_games: int = DEFAULT_CONFIG['num_games'],
    sims_per_move: int = DEFAULT_CONFIG['sims_per_move'],
    num_epochs: int = DEFAULT_CONFIG['num_epochs'],
    batch_size: int = DEFAULT_CONFIG['batch_size'],
    learning_rate: float = DEFAULT_CONFIG['learning_rate'],
    num_workers: int = DEFAULT_CONFIG['num_workers'],
    max_moves: int = DEFAULT_CONFIG['max_moves'],
    data_augmentation: bool = DEFAULT_CONFIG['data_augmentation'],
    train_value: bool = DEFAULT_CONFIG['train_value'],
    model_dir: str = "models",
    verbose: bool = True,
) -> Tuple[int, float, Dict]:
    """
    执行单轮自对弈训练迭代。

    流程：
    1. 加载当前模型（从 model_latest.pt 或指定 iteration）
    2. 并行生成 num_games 局自对弈棋谱
    3. 训练 num_epochs 个 epoch
    4. 保存新模型为 model_iter_{iteration+1}.pt
    5. 更新 model_latest.pt

    Args:
        net: ChessNet 神经网络
        device: 计算设备
        iteration: 当前迭代编号（加载这个编号的模型作为起点）
        num_games: 每轮生成多少局
        sims_per_move: 每步 MCTS 模拟次数
        num_epochs: 每轮训练几个 epoch
        batch_size: 批量大小
        learning_rate: 学习率
        num_workers: 并行 worker 数量
        max_moves: 每局最大步数
        data_augmentation: 是否做数据增强（镜像）
        train_value: 是否训练 value head
        model_dir: 模型保存目录
        verbose: 是否打印详细信息

    Returns:
        (next_iteration, final_loss, stats)
        next_iteration: 下一个迭代编号（即本次保存的模型编号）
        final_loss: 最后一个 epoch 的总 loss
        stats: 训练统计信息
    """
    iter_start = time.time()

    if verbose:
        print(f"\n{'='*60}")
        print(f"迭代 {iteration + 1}")
        print(f"{'='*60}")
        print(f"  游戏数: {num_games}")
        print(f"  Sims/步: {sims_per_move}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  LR: {learning_rate}")
        print(f"  Workers: {num_workers}")

    # ── Step 1: 加载模型 ──────────────────────────────────────────────
    if verbose:
        print(f"\n[Step 1/4] 加载模型...")

    base_model_path = load_model_for_iteration(iteration, net, device, model_dir)
    base_iter = find_latest_iter(model_dir) if iteration <= 0 else iteration

    # ── Step 2: 生成自对弈数据 ──────────────────────────────────────────
    if verbose:
        print(f"\n[Step 2/4] 生成 {num_games} 局自对弈数据...")

    gen_start = time.time()
    game_data, stats = generate_parallel_games(
        n_games=num_games,
        net=net,
        device=device,
        n_workers=num_workers,
        simulations=sims_per_move,
        max_moves=max_moves,
        data_augmentation=data_augmentation,
        verbose=verbose,
        weight_path=None,  # 由 generate_parallel_games 写入临时文件
    )
    gen_time = time.time() - gen_start

    if verbose:
        w = stats['white_wins']
        b = stats['black_wins']
        d = stats['draws']
        total = w + b + d
        print(f"  生成完毕: {num_games} 局 "
              f"(白胜 {w} {100*w/total:.0f}% / "
              f"黑胜 {b} {100*b/total:.0f}% / "
              f"平局 {d} {100*d/total:.0f}%)")
        print(f"  总样本: {len(game_data)} 步")
        print(f"  耗时: {gen_time:.1f}s ({num_games/gen_time:.1f} 局/秒)")

    # ── Step 3: 训练 ───────────────────────────────────────────────────
    if verbose:
        print(f"\n[Step 3/4] 训练 {num_epochs} 个 epoch...")

    # 创建 trainer（复用 net 对象，训练在上面继续）
    trainer = Trainer(
        net=net,
        device=device,
        lr=learning_rate,
        batch_size=batch_size,
        num_workers=4,
        model_dir=model_dir,
    )

    # 加载 optimizer 状态（如果 base model 有的话）
    try:
        trainer.load_model(base_model_path)
        if verbose:
            print(f"  已加载优化器状态（从 {os.path.basename(base_model_path)}）")
    except Exception:
        if verbose:
            print(f"  未加载优化器状态（从头训练）")

    epoch_losses = []
    train_start = time.time()

    for epoch in range(1, num_epochs + 1):
        epoch_loss_start = time.time()

        avg_loss, policy_loss, value_loss = trainer.train_epoch(
            game_data, train_value=train_value
        )
        trainer.scheduler.step()

        epoch_time = time.time() - epoch_loss_start
        epoch_losses.append(avg_loss)

        lr_now = trainer.scheduler.get_last_lr()[0]
        if verbose:
            print(f"  Epoch {epoch}/{num_epochs}: "
                  f"loss={avg_loss:.4f} "
                  f"(policy={policy_loss:.4f}, value={value_loss:.4f}) "
                  f"lr={lr_now:.6f} "
                  f"[{epoch_time:.1f}s]")

    train_time = time.time() - train_start

    if verbose:
        print(f"  训练耗时: {train_time:.1f}s")
        print(f"  Loss 变化: {epoch_losses[0]:.4f} → {epoch_losses[-1]:.4f} "
              f"({'↓' if epoch_losses[-1] < epoch_losses[0] else '↑'} "
              f"{abs(epoch_losses[0] - epoch_losses[-1]):.4f})")

    # ── Step 4: 保存模型 ───────────────────────────────────────────────
    if verbose:
        print(f"\n[Step 4/4] 保存模型...")

    next_iter = base_iter + 1
    new_model_path = os.path.join(model_dir, f"model_iter_{next_iter}.pt")
    latest_path = os.path.join(model_dir, "model_latest.pt")

    # 保存本轮迭代的模型
    trainer.save_model(new_model_path)
    if verbose:
        print(f"  已保存: {os.path.basename(new_model_path)}")

    # 更新 model_latest.pt
    trainer.save_model(latest_path)
    if verbose:
        print(f"  已更新: model_latest.pt")

    total_time = time.time() - iter_start

    if verbose:
        print(f"\n  迭代 {next_iter} 完成！")
        print(f"  总耗时: {total_time:.1f}s")
        print(f"  预期剩余 ({'∞' if num_epochs == 0 else '估算'}): "
              f"{total_time * 10 / 3600:.1f}h (10轮)")

    stats.update({
        'iteration': next_iter,
        'base_iteration': base_iter,
        'final_loss': epoch_losses[-1] if epoch_losses else 0.0,
        'first_loss': epoch_losses[0] if epoch_losses else 0.0,
        'loss_delta': (epoch_losses[-1] - epoch_losses[0]) if epoch_losses else 0.0,
        'gen_time': gen_time,
        'train_time': train_time,
        'total_time': total_time,
        'samples': len(game_data),
    })

    return next_iter, epoch_losses[-1] if epoch_losses else 0.0, stats


# =============================================================================
# 多轮迭代循环
# =============================================================================

def run_training_loop(
    start_iteration: int = 0,
    num_iterations: int = 1,
    model_dir: str = "models",
    **train_kwargs,
) -> List[Dict]:
    """
    运行多轮自对弈训练循环。

    Args:
        start_iteration: 从哪个迭代开始（0 = 自动选择最新）
        num_iterations: 运行多少轮迭代
        model_dir: 模型目录
        **train_kwargs: 传递给 run_iteration 的其他参数

    Returns:
        每轮迭代的统计信息列表
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[训练循环] 设备: {device}")

    # 先查 checkpoint 的 channels，避免结构不匹配
    from src.network_pytorch import HIDDEN_CHANNELS
    dummy_net = ChessNet().to(device)
    model_path = get_latest_model_path(model_dir) if start_iteration <= 0 else get_model_path(start_iteration, model_dir)
    if os.path.exists(model_path):
        ckpt = torch.load(model_path, map_location=device)
        channels = ckpt.get('channels', HIDDEN_CHANNELS)
        del dummy_net
    else:
        channels = HIDDEN_CHANNELS
    net = ChessNet(channels=channels).to(device)
    net.eval()

    all_stats = []
    current_iter = start_iteration

    for i in range(num_iterations):
        next_iter, loss, stats = run_iteration(
            net=net,
            device=device,
            iteration=current_iter,
            model_dir=model_dir,
            **train_kwargs,
        )
        all_stats.append(stats)
        current_iter = next_iter

    return all_stats


# =============================================================================
# 主入口
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="自对弈训练迭代脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 快速验证（500 局，2 epochs）
  python train_iteration.py --games 500 --epochs 2 --sims 2000

  # 正式训练（2000 局，3 epochs）
  python train_iteration.py --games 2000 --epochs 3 --sims 4000 -w 20

  # 运行 5 轮迭代
  python train_iteration.py --games 2000 --epochs 3 --sims 4000 -w 20 -n 5

  # 从第 10 轮迭代继续训练
  python train_iteration.py --games 2000 --epochs 3 --sims 4000 -w 20 -n 5 --start-iter 10

  # 验证 PV 深度
  PYTHONPATH=. python3 test_parallel.py -w 20 -s 6400
        """
    )

    # 训练参数
    parser.add_argument('--games', '-g', type=int,
                        default=DEFAULT_CONFIG['num_games'],
                        help=f'每轮生成多少局自对弈 (默认: {DEFAULT_CONFIG["num_games"]})')
    parser.add_argument('--epochs', '-e', type=int,
                        default=DEFAULT_CONFIG['num_epochs'],
                        help=f'每轮训练几个 epoch (默认: {DEFAULT_CONFIG["num_epochs"]})')
    parser.add_argument('--sims', '-s', type=int,
                        default=DEFAULT_CONFIG['sims_per_move'],
                        help=f'每步 MCTS 模拟次数 (默认: {DEFAULT_CONFIG["sims_per_move"]})')
    parser.add_argument('--batch-size', '-b', type=int,
                        default=DEFAULT_CONFIG['batch_size'],
                        help=f'批量大小 (默认: {DEFAULT_CONFIG["batch_size"]})')
    parser.add_argument('--lr', type=float,
                        default=DEFAULT_CONFIG['learning_rate'],
                        help=f'学习率 (默认: {DEFAULT_CONFIG["learning_rate"]})')
    parser.add_argument('--workers', '-w', type=int,
                        default=DEFAULT_CONFIG['num_workers'],
                        help=f'并行 worker 数量 (默认: {DEFAULT_CONFIG["num_workers"]})')
    parser.add_argument('--max-moves', type=int,
                        default=DEFAULT_CONFIG['max_moves'],
                        help=f'每局最大步数 (默认: {DEFAULT_CONFIG["max_moves"]})')
    parser.add_argument('--no-augment', action='store_true',
                        help='禁用数据增强（镜像）')
    parser.add_argument('--no-value-head', action='store_true',
                        help='禁用 value head 训练')

    # 迭代控制
    parser.add_argument('--iterations', '-n', type=int, default=1,
                        help='运行多少轮迭代 (默认: 1)')
    parser.add_argument('--start-iter', type=int, default=0,
                        help='从哪个迭代开始 (0=自动选择最新, 默认: 0)')

    # 其他
    parser.add_argument('--model-dir', '-d', type=str, default="models",
                        help='模型目录 (默认: models)')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='减少输出')

    args = parser.parse_args()

    # 构建配置字典
    train_config = {
        'num_games': args.games,
        'sims_per_move': args.sims,
        'num_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'num_workers': args.workers,
        'max_moves': args.max_moves,
        'data_augmentation': not args.no_augment,
        'train_value': not args.no_value_head,
        'model_dir': args.model_dir,
        'verbose': not args.quiet,
    }

    print(f"\n{'='*60}")
    print("自对弈训练迭代")
    print(f"{'='*60}")
    print(f"  游戏数/轮: {args.games}")
    print(f"  Sims/步: {args.sims}")
    print(f"  Epochs/轮: {args.epochs}")
    print(f"  批量大小: {args.batch_size}")
    print(f"  学习率: {args.lr}")
    print(f"  Workers: {args.workers}")
    print(f"  迭代轮数: {args.iterations}")
    print(f"  起始迭代: {args.start_iter} ({'自动' if args.start_iter == 0 else f'第{args.start_iter}轮'})")
    print(f"  模型目录: {args.model_dir}")
    print(f"  数据增强: {'是' if train_config['data_augmentation'] else '否'}")
    print(f"  Value Head: {'是' if train_config['train_value'] else '否'}")
    print(f"{'='*60}\n")

    # 验证 CUDA
    if torch.cuda.is_available():
        print(f"[CUDA] 可用: {torch.cuda.get_device_name(0)}")
        print(f"[CUDA] 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("[CUDA] 不可用，使用 CPU（会很慢）")

    # 开始训练
    all_stats = run_training_loop(
        start_iteration=args.start_iter,
        num_iterations=args.iterations,
        **train_config,
    )

    # 汇总
    print(f"\n{'='*60}")
    print(f"训练完成！共 {len(all_stats)} 轮")
    print(f"{'='*60}")

    for stats in all_stats:
        print(f"\n迭代 {stats['iteration']}:")
        print(f"  Loss: {stats['first_loss']:.4f} → {stats['final_loss']:.4f} "
              f"(Δ {stats['loss_delta']:+.4f})")
        print(f"  样本数: {stats['samples']}")
        print(f"  生成耗时: {stats['gen_time']:.1f}s")
        print(f"  训练耗时: {stats['train_time']:.1f}s")
        print(f"  总耗时: {stats['total_time']:.1f}s")

        w = stats.get('white_wins', 0)
        b = stats.get('black_wins', 0)
        d = stats.get('draws', 0)
        total = w + b + d
        if total > 0:
            print(f"  战绩: 白{w}({100*w/total:.0f}%) / 黑{b}({100*b/total:.0f}%) / 平{d}({100*d/total:.0f}%)")

    latest = all_stats[-1] if all_stats else None
    if latest:
        print(f"\n✅ 最新模型: models/model_iter_{latest['iteration']}.pt")
        print(f"   对应 latest: models/model_latest.pt")

    # 提示验证
    print(f"\n💡 验证 PV 深度:")
    print(f"   PYTHONPATH=. python3 test_parallel.py -w 20 -s 6400")


if __name__ == "__main__":
    main()
