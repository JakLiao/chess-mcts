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
"""
国际象棋 AlphaZero 风格训练 - 主入口

用法:
    python -m entry.main_train                        # 使用默认参数开始训练
    python -m entry.main_train --iterations 100      # 指定迭代次数
    python -m entry.main_train --games 50           # 每轮自对弈局数
    python -m entry.main_train --sims 100           # MCTS 模拟次数
    python -m entry.main_train --resume             # 从最新检查点恢复
    python -m entry.main_train --test               # 测试模式 (生成少量数据)
    python -m entry.main_train --workers 16          # 并行 self-play worker 数量
"""
import argparse
import os
import torch

from src.network_pytorch import ChessNet
from src.trainer import train, Trainer


def parse_args():
    parser = argparse.ArgumentParser(description='国际象棋 AlphaZero 风格训练')
    
    # 训练参数
    parser.add_argument('--iterations', type=int, default=100,
                        help='训练迭代次数 (default: 100)')
    parser.add_argument('--games', type=int, default=100,
                        help='每次迭代自对弈的局数 (default: 100)')
    parser.add_argument('--sims', type=int, default=400,
                        help='每步的 MCTS 模拟次数 (default: 400)')
    parser.add_argument('--max-moves', type=int, default=400,
                        help='每局最大步数 (default: 400)')
    parser.add_argument('--batch-size', type=int, default=512,
                        help='训练批量大小 (default: 512)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='学习率 (default: 0.001)')
    parser.add_argument('--workers', type=int, default=16,
                        help='Self-play 并行 worker 数量 (default: 12, 0=禁用并行)')
    
    # 模型参数
    parser.add_argument('--channels', type=int, default=168,
                        help='网络中间通道数 (default: 128)')
    parser.add_argument('--blocks', type=int, default=8,
                        help='残差块数量 (default: 8)')
    
    # 预训练参数
    parser.add_argument('--pretrain', action='store_true',
                        help='启用预训练模式')
    parser.add_argument('--pretrain-data', type=str, default='data/polgar_puzzles.json',
                        help='预训练数据路径或 URL (default: data/polgar_puzzles.json)')
    parser.add_argument('--pretrain-epochs', type=int, default=5,
                        help='预训练轮数 (default: 5)')
    parser.add_argument('--pretrain-games', type=int, default=100000,
                        help='最大使用预训练数据条数 (default: 100000)')
    parser.add_argument('--pretrain-lr', type=float, default=0.0001,
                        help='预训练学习率 (default: 0.0001)')

    # 路径
    parser.add_argument('--model-dir', type=str, default='models',
                        help='模型保存目录 (default: models)')

    
    # 控制
    parser.add_argument('--resume', action='store_true',
                        help='从最新检查点恢复训练')
    parser.add_argument('--checkpoint-every', type=int, default=10,
                        help='每隔几次迭代保存检查点 (default: 10)')
    parser.add_argument('--test', action='store_true',
                        help='测试模式: 只生成少量数据验证流程')
    parser.add_argument('--device', type=str, default=None,
                        help='指定设备 (cuda/cpu), 默认自动选择')
    parser.add_argument('--verbose', action='store_true',
                        help='打印详细信息')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 选择设备
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    print("="*60)
    print("国际象棋 AlphaZero 风格训练")
    print("="*60)
    print(f"Device: {device}")
    print(f"Iterations: {args.iterations}")
    print(f"Games per iteration: {args.games}")
    print(f"MCTS simulations: {args.sims}")
    print(f"Max moves per game: {args.max_moves}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Network: {args.blocks} residual blocks, {args.channels} channels")
    print("="*60)
    
    # 创建模型目录
    os.makedirs(args.model_dir, exist_ok=True)
    
    # 初始化网络
    net = ChessNet(channels=args.channels, num_blocks=args.blocks)
    net = net.to(device)
    
    # 计算参数量
    num_params = sum(p.numel() for p in net.parameters())
    print(f"\nNetwork parameters: {num_params:,}")
    
    # 从检查点恢复
    if args.resume:
        checkpoint_path = os.path.join(args.model_dir, "model_latest.pt")
        if os.path.exists(checkpoint_path):
            print(f"\nResuming from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            net.load_state_dict(checkpoint['net_state_dict'])
            print("Checkpoint loaded!")
        else:
            print(f"Warning: No checkpoint found at {checkpoint_path}, starting fresh")
    
    # 测试模式
    if args.test:
        print("\n" + "="*60)
        print("测试模式: 生成少量数据验证流程")
        print("="*60)
        
        # 优先使用并行 self-play（--workers=0 禁用）
        if args.workers > 0:
            from src.self_play import generate_parallel_games
            print(f"\nGenerating 5 test games with {args.sims} simulations "
                  f"using {args.workers} workers...")
            game_data, stats = generate_parallel_games(
                n_games=5,
                net=net,
                device=device,
                n_workers=args.workers,
                simulations=args.sims,
                max_moves=50,
                verbose=True
            )
        else:
            from src.self_play import generate_self_play_data
            print(f"\nGenerating 5 test games with {args.sims} simulations (serial)...")
            game_data, stats = generate_self_play_data(
                net=net,
                device=device,
                num_games=5,
                simulations=args.sims,
                max_moves=50,
                verbose=True
            )
        
        print(f"\n测试结果:")
        print(f"  生成样本数: {len(game_data)}")
        print(f"  白胜: {stats['white_wins']}, 黑胜: {stats['black_wins']}, 和棋: {stats['draws']}")
        
        if game_data:
            sample = game_data[0]
            print(f"\n  样本示例:")
            print(f"    State shape: {sample['state'].shape}")
            print(f"    Policy shape: {sample['policy'].shape}")
            print(f"    Value: {sample['value']}")
            
        print("\n测试完成!")
        return
    
    # 预训练阶段
    if args.pretrain:
        print("\n" + "="*60)
        print("预训练阶段: 监督学习")
        print("="*60)

        from src.pretrain_data import (
            load_polgar_puzzles,
            generate_training_samples,
            ensure_puzzle_data,
            print_statistics,
        )

        # 确保数据可用
        data_path = args.pretrain_data
        if not args.pretrain_data.startswith('http://') and not args.pretrain_data.startswith('https://'):
            if not os.path.exists(args.pretrain_data):
                print(f"[pretrain] Data not found at {args.pretrain_data}, attempting auto-download...")
                if not ensure_puzzle_data():
                    print("[pretrain] ERROR: Could not obtain pretrain data. Exiting.")
                    return
                data_path = "data/polgar_puzzles.json"

        # 加载习题数据
        print(f"\n[pretrain] Loading puzzles from: {data_path}")
        try:
            puzzles = load_polgar_puzzles(data_path, max_puzzles=args.pretrain_games)
            print(f"[pretrain] Loaded {len(puzzles)} puzzles")
        except Exception as e:
            print(f"[pretrain] ERROR loading puzzles: {e}")
            print("[pretrain] Falling back to auto-download...")
            if ensure_puzzle_data():
                puzzles = load_polgar_puzzles("data/polgar_puzzles.json", max_puzzles=args.pretrain_games)
                print(f"[pretrain] Loaded {len(puzzles)} puzzles from fallback")
            else:
                print("[pretrain] ERROR: No data available. Exiting.")
                return

        if not puzzles:
            print("[pretrain] ERROR: No puzzles loaded. Exiting.")
            return

        # 生成训练样本 (用当前网络推理 policy 分布)
        print(f"\n[pretrain] Generating training samples with current network...")
        try:
            supervised_data = generate_training_samples(
                puzzle_samples=puzzles,
                net=net,
                device=device,
                batch_size=args.batch_size,
                mirror_augment=True,
            )
            print(f"[pretrain] Generated {len(supervised_data)} training samples")
            print_statistics(supervised_data)
        except Exception as e:
            print(f"[pretrain] ERROR generating samples: {e}")
            import traceback
            traceback.print_exc()
            return

        if not supervised_data:
            print("[pretrain] ERROR: No training samples generated. Exiting.")
            return

        # 执行预训练
        pretrain_trainer = Trainer(net, device, lr=args.lr, batch_size=args.batch_size, model_dir=args.model_dir)
        print(f"\n[pretrain] Starting {args.pretrain_epochs} epochs with LR={args.pretrain_lr}...")
        try:
            pretrain_trainer.pretrain_from_supervised_data(
                supervised_data=supervised_data,
                epochs=args.pretrain_epochs,
                lr=args.pretrain_lr,
                verbose=True,
            )
        except Exception as e:
            print(f"[pretrain] ERROR during pretrain: {e}")
            import traceback
            traceback.print_exc()
            return

        # 保存预训练后的模型
        pretrain_path = os.path.join(args.model_dir, "model_pretrain.pt")
        pretrain_trainer.save_model(pretrain_path)
        print(f"[pretrain] Saved pretrain model to: {pretrain_path}")
        print("="*60)
        print("预训练完成! 接下来进入自对弈训练...")
        print("="*60 + "\n")

    # 开始训练
    print("\n开始训练...")
    print("按 Ctrl+C 可以中断训练，训练进度会保存在 checkpoints 中")
    print("-"*60)
    
    try:
        train(
            net=net,
            device=device,
            iterations=args.iterations,
            games_per_iteration=args.games,
            simulations_per_move=args.sims,
            max_moves_per_game=args.max_moves,
            lr=args.lr,
            batch_size=args.batch_size,
            model_dir=args.model_dir,
            checkpoint_every=args.checkpoint_every,
            verbose=args.verbose,
            n_workers=args.workers
        )
        
        print("\n" + "="*60)
        print("训练完成!")
        print("="*60)
        print(f"模型保存在: {args.model_dir}/")
        print(f"  - model_latest.pt  (最新)")
        print(f"  - model_best.pt    (最佳)")
        
    except KeyboardInterrupt:
        print("\n\n训练被中断")
        print("进度已保存，可以下次运行 --resume 继续训练")


if __name__ == "__main__":
    main()
