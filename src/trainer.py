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
训练器 - AlphaZero 风格训练循环

训练流程:
1. 自对弈生成数据
2. 训练网络
3. 评估并保存最佳模型
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import time
import math
from typing import List, Dict, Tuple, Optional

from src.network_pytorch import ChessNet, NUM_MOVES
from src.self_play import generate_self_play_data
from src.self_play import generate_parallel_games


class ChessDataset(Dataset):
    """训练数据集"""

    def __init__(self, game_data: List[Dict]):
        self.game_data = game_data

    def __len__(self) -> int:
        return len(self.game_data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.game_data[idx]

        state = torch.from_numpy(sample['state'])  # [18, 8, 8]
        policy = torch.from_numpy(sample['policy'])  # [num_moves]
        value = torch.tensor([sample['value']], dtype=torch.float32)  # [1]

        return state, policy, value


class Trainer:
    """
    AlphaZero 风格训练器
    """

    def __init__(
        self,
        net: ChessNet,
        device: torch.device,
        lr: float = 0.001,
        batch_size: int = 256,
        num_workers: int = 4,
        model_dir: str = "models",
        total_iterations: int = 100,
    ):
        self.net = net
        self.device = device
        self.lr = lr
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.model_dir = model_dir
        self.total_iterations = total_iterations

        # 优化器
        self.optimizer = optim.Adam(net.parameters(), lr=lr)

        # 学习率调度: Cosine annealing with warmup (3 iterations)
        # ⚠️ 历史 bug：曾硬编码 total=100，导致 30 iter 训练 LR 实际只衰减到 82.7%
        # 修复：按真实 iterations 归一化，确保末轮 LR 落到 0
        warmup_iters = 3
        def lr_lambda(epoch):
            if epoch < warmup_iters:
                return (epoch + 1) / warmup_iters
            else:
                progress = (epoch - warmup_iters) / max(1, total_iterations - warmup_iters)
                return 0.5 * (1 + math.cos(math.pi * progress))
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

        # 创建模型目录
        os.makedirs(model_dir, exist_ok=True)

        # 最佳模型
        self.best_loss = float('inf')

    def train_step(self, states: torch.Tensor, target_policies: torch.Tensor,
                   target_values: torch.Tensor, train_value: bool = True) -> Tuple[float, float, float]:
        """
        单个训练步骤

        Args:
            states: [batch, 18, 8, 8]
            target_policies: [batch, num_moves]
            target_values: [batch, 1]
            train_value: 是否训练 value head (pretrain 时关闭)

        Returns:
            (total_loss, policy_loss, value_loss)
        """
        self.net.train()

        states = states.to(self.device)
        target_policies = target_policies.to(self.device)
        target_values = target_values.to(self.device)

        # 前向传播
        pred_policies, pred_values = self.net(states)

        # 策略损失 (交叉熵)
        policy_loss = -torch.sum(target_policies * torch.log(pred_policies + 1e-8)) / states.size(0)

        # 价值损失 (MSE) with Label Smoothing
        # Label smoothing: 1.0 → 0.95, -1.0 → -0.95, 0.0 → 0.05
        # FIX: pretrain 阶段关闭 value head 训练,避免最终赛果噪声干扰
        if train_value:
            # 修复 label smoothing 不对称 bug:
            # 旧代码 .clamp(min=0) 导致负值时 sign(-1)=-1 → clamp(-1,0)=0 → 只对正样本生效
            # 新代码直接用 sign(),正样本→+0.05,负样本→-0.05,对称分布
            smoothed_target = target_values * 0.9 + 0.05 * torch.sign(target_values)
            value_loss = torch.mean((pred_values - smoothed_target) ** 2)
        else:
            value_loss = torch.tensor(0.0, device=pred_values.device)

        # 总损失
        total_loss = policy_loss + value_loss

        # 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)

        self.optimizer.step()

        return total_loss.detach().item(), policy_loss.detach().item(), value_loss.detach().item()

    def train_epoch(self, game_data: List[Dict], train_value: bool = True) -> Tuple[float, float, float]:
        """
        训练一个 epoch
        """
        dataset = ChessDataset(game_data)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )

        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        for states, target_policies, target_values in dataloader:
            loss, policy_loss, value_loss = self.train_step(
                states, target_policies, target_values, train_value=train_value
            )
            total_loss += loss
            total_policy_loss += policy_loss
            total_value_loss += value_loss
            num_batches += 1

        avg_loss = total_loss / num_batches
        avg_policy_loss = total_policy_loss / num_batches
        avg_value_loss = total_value_loss / num_batches

        return avg_loss, avg_policy_loss, avg_value_loss

    def pretrain_from_supervised_data(
        self,
        supervised_data: List[Dict],
        epochs: int = 5,
        lr: Optional[float] = None,
        verbose: bool = True
    ) -> Tuple[float, float, float]:
        """
        监督学习预训练

        与自对弈训练不同,这里直接用专家着法作为 policy 目标,
        而不是 MCTS 搜索结果。

        监督数据格式 (与 generate_training_samples 输出相同):
            {
                'state': np.ndarray,  # [18, 8, 8]
                'policy': np.ndarray,  # [num_moves] 专家着法的 one-hot
                'value': float,       # +1.0/-1.0/0.0
            }

        Args:
            supervised_data: 监督学习样本列表
            epochs: 预训练轮数
            lr: 学习率 (None = 使用当前 lr)
            verbose: 是否打印详细信息

        Returns:
            (final_loss, final_policy_loss, final_value_loss)
        """
        if not supervised_data:
            if verbose:
                print("[pretrain] No supervised data provided, skipping pretrain")
            return 0.0, 0.0, 0.0

        # 临时提高学习率 (如果指定)
        original_lr = None
        if lr is not None:
            original_lr = self.optimizer.param_groups[0]['lr']
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

        if verbose:
            print(f"\n[pretrain] Starting supervised pretraining")
            print(f"  Samples: {len(supervised_data)}")
            print(f"  Epochs: {epochs}")
            print(f"  Batch size: {self.batch_size}")
            print(f"  LR: {lr if lr is not None else self.lr}")

        best_loss = float('inf')
        final_loss = 0.0
        final_policy_loss = 0.0
        final_value_loss = 0.0

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()

            avg_loss, policy_loss, value_loss = self.train_epoch(supervised_data, train_value=False)

            epoch_time = time.time() - epoch_start

            if verbose:
                print(f"  Epoch {epoch}/{epochs}: "
                      f"loss={avg_loss:.4f} "
                      f"(policy={policy_loss:.4f}, value={value_loss:.4f}) "
                      f"[{epoch_time:.1f}s]")

            final_loss = avg_loss
            final_policy_loss = policy_loss
            final_value_loss = value_loss

            if avg_loss < best_loss:
                best_loss = avg_loss

        # 恢复学习率
        if original_lr is not None:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = original_lr

        if verbose:
            print(f"[pretrain] Completed. Best loss: {best_loss:.4f}")

        # 保存预训练模型
        pretrain_path = os.path.join(self.model_dir, "model_pretrain.pt")
        self.save_model(pretrain_path)
        if verbose:
            print(f"  Saved pretrain model to {pretrain_path}")

        return final_loss, final_policy_loss, final_value_loss

    def save_model(self, path: str):
        """保存模型"""
        # 从 state_dict 反推 channels(input_conv 输出通道数)
        channels = self.net.state_dict()['input_conv.conv.weight'].shape[0]
        torch.save({
            'net_state_dict': self.net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'channels': channels,
        }, path)

    def load_model(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.net.load_state_dict(checkpoint['net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_loss = checkpoint.get('best_loss', float('inf'))


def train(
    net: ChessNet,
    device: torch.device,
    iterations: int = 100,
    games_per_iteration: int = 100,
    simulations_per_move: int = 800,
    max_moves_per_game: int = 400,
    lr: float = 0.001,
    batch_size: int = 256,
    model_dir: str = "models",
    checkpoint: str = None,  # None=无恢复, "auto"=自动选择, path=指定checkpoint
    checkpoint_every: int = 10,
    verbose: bool = True,
    n_workers: int = 8
) -> ChessNet:
    """
    主训练循环

    Args:
        net: 神经网络
        device: CUDA 设备
        iterations: 训练迭代次数
        games_per_iteration: 每次迭代自对弈的局数
        simulations_per_move: 每步的 MCTS 模拟次数
        max_moves_per_game: 每局最大步数
        lr: 学习率
        batch_size: 批量大小
        model_dir: 模型保存目录
        checkpoint_every: 每隔几次迭代保存检查点
        verbose: 是否打印详细信息

    Returns:
        训练好的网络
    """
    trainer = Trainer(
        net, device, lr=lr, batch_size=batch_size, model_dir=model_dir,
        total_iterations=iterations,
    )

    # ── checkpoint 恢复逻辑 ──────────────────────────────────────────
    resume_from = None
    start_iteration = 1

    if checkpoint == "auto":
        # 自动选择:优先最新的 iter 模型,其次 pretrain
        import glob
        iter_models = sorted(glob.glob(os.path.join(model_dir, "model_iter_*.pt")))
        if iter_models:
            resume_from = iter_models[-1]
        elif os.path.exists(os.path.join(model_dir, "model_pretrain.pt")):
            resume_from = os.path.join(model_dir, "model_pretrain.pt")
    elif checkpoint and os.path.exists(checkpoint):
        resume_from = checkpoint

    if resume_from:
        trainer.load_model(resume_from)
        fname = os.path.basename(resume_from)
        if fname.startswith("model_iter_"):
            try:
                # model_iter_N.pt: 第 N 次迭代保存的检查点
                # start_iteration = N:下次从第 N 次迭代开始(重新跑)
                # 配合 "已完成则跳过" 的保存逻辑:iter N 保存 → 下次从 N 开始 → 如果 N 已存在则不覆盖
                start_iteration = int(fname.replace("model_iter_", "").replace(".pt", ""))
            except:
                start_iteration = 1
        if verbose:
            print(f"\n[Resume] Loaded checkpoint: {resume_from}")
            print(f"[Resume] Starting from iteration {start_iteration}")
    # ── 预训练(仅需要时运行)────────────────────────────────
    pretrain_path = os.path.join(model_dir, "model_pretrain.pt")
    # 只有 start_iteration==1 且 model_pretrain.pt 不存在时才跑预训练
    # 如果有 model_pretrain.pt(resume 或手动复制),直接跳过预训练
    if start_iteration == 1 and not os.path.exists(pretrain_path):
        broadcast_files = [
            "/mnt/f/chess_data/lichess_db_broadcast_2026-03.pgn.zst",
            "/mnt/f/chess_data/lichess_db_broadcast_2026-02.pgn.zst",
            "/mnt/f/chess_data/lichess_db_broadcast_2026-01.pgn.zst",
        ]
        available_broadcast = [f for f in broadcast_files if os.path.exists(f)]

        pgn_path = "/mnt/f/chess_data/lichess_games.pgn"
        use_broadcast = len(available_broadcast) > 0

        if use_broadcast:
            print(f"\n[0/3] Loading supervised data from {len(available_broadcast)} Broadcast file(s)...")
            from src.pretrain_data import load_broadcast_pgn
            all_supervised = []
            for bf in available_broadcast:
                print(f"  Loading {os.path.basename(bf)}...")
                data = load_broadcast_pgn(bf, max_games=50000, min_elo=2000, max_moves_per_game=40)
                print(f"    -> {len(data)} samples")
                all_supervised.extend(data)
            supervised_data = all_supervised
            original_count = len(supervised_data)
            supervised_data = [s for s in supervised_data if s['value'] != 0.0]
            print(f"  Total: {len(supervised_data)} supervised samples ({original_count - len(supervised_data)} draw samples filtered)")
            print(f"  Pretraining (15 epochs)...")
            trainer.pretrain_from_supervised_data(supervised_data, epochs=15, lr=0.002, verbose=True)
        elif os.path.exists(pgn_path):
            print(f"\n[0/3] Loading supervised data from {pgn_path}...")
            from src.pretrain_data import load_pgn_games
            supervised_data = load_pgn_games(pgn_path, max_games=10000, max_moves_per_game=20)
            original_count = len(supervised_data)
            supervised_data = [s for s in supervised_data if s['value'] != 0.0]
            print(f"  Loaded {len(supervised_data)} samples ({original_count - len(supervised_data)} draw samples filtered)")
            print(f"  Pretraining (15 epochs)...")
            trainer.pretrain_from_supervised_data(supervised_data, epochs=15, lr=0.002, verbose=True)
        else:
            print(f"\n[0/3] No supervised data found, skipping pretrain")
    else:
        if start_iteration == 1 and os.path.exists(pretrain_path):
            if verbose:
                print(f"\n[Resume] Skipping pretrain (model_pretrain.pt found) - starting self-play from iteration 1")
        elif verbose:
            print(f"\n[Resume] Skipping pretrain - starting self-play from iteration {start_iteration}")

    for iteration in range(start_iteration, iterations + 1):
        iter_start = time.time()

        if verbose:
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}/{iterations}")
            print(f"{'='*60}")

        # 1. 自对弈生成数据
        if verbose:
            worker_desc = f"{n_workers} workers" if n_workers > 0 else "serial"
            print(f"\n[1/3] Self-play ({games_per_iteration} games, {simulations_per_move} sims/move, {worker_desc})...")

        if n_workers > 0:
            game_data, stats = generate_parallel_games(
                n_games=games_per_iteration,
                net=net,
                device=device,
                n_workers=n_workers,
                simulations=simulations_per_move,
                max_moves=max_moves_per_game,
                verbose=verbose
            )
        else:
            game_data, stats = generate_self_play_data(
                net=net,
                device=device,
                num_games=games_per_iteration,
                simulations=simulations_per_move,
                max_moves=max_moves_per_game,
                verbose=verbose
            )

        if verbose:
            print(f"  Games: {stats['total_games']}, "
                  f"White: {stats['white_wins']}, "
                  f"Black: {stats['black_wins']}, "
                  f"Draws: {stats['draws']}")
            print(f"  Total samples: {len(game_data)}")

        # 2. 训练网络
        if verbose:
            print(f"\n[2/3] Training ({len(game_data)} samples, batch_size={batch_size})...")

        train_start = time.time()
        avg_loss, policy_loss, value_loss = trainer.train_epoch(game_data)
        trainer.scheduler.step()

        if verbose:
            print(f"  Loss: {avg_loss:.4f} (policy: {policy_loss:.4f}, value: {value_loss:.4f})")
            print(f"  LR: {trainer.scheduler.get_last_lr()[0]:.6f}")
            print(f"  Time: {time.time() - train_start:.1f}s")

        # 3. 保存模型
        if verbose:
            print(f"\n[3/3] Saving model...")

        model_path = os.path.join(model_dir, f"model_iter_{iteration}.pt")
        trainer.save_model(model_path)

        # 保存最新模型
        latest_path = os.path.join(model_dir, "model_latest.pt")
        trainer.save_model(latest_path)

        # 保存最佳模型
        if avg_loss < trainer.best_loss:
            trainer.best_loss = avg_loss
            best_path = os.path.join(model_dir, "model_best.pt")
            trainer.save_model(best_path)
            if verbose:
                print(f"  Saved best model (loss: {avg_loss:.4f})")
        else:
            if verbose:
                print(f"  Skipped (loss: {avg_loss:.4f} >= best: {trainer.best_loss:.4f})")

        iter_time = time.time() - iter_start
        if verbose:
            print(f"\nIteration time: {iter_time:.1f}s")
            print(f"Estimated remaining: {iter_time * (iterations - iteration) / 3600:.1f} hours")

    return net


if __name__ == "__main__":
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 测试训练
    net = ChessNet().to(device)

    # 生成少量测试数据
    print("\nGenerating test data...")
    game_data, stats = generate_self_play_data(
        net, device, num_games=2, simulations=20, max_moves=20, verbose=False
    )
    print(f"Generated {len(game_data)} samples")

    # 测试训练步骤
    print("\nTesting training step...")
    trainer = Trainer(net, device)

    states = torch.randn(32, 18, 8, 8).to(device)
    policies = torch.rand(32, NUM_MOVES).to(device)
    policies = policies / policies.sum(dim=1, keepdim=True)
    values = torch.randn(32, 1).to(device)

    loss, p_loss, v_loss = trainer.train_step(states, policies, values)
    print(f"  Loss: {loss:.4f}, Policy: {p_loss:.4f}, Value: {v_loss:.4f}")

    print("\nTest passed!")
