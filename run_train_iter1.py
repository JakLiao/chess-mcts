#!/usr/bin/env python3
"""从 Iteration 1 开始训练（pretrain 已完成）"""
import sys, os
sys.path.insert(0, '/home/xiaoduo/.openclaw/workspace-coding/chess-mcts-prototype')

from src.trainer import train
from src.network_pytorch import ChessNet
import torch


def main():
    device = torch.device('cuda')
    net = ChessNet().to(device)

    model_dir = 'models'
    print(f'pretrain.pt exists: {os.path.exists(os.path.join(model_dir, "model_pretrain.pt"))}')
    print(f'Starting self-play from Iteration 1...')

    # num_workers=0 避免 DataLoader fork/spawn 问题
    train(net, device,
          iterations=10,
          games_per_iteration=64,
          simulations_per_move=400,
          max_moves_per_game=256,
          lr=0.001,
          batch_size=256,
          model_dir=model_dir,
          checkpoint='auto',
          n_workers=0,        # 串行，避免 DataLoader 多进程问题
          verbose=True)


if __name__ == '__main__':
    main()
