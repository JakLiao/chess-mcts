#!/usr/bin/env python3
"""True daemon launcher - uses multiprocessing spawn which creates a truly new process."""
import multiprocessing as mp
import sys
import os

def trainer_worker():
    """Worker function that runs in a separate process."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.environ['PYTHONPATH'] = os.path.dirname(os.path.abspath(__file__))
    
    import torch
    from src.network_pytorch import ChessNet
    from src.trainer import train
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[launcher] Device: {device}")
    
    net = ChessNet().to(device)
    train(
        net=net,
        device=device,
        iterations=200,
        games_per_iteration=50,
        simulations_per_move=400,
        n_workers=16,
        verbose=True
    )

if __name__ == '__main__':
    # Spawn a completely new process (not fork)
    ctx = mp.get_context('spawn')
    p = ctx.Process(target=trainer_worker, daemon=False)
    p.start()
    print(f"[launcher] Training started as PID {p.pid}")
    print(f"[launcher] This launcher will exit, training continues independently.")
    p.join()
