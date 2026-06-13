"""
Smoke test: tiny self-play training loop to confirm GPUMonitor prints/writes.

Uses 1 worker + small model + small sims to avoid OOM in this quick check.
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def main():
    import torch
    from src.network_pytorch import ChessNet
    from src.self_play import generate_parallel_games

    JSONL = os.path.join(_HERE, "metrics", "gpu_monitor_smoke.jsonl")
    if os.path.exists(JSONL):
        os.remove(JSONL)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[smoke] device={device}")
    print(f"[smoke] jsonl_path={JSONL}")
    print()

    # Use a small model (fewer channels) to keep memory low
    # Note: must match default num_blocks (8) in run_self_play_game's ChessNet reconstruction
    # (preexisting constraint, not related to GPUMonitor)
    net = ChessNet(channels=32).to(device)
    net.eval()

    t0 = time.time()
    data, stats = generate_parallel_games(
        n_games=4,
        net=net,
        device=device,
        n_workers=1,
        simulations=8,
        max_moves=10,
        data_augmentation=False,
        verbose=True,
        weight_path=None,
        gpu_monitor_every_n=1,  # sample every game
        gpu_monitor_jsonl_path=JSONL,
        gpu_monitor_sample_interval_s=0.1,
        gpu_monitor_ema_alpha=0.3,
    )
    elapsed = time.time() - t0
    print()
    print(f"[smoke] completed in {elapsed:.1f}s, samples={len(data)}, "
          f"W/B/D={stats['white_wins']}/{stats['black_wins']}/{stats['draws']}")
    print()
    print(f"[smoke] jsonl exists: {os.path.exists(JSONL)}")
    if os.path.exists(JSONL):
        with open(JSONL) as f:
            lines = f.read().splitlines()
        print(f"[smoke] jsonl lines: {len(lines)}")
        if lines:
            print(f"[smoke] last record:")
            print(lines[-1])


if __name__ == "__main__":
    main()
