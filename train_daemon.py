#!/usr/bin/env python3
"""Daemon wrapper - forks into background then execs the trainer."""
import os
import sys
import signal

# Fork once to detach from parent
pid = os.fork()
if pid != 0:
    # Parent exits
    print(f"Daemon forked, child PID: {pid}", file=sys.stderr)
    sys.exit(0)

# Child: create new session (fully detached)
os.setsid()
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.umask(0)

# Redirect stdin/stdout/stderr to /dev/null
fd_null = os.open("/dev/null", os.O_RDWR)
os.dup2(fd_null, 0)
os.dup2(fd_null, 1)  # stdout -> /dev/null (logs go to file)
os.dup2(fd_null, 2)

# Now exec the real training script
os.environ["PYTHONPATH"] = "."
os.execvp("python3", [
    "python3", "-c", f"""
import sys
sys.path.insert(0, '{os.path.dirname(os.path.abspath(__file__))}')
import torch
from src.network_pytorch import ChessNet
from src.trainer import train

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {{device}}')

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
"""
])
