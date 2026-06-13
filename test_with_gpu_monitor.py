"""
GPU 利用率监控 + 跑多组 sims 数的 entry 测试
"""
import time
import threading
import pynvml
from src.network_pytorch import ChessNet
from src.game_state import GameState
from src.self_play import SelfPlayMCTS
from src.chess_types import STARTING_FEN
import torch


# ===== GPU 监控 =====
class GPUMonitor:
    def __init__(self, sample_interval=0.05):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.interval = sample_interval
        self.samples = []
        self.running = False
        self.thread = None

    def _sample(self):
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            self.samples.append({
                'gpu_util': util.gpu,
                'mem_util': util.memory,
                'mem_used_mb': mem.used / 1024**2,
                'power_w': pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0,
            })
        except Exception as e:
            pass

    def start(self):
        self.running = True
        self.samples = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            self._sample()
            time.sleep(self.interval)

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        pynvml.nvmlShutdown()

    def report(self, label=""):
        if not self.samples:
            return
        n = len(self.samples)
        avg_gpu = sum(s['gpu_util'] for s in self.samples) / n
        max_gpu = max(s['gpu_util'] for s in self.samples)
        avg_mem = sum(s['mem_used_mb'] for s in self.samples) / n
        max_mem = max(s['mem_used_mb'] for s in self.samples)
        avg_pwr = sum(s['power_w'] for s in self.samples) / n
        max_pwr = max(s['power_w'] for s in self.samples)
        n_active = sum(1 for s in self.samples if s['gpu_util'] > 0)
        n_busy = sum(1 for s in self.samples if s['gpu_util'] > 30)
        n_full = sum(1 for s in self.samples if s['gpu_util'] > 80)
        print(f"  [{label}] 样本={n}  GPU 平均={avg_gpu:5.1f}%  峰值={max_gpu}%  "
              f"活动占比={n_active/n*100:.0f}%  繁忙(>30%)={n_busy/n*100:.0f}%  打满(>80%)={n_full/n*100:.0f}%  "
              f"显存={avg_mem:.0f}MB(峰值{max_mem:.0f}MB)  功率={avg_pwr:.0f}W(峰值{max_pwr:.0f}W)")


# ===== 主测试 =====
device = 'cuda'
print("Loading model...")
net = ChessNet().to(device)
ckpt = torch.load('models/model_iter_32.pt', map_location=device)
if isinstance(ckpt, dict) and 'net_state_dict' in ckpt:
    net.load_state_dict(ckpt['net_state_dict'])
else:
    net.load_state_dict(ckpt)
net.eval()
state = GameState(STARTING_FEN)
print(f"FEN: {state._fen}")
print()

# 测试多个 sims 数
test_sims = [100, 400, 800, 1600, 3200, 6400]

for sims in test_sims:
    mcts = SelfPlayMCTS(net, device, simulations=sims, use_tt=True)

    mon = GPUMonitor(sample_interval=0.02)
    mon.start()
    t0 = time.time()
    best_move, move_probs = mcts.search(state)
    elapsed = time.time() - t0
    mon.stop()

    value = mcts.get_equilibrium_value()
    nps = sims / elapsed if elapsed > 0 else 0
    visits = mcts.root.visit_count
    children = len(mcts.root.children)

    print(f"sims={sims:5d} | wall={elapsed:6.3f}s | NPS={nps:6.0f} sims/s | "
          f"visits={visits} | children={children} | best={state.board.move_to_uci(best_move)} | value={value:+.4f}")
    mon.report(label=f"sims={sims}")
    print()
