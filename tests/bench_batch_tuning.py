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
Benchmark: max_batch_size × EVAL_THRESHOLD 调优矩阵

目标: 在 RTX 5070 Ti 16GB 上找 Pareto 最优凑批配置

网格:
- max_batch_size ∈ {32, 64, 96, 128, 192}
- EVAL_THRESHOLD ∈ {32, 48, 64, 96, 128}
- sims ∈ {200, 800, 6400}

每个组合: warmup 1 次 + 测量 3 次（取中位数）

测: wall time, NPS, GPU util (pynvml 50ms 采样), VRAM peak (torch.cuda)

输出:
- tests/batch_tuning_results.json
- tests/batch_tuning_results.md

用法:
    cd /home/xiaoduo/.openclaw/workspace-coding/chess-mcts-prototype/
    source venv/bin/activate
    python tests/bench_batch_tuning.py
"""
import sys
import os
import time
import json
import statistics
import threading
import warnings
from pathlib import Path

# pynvml 在新版 nvidia_ml_py 里已弃用
warnings.filterwarnings('ignore', category=FutureWarning, module='pynvml')

# 保证从项目根跑
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import pynvml
from src.network_pytorch import ChessNet
from src.game_state import GameState
from src.chess_types import STARTING_FEN
from src.self_play import SelfPlayMCTS
import src.self_play as sp


# ====== GPU 监控（pynvml 后台线程采样） ======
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
            self.samples.append({'gpu_util': util.gpu})
        except Exception:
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
            self.thread.join(timeout=2.0)

    def avg_gpu_util(self):
        if not self.samples:
            return 0.0
        return sum(s['gpu_util'] for s in self.samples) / len(self.samples)


def run_one_search(net, sims, mbs, eth):
    """
    跑一次 search()，monkey-patch 模块常量来切换配置。
    返回 (wall, nps, gpu_avg, vram_peak_mb)
    """
    sp.DEFAULT_MAX_BATCH_SIZE = mbs
    sp.DEFAULT_EVAL_THRESHOLD = eth

    mcts = SelfPlayMCTS(net, 'cuda', simulations=sims, use_tt=False)
    state = GameState(STARTING_FEN)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    mon = GPUMonitor(sample_interval=0.02)
    mon.start()
    t0 = time.time()
    mcts.search(state, temperature=0.0)
    wall = time.time() - t0
    mon.stop()

    nps = sims / wall if wall > 0 else 0
    gpu_avg = mon.avg_gpu_util()
    vram_peak_mb = torch.cuda.max_memory_allocated() / 1024**2

    return wall, nps, gpu_avg, vram_peak_mb


def bench_cell(net, sims, mbs, eth, warmup=1, runs=3):
    """一个网格点: warmup + 多跑取中位数"""
    for _ in range(warmup):
        run_one_search(net, sims, mbs, eth)

    walls, npss, gpuis, vrams = [], [], [], []
    for _ in range(runs):
        wall, nps, gpu, vram = run_one_search(net, sims, mbs, eth)
        walls.append(wall)
        npss.append(nps)
        gpuis.append(gpu)
        vrams.append(vram)

    return {
        'wall_med': statistics.median(walls),
        'wall_min': min(walls),
        'wall_max': max(walls),
        'nps_med': statistics.median(npss),
        'gpu_avg': statistics.median(gpuis),
        'vram_peak_mb': max(vrams),
    }


def main():
    print("=" * 80)
    print("BATCH TUNING BENCHMARK  (max_batch_size × EVAL_THRESHOLD)")
    print("=" * 80)

    device = 'cuda'
    gpu_name = torch.cuda.get_device_name(0)
    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name}  ({vram_total_gb:.2f} GB)")

    # 加载模型
    model_path = PROJECT_ROOT / 'models' / 'model_iter_34.pt'
    print(f"Loading model: {model_path}")
    ckpt = torch.load(str(model_path), map_location=device)
    channels = ckpt.get('channels', 192)
    net = ChessNet(channels=channels).to(device)
    net.load_state_dict(ckpt['net_state_dict'])
    net.eval()
    print(f"Model loaded (channels={channels})")
    print()

    # 网格（按任务定义）
    MBS_VALUES = [32, 64, 96, 128, 192]
    ETH_VALUES = [32, 48, 64, 96, 128]
    SIMS_VALUES = [200, 800, 6400]

    results = []
    total_cells = len(MBS_VALUES) * len(ETH_VALUES) * len(SIMS_VALUES)
    cell_idx = 0
    t_start = time.time()

    for sims in SIMS_VALUES:
        for mbs in MBS_VALUES:
            for eth in ETH_VALUES:
                cell_idx += 1
                tag = f"[{cell_idx:3d}/{total_cells}] sims={sims:5d} mbs={mbs:3d} eth={eth:3d}"
                print(f"{tag} ...", end=' ', flush=True)
                r = bench_cell(net, sims, mbs, eth, warmup=1, runs=3)
                r['sims'] = sims
                r['mbs'] = mbs
                r['eth'] = eth
                results.append(r)
                print(f"wall_med={r['wall_med']:.3f}s nps={r['nps_med']:6.0f} "
                      f"gpu={r['gpu_avg']:5.1f}% vram={r['vram_peak_mb']:7.1f}MB")

    elapsed = time.time() - t_start
    print(f"\nDone. Total wall: {elapsed:.1f}s")

    # 写 JSON
    out_dir = PROJECT_ROOT / 'tests'
    json_path = out_dir / 'batch_tuning_results.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"JSON: {json_path}")

    # 写 Markdown
    md_path = out_dir / 'batch_tuning_results.md'
    with open(md_path, 'w') as f:
        f.write("# Batch Size & EVAL_THRESHOLD 调优结果\n\n")
        f.write(f"**日期**: 2026-06-12\n\n")
        f.write(f"**GPU**: {gpu_name} ({vram_total_gb:.2f} GB)\n\n")
        f.write(f"**模型**: model_iter_34.pt (channels={channels})\n\n")
        f.write(f"**Transposition Table**: 关闭 (避免 cache 干扰)\n\n")
        f.write(f"**测量方法**: warmup 1 次 + 测量 3 次取中位数\n\n")
        f.write(f"**网格**: max_batch_size × EVAL_THRESHOLD × sims\n")
        f.write(f"- max_batch_size ∈ {MBS_VALUES}\n")
        f.write(f"- EVAL_THRESHOLD ∈ {ETH_VALUES}\n")
        f.write(f"- sims ∈ {SIMS_VALUES}\n")
        f.write(f"**总耗时**: {elapsed:.1f}s\n\n")
        f.write(f"**Baseline** (mbs=64, eth=64, sims=800): 0.89s (来自 _projects/chess-mcts-entry-optimization.md)\n\n")
        f.write("---\n\n")

        for sims in SIMS_VALUES:
            f.write(f"## sims={sims}\n\n")
            f.write("| max_batch_size | EVAL_THRESHOLD | wall_med (s) | wall_min (s) | NPS (sims/s) | GPU util (%) | VRAM peak (MB) |\n")
            f.write("|---:|---:|---:|---:|---:|---:|---:|\n")
            sub = sorted([x for x in results if x['sims'] == sims], key=lambda x: x['wall_med'])
            for r in sub:
                f.write(f"| {r['mbs']} | {r['eth']} | {r['wall_med']:.3f} | {r['wall_min']:.3f} | {r['nps_med']:.0f} | {r['gpu_avg']:.1f} | {r['vram_peak_mb']:.1f} |\n")
            f.write("\n")

    print(f"MD:   {md_path}")


if __name__ == '__main__':
    main()
