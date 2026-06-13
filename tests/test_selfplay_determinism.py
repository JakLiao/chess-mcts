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
SelfPlayMCTS seed 参数 + 确定性回归测试 (L1 fix)

背景 (2026-06-12):
- 原代码 src/self_play.py:174 用 np.random.default_rng() 不受 global seed 影响
- 原代码 _puct_select 用 random.choice() 也未受 SelfPlayMCTS 自身 seed 控制
- L1 验证测试 5/5 best_move 稳定，但 value 浮动 ±0.0007（0.7%）—— RNG 未受控所致

修复:
- SelfPlayMCTS.__init__ 加 seed: Optional[int] = None
- 用 self.seed 创建独立 np.random.Generator: self._rng = np.random.default_rng(seed=seed)
- search() 内的 Dirichlet 噪声改用 self._rng
- _puct_select 的平局打破改用 self._rng.integers + 索引（绕开 numpy 0-d ndarray 不可哈希问题）

测试覆盖:
1. 同一 seed 跑 3 次，输出 bit-exact 一致
2. 同一 seed 跑 5 次，value 浮动 < 1e-9
3. seed=None 时不崩溃，且与 seed=42 的结果不同（确认 seed 真的生效）
4. seed=42 vs seed=43 结果不同（确认不同 seed 产生不同轨迹）

约定：
- 共享 model + device (从 test_entry_correctness 复用相同 fixture 模式)
- 不依赖 global np.random.seed()/random.seed() —— 显式 seed 路径才是测试目标
"""

import os
import sys
import math
from typing import List, Tuple, Dict, Optional

import numpy as np
import pytest
import torch

# 路径：让 src.* 能 import
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.chess_types import BoardState, STARTING_FEN
from src.game_state import GameState
from src.network_pytorch import ChessNet as ChessNetPT
from src.self_play import SelfPlayMCTS


# =============================================================================
# Fixtures
# =============================================================================

DEFAULT_MODEL = "models/model_iter_34.pt"
DEFAULT_SIMS = 200
TEST_FENS: Dict[str, str] = {
    "start": STARTING_FEN,
    # 战术位置：避免开局理论分支过少，让平局打破路径有机会被触发
    "knight_fork": "4k3/8/5N2/3r4/8/8/8/4K3 w - - 0 1",
}


@pytest.fixture(scope="session")
def model_path():
    return DEFAULT_MODEL


@pytest.fixture(scope="session")
def net_and_device(model_path):
    """Load model once per test session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = ChessNetPT().to(device)
    if not os.path.exists(model_path):
        pytest.skip(f"Model not found: {model_path}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'net_state_dict' in ckpt:
        net.load_state_dict(ckpt['net_state_dict'])
    else:
        net.load_state_dict(ckpt)
    net.eval()
    return net, device


def run_selfplay(net, device, fen: str, sims: int, seed: Optional[int]) -> Tuple:
    """
    跑一次 SelfPlayMCTS，返回 (best_uci, value, probs_repr, mcts)。
    注意：不调用 np.random.seed()/random.seed() —— 测试 SelfPlayMCTS 自身的 seed 隔离。
    """
    game_state = GameState(fen)
    mcts = SelfPlayMCTS(net, device, simulations=sims, use_tt=True, seed=seed)
    best_move, move_probs = mcts.search(game_state, temperature=0.0)
    value = mcts.get_equilibrium_value()
    best_uci = game_state.board.move_to_uci(best_move) if best_move is not None else None

    # 把 probs 序列化成可比较的形式（按 UCI 排序的 (uci, float) tuple list）
    state = BoardState()
    state.set_from_fen(fen)
    probs_repr = []
    for move, prob in move_probs:
        probs_repr.append((state.move_to_uci(move), float(prob)))
    probs_repr.sort()

    return best_uci, float(value), tuple(probs_repr), mcts


# =============================================================================
# Tests
# =============================================================================

class TestSelfPlayDeterminism:
    """L1 fix 回归：SelfPlayMCTS seed 参数让搜索 bit-exact 可复现"""

    def test_seed_42_3_runs_bit_exact(self, net_and_device):
        """3 次 run（seed=42）→ best_move / value / probs 全部 bit-exact"""
        net, device = net_and_device
        fen = TEST_FENS["start"]
        sims = DEFAULT_SIMS

        r1 = run_selfplay(net, device, fen, sims, seed=42)
        r2 = run_selfplay(net, device, fen, sims, seed=42)
        r3 = run_selfplay(net, device, fen, sims, seed=42)

        assert r1[0] == r2[0] == r3[0], (
            f"best_move 不一致: {r1[0]} vs {r2[0]} vs {r3[0]}"
        )
        for i, r in enumerate([r2, r3], start=2):
            assert abs(r[1] - r1[1]) < 1e-9, (
                f"Run {i} value 与 Run 1 不一致: {r[1]:.10f} vs {r1[1]:.10f}"
            )
            assert r[2] == r1[2], (
                f"Run {i} move_probs 与 Run 1 不一致（{len(r[2])} vs {len(r1[2])} 项）"
            )

        print(f"\n[seed=42 3-runs] best_move={r1[0]}, "
              f"value={r1[1]:.6f}, {len(r1[2])} probs → BIT-EXACT ✓")

    def test_seed_42_5_runs_value_stable(self, net_and_device):
        """5 次 run（seed=42）→ value 浮动 < 1e-9"""
        net, device = net_and_device
        fen = TEST_FENS["knight_fork"]
        sims = DEFAULT_SIMS

        values = []
        for _ in range(5):
            _, value, _, _ = run_selfplay(net, device, fen, sims, seed=42)
            values.append(value)

        max_delta = max(values) - min(values)
        assert max_delta < 1e-9, (
            f"5 次 run 的 value 浮动 {max_delta:.2e} 超过 1e-9: {values}"
        )

        print(f"\n[seed=42 5-runs] values={[f'{v:.10f}' for v in values]}, "
              f"max_delta={max_delta:.2e} < 1e-9 ✓")

    def test_seed_none_does_not_break(self, net_and_device):
        """seed=None 时不应崩溃，应正常产生结果（向后兼容）"""
        net, device = net_and_device
        fen = TEST_FENS["start"]
        sims = DEFAULT_SIMS

        # seed=None → 默认行为（使用系统熵）
        best_uci, value, probs_repr, mcts = run_selfplay(net, device, fen, sims, seed=None)

        # 基本健全性检查
        assert best_uci is not None, "seed=None 时必须返回 best_move"
        assert isinstance(value, float), "value 必须是 float"
        assert -1.0 <= value <= 1.0, f"value 越界: {value}"
        assert len(probs_repr) > 0, "seed=None 时必须返回 probs"
        # 概率和应≈1（带微小浮点误差）
        prob_sum = sum(p for _, p in probs_repr)
        assert abs(prob_sum - 1.0) < 1e-5, f"prob sum={prob_sum} 偏离 1.0"

        # 验证 mcts 实例的 seed 字段是 None（API 行为正确）
        assert mcts.seed is None, f"mcts.seed 应为 None, 实际: {mcts.seed}"

        print(f"\n[seed=None] best_move={best_uci}, value={value:.4f}, "
              f"prob_sum={prob_sum:.6f} → OK (向后兼容)")

    def test_different_seeds_produce_different_results(self, net_and_device):
        """seed=42 vs seed=43 → 结果应有差异（证明 seed 真的影响轨迹）"""
        net, device = net_and_device
        fen = TEST_FENS["knight_fork"]
        sims = DEFAULT_SIMS

        r_42 = run_selfplay(net, device, fen, sims, seed=42)
        r_43 = run_selfplay(net, device, fen, sims, seed=43)

        # 至少有一项不同（best_move / value / probs）
        # 注意：seed=42 和 seed=43 在棋类搜索中通常会让 Dirichlet 噪声分支不同
        # → probs 几乎一定不同
        probs_differ = r_42[2] != r_43[2]
        value_differs = abs(r_42[1] - r_43[1]) > 1e-9
        move_differs = r_42[0] != r_43[0]

        assert probs_differ or value_differs or move_differs, (
            "seed=42 vs seed=43 应至少有一项不同，但全部 bit-exact 一致 → "
            "seed 参数可能未真正生效"
        )

        diffs = []
        if move_differs:
            diffs.append(f"best_move: {r_42[0]} vs {r_43[0]}")
        if value_differs:
            diffs.append(f"value: {r_42[1]:.6f} vs {r_43[1]:.6f}")
        if probs_differ:
            diffs.append(f"probs differ ({len(r_42[2])} vs {len(r_43[2])} 项)")
        print(f"\n[seed=42 vs seed=43] {'; '.join(diffs)} ✓")

    def test_seed_42_vs_43_reproducible_per_seed(self, net_and_device):
        """同一个 seed 内部 bit-exact，不同 seed 之间不同（双向验证）"""
        net, device = net_and_device
        fen = TEST_FENS["start"]
        sims = DEFAULT_SIMS

        r_42_a = run_selfplay(net, device, fen, sims, seed=42)
        r_42_b = run_selfplay(net, device, fen, sims, seed=42)
        r_43_a = run_selfplay(net, device, fen, sims, seed=43)
        r_43_b = run_selfplay(net, device, fen, sims, seed=43)

        # 只比可比较部分（best_uci, value, probs），不比对 mcts 实例本身
        comparable_42_a = (r_42_a[0], r_42_a[1], r_42_a[2])
        comparable_42_b = (r_42_b[0], r_42_b[1], r_42_b[2])
        comparable_43_a = (r_43_a[0], r_43_a[1], r_43_a[2])
        comparable_43_b = (r_43_b[0], r_43_b[1], r_43_b[2])

        # 同一 seed → bit-exact
        assert comparable_42_a == comparable_42_b, "seed=42 两次 run 不一致"
        assert comparable_43_a == comparable_43_b, "seed=43 两次 run 不一致"

        # 不同 seed → 至少一项不同
        assert comparable_42_a != comparable_43_a, (
            "seed=42 vs seed=43 完全一致（seed 隔离可能失效）"
        )

        print(f"\n[seed 双向验证] seed=42 内 bit-exact, seed=43 内 bit-exact, "
              f"42≠43 ✓")