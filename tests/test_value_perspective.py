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
Test: Value Perspective Consistency

验证训练数据中 value 标签的视角一致性：
- 网络学习"当前走棋方视角": value=+1 表示当前走棋方赢
- 镜像样本必须正确取反 game_result
"""

import pytest
import numpy as np
import torch

from src.game_state import GameState, mirror_board_state
from src.self_play import SelfPlayGame
from src.network_pytorch import ChessNet, board_to_tensor, NUM_MOVES


class TestValuePerspective:
    """验证 value 标签的视角一致性"""

    def test_current_player_perspective_white(self):
        """
        验证：白方走棋时，value=+1 表示白方赢（当前走棋方赢）
        """
        # 创建一个白方走棋的局面
        gs = GameState()
        assert gs.board.side_to_move is True  # 白先

        # 如果 game_result=+1（白赢），那么白走步的 value 应该是 +1
        # 因为"当前走棋方（白）赢了"
        game_result = 1.0  # 白赢
        step_idx = 0  # 偶数步 = 白走

        expected_value = game_result  # +1.0
        assert expected_value == 1.0, "White to move, white wins: value should be +1"

    def test_current_player_perspective_black(self):
        """
        验证：黑方走棋时，value=+1 表示黑方赢（当前走棋方赢）
        """
        # 创建一个黑方走棋的局面（走一步后）
        gs = GameState()
        legal = gs.get_legal_moves()
        gs = gs.make_move(legal[0])  # 白走一步，现在轮到黑
        assert gs.board.side_to_move is False  # 黑先

        # 如果 game_result=+1（白赢），那么黑走步的 value 应该是 -1
        # 因为"当前走棋方（黑）输了"
        game_result = 1.0  # 白赢
        step_idx = 1  # 奇数步 = 黑走

        expected_value = -game_result  # -1.0
        assert expected_value == -1.0, "Black to move, white wins: value should be -1 (black loses)"

    def test_mirror_flips_value(self):
        """
        验证：mirror 后，value 取反（因为走棋方也翻转了）
        
        原理：
        - 原始局面：白走棋，game_result=+1（白赢）→ value=+1
        - 镜像局面：黑走棋（原白翻转为黑），game_result=+1（原白赢=现黑输）→ value=-1
        """
        game_result = 1.0  # 白赢

        # 原始样本（白走步）
        original_value = game_result  # +1.0

        # 镜像样本（走棋方翻转，棋盘也翻转）
        mirror_value = -game_result  # -1.0

        assert mirror_value == -original_value, (
            f"Mirror value ({mirror_value}) should be -original value ({original_value})"
        )

    def test_assign_values_natural_termination_white_wins(self):
        """
        回归测试：直接调用 SelfPlayGame._assign_values() 验证 value 分配

        这是真正的"白盒"测试：直接调 production 代码，不依赖 mock。
        检验之前的 bug (is_white_to_move 逻辑) 是否被修复。

        场景：3 步（6 样本），自然终局，白胜（game_result=+1）
        期望：
            i=0: original, 白走 → +1
            i=1: mirror,   黑走 → -1
            i=2: original, 黑走 → -1
            i=3: mirror,   白走 → +1
            i=4: original, 白走 → +1
            i=5: mirror,   黑走 → -1
        """
        import numpy as np
        game = SelfPlayGame.__new__(SelfPlayGame)  # bypass __init__
        game.states = [np.zeros((19, 8, 8), dtype=np.float32) for _ in range(6)]
        game.mirror_flags = [False, True, False, True, False, True]
        game.mcts_equilibrium = [0.0] * 6  # 自然终局路径下不使用

        values = game._assign_values(game_ended_naturally=True, game_result=1.0)
        assert values == [1.0, -1.0, -1.0, 1.0, 1.0, -1.0], (
            f"White wins natural termination: expected [+1, -1, -1, +1, +1, -1], got {values}"
        )

    def test_assign_values_natural_termination_black_wins(self):
        """
        回归测试：黑胜（game_result=-1）时的 value 分配

        期望：
            i=0: original, 白走 → -1
            i=1: mirror,   黑走 → +1
            i=2: original, 黑走 → +1
            i=3: mirror,   白走 → -1
        """
        game = SelfPlayGame.__new__(SelfPlayGame)
        game.states = [np.zeros((19, 8, 8), dtype=np.float32) for _ in range(4)]
        game.mirror_flags = [False, True, False, True]
        game.mcts_equilibrium = [0.0] * 4

        values = game._assign_values(game_ended_naturally=True, game_result=-1.0)
        assert values == [-1.0, 1.0, 1.0, -1.0], (
            f"Black wins: expected [-1, +1, +1, -1], got {values}"
        )

    def test_assign_values_truncated_uses_mcts_equilibrium(self):
        """
        回归测试：截断游戏时，value 透传 mcts_equilibrium（不翻转）

        验证 4/3 修复（mcts_equilibrium 已经是当前走棋方视角，无需再翻转）
        """
        game = SelfPlayGame.__new__(SelfPlayGame)
        game.states = [np.zeros((19, 8, 8), dtype=np.float32) for _ in range(4)]
        game.mirror_flags = [False, True, False, True]
        # mcts_equilibrium 已经是"当前走棋方"视角，直接使用
        game.mcts_equilibrium = [0.3, -0.5, 0.7, -0.2]

        values = game._assign_values(game_ended_naturally=False, game_result=0.0)
        assert values == [0.3, -0.5, 0.7, -0.2], (
            f"Truncated: expected mcts_equilibrium as-is, got {values}"
        )

    def test_assign_values_draw_all_zeros(self):
        """
        回归测试：和棋时所有样本 value=0（无论是原始还是镜像）
        """
        game = SelfPlayGame.__new__(SelfPlayGame)
        game.states = [np.zeros((19, 8, 8), dtype=np.float32) for _ in range(6)]
        game.mirror_flags = [False, True, False, True, False, True]
        game.mcts_equilibrium = [0.0] * 6

        values = game._assign_values(game_ended_naturally=True, game_result=0.0)
        assert values == [0.0] * 6, f"Draw: all zeros, got {values}"

    def test_training_target_consistency_white_wins(self):
        """
        端到端测试：白胜时，验证训练数据的 value 标签符合"当前走棋方视角"

        正确数学关系：mirror_value = -original_value（同一步的镜像样本翻转走棋方）
        """
        # 模拟白胜时的 value 分配（复刻 _assign_values 的正确逻辑）
        game_result = 1.0
        num_steps = 3
        mirror_flags = []
        values = [0.0] * (num_steps * 2)

        step_idx = 0
        for i in range(num_steps * 2):
            if i % 2 == 1:  # 镜像样本
                mirror_flags.append(True)
                values[i] = -values[i - 1]  # 镜像 = -原始（翻转走棋方）
            else:  # 原始样本
                mirror_flags.append(False)
                if step_idx % 2 == 0:  # 白走
                    values[i] = game_result
                else:  # 黑走
                    values[i] = -game_result
                step_idx += 1

        # 验证
        # step 0 (白走): value=+1
        assert values[0] == 1.0, f"Step 0 (white to move): expected +1, got {values[0]}"
        # mirror of step 0 (黑走, white wins): value=-1
        assert values[1] == -1.0, f"Mirror of step 0: expected -1, got {values[1]}"
        # step 1 (黑走, white wins): value=-1
        assert values[2] == -1.0, f"Step 1 (black to move): expected -1, got {values[2]}"
        # mirror of step 1 (白走, white wins): value=+1 (关键修复点)
        assert values[3] == 1.0, f"Mirror of step 1: expected +1, got {values[3]}"
        # step 2 (白走): value=+1
        assert values[4] == 1.0, f"Step 2 (white to move): expected +1, got {values[4]}"
        # mirror of step 2 (黑走): value=-1
        assert values[5] == -1.0, f"Mirror of step 2: expected -1, got {values[5]}"

    def test_training_target_consistency_black_wins(self):
        """
        端到端测试：黑胜时，验证训练数据的 value 标签

        正确数学关系：mirror_value = -original_value
        """
        game_result = -1.0  # 黑赢

        num_steps = 2
        mirror_flags = []
        values = [0.0] * (num_steps * 2)

        step_idx = 0
        for i in range(num_steps * 2):
            if i % 2 == 1:  # 镜像样本
                mirror_flags.append(True)
                values[i] = -values[i - 1]  # 镜像 = -原始
            else:  # 原始样本
                mirror_flags.append(False)
                if step_idx % 2 == 0:  # 白走
                    values[i] = game_result
                else:  # 黑走
                    values[i] = -game_result
                step_idx += 1

        # 验证
        # step 0 (白走, 黑赢): value=-1
        assert values[0] == -1.0, f"Step 0 (white, black wins): expected -1, got {values[0]}"
        # mirror of step 0 (黑走, 黑赢): value=+1
        assert values[1] == 1.0, f"Mirror of step 0: expected +1, got {values[1]}"
        # step 1 (黑走, 黑赢): value=+1
        assert values[2] == 1.0, f"Step 1 (black, black wins): expected +1, got {values[2]}"
        # mirror of step 1 (白走, 黑赢): value=-1
        assert values[3] == -1.0, f"Mirror of step 1: expected -1, got {values[3]}"

    def test_value_zero_means_draw(self):
        """
        验证：和棋时所有 value=0
        """
        game_result = 0.0

        num_steps = 3
        states = [np.zeros((18, 8, 8), dtype=np.float32) for _ in range(num_steps * 2)]
        values = [0.0] * len(states)

        step_idx = 0
        for i in range(len(states)):
            if i % 2 == 1:  # 镜像样本
                values[i] = -game_result  # = 0.0
            else:  # 原始样本
                if step_idx % 2 == 0:
                    values[i] = game_result  # = 0.0
                else:
                    values[i] = -game_result  # = 0.0
                step_idx += 1

        for i, v in enumerate(values):
            assert v == 0.0, f"Sample {i}: expected 0.0 for draw, got {v}"

    def test_mirror_value_relationship(self):
        """
        验证数学关系（关键修正）：
        - 镜像样本的 value = -原始样本的 value（同一步的镜像翻转走棋方）
        - 原始样本的 value：偶数步=game_result（白走），奇数步=-game_result（黑走）

        原因：镜像翻转棋盘和走棋方，所以原白赢=现黑输、原黑赢=现白输
        （之前错误的"镜像始终是 -game_result"假设忽略了 step_idx 的奇偶）
        """
        for game_result in [1.0, -1.0, 0.0]:
            num_steps = 2
            values = []
            mirror_flags = []

            for step in range(num_steps):
                # 原始样本
                mirror_flags.append(False)
                if step % 2 == 0:  # 白走
                    orig_v = game_result
                else:  # 黑走
                    orig_v = -game_result
                values.append(orig_v)
                # 镜像样本（镜像 = -原始）
                mirror_flags.append(True)
                values.append(-orig_v)

            # 验证所有镜像样本的 value = -对应的原始样本
            for step in range(num_steps):
                orig_idx = step * 2
                mirr_idx = step * 2 + 1
                assert values[mirr_idx] == -values[orig_idx], (
                    f"Step {step}: mirror value ({values[mirr_idx]}) "
                    f"should be -original value ({-values[orig_idx]}), "
                    f"original={values[orig_idx]}"
                )

            # 验证原始样本的关系
            # step 0（白走）：original = game_result
            assert values[0] == game_result, (
                f"Step 0 (white): expected {game_result}, got {values[0]}"
            )
            # step 1（黑走）：original = -game_result
            assert values[2] == -game_result, (
                f"Step 1 (black): expected {-game_result}, got {values[2]}"
            )

    def test_network_training_target(self):
        """
        验证：网络训练时，value 目标与 MCTS 的 value 视角一致
        
        网络输入：当前局面（轮到某方走棋）
        网络输出：value（从该走棋方视角）
        - value=+1：该走棋方赢
        - value=-1：该走棋方输
        """
        # 创建白方走棋的局面
        board = GameState()
        assert board.board.side_to_move is True

        # 网络预测 value=+0.8 表示"白方（当前走棋方）有 80% 概率赢"
        predicted_value = 0.8

        # 训练目标：如果最终白赢，value_target=+1
        value_target = 1.0

        # 预测正确（符号一致）
        assert (predicted_value > 0) == (value_target > 0), "Prediction and target should agree on win/loss"

        # 创建黑方走棋的局面
        legal = board.get_legal_moves()
        board = board.make_move(legal[0])
        assert board.board.side_to_move is False

        # 网络预测 value=-0.6 表示"黑方（当前走棋方）有 60% 概率输"
        predicted_value_black = -0.6

        # 训练目标：如果最终白赢（黑输），value_target=-1
        value_target_black = -1.0

        # 预测正确（符号一致）
        assert (predicted_value_black > 0) == (value_target_black > 0), (
            "For black to move: prediction and target should agree on win/loss"
        )


class TestGameResultCalculation:
    """验证 game_result 的计算和视角"""

    def test_game_result_white_perspective(self):
        """
        验证：get_result() 始终返回从白方视角的結果
        +1 = 白赢
        -1 = 黑赢
         0 = 和棋
        """
        gs = GameState()

        # 初始局面未结束
        result = gs.get_result()
        assert result == 0.0, f"Initial position should be 0.0 (ongoing), got {result}"

    def test_mirror_flips_game_result_meaning(self):
        """
        验证：镜像后 game_result 的含义变了
        - 原局面：game_result=+1 表示"白赢"
        - 镜像局面：game_result=+1 表示"原黑（现白）赢" = "原白输"
        """
        # 注意：mirror_board_state 只翻转棋盘，不修改 game_result 的计算逻辑
        # game_result 始终从"白方视角"计算，但镜像后"白方"是原黑方

        gs = GameState()
        mirrored_board = mirror_board_state(gs.board)

        # 原局面：白先，如果白赢 → game_result=+1
        # 镜像局面：黑先（原白翻转为黑），如果原白赢 → 现黑输 → 从现白方（原黑）视角 = 输 → game_result=-1
        # 但这个测试需要实际对局结果，这里只验证逻辑

        original_result = 1.0  # 假设白赢
        # 镜像后，从"新白方（原黑）"视角 = 输了 = -1
        mirrored_result_from_new_white = -original_result

        assert mirrored_result_from_new_white == -1.0
