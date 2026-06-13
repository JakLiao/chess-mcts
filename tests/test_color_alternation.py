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
Test 2: 黑白交替验证

验证自对弈过程中 side_to_move 是否严格交替，以及镜像后是否正确翻转。
"""
import pytest
from src.game_state import GameState, mirror_board_state
from src.chess_types import Piece, STARTING_FEN


class TestColorAlternation:
    """验证 side_to_move 在走棋过程中严格交替"""

    def test_side_to_move_alternates_strictly(self):
        """
        创建 GameState，初始 side_to_move=True（白先）。
        连续走 N 步，验证每步后 side_to_move 是否严格交替。

        逻辑：
        - 走 step 步后，轮到 (step % 2) 对应的颜色走棋
        - step 0=白刚走完 → 下一步轮到黑 → side_to_move=False
        - step 1=黑刚走完 → 下一步轮到白 → side_to_move=True
        - step 2=白刚走完 → 下一步轮到黑 → side_to_move=False
        """
        gs = GameState(STARTING_FEN)
        assert gs.board.side_to_move is True, "White should move first"

        import random
        rng = random.Random(42)

        for step in range(20):
            legal_moves = gs.get_legal_moves()
            assert len(legal_moves) > 0, f"Step {step}: No legal moves available"

            move = rng.choice(legal_moves)
            gs = gs.make_move(move)

            # 走 step 步之后，下一步轮到 step%2 对应的颜色
            # step=0: 白刚走完 → 轮到黑 (False)
            # step=1: 黑刚走完 → 轮到白 (True)
            expected = (step % 2 == 1)  # True=白, False=黑
            actual = gs.board.side_to_move
            assert actual == expected, (
                f"Step {step}: after making move, side_to_move={actual}, "
                f"expected={'white' if expected else 'black'} (step {step} means "
                f"{'white' if step % 2 == 0 else 'black'} just moved)"
            )

    def test_mirror_flips_side_to_move(self):
        """
        验证 mirror_board_state 后 side_to_move 是否正确翻转。
        """
        # 白先走局面
        gs_white = GameState(STARTING_FEN)
        assert gs_white.board.side_to_move is True
        mirror_white = mirror_board_state(gs_white.board)
        assert mirror_white.side_to_move is False, (
            "Mirror of white-to-move should be black-to-move"
        )

        # 黑先走局面
        gs_black = GameState(STARTING_FEN)
        legal = gs_black.get_legal_moves()
        move = legal[0]  # e2e4
        gs_black = gs_black.make_move(move)
        assert gs_black.board.side_to_move is False, "After white moves, black to move"
        mirror_black = mirror_board_state(gs_black.board)
        assert mirror_black.side_to_move is True, (
            "Mirror of black-to-move should be white-to-move"
        )

    def test_alternation_consistency_across_multiple_moves(self):
        """
        走 10 步，验证最后 side_to_move 状态。
        走 9 步（step 8 之后）：黑刚走完 → 轮到白
        """
        gs = GameState(STARTING_FEN)

        import random
        rng = random.Random(123)

        step = 0
        for step in range(10):
            legal_moves = gs.get_legal_moves()
            if len(legal_moves) == 0:
                break
            move = rng.choice(legal_moves)
            gs = gs.make_move(move)

        # step=9: 9步之后，黑刚走完(step是0-indexed, 9=第10步) → 轮到白 → True
        # step=9 → step%2==1 → 轮到白(True)
        expected = (step % 2 == 1)  # True=白, False=黑
        assert gs.board.side_to_move == expected, (
            f"After {step+1} moves, side_to_move should be "
            f"{'white' if expected else 'black'}, got {gs.board.side_to_move}"
        )

    def test_alternation_with_specific_opening_sequence(self):
        """
        使用确定的开局着法序列，精确验证交替。
        1.e4 e5 2.Nf3 Nc6 3.Bb5
        """
        gs = GameState(STARTING_FEN)

        def find_move(state, uci_str):
            for m in state.get_legal_moves():
                if state.board.move_to_uci(m) == uci_str:
                    return m
            return None

        steps = [
            ("e2e4", True),   # step0: 白走e4, after=黑走
            ("e7e5", False), # step1: 黑走e5, after=白走
            ("g1f3", True),  # step2: 白走Nf3, after=黑走
            ("b8c6", False), # step3: 黑走Nc6, after=白走
            ("f1b5", True),  # step4: 白走Bb5, after=黑走
        ]

        for uci, expected_before in steps:
            assert gs.board.side_to_move == expected_before, (
                f"Before {uci}: side_to_move={gs.board.side_to_move}, "
                f"expected={'white' if expected_before else 'black'}"
            )
            move = find_move(gs, uci)
            assert move is not None, f"Move {uci} not found"
            gs = gs.make_move(move)

        assert gs.board.side_to_move is False, "After 3.Bb5, black should be to move"
