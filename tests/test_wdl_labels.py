"""
Test 1: WDL (Win/Draw/Loss) 标签验证

验证自对弈产生的训练样本中，value 标签是否正确对应棋局结果和走棋颜色。

规则（来自 SelfPlayGame.play() 的实际实现）：
- game_result: 从白棋子角度的结果 (+1=白赢, -1=黑赢, 0=和棋)
- 原始样本（mirror=False）：偶数步(白走)→value=game_result，奇数步(黑走)→value=-game_result
- 镜像样本（mirror=True）：value=-game_result（与 step_idx 无关）

由于 step_idx 只在 mirror=False 时递增，而 mirror 样本紧跟在同一步的原始样本之后：
- step 0: 原始样本(mirror=False, step_idx=0) → value=game_result
- step 0: 镜像样本(mirror=True) → value=-game_result
- step 1: 原始样本(mirror=False, step_idx=1) → value=-game_result
- step 1: 镜像样本(mirror=True) → value=-game_result
- step 2: 原始样本(mirror=False, step_idx=2) → value=game_result

新增测试（增强）：
- 边界测试：0步、1步、2步
- 数学性质：mirror_value = -original_value_for_same_step
- 统计验证：白胜时白走步value>0的比例
- 数据增强切换测试
"""

import pytest
import numpy as np
import torch

from src.self_play import SelfPlayGame
from src.game_state import GameState, mirror_board_state
from src.chess_types import Piece, STARTING_FEN
from src.network_pytorch import ChessNet, board_to_tensor, NUM_MOVES


# ---------------------------------------------------------------------------
# 测试策略：直接对 SelfPlayGame 的 WDL 标签分配逻辑做单元测试。
# 不依赖 MCTS 搜索，而是直接构造 states/policies/values/mirror_flags 数组，
# 然后复刻 play() 末尾的标签分配代码，验证正确性。
# ---------------------------------------------------------------------------

def _build_wdl_values(num_steps: int, game_result: float, data_augmentation: bool) -> list:
    """
    直接复刻 SelfPlayGame.play() 的 WDL 标签分配逻辑。

    Args:
        num_steps: 步数（每步含原始样本，data_augmentation=True 时额外加镜像样本）
        game_result: 终局结果（+1/-1/0）
        data_augmentation: 是否启用镜像增强

    Returns:
        values 列表，长度为 num_steps * (2 if augmentation else 1)
    """
    # 复刻 SelfPlayGame 的数据结构
    states = [np.zeros((19, 8, 8), dtype=np.float32) for _ in range(num_steps * (2 if data_augmentation else 1))]
    mirror_flags = []
    values = [0.0] * len(states)

    # 填充 mirror_flags（复刻 play() 的逻辑）
    step_idx = 0
    for i in range(len(states)):
        is_mirror = (i % 2 == 1) if data_augmentation else False
        mirror_flags.append(is_mirror)

    # 分配 values（复刻 play() 末尾的逻辑）
    step_idx = 0
    for i in range(len(states)):
        if mirror_flags[i]:
            values[i] = -game_result
        else:
            if step_idx % 2 == 0:
                values[i] = game_result
            else:
                values[i] = -game_result
            step_idx += 1

    return values, mirror_flags


class TestWDLLabels:
    """验证 WDL value 标签的正确性"""

    def test_white_win_value_pattern(self):
        """
        白胜（game_result=+1）的 value 模式：
        - 原始样本（偶数步白走）→ +1
        - 原始样本（奇数步黑走）→ -1
        - 镜像样本 → -1
        """
        values, mirrors = _build_wdl_values(
            num_steps=3,
            game_result=1.0,
            data_augmentation=True
        )

        # 期望序列（mirror_flags 交替）:
        # i=0: mirror=F, step0白走 → +1
        # i=1: mirror=T → -1
        # i=2: mirror=F, step1黑走 → -1
        # i=3: mirror=T → -1
        # i=4: mirror=F, step2白走 → +1
        # i=5: mirror=T → -1
        expected = [1.0, -1.0, -1.0, -1.0, 1.0, -1.0]
        assert values == expected, f"White win: expected {expected}, got {values}"

        # 验证 mirror_flags 交替模式
        assert mirrors == [False, True, False, True, False, True]

    def test_black_win_value_pattern(self):
        """
        黑胜（game_result=-1）的 value 模式：
        - 原始样本（偶数步白走）→ -1
        - 原始样本（奇数步黑走）→ +1
        - 镜像样本 → +1
        """
        values, mirrors = _build_wdl_values(
            num_steps=3,
            game_result=-1.0,
            data_augmentation=True
        )

        expected = [-1.0, 1.0, 1.0, 1.0, -1.0, 1.0]
        assert values == expected, f"Black win: expected {expected}, got {values}"

    def test_draw_value_pattern(self):
        """
        和棋（game_result=0）的 value 模式：所有样本都是 0
        """
        values, mirrors = _build_wdl_values(
            num_steps=4,
            game_result=0.0,
            data_augmentation=True
        )

        expected = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        assert values == expected, f"Draw: expected all 0.0, got {values}"

    def test_no_augmentation_white_win(self):
        """
        无镜像增强时（data_augmentation=False）：
        每步只有一个样本，step_idx 直接等于样本索引。
        - 偶数步（白走）→ value=game_result
        - 奇数步（黑走）→ value=-game_result
        """
        values, mirrors = _build_wdl_values(
            num_steps=4,
            game_result=1.0,
            data_augmentation=False
        )

        # 无增强时：没有镜像样本，mirror_flags 全为 False
        assert mirrors == [False, False, False, False]
        # 白胜模式：偶数步(+1), 奇数步(-1), 偶数步(+1), 奇数步(-1)
        expected = [1.0, -1.0, 1.0, -1.0]
        assert values == expected, f"No aug white win: expected {expected}, got {values}"

    def test_mirror_breaks_step_parity_dependency(self):
        """
        验证镜像样本的 value 与 step_idx 无关，始终为 -game_result。
        这保证了 WDL 标签在镜像后保持数学一致性。
        """
        # game_result=+1 白胜 case
        values, mirrors = _build_wdl_values(
            num_steps=4,
            game_result=1.0,
            data_augmentation=True
        )

        # 所有镜像样本（mirrors[i]=True）的 value 都应该是 -1.0
        for i, (v, m) in enumerate(zip(values, mirrors)):
            if m:
                assert v == -1.0, (
                    f"Mirror sample {i}: expected -1.0, got {v} "
                    f"(mirror value should always be -game_result)"
                )

        # game_result=-1 黑胜 case
        values2, mirrors2 = _build_wdl_values(
            num_steps=4,
            game_result=-1.0,
            data_augmentation=True
        )

        for i, (v, m) in enumerate(zip(values2, mirrors2)):
            if m:
                assert v == 1.0, (
                    f"Mirror sample {i} (black win): expected +1.0, got {v}"
                )

    def test_end_to_end_with_real_game(self):
        """
        端到端测试：运行一个真实 SelfPlayGame（小网络，少模拟次数），
        验证最终 game_data 中的 value 标签符合 WDL 规则。
        """
        device = torch.device("cpu")

        # 使用极小的网络和 1 次模拟，减少计算时间
        net = ChessNet()

        game = SelfPlayGame(
            net=net,
            device=device,
            simulations=1,
            max_moves=10,
            data_augmentation=True
        )

        game_data, game_result = game.play()

        # 验证 game_data 非空
        assert len(game_data) > 0, "Should have at least some game data"

        # 提取 values 和 mirror_flags
        values = [d['value'] for d in game_data]
        mirror_flags = [d['mirror'] for d in game_data]

        # 验证 mirror_flags 交替模式（data_augmentation=True）
        for i, m in enumerate(mirror_flags):
            expected_mirror = (i % 2 == 1)
            assert m == expected_mirror, (
                f"Sample {i}: mirror={m}, expected {expected_mirror}"
            )

        # 验证 WDL 一致性
        for i, (v, m) in enumerate(zip(values, mirror_flags)):
            if m:
                # 镜像样本：value = -game_result
                assert v == -game_result, (
                    f"Sample {i} (mirror): value={v}, "
                    f"expected {-game_result} (= -game_result)"
                )
            else:
                # 原始样本：value = game_result 或 -game_result（取决于 step_idx）
                # 找到原始样本对应的 step_idx
                step_idx = 0
                for j in range(i + 1):
                    if not mirror_flags[j]:
                        step_idx += 1
                step_idx -= 1  # 回退一步

                expected = game_result if step_idx % 2 == 0 else -game_result
                assert v == expected, (
                    f"Sample {i} (step {step_idx}): value={v}, expected {expected} "
                    f"(game_result={game_result})"
                )

    def test_single_step_white_win(self):
        """白胜时，单步偶数步原始样本 value=+1"""
        values, mirrors = _build_wdl_values(
            num_steps=1,
            game_result=1.0,
            data_augmentation=True
        )
        # i=0: 原始样本(偶数步白走) → +1
        assert values[0] == 1.0, f"Expected 1.0, got {values[0]}"
        # i=1: 镜像样本 → -1
        assert values[1] == -1.0, f"Expected -1.0, got {values[1]}"

    def test_single_step_black_win(self):
        """黑胜时，单步偶数步原始样本 value=-1"""
        values, mirrors = _build_wdl_values(
            num_steps=1,
            game_result=-1.0,
            data_augmentation=True
        )
        # i=0: 原始样本(偶数步白走) → game_result=-1
        assert values[0] == -1.0, f"Expected -1.0, got {values[0]}"
        # i=1: 镜像样本 → -game_result=+1
        assert values[1] == 1.0, f"Expected 1.0, got {values[1]}"

    def test_game_result_determines_label_scale(self):
        """
        验证 game_result 决定 value 的符号和大小：
        - 白胜（+1）：原始样本 value ∈ {+1, -1}
        - 黑胜（-1）：原始样本 value ∈ {-1, +1}
        - 和棋（0）：所有 value = 0
        """
        for game_result, expected_scale in [(1.0, 1.0), (-1.0, 1.0), (0.0, 0.0)]:
            values, _ = _build_wdl_values(
                num_steps=5,
                game_result=game_result,
                data_augmentation=True
            )
            for v in values:
                assert abs(v) == expected_scale or v == 0.0, (
                    f"game_result={game_result}: value {v} has wrong scale"
                )

    def test_value_symmetry_property(self):
        """
        验证数学性质：
        - 镜像样本的 value 始终是 -game_result（与 step_idx 无关）
        - 当原始样本是白走时（step_idx偶），mirror_value = -original_value
        - 当原始样本是黑走时（step_idx奇），original_value = mirror_value = -game_result

        原因：镜像翻转了走棋方和棋盘，所以原白赢=现黑输
        """
        for game_result in [1.0, -1.0, 0.0]:
            values, mirrors = _build_wdl_values(
                num_steps=4,
                game_result=game_result,
                data_augmentation=True
            )

            # 验证：所有镜像样本的 value = -game_result
            for step in range(4):
                mirr_idx = step * 2 + 1  # 镜像样本
                assert values[mirr_idx] == -game_result, (
                    f"Step {step}, game_result={game_result}: "
                    f"mirror value should be {-game_result}, "
                    f"got {values[mirr_idx]}"
                )

            # 验证：原始样本白走时（step_idx偶），mirror = -original
            # step 0: 原始=game_result, 镜像=-game_result → 满足
            assert values[1] == -values[0], (
                f"Step 0: mirror ({-game_result}) should be -original ({game_result})"
            )

            # step 2: 原始=game_result（白走）, 镜像=-game_result → 满足
            assert values[5] == -values[4], (
                f"Step 2: mirror should be -original"
            )

            # 验证：原始样本黑走时（step_idx奇），original = -game_result
            # step 1: 原始=-game_result（黑走）, 镜像=-game_result → original = mirror
            assert values[2] == values[3], (
                f"Step 1: original (black to move) = mirror = {-game_result}"
            )

    def test_game_result_zero_means_all_zero(self):
        """
        验证 game_result=0 时，所有 value=0（无论 mirror 与否）
        """
        for augmentation in [True, False]:
            values, _ = _build_wdl_values(
                num_steps=5,
                game_result=0.0,
                data_augmentation=augmentation
            )

            for i, v in enumerate(values):
                assert v == 0.0, (
                    f"game_result=0: all values should be 0.0, "
                    f"got {v} at index {i}"
                )

    def test_step_idx_independence_for_mirror(self):
        """
        验证镜像样本的 value 与 step_idx 无关，始终为 -game_result。

        这保证了 WDL 标签在镜像后保持数学一致性。
        """
        # game_result=+1 白胜 case
        values, mirrors = _build_wdl_values(
            num_steps=5,
            game_result=1.0,
            data_augmentation=True
        )

        # 所有镜像样本的 value 都应该是 -1.0
        for i, (v, m) in enumerate(zip(values, mirrors)):
            if m:
                assert v == -1.0, (
                    f"Mirror sample {i}: expected -1.0, got {v} "
                    f"(mirror value should always be -game_result)"
                )

        # game_result=-1 黑胜 case
        values2, mirrors2 = _build_wdl_values(
            num_steps=5,
            game_result=-1.0,
            data_augmentation=True
        )

        for i, (v, m) in enumerate(zip(values2, mirrors2)):
            if m:
                assert v == 1.0, (
                    f"Mirror sample {i} (black win): expected +1.0, got {v}"
                )

    def test_wdl_distribution_white_wins(self):
        """
        统计验证：白胜时，白走步的value应该>0，黑走步的value应该<0

        这是"当前走棋方视角"的直接推论：
        - 白走（偶数步）→ value=+1（白赢=当前走棋方赢）
        - 黑走（奇数步）→ value=-1（白赢=当前走棋方输）
        """
        values, mirrors = _build_wdl_values(
            num_steps=10,
            game_result=1.0,
            data_augmentation=True
        )

        # 检查原始样本（非镜像）
        step_idx = 0
        for i, (v, m) in enumerate(zip(values, mirrors)):
            if not m:  # 原始样本
                if step_idx % 2 == 0:  # 白走
                    assert v == 1.0, (
                        f"Step {step_idx} (white to move): expected +1.0, got {v}"
                    )
                else:  # 黑走
                    assert v == -1.0, (
                        f"Step {step_idx} (black to move): expected -1.0, got {v}"
                    )
                step_idx += 1

    def test_data_augmentation_toggle(self):
        """
        验证切换 data_augmentation，样本数量正确：
        - True: 样本数 = num_steps * 2
        - False: 样本数 = num_steps
        """
        num_steps = 5

        # 有增强
        values_aug, mirrors_aug = _build_wdl_values(
            num_steps=num_steps,
            game_result=1.0,
            data_augmentation=True
        )
        assert len(values_aug) == num_steps * 2, (
            f"With augmentation: expected {num_steps * 2} samples, "
            f"got {len(values_aug)}"
        )
        assert len(mirrors_aug) == num_steps * 2

        # 无增强
        values_no_aug, mirrors_no_aug = _build_wdl_values(
            num_steps=num_steps,
            game_result=1.0,
            data_augmentation=False
        )
        assert len(values_no_aug) == num_steps, (
            f"Without augmentation: expected {num_steps} samples, "
            f"got {len(values_no_aug)}"
        )
        assert all(m is False for m in mirrors_no_aug), (
            "Without augmentation, all mirror flags should be False"
        )

    def test_boundary_zero_steps(self):
        """边界测试：0步时应该没有样本"""
        values, mirrors = _build_wdl_values(
            num_steps=0,
            game_result=1.0,
            data_augmentation=True
        )
        assert len(values) == 0, f"0 steps should produce 0 samples, got {len(values)}"

    def test_boundary_one_step(self):
        """边界测试：1步时的 value 模式"""
        values, mirrors = _build_wdl_values(
            num_steps=1,
            game_result=1.0,
            data_augmentation=True
        )

        # 应该有2个样本（原始+镜像）
        assert len(values) == 2

        # 原始样本（白走，白赢）→ +1
        assert values[0] == 1.0
        assert mirrors[0] is False

        # 镜像样本 → -1
        assert values[1] == -1.0
        assert mirrors[1] is True

    def test_original_vs_mirror_count(self):
        """
        验证原始样本和镜像样本数量相等（当 data_augmentation=True）
        """
        num_steps = 7
        values, mirrors = _build_wdl_values(
            num_steps=num_steps,
            game_result=1.0,
            data_augmentation=True
        )

        original_count = sum(1 for m in mirrors if not m)
        mirror_count = sum(1 for m in mirrors if m)

        assert original_count == num_steps, (
            f"Should have {num_steps} original samples, got {original_count}"
        )
        assert mirror_count == num_steps, (
            f"Should have {num_steps} mirror samples, got {mirror_count}"
        )

    def test_alternating_mirror_pattern(self):
        """
        验证 mirror_flags 严格交替：F,T,F,T,...
        """
        num_steps = 6
        _, mirrors = _build_wdl_values(
            num_steps=num_steps,
            game_result=1.0,
            data_augmentation=True
        )

        expected_pattern = [False, True] * num_steps
        assert mirrors == expected_pattern, (
            f"Mirror pattern mismatch: expected {expected_pattern}, got {mirrors}"
        )
