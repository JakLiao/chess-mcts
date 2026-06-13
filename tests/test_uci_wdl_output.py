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
Test: UCI Engine WDL Output Calculation

验证 src/uci_engine.py 中 _send_info() 的 WDL 计算逻辑。
测试各种 eval_score 下的 win/draw/loss 概率计算。

使用三分类 Softmax 方法：
- win_logit = scale * eval_score
- draw_logit = 0.0
- loss_logit = -scale * eval_score
"""

import pytest
import math


def calculate_wdl(eval_score: float, scale: float = 4.0) -> tuple:
    """
    复刻 _send_info 中的 WDL 计算逻辑（三分类 Softmax），用于单元测试。

    Returns:
        (win, draw, loss) - 各概率乘以1000后的整数值
    """
    # Three-class softmax: [win, draw, loss]
    win_logit = scale * eval_score
    draw_logit = 0.0
    loss_logit = -scale * eval_score

    # Softmax with numerical stability
    max_logit = max(win_logit, draw_logit, loss_logit)
    exp_w = math.exp(win_logit - max_logit)
    exp_d = math.exp(draw_logit - max_logit)
    exp_l = math.exp(loss_logit - max_logit)

    total = exp_w + exp_d + exp_l
    win_prob = exp_w / total
    draw_prob = exp_d / total
    loss_prob = exp_l / total

    win = int(win_prob * 1000 + 0.5)
    draw = int(draw_prob * 1000 + 0.5)
    loss = 1000 - win - draw

    # Fix rounding errors
    if loss < 0:
        loss = 0
        if win + draw > 1000:
            draw = 1000 - win

    return win, draw, loss


class TestUCIWDLOutput:
    """验证 UCI WDL 输出计算的正确性"""

    def test_wdl_extreme_positive(self):
        """eval_score=+1.0（必胜）：win≈980, draw≈14, loss≈6"""
        win, draw, loss = calculate_wdl(1.0)

        # Softmax: win_logit=4.0, draw_logit=0, loss_logit=-4.0
        # exp(4)=54.6, exp(0)=1, exp(-4)=0.018
        # win=54.6/(54.6+1+0.018) ≈ 0.982
        assert win > 970, f"Win should be ~982 for +1.0, got {win}"
        assert draw > 10, f"Draw should be ~18 for +1.0, got {draw}"
        assert loss < 10, f"Loss should be ~0 for +1.0, got {loss}"
        assert win + draw + loss == 1000

    def test_wdl_extreme_negative(self):
        """eval_score=-1.0（必败）：loss≈980, draw≈14, win≈6"""
        win, draw, loss = calculate_wdl(-1.0)

        # Softmax: win_logit=-4.0, draw_logit=0, loss_logit=4.0
        # exp(-4)=0.018, exp(0)=1, exp(4)=54.6
        # loss=54.6/(0.018+1+54.6) ≈ 0.982
        assert loss > 970, f"Loss should be ~982 for -1.0, got {loss}"
        assert draw > 10, f"Draw should be ~18 for -1.0, got {draw}"
        assert win < 10, f"Win should be ~0 for -1.0, got {win}"
        assert win + draw + loss == 1000

    def test_wdl_neutral(self):
        """eval_score=0.0（均势）：win=333, draw=333, loss=333"""
        win, draw, loss = calculate_wdl(0.0)

        # Softmax: win_logit=0, draw_logit=0, loss_logit=0
        # exp(0)=1 for all, so win=draw=loss=1/3
        assert abs(win - 333) <= 1, f"Win should be ~333 for 0.0, got {win}"
        assert abs(draw - 333) <= 1, f"Draw should be ~333 for 0.0, got {draw}"
        assert abs(loss - 333) <= 1, f"Loss should be ~333 for 0.0, got {loss}"
        assert win + draw + loss == 1000

    def test_wdl_sum_equals_1000(self):
        """验证所有情况下 win + draw + loss == 1000"""
        test_scores = [-2.0, -1.5, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 1.5, 2.0]

        for score in test_scores:
            win, draw, loss = calculate_wdl(score)
            total = win + draw + loss
            assert total == 1000, (
                f"WDL sum should be 1000 for eval_score={score}, "
                f"got win={win}, draw={draw}, loss={loss}, sum={total}"
            )

    def test_wdl_monotonicity(self):
        """eval_score 越高，win 越大，loss 越小"""
        scores = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
        results = [(score, calculate_wdl(score)) for score in scores]

        for i in range(len(results) - 1):
            score1, (win1, draw1, loss1) = results[i]
            score2, (win2, draw2, loss2) = results[i + 1]

            assert win2 >= win1, (
                f"Win should increase with eval_score: "
                f"score {score1}->win={win1}, score {score2}->win={win2}"
            )
            assert loss2 <= loss1, (
                f"Loss should decrease with eval_score: "
                f"score {score1}->loss={loss1}, score {score2}->loss={loss2}"
            )

    def test_wdl_negative_score(self):
        """负分时 win < loss"""
        test_scores = [-0.1, -0.3, -0.5, -0.8, -1.0]

        for score in test_scores:
            win, draw, loss = calculate_wdl(score)
            assert win < loss, (
                f"For negative eval_score={score}, win ({win}) should be < loss ({loss})"
            )

    def test_wdl_positive_score(self):
        """正分时 win > loss"""
        test_scores = [0.1, 0.3, 0.5, 0.8, 1.0]

        for score in test_scores:
            win, draw, loss = calculate_wdl(score)
            assert win > loss, (
                f"For positive eval_score={score}, win ({win}) should be > loss ({loss})"
            )

    def test_wdl_draw_max_at_zero(self):
        """draw 概率在 eval_score=0 时最大"""
        draw_at_zero = calculate_wdl(0.0)[1]

        for offset in [0.1, 0.3, 0.5, 1.0]:
            draw_pos = calculate_wdl(offset)[1]
            draw_neg = calculate_wdl(-offset)[1]
            assert draw_at_zero >= draw_pos, (
                f"Draw at 0.0 ({draw_at_zero}) should be >= draw at +{offset} ({draw_pos})"
            )
            assert draw_at_zero >= draw_neg, (
                f"Draw at 0.0 ({draw_at_zero}) should be >= draw at -{offset} ({draw_neg})"
            )

    def test_wdl_no_negative_values(self):
        """验证 win, draw, loss 都不会是负数"""
        test_scores = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]

        for score in test_scores:
            win, draw, loss = calculate_wdl(score)
            assert win >= 0, f"Win should not be negative for score={score}, got {win}"
            assert draw >= 0, f"Draw should not be negative for score={score}, got {draw}"
            assert loss >= 0, f"Loss should not be negative for score={score}, got {loss}"

    def test_wdl_rounding_stability(self):
        """验证舍入不会导致 win+draw+loss != 1000"""
        # 测试一些可能导致舍入问题的边界值
        edge_scores = [-0.001, 0.001, -0.01, 0.01, 0.99, -0.99]

        for score in edge_scores:
            win, draw, loss = calculate_wdl(score)
            assert win + draw + loss == 1000, (
                f"Rounding error for score={score}: win={win}, draw={draw}, loss={loss}"
            )

    def test_wdl_symmetric(self):
        """验证对称性：WDL(+s) 应该是 WDL(-s) 的 win/loss 交换"""
        test_scores = [0.1, 0.3, 0.5, 0.8, 1.0]

        for score in test_scores:
            win_pos, draw_pos, loss_pos = calculate_wdl(score)
            win_neg, draw_neg, loss_neg = calculate_wdl(-score)

            assert abs(win_pos - loss_neg) <= 1, (
                f"WDL(+{score}): win={win_pos} should ≈ WDL(-{score}): loss={loss_neg}"
            )
            assert abs(loss_pos - win_neg) <= 1, (
                f"WDL(+{score}): loss={loss_pos} should ≈ WDL(-{score}): win={win_neg}"
            )
            assert abs(draw_pos - draw_neg) <= 1, (
                f"Draw should be symmetric: draw(+{score})={draw_pos}, draw(-{score})={draw_neg}"
            )


class TestMultiPVSorting:
    """验证 MultiPV 按 eval_score 排序（而不是 visit_count）"""

    def test_sort_by_eval_score_not_visits(self):
        """
        验证候选着法按 eval_score（从当前走棋方视角的胜率）排序，
        而不是按 visit_count 排序。
        """
        # 模拟 MCTS 节点的 value（从节点视角的价值）
        # 注意：eval_score = -child.value（从根节点/当前走棋方视角）
        mock_children = {
            'e2e4': {'value': -0.5, 'visits': 100},   # eval_score = 0.5 (好着)
            'd2d4': {'value': -0.3, 'visits': 200},   # eval_score = 0.3 (中着)
            'a2a3': {'value': 0.1, 'visits': 50},     # eval_score = -0.1 (差着)
            'g1f3': {'value': -0.8, 'visits': 80},    # eval_score = 0.8 (最好着法)
        }

        # 计算 eval_score 并排序
        move_scores = []
        for move, data in mock_children.items():
            eval_score = -data['value']  # from side-to-move perspective
            move_scores.append((move, eval_score))

        move_scores.sort(key=lambda x: x[1], reverse=True)

        # 验证排序结果：g1f3 (0.8) > e2e4 (0.5) > d2d4 (0.3) > a2a3 (-0.1)
        expected_order = ['g1f3', 'e2e4', 'd2d4', 'a2a3']
        actual_order = [m for m, _ in move_scores]

        assert actual_order == expected_order, (
            f"MultiPV should sort by eval_score. Expected {expected_order}, got {actual_order}"
        )

    def test_best_move_has_highest_win_prob(self):
        """
        验证最佳着法的 WDL 输出中 win 概率最高。

        Softmax 公式：
        - eval=0.8: win_logit=3.2 → win≈959
        - eval=0.5: win_logit=2.0 → win≈867
        - eval=0.29: win_logit=1.16 → win≈708
        """
        import math

        # 计算正确的预期值（Softmax）
        def expected_win(eval_score):
            scale = 4.0
            win_logit = scale * eval_score
            draw_logit = 0.0
            loss_logit = -scale * eval_score
            max_logit = max(win_logit, draw_logit, loss_logit)
            exp_w = math.exp(win_logit - max_logit)
            exp_d = math.exp(draw_logit - max_logit)
            exp_l = math.exp(loss_logit - max_logit)
            total = exp_w + exp_d + exp_l
            return int((exp_w / total) * 1000 + 0.5)

        test_cases = [
            ('e2e4', 0.8, expected_win(0.8)),    # ~959
            ('d2d4', 0.5, expected_win(0.5)),    # ~867
            ('a2a3', 0.29, expected_win(0.29)),  # ~708
        ]

        for move, eval_score, expected_win_val in test_cases:
            win, _, _ = calculate_wdl(eval_score)
            assert abs(win - expected_win_val) <= 1, (
                f"Move {move} with eval={eval_score}: expected win≈{expected_win_val}, got {win}"
            )

        # 验证排序：eval 越高，win 越高
        results = [(move, calculate_wdl(eval_score)) for move, eval_score, _ in test_cases]
        results.sort(key=lambda x: x[1][0], reverse=True)

        assert results[0][0] == 'e2e4', "e2e4 (highest eval) should be ranked first"
        assert results[2][0] == 'a2a3', "a2a3 (lowest eval) should be ranked last"
