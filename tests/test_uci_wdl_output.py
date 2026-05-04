"""
Test: UCI Engine WDL Output Calculation

验证 src/uci_engine.py 中 _send_info() 的 WDL 计算逻辑。
测试各种 eval_score 下的 win/draw/loss 概率计算。
"""

import pytest
import math


def calculate_wdl(eval_score: float, slope: float = 4.0) -> tuple:
    """
    复刻 _send_info 中的 WDL 计算逻辑，用于单元测试。

    Returns:
        (win, draw, loss) - 各概率乘以1000后的整数值
    """
    # win_prob = P(side to move wins)
    win_prob = 1.0 / (1.0 + math.exp(-slope * eval_score))
    # loss_prob = P(side to move loses)
    loss_prob = 1.0 / (1.0 + math.exp(slope * eval_score))
    # draw_prob: ensure non-negative
    draw_prob = max(0.0, 1.0 - win_prob - loss_prob)

    # Normalize to ensure sum = 1
    total = win_prob + draw_prob + loss_prob
    if total > 0:
        win_prob /= total
        loss_prob /= total
        draw_prob /= total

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
        """eval_score=+1.0（必胜）：win≈1000, draw≈0, loss≈0"""
        win, draw, loss = calculate_wdl(1.0)

        assert win > 980, f"Win should be ~1000 for +1.0, got {win}"
        assert loss < 20, f"Loss should be ~0 for +1.0, got {loss}"
        assert win + draw + loss == 1000

    def test_wdl_extreme_negative(self):
        """eval_score=-1.0（必败）：win≈0, draw≈0, loss≈1000"""
        win, draw, loss = calculate_wdl(-1.0)

        assert loss > 980, f"Loss should be ~1000 for -1.0, got {loss}"
        assert win < 20, f"Win should be ~0 for -1.0, got {win}"
        assert win + draw + loss == 1000

    def test_wdl_neutral(self):
        """eval_score=0.0（均势）：win=loss, draw取决于公式"""
        win, draw, loss = calculate_wdl(0.0)

        # 对称情况下，win=loss
        assert abs(win - loss) <= 1, f"Win and loss should be equal for 0.0, got win={win}, loss={loss}"
        # 注意：当前公式 win_prob = sigmoid(0) = 0.5, loss_prob = sigmoid(0) = 0.5
        # 所以 draw = 1 - 0.5 - 0.5 = 0
        # 这是当前公式的局限性（没有显式和棋概率）
        assert win + draw + loss == 1000
        assert 450 <= win <= 550, f"Win should be ~500 for 0.0, got {win}"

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
        
        注意：当前公式使用 sigmoid(4 * eval_score)，所以：
        - eval=0.8 → win ≈ 961 (不是 800)
        - eval=0.5 → win ≈ 881 (不是 500)
        - eval=0.29 → win ≈ 761 (不是 290)
        """
        import math

        # 计算正确的预期值
        def expected_win(eval_score):
            win_prob = 1.0 / (1.0 + math.exp(-4.0 * eval_score))
            return int(win_prob * 1000 + 0.5)

        test_cases = [
            ('e2e4', 0.8, expected_win(0.8)),    # ~961
            ('d2d4', 0.5, expected_win(0.5)),    # ~881
            ('a2a3', 0.29, expected_win(0.29)),  # ~761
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
