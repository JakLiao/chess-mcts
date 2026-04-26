"""
自对弈数据生成 - 批量 MCTS 推理优化版

从当前网络生成训练数据:
1. 使用 MCTS 搜索选择着法
2. 记录每一步的 (棋盘, 策略, 价值)
3. 终局时反向传播价值

优化: 批量评估多个叶节点，最大化 GPU 利用率

策略: Interleaved Micro-Batch
- 每 NUM_SIMS_PER_BATCH 次模拟后，批量评估所有待评估节点
- 批量大小取决于该阶段发现的唯一叶节点数量
- 树能持续生长，GPU 利用率提升
"""
import torch
import numpy as np
from typing import List, Tuple, Dict, Optional, Set
import random

from chess_types import BoardState, STARTING_FEN, Move
from game_state import GameState, mirror_board_state, mirror_move
from network_pytorch import ChessNet, board_to_tensor


# MCTS 超参数
PUCT_C1 = 1.25  # PUCT 探索常数
DEFAULT_SIMULATIONS = 400  # 每次决策的模拟次数

# 每多少次模拟后批量评估一次
# 设小一点让树能较快生长，同时保持批量 GPU 推理
NUM_SIMS_PER_BATCH = 8


class BatchCollector:
    """
    批量推理收集器

    负责:
    1. 收集待评估的叶节点（去重）
    2. 一次性批量 GPU 推理
    3. 创建子节点（带 prior）
    """

    def __init__(self, net: ChessNet, device: torch.device, max_batch_size: int = 256):
        self.net = net
        self.device = device
        self.max_batch_size = max_batch_size
        self.pending_nodes: List[Tuple['MCTSNode', List[Move]]] = []
        self.expanded_set: Set['MCTSNode'] = set()

    def add(self, node: 'MCTSNode', legal_moves: List[Move]) -> bool:
        """收集一个需要评估的节点"""
        if node in self.expanded_set:
            return False
        self.expanded_set.add(node)
        self.pending_nodes.append((node, legal_moves))
        return True

    def is_empty(self) -> bool:
        return len(self.pending_nodes) == 0

    def size(self) -> int:
        return len(self.pending_nodes)

    def evaluate(self) -> int:
        """批量推理所有待评估节点"""
        if not self.pending_nodes:
            return 0

        count = 0
        for i in range(0, len(self.pending_nodes), self.max_batch_size):
            batch = self.pending_nodes[i:i + self.max_batch_size]
            self._evaluate_batch(batch)
            count += len(batch)

        self.pending_nodes = []
        self.expanded_set.clear()

        return count

    def _evaluate_batch(self, batch: List[Tuple['MCTSNode', List[Move]]]) -> None:
        """评估一批节点"""
        tensors = []
        move_infos = []

        for node, legal_moves in batch:
            tensor = board_to_tensor(node.state.board)
            tensors.append(tensor)
            move_infos.append((node, legal_moves))

        batch_tensor = torch.stack(tensors).to(self.device)

        with torch.no_grad():
            policy_logits, values = self.net(batch_tensor)

        policy = policy_logits.cpu().numpy()
        values = values.cpu().numpy().flatten()

        for i, (node, legal_moves) in enumerate(move_infos):
            node.visit_count += 1
            node.value_sum += values[i]

            for move in legal_moves:
                move_idx = self._move_to_index(move)
                prior = float(policy[i, move_idx]) if move_idx < len(policy[i]) else 0.0

                new_state = node.state.make_move(move)
                child = MCTSNode(new_state, parent=node, move=move, prior=prior)
                node.children[move] = child

    def _move_to_index(self, move: Move) -> int:
        from_sq, to_sq = move
        return from_sq * 64 + to_sq


class MCTSNode:
    """MCTS 树节点"""

    def __init__(self, state: GameState, parent: Optional['MCTSNode'] = None,
                 move: Optional[Move] = None, prior: float = 0.0):
        self.state = state
        self.parent = parent
        self.move = move
        self.prior = prior

        self.children: Dict[Move, 'MCTSNode'] = {}
        self.visit_count: int = 0
        self.value_sum: float = 0.0

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_expanded(self) -> bool:
        return len(self.children) > 0

    def is_terminal(self) -> bool:
        is_over, _, _ = self.state.is_game_over()
        return is_over

    def __hash__(self):
        return id(self)


class SelfPlayMCTS:
    """
    自对弈用的 MCTS（批量推理优化版）

    策略: Interleaved Micro-Batch
    - 每 NUM_SIMS_PER_BATCH 次模拟后批量评估
    - 批量大小 = 实际发现的唯一叶节点数量
    - 树能较快生长，GPU 利用率提升
    """

    def __init__(self, net: ChessNet, device: torch.device, simulations: int = DEFAULT_SIMULATIONS,
                 batch_collector: Optional[BatchCollector] = None):
        self.net = net
        self.device = device
        self.simulations = simulations
        self.root: Optional[MCTSNode] = None
        self.batch_collector = batch_collector

    def search(self, state: GameState) -> Tuple[Move, List[Tuple[Move, float]]]:
        """执行 MCTS 搜索"""
        self.root = MCTSNode(state)

        if self.batch_collector is None:
            self.batch_collector = BatchCollector(self.net, self.device)

        self.batch_collector.pending_nodes = []
        self.batch_collector.expanded_set = set()

        for sim_idx in range(self.simulations):
            self._run_simulation(self.root)

            if (sim_idx + 1) % NUM_SIMS_PER_BATCH == 0:
                self.batch_collector.evaluate()

        self.batch_collector.evaluate()

        move_probs = self._get_move_probs(self.root)

        if move_probs:
            best_move = max(move_probs, key=lambda x: x[1])[0]
        else:
            best_move = state.get_legal_moves()[0] if state.get_legal_moves() else None

        return best_move, move_probs

    def _run_simulation(self, node: MCTSNode) -> float:
        """运行一次模拟"""
        import math

        if node.is_terminal():
            return self._get_terminal_value(node.state)

        if not node.is_expanded():
            legal_moves = node.state.get_legal_moves()
            if len(legal_moves) == 0:
                return self._get_terminal_value(node.state)

            self.batch_collector.add(node, legal_moves)
            return 0.0

        move = self._puct_select(node)
        child = node.children[move]

        value = self._run_simulation(child)

        self._backup(node, value)

        return value

    def _puct_select(self, node: MCTSNode) -> Move:
        """PUCT 选择算法"""
        import math

        best_score = float('-inf')
        best_move = None

        parent_visits = node.visit_count + 1
        log_parent = math.log(parent_visits)

        for move, child in node.children.items():
            prior = max(child.prior, 1e-8)
            q = child.value
            u = PUCT_C1 * prior * math.sqrt(log_parent) / (1 + child.visit_count)
            score = q + u

            if score > best_score:
                best_score = score
                best_move = move

        return best_move

    def _backup(self, node: MCTSNode, value: float):
        """反向传播"""
        current = node
        while current.parent is not None:
            current.visit_count += 1
            current.value_sum += value
            value = -value
            current = current.parent

    def _get_terminal_value(self, state: GameState) -> float:
        _, result, value = state.is_game_over()
        if result == "checkmate":
            return value
        return 0.0

    def _get_move_probs(self, node: MCTSNode, temperature: float = 1.0) -> List[Tuple[Move, float]]:
        """获取着法概率分布"""
        moves = []
        counts = []

        for move, child in node.children.items():
            moves.append(move)
            counts.append(child.visit_count)

        if not moves:
            return []

        counts = np.array(counts, dtype=np.float32)

        if temperature == 0:
            probs = np.zeros_like(counts)
            probs[np.argmax(counts)] = 1.0
        else:
            counts = counts / temperature
            exp_counts = np.exp(counts - np.max(counts))
            probs = exp_counts / np.sum(exp_counts)

        return [(m, float(p)) for m, p in zip(moves, probs)]

    def _move_to_index(self, move: Move) -> int:
        from_sq, to_sq = move
        return from_sq * 64 + to_sq


class SelfPlayGame:
    """一局自对弈"""

    def __init__(self, net: ChessNet, device: torch.device,
                 simulations: int = DEFAULT_SIMULATIONS,
                 max_moves: int = 400,
                 data_augmentation: bool = True):
        self.mcts = SelfPlayMCTS(net, device, simulations)
        self.max_moves = max_moves
        self.data_augmentation = data_augmentation

        self.states: List[np.ndarray] = []
        self.policies: List[np.ndarray] = []
        self.values: List[float] = []
        self.mirror_flags: List[bool] = []

        self.state = GameState()

    def play(self) -> Tuple[List[Dict], float]:
        """播放一局游戏"""
        game_data = []

        while True:
            is_over, result, game_result = self.state.is_game_over()
            if is_over:
                break

            if len(self.states) >= self.max_moves:
                break

            best_move, move_probs = self.mcts.search(self.state)

            if best_move is None:
                break

            state_np = board_to_tensor(self.state.board).numpy()

            policy = np.zeros(1792, dtype=np.float32)
            for move, prob in move_probs:
                idx = self._move_to_index(move)
                if idx < len(policy):
                    policy[idx] = prob

            if policy.sum() > 0:
                policy = policy / policy.sum()

            self.states.append(state_np)
            self.policies.append(policy)
            self.mirror_flags.append(False)

            if self.data_augmentation:
                mirror_state = mirror_board_state(self.state.board)
                state_mirror_np = board_to_tensor(mirror_state).numpy()

                mirror_policy = np.zeros(1792, dtype=np.float32)
                for move, prob in move_probs:
                    m_move = mirror_move(move)
                    idx = self._move_to_index(m_move)
                    if idx < len(mirror_policy):
                        mirror_policy[idx] = prob

                if mirror_policy.sum() > 0:
                    mirror_policy = mirror_policy / mirror_policy.sum()

                self.states.append(state_mirror_np)
                self.policies.append(mirror_policy)
                self.mirror_flags.append(True)

            self.state = self.state.make_move(best_move)

        game_result = self.state.get_result()

        self.values = [0.0] * len(self.states)

        for i in range(len(self.states)):
            if i % 2 == 0:
                self.values[i] = game_result
            else:
                self.values[i] = -game_result

        for i in range(len(self.states)):
            game_data.append({
                'state': self.states[i],
                'policy': self.policies[i],
                'value': self.values[i],
                'mirror': self.mirror_flags[i]
            })

        return game_data, game_result

    def _move_to_index(self, move: Move) -> int:
        from_sq, to_sq = move
        return from_sq * 64 + to_sq


def generate_self_play_data(net: ChessNet, device: torch.device,
                           num_games: int = 100,
                           simulations: int = DEFAULT_SIMULATIONS,
                           max_moves: int = 400,
                           data_augmentation: bool = True,
                           verbose: bool = True) -> Tuple[List[Dict], Dict]:
    """生成自对弈训练数据"""
    all_game_data = []
    stats = {
        'total_games': 0,
        'white_wins': 0,
        'black_wins': 0,
        'draws': 0,
        'total_steps': 0
    }

    for game_idx in range(num_games):
        game = SelfPlayGame(net, device, simulations, max_moves, data_augmentation)
        game_data, result = game.play()

        all_game_data.extend(game_data)
        stats['total_games'] += 1
        stats['total_steps'] += len(game_data)

        if result > 0:
            stats['white_wins'] += 1
        elif result < 0:
            stats['black_wins'] += 1
        else:
            stats['draws'] += 1

        if verbose and (game_idx + 1) % 10 == 0:
            print(f"  Completed {game_idx + 1}/{num_games} games "
                  f"(W:{stats['white_wins']} B:{stats['black_wins']} D:{stats['draws']})")

    return all_game_data, stats


if __name__ == "__main__":
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    net = ChessNet().to(device)
    net.eval()

    print("Testing self-play with random network (batch MCTS)...")

    game = SelfPlayGame(net, device, simulations=50, max_moves=50)
    game_data, result = game.play()

    print(f"\nGame completed!")
    print(f"  Steps: {len(game_data)}")
    print(f"  Result: {'White wins' if result > 0 else 'Black wins' if result < 0 else 'Draw'}")
    print(f"  Data samples: {len(game_data)}")

    if game_data:
        sample = game_data[0]
        print(f"\nSample data:")
        print(f"  State shape: {sample['state'].shape}")
        print(f"  Policy shape: {sample['policy'].shape}")
        print(f"  Policy sum: {sample['policy'].sum():.4f}")
        print(f"  Value: {sample['value']}")

    print("\n" + "=" * 50)
    print("Performance test: generate 2 games, 50 simulations/step")
    import time
    start = time.time()
    game_data, stats = generate_self_play_data(
        net, device, num_games=2, simulations=50, max_moves=30, verbose=True
    )
    elapsed = time.time() - start
    print(f"\nTime: {elapsed:.1f}s")
    print(f"Samples: {len(game_data)}")
    print(f"Stats: W:{stats['white_wins']} B:{stats['black_wins']} D:{stats['draws']}")
