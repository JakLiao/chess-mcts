"""
多线程自对弈 + 共享 GPU 推理队列

架构:
  [GameThread-1] → [Leaf nodes] →  \
  [GameThread-2] → [Leaf nodes] →  [SharedQueue] → [GPU Thread] → [Batch to PyTorch]
  [GameThread-N] → [Leaf nodes] →  /        (每64节点或超时触发)

关键设计:
1. GPUThread: 独占一个 threading.Thread，拥有 GPU 模型，持续从 Queue 取请求
2. GameThread: ThreadPoolExecutor 中的每个线程，跑一局完整的自对弈
3. 主线程: 等待所有 GameThread 完成后收集结果

优势:
- 多个游戏线程共享同一个 GPU 推理队列，batch 利用率更高
- 避免 multiprocessing spawn 的进程创建开销
- 线程比进程轻量，通信更高效
"""
import queue
import threading
import time
import torch
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass

from src.chess_types import Move
from src.game_state import GameState, mirror_board_state, mirror_move
from src.network_pytorch import ChessNet, board_to_tensor, NUM_MOVES
from src.move_encoding import move_to_index
from src.self_play import SelfPlayGame, DEFAULT_SIMULATIONS, MCTSNode


@dataclass
class EvalRequest:
    """GPU 评估请求"""
    node: MCTSNode
    legal_moves: List[Move]


@dataclass
class EvalResult:
    """GPU 评估结果"""
    policy: np.ndarray
    value: float


class SharedGPUQueue:
    """
    共享 GPU 推理队列

    多个 GameThread 通过 submit() 提交评估请求
    GPUThread 持续从队列取请求，满 batch_size 或超时则批量推理
    """

    def __init__(self, net: ChessNet, device: torch.device, batch_size: int = 64, timeout: float = 0.2):
        self.queue: queue.Queue = queue.Queue()
        self.net = net
        self.device = device
        self.batch_size = batch_size
        self.timeout = timeout
        self.running = True

        # 用于同步的锁
        self.lock = threading.Lock()

        # 跟踪待处理的请求数量
        self._pending_count = 0
        self._pending_lock = threading.Lock()
        self._all_processed = threading.Event()
        self._all_processed.set()  # 初始状态：没有待处理请求

        # 启动 GPU 推理线程
        self.thread = threading.Thread(target=self._gpu_loop, daemon=True)
        self.thread.start()

    def submit(self, node: MCTSNode, legal_moves: List[Move]) -> None:
        """GameThread 调用：提交一个节点的评估请求"""
        with self._pending_lock:
            self._pending_count += 1
            self._all_processed.clear()
        self.queue.put((node, legal_moves))

    def wait_processed(self) -> None:
        """等待所有已提交的请求处理完成"""
        self._all_processed.wait()

    def _gpu_loop(self) -> None:
        """GPU 推理线程：批量收集 + 推理"""
        while self.running:
            batch: List[Tuple[MCTSNode, List[Move]]] = []

            deadline = time.time() + self.timeout

            # 收集最多 batch_size 个请求，或直到超时
            while len(batch) < self.batch_size and time.time() < deadline:
                try:
                    item = self.queue.get(timeout=0.01)
                    batch.append(item)
                except queue.Empty:
                    # 超时了，如果已经收集了一些就处理
                    if batch:
                        break
                    # 否则继续等待
                    continue

            if batch:
                self._evaluate_batch(batch)

            # 更新待处理计数
            with self._pending_lock:
                if self._pending_count > 0 and len(batch) >= self._pending_count:
                    self._pending_count = 0
                    self._all_processed.set()

    def _evaluate_batch(self, batch: List[Tuple[MCTSNode, List[Move]]]) -> None:
        """批量 GPU 推理"""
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
            # 扩展子节点（带 prior）
            for move in legal_moves:
                move_idx = move_to_index(move)
                prior = float(policy[i, move_idx]) if move_idx < len(policy[i]) else 0.0

                new_state = node.state.make_move(move)
                child = MCTSNode(new_state, parent=node, move=move, prior=prior)
                node.children[move] = child

        # 减少待处理计数
        with self._pending_lock:
            self._pending_count -= len(batch)
            if self._pending_count <= 0:
                self._pending_count = 0
                self._all_processed.set()

    def shutdown(self) -> None:
        """关闭 GPU 推理线程"""
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


class ThreadedSelfPlayMCTS:
    """
    多线程自对弈用的 MCTS（使用共享 GPU 队列）

    与 SelfPlayMCTS 的区别：
    - 不使用 BatchEvaluator，而是通过 SharedGPUQueue 提交评估请求
    - 评估在后台 GPU 线程异步完成
    """

    def __init__(self, net: ChessNet, device: torch.device, gpu_queue: SharedGPUQueue,
                 simulations: int = DEFAULT_SIMULATIONS):
        self.net = net
        self.device = device
        self.gpu_queue = gpu_queue
        self.simulations = simulations
        self.root: Optional[MCTSNode] = None

    def search(self, state: GameState) -> Tuple[Move, List[Tuple[Move, float]]]:
        """执行 MCTS 搜索（使用共享 GPU 队列）"""
        self.root = MCTSNode(state)

        # ============================================================
        # Phase 1: 运行所有模拟，收集未评估节点（通过 GPU 队列异步评估）
        # ============================================================
        for _ in range(self.simulations):
            self._collect_simulation(self.root)

        # 等待 GPU 队列处理完所有请求
        self.gpu_queue.wait_processed()

        # ============================================================
        # Phase 2: 重新运行所有模拟，这次带真实 value（用于反向传播）
        # ============================================================
        for _ in range(self.simulations):
            self._backup_simulation(self.root)

        move_probs = self._get_move_probs(self.root)

        if move_probs:
            best_move = max(move_probs, key=lambda x: x[1])[0]
        else:
            best_move = state.get_legal_moves()[0] if state.get_legal_moves() else None

        return best_move, move_probs

    def _collect_simulation(self, node: MCTSNode) -> float:
        """Phase 1 模拟：收集未评估节点，通过 GPU 队列异步评估"""
        import math

        if node.is_terminal():
            return self._get_terminal_value(node.state)

        if not node.is_expanded():
            legal_moves = node.state.get_legal_moves()
            if len(legal_moves) == 0:
                return self._get_terminal_value(node.state)

            # 通过共享 GPU 队列提交评估请求
            self.gpu_queue.submit(node, legal_moves)
            return 0.0

        move = self._puct_select(node)
        child = node.children[move]

        value = self._collect_simulation(child)

        return value

    def _backup_simulation(self, node: MCTSNode) -> float:
        """Phase 2 模拟：使用真实评估值进行反向传播"""
        import math

        if node.is_terminal():
            return self._get_terminal_value(node.state)

        if not node.is_expanded():
            return 0.0

        move = self._puct_select(node)
        child = node.children[move]

        value = self._backup_simulation(child)

        # 反向传播
        node.visit_count += 1
        node.value_sum += value

        return -value if node.parent is not None else value

    def _puct_select(self, node: MCTSNode) -> Move:
        """PUCT 选择算法"""
        import math

        PUCT_C1 = 1.25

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


class ThreadedSelfPlayGame:
    """使用共享 GPU 队列的自对弈游戏"""

    def __init__(self, net: ChessNet, device: torch.device, gpu_queue: SharedGPUQueue,
                 simulations: int = DEFAULT_SIMULATIONS, max_moves: int = 400,
                 data_augmentation: bool = True):
        self.mcts = ThreadedSelfPlayMCTS(net, device, gpu_queue, simulations)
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

            policy = np.zeros(NUM_MOVES, dtype=np.float32)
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

                mirror_policy = np.zeros(NUM_MOVES, dtype=np.float32)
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
        return move_to_index(move)


def _game_worker(game_id: int, net: ChessNet, device: torch.device,
                 gpu_queue: SharedGPUQueue, simulations: int, max_moves: int,
                 data_augmentation: bool) -> Tuple[int, List[Dict], float]:
    """
    GameThread 工作函数

    Args:
        game_id: 游戏编号
        net: 神经网络（与 GPU 队列共享同一个）
        device: 设备
        gpu_queue: 共享 GPU 推理队列
        simulations: MCTS 模拟次数
        max_moves: 最大步数
        data_augmentation: 数据增强

    Returns:
        (game_id, game_data, result)
    """
    game = ThreadedSelfPlayGame(
        net=net,
        device=device,
        gpu_queue=gpu_queue,
        simulations=simulations,
        max_moves=max_moves,
        data_augmentation=data_augmentation
    )
    game_data, result = game.play()
    return game_id, game_data, result


def generate_threaded_games(
    n_games: int,
    net: ChessNet,
    device: torch.device,
    n_workers: int = 8,
    simulations: int = DEFAULT_SIMULATIONS,
    max_moves: int = 400,
    data_augmentation: bool = True,
    verbose: bool = True,
    batch_size: int = 64,
    timeout: float = 0.2
) -> Tuple[List[Dict], Dict]:
    """
    多线程自对弈生成多局游戏数据

    使用 ThreadPoolExecutor + 共享 GPU 推理队列

    Args:
        n_games: 总局数
        net: 神经网络
        device: CUDA 设备
        n_workers: 并行线程数（默认 8）
        simulations: 每步的 MCTS 模拟次数
        max_moves: 每局最大步数
        data_augmentation: 数据增强
        verbose: 打印进度
        batch_size: GPU 批量大小（默认 64）
        timeout: GPU 超时时间（秒，默认 0.2）

    Returns:
        (all_game_data, stats): 所有游戏数据 + 统计信息
    """
    import threading

    # 创建共享 GPU 推理队列
    gpu_queue = SharedGPUQueue(net, device, batch_size=batch_size, timeout=timeout)

    all_game_data: List[Dict] = []
    stats = {
        'total_games': 0,
        'white_wins': 0,
        'black_wins': 0,
        'draws': 0,
        'total_steps': 0
    }

    # 用于收集结果的锁
    lock = threading.Lock()

    start_time = time.time()

    def worker_wrapper(game_id: int) -> Tuple[int, List[Dict], float]:
        """包装 worker，捕获异常"""
        try:
            return _game_worker(game_id, net, device, gpu_queue,
                              simulations, max_moves, data_augmentation)
        except Exception as e:
            print(f"  [Threaded] Game {game_id} failed: {e}")
            import traceback
            traceback.print_exc()
            return game_id, [], 0.0

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(worker_wrapper, game_id)
            for game_id in range(n_games)
        ]

        for future in futures:
            game_id, game_data, result = future.result()

            with lock:
                all_game_data.extend(game_data)
                stats['total_games'] += 1
                stats['total_steps'] += len(game_data)

                if result > 0:
                    stats['white_wins'] += 1
                elif result < 0:
                    stats['black_wins'] += 1
                else:
                    stats['draws'] += 1

                if verbose:
                    elapsed = time.time() - start_time
                    completed = stats['total_games']
                    rate = completed / elapsed if elapsed > 0 else 0
                    print(f"  [Threaded] Completed {completed}/{n_games} games "
                          f"({stats['white_wins']}W/{stats['black_wins']}B/{stats['draws']}D) "
                          f"· {rate:.1f} games/s")

    # 关闭 GPU 队列
    gpu_queue.shutdown()

    elapsed = time.time() - start_time
    if verbose:
        print(f"  [Threaded] All {n_games} games completed in {elapsed:.1f}s "
              f"({n_games / elapsed:.2f} games/sec)")

    return all_game_data, stats


if __name__ == "__main__":
    import torch
    import time

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    net = ChessNet().to(device)
    net.eval()

    print("Testing threaded self-play with shared GPU queue...")

    print("\n--- Single game test ---")
    gpu_queue = SharedGPUQueue(net, device, batch_size=64, timeout=0.2)

    game = ThreadedSelfPlayGame(net, device, gpu_queue, simulations=50, max_moves=50)
    game_data, result = game.play()

    gpu_queue.shutdown()

    print(f"\nGame completed!")
    print(f"  Steps: {len(game_data)}")
    print(f"  Result: {'White wins' if result > 0 else 'Black wins' if result < 0 else 'Draw'}")
    print(f"  Data samples: {len(game_data)}")

    print("\n--- Multi-game test ---")
    start = time.time()
    game_data, stats = generate_threaded_games(
        n_games=2,
        net=net,
        device=device,
        n_workers=2,
        simulations=50,
        max_moves=30,
        verbose=True
    )
    elapsed = time.time() - start
    print(f"\nTime: {elapsed:.1f}s")
    print(f"Samples: {len(game_data)}")
    print(f"Stats: W:{stats['white_wins']} B:{stats['black_wins']} D:{stats['draws']}")
