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
自对弈数据生成 - 两阶段批量 MCTS 版

核心优化：将"每8次模拟评估1次"改为"所有模拟完成后一次性评估所有节点"

两阶段策略:
- Phase 1: 运行所有 sims 次模拟，收集所有未评估节点（不反向传播）
- Phase 2: GPU 批量评估所有收集到的节点
- 优势: GPU batch 从 1-2 节点提升到 30-60 节点，利用率提升 20-30x

相比原版 "interleaved micro-batch" 策略:
- 原版: 8 sims → eval → 8 sims → eval (每次 1-2 nodes, 50+ 次 GPU 调用)
- 新版: 400 sims → eval (每次 30-60 nodes, ~1 次 GPU 调用)
"""
import torch
import numpy as np
from typing import List, Tuple, Dict, Optional, Set
import random
import threading
import time as _time

from src.chess_types import BoardState, STARTING_FEN, Move
from src.game_state import GameState, mirror_board_state, mirror_move
from src.network_pytorch import ChessNet, board_to_tensor, NUM_MOVES
from src.move_encoding import move_to_index
from src.transposition_table import TranspositionTable, TT_EXACT


# =============================================================================
# GPUMonitor — pynvml-based GPU utilization monitor with EMA smoothing
# =============================================================================
#
# Why this exists:
#   pynvml.nvmlDeviceGetUtilizationRates() samples at the NVIDIA driver level
#   (approx 1 second resolution). When GPU inference is < 5 ms (e.g. chess
#   MCTS batched eval), short pulses are missed and the reported utilization
#   is 0% — a sampling window artifact.
#
# Fix:
#   - Background thread samples pynvml at sample_interval_s (default 100 ms)
#   - Each sample is folded into an EMA (alpha-blended), smoothing out gaps
#   - Main thread calls .read() at N-game boundaries to get the current EMA
#
# Graceful fallback:
#   - If pynvml is unavailable (no NVIDIA driver, no GPU, ImportError), the
#     monitor degrades to a no-op. .available returns False, .read() returns
#     zeros. No exceptions escape.
# =============================================================================
class GPUMonitor:
    """Lightweight GPU utilization monitor with EMA smoothing.

    Designed to be safely used from the orchestrator process of a multiprocess
    self-play pipeline. Workers drive GPU inference; the orchestrator polls
    pynvml at high frequency via a background thread and exposes an EMA view
    that is robust to < 5 ms inference pulses.
    """

    def __init__(self, sample_interval_s: float = 0.1, ema_alpha: float = 0.3,
                 warn_on_unavailable: bool = True, device_index: int = 0):
        self.sample_interval = sample_interval_s
        self.alpha = ema_alpha
        self._device_index = device_index
        self._available = False
        self._handle = None
        self._lock = threading.Lock()
        self._ema = {
            'gpu_util': 0.0,
            'mem_util': 0.0,
            'mem_used_mb': 0.0,
            'power_w': 0.0,
        }
        self._max = {
            'gpu_util': 0.0,
            'mem_util': 0.0,
            'mem_used_mb': 0.0,
            'power_w': 0.0,
        }
        self._samples = 0
        self._errors = 0
        self._running = False
        self._thread = None

        try:
            import pynvml  # noqa: F401
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._available = True
        except Exception as e:
            if warn_on_unavailable:
                print(f"  [GPUMonitor] pynvml unavailable ({type(e).__name__}: {e}); "
                      f"GPU monitoring disabled")
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def start(self) -> None:
        """Start the background sampling thread. No-op if unavailable."""
        if not self._available or self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._sample_loop, daemon=True,
                                        name='GPU-Monitor')
        self._thread.start()

    def stop(self) -> None:
        """Stop the background sampling thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def close(self) -> None:
        """Stop the thread and release pynvml."""
        self.stop()
        if self._available:
            try:
                import pynvml
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._available = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def _sample_loop(self) -> None:
        import pynvml
        while self._running:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                power_w = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0

                raw = {
                    'gpu_util': float(util.gpu),
                    'mem_util': float(util.memory),
                    'mem_used_mb': float(mem.used) / (1024.0 ** 2),
                    'power_w': float(power_w),
                }

                with self._lock:
                    for k, v in raw.items():
                        # EMA: alpha * new + (1 - alpha) * old
                        self._ema[k] = self.alpha * v + (1.0 - self.alpha) * self._ema[k]
                        if v > self._max[k]:
                            self._max[k] = v
                    self._samples += 1
            except Exception:
                # Driver hiccup; count and continue
                with self._lock:
                    self._errors += 1

            _time.sleep(self.sample_interval)

    def read(self) -> dict:
        """Read current EMA + max values. Non-blocking, thread-safe."""
        with self._lock:
            if not self._available:
                return {
                    'available': False,
                    'ema': {k: 0.0 for k in self._ema},
                    'max': {k: 0.0 for k in self._max},
                    'samples': 0,
                    'errors': 0,
                }
            return {
                'available': True,
                'ema': dict(self._ema),
                'max': dict(self._max),
                'samples': self._samples,
                'errors': self._errors,
            }

    # ------------------------------------------------------------------
    # Test-friendly seam: a synchronous sample+update without spawning a
    # background thread. Used by tests to drive the EMA deterministically.
    # ------------------------------------------------------------------
    def sample_once_sync(self) -> dict:
        """Sample pynvml once on the calling thread and update the EMA.

        Bypasses the background thread. Returns a dict identical in shape
        to read(). Useful for unit tests that want to control timing.
        """
        if not self._available:
            return self.read()
        try:
            import pynvml
            util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            power_w = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            raw = {
                'gpu_util': float(util.gpu),
                'mem_util': float(util.memory),
                'mem_used_mb': float(mem.used) / (1024.0 ** 2),
                'power_w': float(power_w),
            }
            with self._lock:
                for k, v in raw.items():
                    self._ema[k] = self.alpha * v + (1.0 - self.alpha) * self._ema[k]
                    if v > self._max[k]:
                        self._max[k] = v
                self._samples += 1
        except Exception:
            with self._lock:
                self._errors += 1
        return self.read()


# MCTS 超参数
PUCT_C1 = 1.25  # PUCT 探索常数
DEFAULT_SIMULATIONS = 128000  # 每次决策的模拟次数（支持深度 30+ 搜索）

# 两阶段批量 MCTS 凑批参数（模块级常量，便于 benchmark 调优时 monkey-patch）
# 调优日期: 2026-06-12  调优人: 码灵 (subagent)  GPU: RTX 5070 Ti 16GB
# 调优方法: tests/bench_batch_tuning.py 全网格 5×5×3=75 cells × (1 warmup + 3 runs)
# 调优结论: mbs=64 (不变) + eth=64→32 在 sims≥6400 提速 1.6-9.4% (TT=True)
#           对 sims=800 保持中性 (≈0.4% 差异，在测量噪声内)
#           显存峰值稳定在 81MB (远低于 14GB 上限)
# 详见 tests/batch_tuning_results.md
DEFAULT_MAX_BATCH_SIZE = 64  # BatchEvaluator 单次 GPU 推理的 batch 上限
DEFAULT_EVAL_THRESHOLD = 32  # 收集满 N 个节点就触发一次 GPU 评估


class BatchEvaluator:
    """
    GPU 批量评估器

    负责:
    1. 收集待评估的叶节点（去重）
    2. 一次性批量 GPU 推理
    3. 扩展子节点（带 prior）
    """

    def __init__(self, net: ChessNet, device: torch.device, max_batch_size: int = 256):
        self.net = net
        self.device = device
        self.max_batch_size = max_batch_size
        self.pending_nodes: List[Tuple['MCTSNode', List[Move]]] = []
        self.expanded_set: Set['MCTSNode'] = set()

    def add(self, node: 'MCTSNode', legal_moves: List[Move]) -> bool:
        """收集一个需要评估的节点（去重）"""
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

        total = 0
        for i in range(0, len(self.pending_nodes), self.max_batch_size):
            batch = self.pending_nodes[i:i + self.max_batch_size]
            self._evaluate_batch(batch)
            total += len(batch)

        self.pending_nodes = []
        self.expanded_set.clear()
        return total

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
            # 注意: 不在这里更新 visit_count/value_sum
            # 这些在反向传播阶段由 Simulation 的调用者更新
            for move in legal_moves:
                move_idx = move_to_index(move)
                prior = float(policy[i, move_idx]) if move_idx < len(policy[i]) else 0.0

                new_state = node.state.make_move(move)
                child = MCTSNode(new_state, parent=node, move=move, prior=prior)
                # 存储网络评估值（从孩子的视角，即当前走子方）
                # raw value v = 网络对 parent 视角的评估（正=parent胜）
                # 孩子的视角相反：孩子的 cached_value = -v
                child._cached_value = -float(values[i])
                node.children[move] = child


class MCTSNode:
    """MCTS 树节点"""

    __slots__ = ('state', 'parent', 'move', 'prior', 'children',
                 'visit_count', 'value_sum', '_cached_value')

    def __init__(self, state: GameState, parent: Optional['MCTSNode'] = None,
                 move: Optional[Move] = None, prior: float = 0.0):
        self.state = state
        self.parent = parent
        self.move = move
        self.prior = prior

        self.children: Dict[Move, 'MCTSNode'] = {}
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self._cached_value: float = 0.0

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return self._cached_value  # 未评估时返回缓存值（来自 prior）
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
    自对弈用的 MCTS（两阶段批量评估版）

    策略:
    - Phase 1: 运行所有 sims 次模拟，收集所有未评估节点
    - Phase 2: 一次性批量 GPU 评估所有节点
    - 优势: GPU batch 从 1-2 节点提升到 30-60 节点
    """

    def __init__(self, net: ChessNet, device: torch.device, simulations: int = DEFAULT_SIMULATIONS, use_tt: bool = True, seed: Optional[int] = None):
        self.net = net
        self.device = device
        self.simulations = simulations
        self.root: Optional[MCTSNode] = None
        self.evaluator: Optional[BatchEvaluator] = None
        self.tt = TranspositionTable(size_mb=256) if use_tt else None
        # L1 fix (2026-06-12): 用 self.seed 创建独立 RNG 实例，
        # 避免 np.random.default_rng() 不受 global seed 影响的问题
        self.seed = seed
        self._rng = np.random.default_rng(seed=seed)

    def search(self, state: GameState, temperature: float = 0.0) -> Tuple[Move, List[Tuple[Move, float]]]:
        """执行 MCTS 搜索（动态阈值批量评估版）"""
        self.root = MCTSNode(state)
        # Reuse evaluator if already set (allows injection of custom evaluator for testing)
        if self.evaluator is None:
            self.evaluator = BatchEvaluator(self.net, self.device, max_batch_size=DEFAULT_MAX_BATCH_SIZE)
        self.evaluator.pending_nodes = []
        self.evaluator.expanded_set = set()

        # 动态阈值参数：每收集 N 个节点就评估一次
        # 读取模块级常量（benchmark 可 monkey-patch 来测不同配置）
        EVAL_THRESHOLD = DEFAULT_EVAL_THRESHOLD

        # ============================================================
        # AlphaZero 风格：根部加 Dirichlet 噪声打破自对弈对称性
        # 0.3 * Dirichlet(0.3) 噪声叠加到网络先验上
        # ============================================================
        # L1 fix: 使用 self._rng（受 self.seed 控制）确保可复现
        np_rng = self._rng

        # 先运行一次评估让根节点展开子节点（如果有的话）
        if not self.root.is_expanded():
            legal_moves = self.root.state.get_legal_moves()
            if len(legal_moves) > 0:
                self.evaluator.add(self.root, legal_moves)
                self.evaluator.evaluate()

        # 给根节点的每个子节点加入 Dirichlet 噪声
        if len(self.root.children) > 0:
            num_children = len(self.root.children)
            dirichlet_noise = np_rng.dirichlet(np.full(num_children, 0.3))  # AlphaZero: alpha=0.3
            for (move, child), noise in zip(self.root.children.items(), dirichlet_noise):
                # 原始网络先验（来自 prior）
                original_prior = max(child.prior, 1e-8)
                # AlphaZero: (1 - 0.25) * p + 0.25 * noise
                noisy_prior = 0.75 * original_prior + 0.25 * noise
                child.prior = noisy_prior

        # ============================================================
        # Phase 1: 运行所有模拟，收集未评估节点（边收边评）
        # ============================================================
        for _ in range(self.simulations):
            self._collect_simulation(self.root)

            # 动态评估：满 N 个节点就评一次
            if self.evaluator.size() >= EVAL_THRESHOLD:
                self.evaluator.evaluate()

        # ============================================================
        # Phase 2: 评估剩余节点
        # ============================================================
        if not self.evaluator.is_empty():
            num_evaluated = self.evaluator.evaluate()
            # print(f"  [DynamicBatch] Evaluated {num_evaluated} nodes on GPU")

        # ============================================================
        # Phase 3: 重新运行所有模拟，这次带真实 value（用于反向传播）
        # ============================================================
        for _ in range(self.simulations):
            self._backup_simulation(self.root)

        move_probs = self._get_move_probs(self.root, temperature=temperature)

        if move_probs:
            best_move = max(move_probs, key=lambda x: x[1])[0]
        else:
            best_move = state.get_legal_moves()[0] if state.get_legal_moves() else None

        return best_move, move_probs

    def get_equilibrium_value(self) -> float:
        """
        返回 MCTS 根节点的均衡值（equilibriium value）。
        这是 Phase 3 反向传播后，root.value_sum / root.visit_count，
        代表 MCTS 对当前局面从"即将走棋方"视角的评估。
        
        范围约在 [-1, +1]，反映 MCTS 对当前玩家优劣的判断。
        """
        if self.root is None:
            return 0.0
        if self.root.visit_count == 0:
            return 0.0
        return self.root.value_sum / self.root.visit_count

    def get_net_evaluation(self) -> float:
        """
        直接用神经网络评估当前根局面的值（无需 MCTS）。
        返回 "即将走棋方视角" 的 value 估计，范围 [-1, +1]。
        用于 SelfPlayGame 的训练数据生成，提供非终局局面的学习信号。
        """
        if self.root is None:
            return 0.0
        from src.network_pytorch import board_to_tensor
        import torch
        state_tensor = board_to_tensor(self.root.state.board).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, value = self.net(state_tensor)
        return float(value.item())

    def _collect_simulation(self, node: MCTSNode) -> float:
        """
        Phase 1 模拟：只收集未评估节点，不反向传播

        发现未评估节点 → 加入 batch → 返回 0.0（暂时值）
        已评估节点 → PUCT 选择 → 递归继续
        终局 → 返回终局值
        """
        import math

        if node.is_terminal():
            return self._get_terminal_value(node.state)

        if not node.is_expanded():
            # 先检查置换表
            if self.tt is not None:
                tt_entry = self.tt.probe(node.state.zobrist_key)
                if tt_entry is not None:
                    # 使用缓存的评估值
                    node._cached_value = tt_entry.value
                    return 0.0
            
            legal_moves = node.state.get_legal_moves()
            if len(legal_moves) == 0:
                return self._get_terminal_value(node.state)

            self.evaluator.add(node, legal_moves)
            # 返回 0.0 表示"还不知道这个节点的价值"
            # 后续会被真实评估值覆盖
            return 0.0

        move = self._puct_select(node)
        child = node.children[move]

        value = self._collect_simulation(child)

        return value

    def _backup_simulation(self, node: MCTSNode) -> float:
        """
        Phase 3 模拟：使用真实评估值进行反向传播

        在 Phase 2 之后调用，此时所有节点都已评估完毕
        """
        import math

        if node.is_terminal():
            # 终端节点：记录访问并返回终局价值
            node.visit_count += 1
            terminal_value = self._get_terminal_value(node.state)
            node.value_sum += terminal_value
            # 返回时需要从"当前走棋方视角"翻转到"父节点视角"
            # 因为父节点是"即将走棋的一方"，视角相反
            # terminal_value 已经是从父节点视角的值（父节点刚走完，terminal是子的视角）
            # 但下一层递归返回时会再次negate，所以这里要先negate一次
            return -terminal_value

        if not node.is_expanded():
            # 未展开节点：使用 Phase 2 批量评估缓存的网络值
            # _cached_value 在 BatchEvaluator._evaluate_batch 中被设置为 -v(子节点视角)
            # 对从未被评估的节点，_cached_value 默认为 0.0（正确，返回 0）
            node.visit_count += 1
            cached = node._cached_value
            node.value_sum += cached
            # 返回时翻转视角（即将走棋方 → 父节点视角）
            return -cached

        move = self._puct_select(node)
        child = node.children[move]

        value = self._backup_simulation(child)

        # 反向传播
        node.visit_count += 1
        node.value_sum += value

        # 存储到置换表
        if self.tt is not None and node.is_expanded() and node.visit_count > 0:
            best_move = None
            if node.children:
                best_child = max(node.children.items(), key=lambda x: x[1].visit_count)[0]
                best_move = (best_child[0], best_child[1]) if isinstance(best_child, tuple) else None
            
            self.tt.store(
                zobrist_key=node.state.zobrist_key,
                depth=0,
                value=node.value,
                flag=TT_EXACT,
                best_move=best_move
            )

        return -value if node.parent is not None else value

    def _puct_select(self, node: MCTSNode) -> Move:
        """PUCT 选择算法"""
        import math

        best_score = float('-inf')
        best_moves = []

        parent_visits = node.visit_count + 1
        log_parent = math.log(parent_visits)

        for move, child in node.children.items():
            prior = max(child.prior, 1e-8)
            q = child.value
            u = PUCT_C1 * prior * math.sqrt(log_parent) / (1 + child.visit_count)
            score = q + u

            if score > best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)

        # L1 fix: 用 self._rng（受 self.seed 控制）打破平局
        # 用 integers + indexing 避免 numpy.choice 把结果包成 0-d ndarray（dict key 不可哈希）
        idx = self._rng.integers(0, len(best_moves))
        return best_moves[idx]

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
        # MCTS 均衡值：在搜索后立即记录，反映"即将走棋方"视角
        self.mcts_equilibrium: List[float] = []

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

            # AlphaZero-style temperature schedule:
            # 前10步高温探索（temperature=1.0），之后低温利用（temperature=0）
            num_moves_made = len(self.states) // (1 if not self.data_augmentation else 2)
            temperature = 1.0 if num_moves_made < 10 else 0.0
            best_move, move_probs = self.mcts.search(self.state, temperature=temperature)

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

            # 记录 MCTS 均衡值（"即将走棋方"视角），用于非终局位置的训练目标
            # 关键修复（v2）：使用 MCTS equilibrium value，而非神经网络直接评估
            # 
            # 原因：迭代1时网络未经训练，value head 输出≈0.5（随机初始化）
            # 若用神经网络直接评估，所有训练样本的 value 标签都集中在±0.5 附近
            # MSE(0.5, 0.5) ≈ 0.027——这"看似小"的 loss 是"预测常数"的假象，
            # 不是真正的学习，导致 value head 无法收敛
            #
            # MCTS equilibrium value 会将终局 outcome（+1/-1）反向传播到所有祖先节点，
            # 即使是中局局面也往往有远大于±0.5 的信号（接近终局的节点尤为明显）
            mcts_val = self.mcts.get_equilibrium_value()
            self.mcts_equilibrium.append(mcts_val)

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
                # 镜像样本取反 mcts_val：
                # mcts_val = 网络对根状态(白先)的评估
                # 镜像后 state 已翻转但网络仍评估原始根状态，
                # 翻转视角（黑先=原白先）→ value 取反
                self.mcts_equilibrium.append(-mcts_val)

            self.state = self.state.make_move(best_move)

        # ============================================================
        # 分配 value 训练目标（转换为当前走棋方视角）
        # ============================================================
        # 混合策略: 自然终局用 game_result，截断游戏用 mcts_equilibrium
        #
        # 自然终局 (checkmate/stalemate/三次重复/50步和棋):
        #   game_result 是白方视角 (+1=白赢)，需转换到当前走棋方视角
        #   白方走棋: value = game_result
        #   黑方走棋: value = -game_result
        #
        # 截断游戏 (max_moves / best_move=None):
        #   mcts_equilibrium[i] 已经是当前走棋方视角，直接使用
        #   白方走棋: value = mcts_equilibrium[i] (白方视角)
        #   黑方走棋: value = mcts_equilibrium[i] (黑方视角)
        #
        # 原始样本: 偶数 i → 白方走棋；奇数 i → 黑方走棋
        # 镜像样本: 偶数 i → 黑方走棋；奇数 i → 白方走棋（互换）
        game_ended_naturally = is_over
        self.values = self._assign_values(game_ended_naturally=is_over, game_result=game_result)

        for i in range(len(self.states)):
            game_data.append({
                'state': self.states[i],
                'policy': self.policies[i],
                'value': self.values[i],
                'mirror': self.mirror_flags[i]
            })

        return game_data, game_result

    def _assign_values(self, game_ended_naturally: bool, game_result: float) -> List[float]:
        """
        为每个样本分配 value 训练目标。

        视角规则（关键）:
        - step_idx = i // 2（每步 2 个样本：original + mirror）
        - 原始样本在 step_idx 为偶数时白方走棋、为奇数时黑方走棋
        - 镜像样本翻转走棋方（白→黑、黑→白）

        训练目标（value head 输出"当前走棋方"视角）:
        - 自然终局 (game_ended_naturally=True):
            * game_result 是白方视角 (+1 白赢, -1 黑赢, 0 和棋)
            * 需转换为当前走棋方视角
        - 截断游戏 (game_ended_naturally=False):
            * mcts_equilibrium[i] 已经是当前走棋方视角，直接使用
        """
        values = []
        for i in range(len(self.states)):
            step_idx = i // 2
            is_white_to_move = ((step_idx % 2 == 0) != self.mirror_flags[i])
            if game_ended_naturally:
                val = game_result
                value = val if is_white_to_move else -val
            else:
                value = self.mcts_equilibrium[i]
            values.append(value)
        return values

    def _move_to_index(self, move: Move) -> int:
        return move_to_index(move)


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
    import time

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    net = ChessNet().to(device)
    net.eval()

    print("Testing self-play with Two-Phase Batch MCTS...")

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
    start = time.time()
    game_data, stats = generate_self_play_data(
        net, device, num_games=2, simulations=50, max_moves=30, verbose=True
    )
    elapsed = time.time() - start
    print(f"\nTime: {elapsed:.1f}s")
    print(f"Samples: {len(game_data)}")
    print(f"Stats: W:{stats['white_wins']} B:{stats['black_wins']} D:{stats['draws']}")

# =============================================================================
# 多进程并行自对弈（从 self_play_parallel.py 合并）
# =============================================================================

import os
import tempfile
import time
from multiprocessing import Pool, cpu_count
import multiprocessing

WorkerGameResult = List[Dict]


def run_self_play_game(args_tuple: Tuple) -> WorkerGameResult:
    """
    Worker 函数：在一局自对弈游戏中生成训练数据

    每个 worker 进程:
    1. 从权重文件加载当前网络权重
    2. 跑一局完整的自对弈
    3. 返回该局的 (states, policies, values) 列表

    Args:
        args_tuple: (game_id, weight_path, device_str, simulations, max_moves, data_augmentation)

    Returns:
        List[Dict]: 该局所有样本数据
    """
    (game_id, weight_path, device_str, simulations, max_moves,
     data_augmentation) = args_tuple

    # 每个 worker 创建自己的 net 实例并从文件加载权重
    device = torch.device(device_str)

    # 先加载 checkpoint 读取元数据，再用对应结构加载权重
    checkpoint = torch.load(weight_path, map_location=device)
    channels = checkpoint.get('channels', 192)  # 兼容旧 checkpoint（默认 192）
    net = ChessNet(channels=channels)
    net = net.to(device)
    net.load_state_dict(checkpoint['net_state_dict'])
    net.eval()

    # 跑一局游戏
    game = SelfPlayGame(
        net=net,
        device=device,
        simulations=simulations,
        max_moves=max_moves,
        data_augmentation=data_augmentation
    )
    game_data, result = game.play()

    return game_data


def _set_mp_start_method():
    """设置 multiprocessing start method 为 spawn（WSL2/Linux CUDA 环境必须）"""
    try:
        ctx = multiprocessing.get_context('spawn')
    except ValueError:
        ctx = multiprocessing  # fallback
    return ctx


def generate_parallel_games(
    n_games: int,
    net: ChessNet,
    device: torch.device,
    n_workers: int = 8,
    simulations: int = DEFAULT_SIMULATIONS,
    max_moves: int = 400,
    data_augmentation: bool = True,
    verbose: bool = True,
    weight_path: Optional[str] = None,
    gpu_monitor_every_n: int = 10,
    gpu_monitor_jsonl_path: Optional[str] = "metrics/gpu_monitor.jsonl",
    gpu_monitor_sample_interval_s: float = 0.1,
    gpu_monitor_ema_alpha: float = 0.3,
) -> Tuple[List[Dict], Dict]:
    """
    并行生成多局自对弈训练数据

    主进程:
    1. 将当前网络权重写入临时文件
    2. 创建 n_workers 个 worker 进程
    3. 用 imap_unordered 异步收集结果
    4. 所有局完成后汇总数据
    5. (Optional) 后台采样 GPU 利用率，每 N 局打印一次 + 周期写 jsonl

    Args:
        n_games: 总局数
        net: 当前神经网络
        device: CUDA 设备
        n_workers: 并行 worker 数量（默认 8）
        simulations: 每步的 MCTS 模拟次数
        max_moves: 每局最大步数
        data_augmentation: 是否做数据增强（镜像）
        verbose: 是否打印进度
        weight_path: 权重文件路径（用于 workers 加载）
        gpu_monitor_every_n: 每完成 N 局采样/打印/写一次 GPU 指标（默认 10）
        gpu_monitor_jsonl_path: 周期写入的 jsonl 路径；设为 None/"" 关闭写盘
        gpu_monitor_sample_interval_s: 后台 pynvml 采样间隔（秒）
        gpu_monitor_ema_alpha: EMA 平滑系数（越大越敏感）

    Returns:
        (all_game_data, stats): 所有游戏数据 + 统计信息
    """
    # 限制 worker 数量不超过 CPU 核心数
    actual_workers = min(n_workers, cpu_count())
    if verbose and n_workers > cpu_count():
        print(f"  [Parallel] Requested {n_workers} workers, using {actual_workers} (CPU cores)")

    # 动态选择 weight_path（避免 temp 文件竞争）
    if weight_path is None:
        # 写入临时文件（每个进程用唯一名字避免竞争）
        # 注意: state_dict 可能还在 GPU，先移到 CPU 再保存
        temp_dir = tempfile.gettempdir()
        weight_path = os.path.join(temp_dir, "chess_net_weights.pt")
        # 主动移到 CPU 避免 CUDA 状态在 worker 加载时出问题
        state_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
        channels = state_cpu['input_conv.conv.weight'].shape[0]  # 从权重反推
        torch.save({
            'net_state_dict': state_cpu,
            'optimizer_state_dict': {},  # 不需要
            'scheduler_state_dict': {},
            'best_loss': float('inf'),
            'channels': channels,
        }, weight_path)
        # 确保文件完全写入磁盘后再启动 worker
        os.sync()

    # 构建任务参数：每局游戏一个任务
    tasks: List[Tuple] = []
    for game_id in range(n_games):
        tasks.append((
            game_id,
            weight_path,
            str(device),
            simulations,
            max_moves,
            data_augmentation
        ))

    all_game_data: List[Dict] = []
    stats = {
        'total_games': 0,
        'white_wins': 0,
        'black_wins': 0,
        'draws': 0,
        'total_steps': 0
    }

    start_time = time.time()

    # ------------------------------------------------------------------
    # GPU 监控初始化
    # ------------------------------------------------------------------
    # 只在 CUDA 设备时启用监控；CPU 设备无意义
    gpu_monitor = None
    gpu_log_path = None
    if device.type == 'cuda':
        gpu_monitor = GPUMonitor(
            sample_interval_s=gpu_monitor_sample_interval_s,
            ema_alpha=gpu_monitor_ema_alpha,
            warn_on_unavailable=verbose,
        )
        if gpu_monitor.available and gpu_monitor_jsonl_path:
            os.makedirs(os.path.dirname(gpu_monitor_jsonl_path) or '.', exist_ok=True)
            gpu_log_path = gpu_monitor_jsonl_path
        gpu_monitor.start()
    elif verbose:
        print(f"  [GPUMonitor] Skipped (device={device}, not cuda)")

    # WSL2/Linux + CUDA: 必须使用 spawn 避免 CUDA 在 fork 子进程中重新初始化
    try:
        ctx = multiprocessing.get_context('spawn')
        pool_class = ctx.Pool
    except ValueError:
        pool_class = Pool

    # 使用 imap_unordered：谁先完成谁先返回，最大化 CPU 利用
    try:
        with pool_class(processes=actual_workers) as pool:
            # chunksize: 每次给 worker 一大块任务，减少 IPC 开销
            chunksize = max(1, n_games // (actual_workers * 4))

            if verbose:
                print(f"  [Parallel] Starting {n_games} games with {actual_workers} workers "
                      f"(chunksize={chunksize})...")

            import json as _json

            for i, game_data in enumerate(pool.imap_unordered(run_self_play_game, tasks,
                                                                chunksize=chunksize)):
                all_game_data.extend(game_data)
                stats['total_games'] += 1
                stats['total_steps'] += len(game_data)

                # 从 game_data 最后一个样本推断该局结果
                # is_game_over() 返回的 value: 白胜=+1, 黑胜=-1, 和棋=0
                # 这个值是"当前 to_move 方"视角，与具体谁刚走完无关
                if game_data:
                    last_value = game_data[-1]['value']
                    if last_value > 0:
                        stats['white_wins'] += 1
                    elif last_value < 0:
                        stats['black_wins'] += 1
                    else:
                        stats['draws'] += 1

                # 进度报告：每完成 10% 或每 2 秒打印一次
                if verbose and (i + 1) % max(1, n_games // 10) == 0:
                    elapsed = time.time() - start_time
                    rate = (i + 1) / elapsed if elapsed > 0 else 0
                    gpu_str = ""
                    if gpu_monitor is not None and gpu_monitor.available:
                        snap = gpu_monitor.read()
                        ema = snap['ema']
                        gpu_str = (f" | GPU util={ema['gpu_util']:5.1f}%  "
                                   f"mem={ema['mem_used_mb']:6.0f}MB  "
                                   f"power={ema['power_w']:4.0f}W  "
                                   f"peak={snap['max']['gpu_util']:5.1f}%  "
                                   f"n_samples={snap['samples']}")
                    print(f"  [Parallel] Completed {i + 1}/{n_games} games "
                          f"({stats['white_wins']}W/{stats['black_wins']}B/{stats['draws']}D) "
                          f"· {rate:.1f} games/s{gpu_str}")

                # GPU 指标周期采样（每 N 局一次）+ 写 jsonl
                if (gpu_monitor is not None and gpu_monitor.available
                        and (i + 1) % max(1, gpu_monitor_every_n) == 0):
                    snap = gpu_monitor.read()
                    if gpu_log_path is not None:
                        record = {
                            'ts': _time.time(),
                            'games_completed': i + 1,
                            'games_total': n_games,
                            'elapsed_s': _time.time() - start_time,
                            'n_workers': actual_workers,
                            'simulations': simulations,
                            'ema': snap['ema'],
                            'peak': snap['max'],
                            'samples': snap['samples'],
                            'errors': snap['errors'],
                        }
                        try:
                            with open(gpu_log_path, 'a') as f:
                                f.write(_json.dumps(record) + '\n')
                        except OSError as e:
                            if verbose:
                                print(f"  [GPUMonitor] jsonl write failed: {e}")
    finally:
        # 无论 pool 是否正常关闭，都要停掉监控线程
        if gpu_monitor is not None:
            gpu_monitor.close()

    elapsed = _time.time() - start_time
    if verbose:
        print(f"  [Parallel] All {n_games} games completed in {elapsed:.1f}s "
              f"({n_games / elapsed:.2f} games/sec)")

    return all_game_data, stats
