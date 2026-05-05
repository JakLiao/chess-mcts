#!/usr/bin/env python3
"""
UCI 引擎接口 - ChessMCTS (批量推理版 v2)

核心优化：非阻塞批量评估
- 模拟线程不等待 GPU 结果，继续探索树
- 专门的评估线程持续监控待评估节点，批量送 GPU
- 使用非阻塞队列 + 事件通知，结果通过 marker 映射查找
"""
import sys, os, argparse, time, threading, socket, math, traceback
import numpy as np
import torch
from typing import Optional, List, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor

from src.network_pytorch import ChessNet, board_to_tensor
from src.chess_types import BoardState, Move, STARTING_FEN
from src.move_encoding import move_to_index, index_to_move
from src.transposition_table import TranspositionTable, TT_EXACT

NUM_SIMS_PER_BATCH = 16


# ---------------------------------------------------------------------------
# 非阻塞批量收集器
# ---------------------------------------------------------------------------

class _PendingLeaf:
    __slots__ = ('mcts_id', 'state_key', 'state', 'legal_moves')
    def __init__(self, mcts_id: int, state_key: str, state: BoardState, legal_moves: List[Move]):
        self.mcts_id = mcts_id
        self.state_key = state_key
        self.state = state
        self.legal_moves = legal_moves


class BatchCollectorNB:
    """
    非阻塞批量收集器（线程安全）

    设计：
    - add() 非阻塞：往队列里加节点，立即返回（是否已存在的标记）
    - 专门的评估线程持续从队列取节点，凑满 batch 后送 GPU
    - 结果存入 results_map，以 (mcts_id, state_key) 为 key
    - get_result() 非阻塞查结果；若结果未就绪，返回 None
    - wait_result() 阻塞等待（用事件通知）
    """

    def __init__(self, net: ChessNet, device: str, max_batch: int = 256):
        self.net = net
        self.device = device
        self.max_batch = max_batch

        self._lock = threading.Lock()
        self._pending_queue: List[_PendingLeaf] = []   # 待评估队列
        self._pending_keys: set = set()               # (mcts_id, state_key) 去重
        self._results: Dict[tuple, Tuple[np.ndarray, float]] = {}  # (mcts_id, state_key) -> result
        self._waiting: Dict[tuple, threading.Event] = {}           # 等待特定结果

        self._stop = False
        self._eval_thread: Optional[threading.Thread] = None

    @staticmethod
    def _state_key(state: BoardState) -> str:
        # 兼容 BoardState（board 是 numpy 2D 数组）和 GameState（board 是 BoardState 对象）
        board_arr = getattr(state, 'board_array', state.board)
        parts = [str(int(board_arr[r][c])) for r in range(8) for c in range(8)]
        parts.append('w' if state.side_to_move else 'b')
        return ','.join(parts)

    def start(self):
        """启动评估线程"""
        if self._eval_thread is None or not self._eval_thread.is_alive():
            self._eval_thread = threading.Thread(target=self._eval_loop, daemon=True)
            self._eval_thread.start()

    def stop(self):
        self._stop = True
        if self._eval_thread:
            self._eval_thread.join(timeout=2000)

    def _eval_loop(self):
        """评估线程：持续凑 batch 并送 GPU"""
        while not self._stop:
            time.sleep(0.0005)  # 50μs 轮询，避免 busy-wait

            with self._lock:
                if len(self._pending_queue) == 0:
                    continue

                # 凑 batch（最多 max_batch）
                batch = self._pending_queue[:self.max_batch]
                self._pending_queue = self._pending_queue[self.max_batch:]
                for leaf in batch:
                    self._pending_keys.discard((leaf.mcts_id, leaf.state_key))

            # GPU 推理（锁外执行）
            tensors = [board_to_tensor(leaf.state) for leaf in batch]
            batch_tensor = torch.stack(tensors)

            with torch.no_grad():
                pol_logits, vals = self.net(batch_tensor.to(self.device))

            policies = torch.softmax(pol_logits, dim=1).cpu().numpy()
            values = vals.cpu().numpy().flatten()

            # 分发结果（持有锁）
            with self._lock:
                for i, leaf in enumerate(batch):
                    marker = (leaf.mcts_id, leaf.state_key)
                    self._results[marker] = (policies[i], float(values[i]))
                    ev = self._waiting.pop(marker, None)
                    if ev is not None:
                        ev.set()

    def add(self, mcts_id: int, state: BoardState, legal_moves: List[Move]) -> bool:
        """非阻塞添加，返回是否成功添加（False=已存在）"""
        sk = self._state_key(state)
        marker = (mcts_id, sk)
        with self._lock:
            if marker in self._pending_keys:
                return False
            self._pending_keys.add(marker)
            self._pending_queue.append(_PendingLeaf(mcts_id, sk, state, legal_moves))
            return True

    def size(self) -> int:
        with self._lock:
            return len(self._pending_queue)

    def get_result_noblock(self, mcts_id: int, state: BoardState) -> Optional[Tuple[np.ndarray, float]]:
        """非阻塞获取结果（返回 None 表示未就绪）"""
        sk = self._state_key(state)
        marker = (mcts_id, sk)
        with self._lock:
            return self._results.pop(marker, None)

    def wait_result(self, mcts_id: int, state: BoardState, timeout: float = 5.0) -> Optional[Tuple[np.ndarray, float]]:
        """阻塞等待结果（超时则强制评估）"""
        sk = self._state_key(state)
        marker = (mcts_id, sk)

        # 快速路径
        with self._lock:
            if marker in self._results:
                return self._results.pop(marker)

        # 慢路径：等待事件
        ev = threading.Event()
        with self._lock:
            if marker in self._results:
                return self._results.pop(marker)
            self._waiting[marker] = ev

        # 等待（带超时）
        if not ev.wait(timeout=timeout):
            # 超时：强制触发一次评估（凑当前所有 pending）
            with self._lock:
                if marker in self._results:
                    self._waiting.pop(marker, None)
                    return self._results.pop(marker)
                # 还没有？说明评估线程出了问题，直接评估
                self._waiting.pop(marker, None)
            return None

        with self._lock:
            return self._results.pop(marker, None)


# ---------------------------------------------------------------------------
# MCTS Node
# ---------------------------------------------------------------------------

class MCTSNode:
    __slots__ = ('state', 'parent', 'move', 'prior', 'children',
                 'visit_count', 'value_sum', 'expanded', 'pending_value')

    def __init__(self, state: BoardState, parent: Optional['MCTSNode'] = None,
                 move: Optional[Move] = None, prior: float = 0.0):
        self.state: BoardState = state
        self.parent: Optional[MCTSNode] = parent
        self.move: Optional[Move] = move
        self.prior: float = prior
        self.children: Dict[Move, 'MCTSNode'] = {}
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.expanded: bool = False
        self.pending_value: Optional[float] = None  # 等待中的评估值

    @property
    def value(self) -> float:
        return 0.0 if self.visit_count == 0 else self.value_sum / self.visit_count

    def is_expanded(self) -> bool:
        return self.expanded

    def is_terminal(self) -> bool:
        legal = self.state.generate_legal_moves()
        if not legal:
            return True
        if self.state.half_move_clock >= 100:
            return True
        return False


# ---------------------------------------------------------------------------
# MCTS Searcher
# ---------------------------------------------------------------------------

PUCT_C1 = 1.25


class MCTS:
    """MCTS 搜索器（批量推理 + 多线程并行搜索）"""

    def __init__(self, network, num_simulations: int = 100, device: str = 'cpu',
                 num_threads: int = 1, batch_collector: Optional[BatchCollectorNB] = None,
                 tt: Optional[TranspositionTable] = None):
        self.network = network
        self.network.eval()
        self.num_simulations = num_simulations
        self.device = device
        self.num_threads = num_threads
        self.tt = tt
        self.root: Optional[MCTSNode] = None
        self._stop_flag = False
        self._mcts_id = id(self)

        if batch_collector is None:
            self._collector: BatchCollectorNB = BatchCollectorNB(network, device)
        else:
            self._collector = batch_collector

        self._collector.start()

    @staticmethod
    def _state_key(state: BoardState) -> int:
        return state.zobrist_key

    def search(self, state: BoardState,
               max_depth: Optional[int] = None,
               max_time_ms: Optional[int] = None,
               multipv: int = 1,
               callback=None,
               num_simulations: Optional[int] = None) -> Tuple[Move, float, List[Tuple[Move, float]]]:
        self._stop_flag = False

        # 如果没有指定 num_simulations，用实例默认值
        # 如果指定了 max_depth 但 num_simulations 太小，扩大上限（深度约束优先）
        if num_simulations is None:
            num_simulations = self.num_simulations
        if max_depth is not None and num_simulations < 100000:
            num_simulations = 100000

        # 增量树复用：如果 root 存在，尝试复用子树
        if self.root is not None:
            state_key = self._state_key(state)
            if state_key == self._state_key(self.root.state):
                # 同一局面，直接复用现有树
                pass
            else:
                # 查找当前状态是否是 root 的某个子节点
                child_state = None
                best_move = None
                for move, child in self.root.children.items():
                    if self._state_key(child.state) == state_key:
                        child_state = child.state
                        best_move = move
                        break
                if child_state is not None:
                    # 复用该子节点的子树作为新 root
                    self.root = self.root.children[best_move]
                    self.root.parent = None
                    self.root.move = None
                else:
                    # 局面不同，丢弃旧树，重新开始
                    self.root = MCTSNode(state)
        else:
            self.root = MCTSNode(state)

        start_time = time.time()
        depth_reached = [0]

        # 多线程模式有 deadlock bug，暂时强制单线程搜索
        self._search_single(start_time, max_depth, max_time_ms, callback, depth_reached,
                            num_simulations=num_simulations)

        move_probs = self._get_move_probs(self.root)
        if not move_probs:
            legal = self.root.state.generate_legal_moves()
            if legal:
                return legal[0], 0.0, []
            return (0, 0), 0.0, []

        move_probs_sorted = sorted(move_probs, key=lambda x: x[1], reverse=True)
        best_move = move_probs_sorted[0][0]
        best_value = self.root.children[best_move].value if best_move in self.root.children else 0.0

        return best_move, best_value, move_probs_sorted

    def _search_single(self, start_time, max_depth, max_time_ms, callback, depth_reached,
                         num_simulations: int):
        sim = 0
        depth_limit_reached = False
        EXTRA_SIMS = 100  # 达到深度限制后，再跑100次模拟让结果稳定

        while not self._stop_flag and sim < num_simulations:
            sim += 1
            depth = self._run_simulation(self.root)
            depth_reached[0] = max(depth_reached[0], depth)

            elapsed_ms = (time.time() - start_time) * 1000

            if callback:
                nodes = sum(c.visit_count for c in self.root.children.values()) + 1
                nps = nodes / max(elapsed_ms / 1000, 0.001)
                callback(depth_reached[0], depth, nodes, nps)

            # 深度限制检查：达到后继续跑少量模拟让结果稳定
            if max_depth and depth_reached[0] >= max_depth:
                if not depth_limit_reached:
                    depth_limit_reached = True
                    # 简单方案：再跑固定100次模拟就停止
                    num_simulations = min(sim + EXTRA_SIMS, num_simulations)

            if max_time_ms and elapsed_ms >= max_time_ms:
                break

    def _search_parallel(self, start_time, max_depth, max_time_ms, callback, depth_reached,
                          num_simulations: int, num_threads: int):
        def worker():
            local_root = MCTSNode(self.root.state)
            sim = 0
            while not self._stop_flag and sim < num_simulations:
                sim += 1
                depth = self._run_simulation(local_root)
                depth_reached[0] = max(depth_reached[0], depth)

                elapsed_ms = (time.time() - start_time) * 1000
                if max_depth and depth_reached[0] >= max_depth:
                    break
                if max_time_ms and elapsed_ms >= max_time_ms:
                    break

        with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
            futures = [executor.submit(worker) for _ in range(self.num_threads)]
            for f in futures:
                try:
                    f.result()
                except Exception:
                    pass

    # 模拟深度限制（防止无限循环）
    MAX_SIMULATION_DEPTH = 800

    def _run_simulation(self, node: MCTSNode) -> int:
        depth = 0
        current = node

        while not self._stop_flag:
            # 检查模拟深度限制
            if depth >= self.MAX_SIMULATION_DEPTH:
                # 到达模拟深度限制，用当前节点的评估值作为结果
                val = current.value if current.visit_count > 0 else 0.0
                self._backup(current, val)
                return depth

            if current.is_terminal():
                val = self._terminal_value(current.state)
                self._backup(current, val)
                return depth

            if not current.is_expanded():
                legal = current.state.generate_legal_moves()
                if not legal:
                    val = self._terminal_value(current.state)
                    self._backup(current, val)
                    return depth + 1

                key = current.state.zobrist_key

                # TT 查找
                tt_hit = False
                if self.tt is not None:
                    tt_entry = self.tt.probe(key)
                    if tt_entry is not None:
                        value_scalar = tt_entry.value
                        tt_hit = True

                if not tt_hit:
                    # 注册到批量收集器（非阻塞）
                    added = self._collector.add(self._mcts_id, current.state, legal)
                    if not added:
                        # 节点已在队列中，跳过
                        return depth + 1

                    # 非阻塞尝试获取结果
                    result = self._collector.get_result_noblock(self._mcts_id, current.state)
                    if result is not None:
                        policy, value_scalar = result
                    else:
                        # 结果未就绪，阻塞等待（同时评估线程在凑 batch）
                        result = self._collector.wait_result(self._mcts_id, current.state, timeout=5.0)
                        if result is None:
                            # 超时：自己直接评估（降级）
                            with torch.no_grad():
                                t = board_to_tensor(current.state).unsqueeze(0).to(self.device)
                                pol, val = self.network(t)
                            policy = torch.softmax(pol[0], dim=0).cpu().numpy()
                            value_scalar = float(val[0, 0].cpu().item())
                        else:
                            policy, value_scalar = result

                    # TT 写入
                    if self.tt is not None:
                        best_idx = int(policy.argmax())
                        best_move = index_to_move(best_idx)
                        self.tt.store(key, depth=1, value=value_scalar, flag=TT_EXACT, best_move=best_move)
                if not tt_hit:
                    for move in legal:
                        idx = move_to_index(move)
                        prior = float(policy[idx]) if idx < len(policy) else 1e-8
                        child_state = current.state.make_move(move)
                        child = MCTSNode(child_state, parent=current, move=move, prior=prior)
                        current.children[move] = child
                else:
                    # TT 命中但仍需展开树以支持后续搜索
                    for move in legal:
                        child_state = current.state.make_move(move)
                        child = MCTSNode(child_state, parent=current, move=move, prior=0.0)
                        current.children[move] = child
                    # 用 TT value 初始化
                    policy = None

                current.expanded = True
                current.visit_count += 1
                current.value_sum += value_scalar
                self._backup_on_result(current, value_scalar)
                return depth + 1

            move = self._puct_select(current)
            child = current.children[move]
            depth += 1
            current = child

        return depth

    def _backup_on_result(self, node: MCTSNode, value: float):
        current = node.parent
        while current is not None:
            current.visit_count += 1
            current.value_sum += value
            value = -value
            current = current.parent

    def _backup(self, node: MCTSNode, value: float):
        current = node
        while current.parent is not None:
            current.visit_count += 1
            current.value_sum += value
            value = -value
            current = current.parent

    def _puct_select(self, node: MCTSNode) -> Move:
        best_score = -float('inf')
        best_move = None
        parent_visits = node.visit_count + 1
        log_parent = math.log(parent_visits) if parent_visits > 1 else 0

        for move, child in node.children.items():
            prior = max(child.prior, 1e-8)
            q = child.value
            u = PUCT_C1 * prior * math.sqrt(log_parent) / (1 + child.visit_count)
            score = q + u
            if score > best_score:
                best_score = score
                best_move = move
        return best_move

    def _terminal_value(self, state: BoardState) -> float:
        legal = state.generate_legal_moves()
        if not legal:
            if state.is_in_check(state.side_to_move):
                return -1.0 if state.side_to_move else 1.0
            return 0.0
        if state.half_move_clock >= 100:
            return 0.0
        return 0.0

    def _get_move_probs(self, node: MCTSNode, temperature: float = 1.0) -> List[Tuple[Move, float]]:
        moves, counts = [], []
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
            exp_c = np.exp((counts / temperature) - np.max(counts / temperature))
            probs = exp_c / np.sum(exp_c)

        return [(m, float(p)) for m, p in zip(moves, probs)]

    def stop(self):
        self._stop_flag = True


# ---------------------------------------------------------------------------
# UCI Engine
# ---------------------------------------------------------------------------

class UCIEngine:
    def __init__(self, model_path: str, num_simulations: int = 100000, device: str = None,
                 num_threads: int = 1):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device

        print(f"Loading model from {model_path} ...", file=sys.stderr)
        self.net = ChessNet().to(device)
        try:
            checkpoint = torch.load(model_path, map_location=device)
            if isinstance(checkpoint, dict) and 'net_state_dict' in checkpoint:
                self.net.load_state_dict(checkpoint['net_state_dict'])
            else:
                self.net.load_state_dict(checkpoint)
        except Exception as e:
            print(f"Error loading model: {e}", file=sys.stderr)
            raise
        self.net.eval()
        print(f"Model loaded on {device} (batch MCTS, threads={num_threads})", file=sys.stderr)

        self._collector = BatchCollectorNB(self.net, self.device, max_batch=256)
        self._collector.start()
        # 共享置换表（所有线程共用）
        self._tt = TranspositionTable(size_mb=256)
        self.mcts = MCTS(self.net, num_simulations=num_simulations, device=device,
                          num_threads=num_threads, batch_collector=self._collector,
                          tt=self._tt)
        self.current_state: Optional[BoardState] = None

        self.multipv: int = 1
        self.num_threads: int = num_threads

        self._search_thread: Optional[threading.Thread] = None
        self._search_result: Optional[Tuple[Move, float, List[Tuple[Move, float]]]] = None
        self._search_done = threading.Event()
        self._stop_flag = False
        self._sock = None

    def set_socket(self, sock):
        self._sock = sock

    def _output(self, line: str):
        if self._sock:
            try:
                self._sock.sendall((line + '\n').encode('utf-8'))
            except Exception:
                pass
        else:
            print(line, file=sys.stdout)
            sys.stdout.flush()

    def on_uci(self):
        print("id name ChessMCTS", file=sys.stdout)
        print("id author ChessMCTS", file=sys.stdout)
        print("option name MultiPV type spin default 1 min 1 max 256", file=sys.stdout)
        print("option name Threads type spin default 1 min 1 max 16", file=sys.stdout)
        print("uciok", file=sys.stdout)
        sys.stdout.flush()

    def on_isready(self):
        print("readyok", file=sys.stdout)
        sys.stdout.flush()

    def on_setoption(self, tokens: List[str]):
        i = 0
        while i < len(tokens):
            if tokens[i] == 'name' and i + 1 < len(tokens):
                i += 1
                name = tokens[i]
                if i + 2 < len(tokens) and tokens[i + 1] == 'value':
                    i += 2; value = tokens[i]
                elif i + 2 < len(tokens) and tokens[i + 1] != 'value':
                    i += 1; value = tokens[i]
                else:
                    i += 1; value = ''
                if name == 'MultiPV':
                    try: self.multipv = max(1, min(256, int(value)))
                    except ValueError: pass
                elif name == 'Threads':
                    try:
                        self.num_threads = max(1, min(16, int(value)))
                        self.mcts.num_threads = self.num_threads
                    except ValueError: pass
            i += 1

    def on_position(self, tokens: List[str]):
        if not tokens:
            return
        i = 0
        if tokens[i] == 'fen':
            fen = ' '.join(tokens[1:6]); i = 6
        elif tokens[i] == 'startpos':
            fen = STARTING_FEN; i = 1
        else:
            fen = STARTING_FEN

        self.current_state = BoardState()
        self.current_state.set_from_fen(fen)

        if i < len(tokens) and tokens[i] == 'moves':
            i += 1
            while i < len(tokens):
                uci = tokens[i]; i += 1
                move = self.current_state.uci_to_move(uci)
                if move:
                    legal = self.current_state.generate_legal_moves()
                    if move in legal:
                        self.current_state = self.current_state.make_move(move)
                    else:
                        for lm in legal:
                            if len(lm) > 2 and lm[:2] == move[:2]:
                                self.current_state = self.current_state.make_move(lm)
                                break

        self.mcts.root = None

    def _format_uci_move(self, move: Move) -> str:
        return '' if self.current_state is None else self.current_state.move_to_uci(move)

    def _send_info(self, depth: int, seldepth: int, nodes: int,
                   nps: float, pv_moves: List[Move],
                   multipv_idx: int = 1, eval_score: float = 0.0):
        uci_moves = [self._format_uci_move(m) for m in pv_moves]
        pv_str = ' '.join(uci_moves) if uci_moves else ''
        # eval_score: from side-to-move perspective, -1 to 1
        # WDL: win/draw/loss probabilities using 3-class softmax
        scale = 4.0

        # Three-class softmax: [win, draw, loss]
        # draw logit fixed at 0, win/loss proportional to eval_score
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

        self._output(f"info depth {depth} seldepth {seldepth} nodes {nodes} "
                     f"nps {int(nps)} multipv {multipv_idx} "
                     f"score cp {int(eval_score * 100)} "
                     f"wdl {win} {draw} {loss} pv {pv_str}")

    def _build_pv(self, node: MCTSNode, move: Move, depth_limit: int = 30) -> List[Move]:
        """
        构建PV：沿着访问次数最多的路径，直到叶子节点或达到深度限制。
        
        Args:
            node: 当前节点（父节点）
            move: 当前着法
            depth_limit: 最大递归深度（防止无限递归，匹配树深度限制）
        """
        pv = [move]
        if depth_limit <= 0:
            return pv
        if move in node.children:
            child = node.children[move]
            # 修改：即使child.children为空，只要visit_count>0就尝试继续
            # （可能正在评估中，或者树还没展开到那一层）
            if child.children:  # 有子节点，继续递归
                # 选择访问次数最多的子节点（构建主变例）
                best = max(child.children.items(), key=lambda x: x[1].visit_count)[0]
                pv.extend(self._build_pv(child, best, depth_limit - 1))
            # 如果没有children，递归自然终止（到达叶子或待展开节点）
        return pv

    def _debug_pv_depth(self, node: MCTSNode, move: Move, depth: int = 0) -> int:
        """调试用：计算从当前move开始的PV路径深度"""
        if move not in node.children:
            return depth
        child = node.children[move]
        if not child.children:
            return depth + 1  # 当前节点是叶子
        # 找visit_count最多的子节点
        best = max(child.children.items(), key=lambda x: x[1].visit_count)[0]
        return self._debug_pv_depth(child, best, depth + 1)

    def on_go(self, tokens: List[str]):
        if self.current_state is None:
            self.current_state = BoardState()
            self.current_state.set_from_fen(STARTING_FEN)

        max_depth: Optional[int] = None; max_time_ms: Optional[int] = None
        i = 0
        while i < len(tokens):
            cmd = tokens[i]
            if cmd == 'depth' and i + 1 < len(tokens):
                max_depth = int(tokens[i + 1]); i += 2
            elif cmd == 'movetime' and i + 1 < len(tokens):
                max_time_ms = int(tokens[i + 1]); i += 2
            elif cmd == 'infinite':
                i += 1
            elif cmd in ('nodes', 'wtime', 'btime', 'winc', 'binc', 'ponder'):
                i += 2 if i + 1 < len(tokens) else 1
            else:
                i += 1

        self._stop_flag = False
        self._search_done.clear()

        def callback(depth: int, seldepth: int, nodes: int, nps: float):
            if self._stop_flag or not self.mcts.root or not self.mcts.root.children:
                return
            # Sort moves by eval_score from side-to-move perspective (best first)
            move_scores = []
            for m in self.mcts.root.children:
                child = self.mcts.root.children[m]
                raw_value = child.value if child else 0.0
                eval_score = -raw_value  # from side-to-move perspective
                move_scores.append((m, eval_score))
            move_scores.sort(key=lambda x: x[1], reverse=True)
            for rank, (move, score) in enumerate(move_scores[:self.multipv], 1):
                pv = self._build_pv(self.mcts.root, move)
                # 调试：输出PV长度（如果太短）
                if len(pv) < 5:
                    debug_depth = self._debug_pv_depth(self.mcts.root, move)
                    print(f"[DEBUG] PV only {len(pv)} moves (expected depth={debug_depth})", file=sys.stderr)
                self._send_info(depth, seldepth, nodes, nps, pv,
                              multipv_idx=rank, eval_score=score)

        effective_sims = self.mcts.num_simulations
        if max_depth is not None and effective_sims < 100000:
            effective_sims = 100000

        # 迭代加深：深度 > 20 时分阶段搜索，每次复用上次的搜索树
        # 阶段 depth：10, 15, 20, 25, 30（如果 max_depth >= 30）
        ID_STAGES = [10, 15, 20, 25, 30]
        # 每个深度阶段分配的模拟次数（累加约 effective_sims）
        ID_SIMS = [int(effective_sims * f) for f in [0.15, 0.20, 0.25, 0.30, 0.35]]

        def search_worker():
            if max_depth is not None and max_depth > 20:
                # 迭代加深模式
                for idx, target_depth in enumerate(ID_STAGES):
                    if self._stop_flag:
                        break
                    if target_depth > max_depth:
                        break
                    stage_sims = ID_SIMS[idx] if idx < len(ID_SIMS) else 100000
                    result = self.mcts.search(
                        self.current_state,
                        max_depth=target_depth,
                        max_time_ms=max_time_ms,
                        multipv=self.multipv,
                        callback=callback,
                        num_simulations=stage_sims,
                    )
                    # 到达或超过目标深度后停止
                    if target_depth >= max_depth:
                        break
                self._search_result = result
            else:
                # 普通模式（深度较浅，直接搜）
                result = self.mcts.search(
                    self.current_state,
                    max_depth=max_depth,
                    max_time_ms=max_time_ms,
                    multipv=self.multipv,
                    callback=callback,
                    num_simulations=effective_sims,
                )
                self._search_result = result

            # 搜索完成后，输出最终PV（完整路径）
            if not self._stop_flag and self.mcts.root and self.mcts.root.children:
                move_scores = []
                for m in self.mcts.root.children:
                    child = self.mcts.root.children[m]
                    eval_score = -child.value if child else 0.0
                    move_scores.append((m, eval_score))
                move_scores.sort(key=lambda x: x[1], reverse=True)

                # 计算最终统计
                depth_reached = max((child.visit_count for child in self.mcts.root.children), default=0)
                nodes = sum(c.visit_count for c in self.mcts.root.children.values()) + 1
                # 使用最后已知的nps，或者估算一个
                elapsed_ms = (time.time() - start_time) * 1000 if 'start_time' in dir() else 0
                nps = nodes / max(elapsed_ms / 1000, 0.001)

                for rank, (move, score) in enumerate(move_scores[:self.multipv], 1):
                    pv = self._build_pv(self.mcts.root, move, depth_limit=max_depth or 30)
                    self._send_info(depth_reached, depth_reached, nodes, nps, pv,
                                  multipv_idx=rank, eval_score=score)

            self._search_done.set()
            if not self._stop_flag:
                best_move, _, _ = self._search_result
                print(f"bestmove {self._format_uci_move(best_move)}", file=sys.stdout)
                sys.stdout.flush()

        self._search_thread = threading.Thread(target=search_worker, daemon=True)
        self._search_thread.start()

    def on_stop(self):
        self._stop_flag = True
        self.mcts.stop()
        if self._search_thread and self._search_thread.is_alive():
            self._search_thread.join(timeout=5000)
        if self._search_result:
            best_move, _, _ = self._search_result
            self._output(f"bestmove {self._format_uci_move(best_move)}")

    def on_quit(self):
        self._stop_flag = True
        self.mcts.stop()
        self._collector.stop()
        if self._search_thread and self._search_thread.is_alive():
            self._search_thread.join(timeout=2000)
        sys.exit(0)


# ---------------------------------------------------------------------------
# UCI Loop
# ---------------------------------------------------------------------------

def uci_loop(engine: UCIEngine):
    while True:
        try:
            line = sys.stdin.readline()
        except EOFError:
            break
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        tokens = line.split()
        cmd = tokens[0]

        if cmd == 'uci':
            engine.on_uci()
        elif cmd == 'isready':
            engine.on_isready()
        elif cmd == 'setoption':
            engine.on_setoption(tokens[1:])
        elif cmd == 'position':
            if 'moves' in tokens:
                idx = tokens.index('moves')
                engine.on_position(tokens[1:idx] + ['moves'] + tokens[idx+1:])
            else:
                engine.on_position(tokens[1:])
        elif cmd == 'go':
            engine.on_go(tokens[1:])
        elif cmd == 'stop':
            engine.on_stop()
            if engine._search_done.is_set() and engine._search_result:
                best_move, _, _ = engine._search_result
                print(f"bestmove {engine._format_uci_move(best_move)}", file=sys.stdout)
                sys.stdout.flush()
        elif cmd == 'quit':
            engine.on_quit()
        elif cmd == 'ucinewgame':
            engine.mcts.root = None
        else:
            pass


# ---------------------------------------------------------------------------
# TCP Server
# ---------------------------------------------------------------------------

def tcp_server_loop(engine: UCIEngine, port: int = 9876, host: str = '0.0.0.0'):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(1)
    print(f"UCI server on {host}:{port}", file=sys.stderr)
    sys.stderr.flush()

    while True:
        try:
            server.settimeout(1.0)
            try:
                conn, addr = server.accept()
            except socket.timeout:
                continue
        except Exception:
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            continue

        print(f"[conn] {addr} connected", file=sys.stderr)
        sys.stderr.flush()

        def recv_line(sock):
            buf = b''
            while True:
                try:
                    ch = sock.recv(1)
                except Exception:
                    return None
                if not ch:
                    return None
                if ch == b'\n':
                    break
                buf += ch
            return buf.decode('utf-8', errors='replace')

        def send(sock, data: str):
            try:
                sock.sendall((data + '\n').encode('utf-8'))
            except Exception:
                pass

        def handle(sock):
            engine.set_socket(sock)
            try:
                while True:
                    line = recv_line(sock)
                    if line is None:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    tokens = line.split()
                    cmd = tokens[0]
                    if cmd == 'uci':
                        send(sock, "id name ChessMCTS"); send(sock, "id author ChessMCTS")
                        send(sock, "option name MultiPV type spin default 1 min 1 max 256")
                        send(sock, "option name Threads type spin default 1 min 1 max 16")
                        send(sock, "uciok")
                    elif cmd == 'isready':
                        send(sock, "readyok")
                    elif cmd == 'setoption':
                        engine.on_setoption(tokens[1:])
                    elif cmd == 'position':
                        if 'moves' in tokens:
                            idx = tokens.index('moves')
                            engine.on_position(tokens[1:idx] + ['moves'] + tokens[idx+1:])
                        else:
                            engine.on_position(tokens[1:])
                    elif cmd == 'go':
                        engine.on_go(tokens[1:])
                    elif cmd == 'stop':
                        engine.on_stop()
                    elif cmd == 'quit':
                        break
                    elif cmd == 'ucinewgame':
                        engine.mcts.root = None
            except Exception:
                traceback.print_exc(file=sys.stderr)
            finally:
                engine.set_socket(None)
                print(f"[conn] disconnected", file=sys.stderr)
                sys.stderr.flush()

        handle(conn)
        try:
            conn.close()
        except Exception:
            pass

    server.close()


def main():
    parser = argparse.ArgumentParser(description='ChessMCTS UCI Engine')
    parser.add_argument('--model', type=str, default='models/model_latest.pt')
    parser.add_argument('--sims', type=int, default=100000)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--threads', type=int, default=1,
                        help='Number of parallel search threads')
    parser.add_argument('--server', action='store_true')
    parser.add_argument('--port', type=int, default=9876)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    args = parser.parse_args()

    model_path = args.model
    if not os.path.exists(model_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt = os.path.join(script_dir, model_path)
        if os.path.exists(alt):
            model_path = alt

    engine = UCIEngine(model_path, num_simulations=args.sims,
                       device=args.device, num_threads=args.threads)

    if args.server:
        tcp_server_loop(engine, port=args.port, host=args.host)
    else:
        uci_loop(engine)


if __name__ == '__main__':
    main()
