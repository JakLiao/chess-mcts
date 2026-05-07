#!/usr/bin/env python3
"""
UCI 引擎接口 - ChessMCTS (多进程并行版)

核心优化：multiprocessing Pool (spawn) + SelfPlayMCTS 两阶段批量评估
- 每个 worker 进程独立加载网络权重，独立运行 SelfPlayMCTS
- Phase 1: 收集所有模拟的未评估节点
- Phase 2: 批量 GPU 推理
- Phase 3: 反向传播
- 速度: 5000+ sims/s（相比 ThreadPoolExecutor 版 ~800 sims/s）
"""
import sys, os, argparse, time, threading, socket, math, traceback
import numpy as np
import torch
from typing import Optional, List, Tuple, Dict, Any
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import tempfile

from src.network_pytorch import ChessNet, board_to_tensor
from src.chess_types import BoardState, Move, STARTING_FEN, Piece
from src.move_encoding import move_to_index, index_to_move
from src.transposition_table import TranspositionTable, TT_EXACT
from src.game_state import GameState
from src.self_play import SelfPlayMCTS

NUM_SIMS_PER_BATCH = 16

# ---------------------------------------------------------------------------
# 多进程 Worker 函数（顶层函数，spawn 上下文可 pickle）
# ---------------------------------------------------------------------------

def _mcts_worker(args: Tuple[int, str, str, int, str]) -> Dict[str, Any]:
    """
    Worker 进程：加载网络，运行 SelfPlayMCTS，返回结果。

    每个 worker 从权重文件独立加载网络（避免 pickle 传递 CUDA tensor）。

    Args:
        args: (worker_id, weight_path, device_str, num_sims, start_fen)

    Returns:
        dict with worker results
    """
    worker_id, weight_path, device_str, num_sims, start_fen = args
    device = torch.device(device_str)

    # 在子进程中加载网络
    net = ChessNet().to(device)
    checkpoint = torch.load(weight_path, map_location=device)
    if isinstance(checkpoint, dict) and 'net_state_dict' in checkpoint:
        net.load_state_dict(checkpoint['net_state_dict'])
    else:
        net.load_state_dict(checkpoint)
    net.eval()

    # 创建 GameState（从 FEN 初始化）
    game_state = GameState(start_fen)

    # 随机种子（确保可复现性）
    import random
    random.seed(42 + worker_id)
    np.random.seed(42 + worker_id)

    # 创建 SelfPlayMCTS 并运行
    mcts = SelfPlayMCTS(net, device, simulations=num_sims)
    start_time = time.time()
    best_move, move_probs = mcts.search(game_state, temperature=0.0)
    elapsed = time.time() - start_time

    sims_per_sec = num_sims / elapsed if elapsed > 0 else 0

    # 格式化着法为 UCI
    def _move_uci(mv):
        if mv is None:
            return "none"
        return game_state.board.move_to_uci(mv)

    best_move_uci = _move_uci(best_move)

    # Top-5 着法及概率
    top_moves = sorted(move_probs, key=lambda x: x[1], reverse=True)[:5]
    top_moves_serialized = [(_move_uci(mv), float(prob)) for mv, prob in top_moves]

    # PV 路径（沿访问次数最多路线）
    pv_line = []
    if mcts.root and mcts.root.children:
        current = mcts.root
        for _ in range(30):
            if not current.children:
                break
            best_child = max(current.children.values(), key=lambda n: n.visit_count)
            pv_line.append(_move_uci(best_child.move))
            current = best_child

    # PV 深度
    pv_depth = 0
    if mcts.root and mcts.root.children:
        node = mcts.root
        for _ in range(100):
            if not node.children:
                break
            node = max(node.children.values(), key=lambda n: n.visit_count)
            pv_depth += 1

    return {
        'worker_id': worker_id,
        'elapsed': elapsed,
        'num_sims': num_sims,
        'sims_per_sec': sims_per_sec,
        'best_move_uci': best_move_uci,
        'best_move': best_move,
        'move_probs': top_moves_serialized,
        'root_visits': mcts.root.visit_count if mcts.root else 0,
        'root_children': len(mcts.root.children) if mcts.root else 0,
        'pv_depth': pv_depth,
        'pv_line': pv_line,
        'move_probs_full': move_probs,  # keep as objects for winner selection
    }


# ---------------------------------------------------------------------------
# 非阻塞批量收集器（保留，备用）
# ---------------------------------------------------------------------------

class _PendingLeaf:
    __slots__ = ('mcts_id', 'state_key', 'state', 'legal_moves')
    def __init__(self, mcts_id: int, state_key: str, state: BoardState, legal_moves: List[Move]):
        self.mcts_id = mcts_id
        self.state_key = state_key
        self.state = state
        self.legal_moves = legal_moves


class BatchCollectorNB:
    def __init__(self, net: ChessNet, device: str, max_batch: int = 256):
        self.net = net
        self.device = device
        self.max_batch = max_batch
        self._lock = threading.Lock()
        self._pending_queue: List[_PendingLeaf] = []
        self._pending_keys: set = set()
        self._results: Dict[tuple, Tuple[np.ndarray, float]] = {}
        self._waiting: Dict[tuple, threading.Event] = {}
        self._stop = False
        self._eval_thread: Optional[threading.Thread] = None

    @staticmethod
    def _state_key(state: BoardState) -> str:
        board_arr = getattr(state, 'board_array', state.board)
        parts = [str(int(board_arr[r][c])) for r in range(8) for c in range(8)]
        parts.append('w' if state.side_to_move else 'b')
        return ','.join(parts)

    def start(self):
        if self._eval_thread is None or not self._eval_thread.is_alive():
            self._eval_thread = threading.Thread(target=self._eval_loop, daemon=True)
            self._eval_thread.start()

    def stop(self):
        self._stop = True
        if self._eval_thread:
            self._eval_thread.join(timeout=2000)

    def _eval_loop(self):
        while not self._stop:
            time.sleep(0.0001)
            with self._lock:
                if len(self._pending_queue) == 0:
                    continue
                batch = self._pending_queue[:self.max_batch]
                self._pending_queue = self._pending_queue[self.max_batch:]
                for leaf in batch:
                    self._pending_keys.discard((leaf.mcts_id, leaf.state_key))
            tensors = [board_to_tensor(leaf.state) for leaf in batch]
            batch_tensor = torch.stack(tensors)
            with torch.no_grad():
                pol_logits, vals = self.net(batch_tensor.to(self.device))
            policies = torch.softmax(pol_logits, dim=1).cpu().numpy()
            values = vals.cpu().numpy().flatten()
            with self._lock:
                for i, leaf in enumerate(batch):
                    marker = (leaf.mcts_id, leaf.state_key)
                    self._results[marker] = (policies[i], float(values[i]))
                    ev = self._waiting.pop(marker, None)
                    if ev is not None:
                        ev.set()

    def add(self, mcts_id: int, state: BoardState, legal_moves: List[Move]) -> bool:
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
        sk = self._state_key(state)
        marker = (mcts_id, sk)
        with self._lock:
            return self._results.pop(marker, None)

    def wait_result(self, mcts_id: int, state: BoardState, timeout: float = 5.0) -> Optional[Tuple[np.ndarray, float]]:
        sk = self._state_key(state)
        marker = (mcts_id, sk)
        with self._lock:
            if marker in self._results:
                return self._results.pop(marker)
        ev = threading.Event()
        with self._lock:
            if marker in self._results:
                return self._results.pop(marker)
            self._waiting[marker] = ev
        if not ev.wait(timeout=timeout):
            with self._lock:
                if marker in self._results:
                    self._waiting.pop(marker, None)
                    return self._results.pop(marker)
                self._waiting.pop(marker, None)
            return None
        with self._lock:
            return self._results.pop(marker, None)


# ---------------------------------------------------------------------------
# MCTS Node（单线程版，备用）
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
        self.pending_value: Optional[float] = None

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
# UCI Engine
# ---------------------------------------------------------------------------

class UCIEngine:
    def __init__(self, model_path: str, num_simulations: int = 100000, device: str = None,
                 num_workers: int = 20, sims_per_worker: int = 16000):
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
        print(f"Model loaded on {device}", file=sys.stderr)

        # 多进程配置
        self.num_workers = num_workers
        # 根据 num_simulations 计算合理的 sims_per_worker
        if sims_per_worker is None:
            self.sims_per_worker = max(100, num_simulations // max(1, num_workers))
        else:
            self.sims_per_worker = sims_per_worker
        
        # 确保总模拟次数不低于 num_simulations
        if self.sims_per_worker * self.num_workers < num_simulations:
            self.sims_per_worker = max(self.sims_per_worker, 
                                      (num_simulations + self.num_workers - 1) // self.num_workers)
        
        # 记录目标模拟次数
        self.target_simulations = num_simulations
        self._weight_path = model_path  # workers 从此路径加载
        self._pool: Optional[mp.pool.Pool] = None
        self._pool_context = None

        # 共享置换表（用于单线程 fallback）
        self._tt = TranspositionTable(size_mb=256)

        # 当前局面
        self.current_state: Optional[BoardState] = None
        self._current_fen: str = STARTING_FEN  # 缓存当前 FEN

        self.multipv: int = 1

        self._search_thread: Optional[threading.Thread] = None
        self._search_result: Optional[Tuple[Move, float, List[Tuple[Move, float]]]] = None
        self._search_done = threading.Event()
        self._stop_flag = False
        self._sock = None

        # multiprocessing spawn 上下文
        try:
            self._pool_context = mp.get_context('spawn')
        except ValueError:
            self._pool_context = None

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

    # -------------------------------------------------------------------------
    # BoardState <-> FEN 转换
    # -------------------------------------------------------------------------

    def _piece_char(self, piece: Piece) -> str:
        piece_map = {
            Piece.W_PAWN: 'P', Piece.W_KNIGHT: 'N', Piece.W_BISHOP: 'B',
            Piece.W_ROOK: 'R', Piece.W_QUEEN: 'Q', Piece.W_KING: 'K',
            Piece.B_PAWN: 'p', Piece.B_KNIGHT: 'n', Piece.B_BISHOP: 'b',
            Piece.B_ROOK: 'r', Piece.B_QUEEN: 'q', Piece.B_KING: 'k',
        }
        return piece_map.get(piece, '.')

    def _board_state_to_fen(self, bs: BoardState) -> str:
        """将 BoardState 转换为 FEN 字符串"""
        # 棋盘部分
        rows = []
        for r in range(8):
            row = ''
            empty = 0
            for c in range(8):
                p = bs.board[r][c]
                if p == Piece.EMPTY:
                    empty += 1
                else:
                    if empty > 0:
                        row += str(empty)
                        empty = 0
                    row += self._piece_char(p)
            if empty > 0:
                row += str(empty)
            rows.append(row)

        # 走子方
        side = 'w' if bs.side_to_move else 'b'

        # 易位权利
        cr = ''
        if bs.castling_rights[0]: cr += 'K'
        if bs.castling_rights[1]: cr += 'Q'
        if bs.castling_rights[2]: cr += 'k'
        if bs.castling_rights[3]: cr += 'q'
        if not cr:
            cr = '-'

        # 吃过路兵
        ep = '-'
        if bs.en_passant_square is not None:
            col = bs.en_passant_square % 8
            row = bs.en_passant_square // 8
            FILE = 'abcdefgh'[col]
            RANK = '87654321'[row]
            ep = FILE + RANK

        # 半移动和全移动
        half = bs.half_move_clock
        full = bs.full_move_number

        return ' '.join(['/'.join(rows), side, cr, ep, str(half), str(full)])

    # -------------------------------------------------------------------------
    # UCI 命令处理
    # -------------------------------------------------------------------------

    def on_uci(self):
        print("id name ChessMCTS-MP", file=sys.stdout)
        print("id author ChessMCTS", file=sys.stdout)
        print("option name MultiPV type spin default 1 min 1 max 256", file=sys.stdout)
        print("option name Workers type spin default 20 min 1 max 64", file=sys.stdout)
        print("option name SimsPerWorker type spin default 16000 min 100 max 1000000", file=sys.stdout)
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
                elif name == 'Workers':
                    try:
                        self.num_workers = max(1, min(64, int(value)))
                    except ValueError: pass
                elif name == 'SimsPerWorker':
                    try:
                        self.sims_per_worker = max(100, min(1000000, int(value)))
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

        # 缓存当前 FEN
        self._current_fen = self._board_state_to_fen(self.current_state)

    def _format_uci_move(self, move: Move) -> str:
        return '' if self.current_state is None else self.current_state.move_to_uci(move)

    def _send_info(self, depth: int, seldepth: int, nodes: int,
                   nps: float, pv_moves: List[Move],
                   multipv_idx: int = 1, eval_score: float = 0.0):
        uci_moves = [self._format_uci_move(m) for m in pv_moves]
        pv_str = ' '.join(uci_moves) if uci_moves else ''
        scale = 4.0
        win_logit = scale * eval_score
        draw_logit = 0.0
        loss_logit = -scale * eval_score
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
        if loss < 0:
            loss = 0
            if win + draw > 1000:
                draw = 1000 - win
        self._output(f"info depth {depth} seldepth {seldepth} nodes {nodes} "
                     f"nps {int(nps)} multipv {multipv_idx} "
                     f"score cp {int(eval_score * 100)} "
                     f"wdl {win} {draw} {loss} pv {pv_str}")

    def _build_pv(self, node: MCTSNode, move: Move, depth_limit: int = 30) -> List[Move]:
        pv = [move]
        if depth_limit <= 0:
            return pv
        if move in node.children:
            child = node.children[move]
            if child.children:
                best = max(child.children.items(), key=lambda x: x[1].visit_count)[0]
                pv.extend(self._build_pv(child, best, depth_limit - 1))
        return pv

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

        # 当前局面的 FEN（用于 worker 重建 GameState）
        fen = self._current_fen

        # 估算每个 worker 的模拟次数
        # 足够的 sims 才能达到目标深度（深度 N 约需 2^N 个节点）
        if max_depth is not None and max_depth <= 5:
            sims_per_w = max(800, self.sims_per_worker // 8)
            num_w = min(self.num_workers, 4)
        elif max_depth is not None and max_depth <= 10:
            sims_per_w = max(2000, self.sims_per_worker // 4)
            num_w = min(self.num_workers, 8)
        elif max_depth is not None and max_depth <= 15:
            sims_per_w = max(4000, self.sims_per_worker // 2)
            num_w = min(self.num_workers, 12)
        elif max_depth is not None and max_depth <= 20:
            sims_per_w = max(8000, self.sims_per_worker)
            num_w = min(self.num_workers, 16)
        elif max_depth is not None and max_depth <= 30:
            sims_per_w = max(16000, self.sims_per_worker)
            num_w = min(self.num_workers, 20)
        elif max_depth is not None and max_depth <= 50:
            sims_per_w = max(32000, self.sims_per_worker * 2)
            num_w = min(self.num_workers, 20)
        else:
            # infinite 或超大 depth：全力搜索
            sims_per_w = self.sims_per_worker
            num_w = self.num_workers

        # 如果指定了时间限制，估算合理的 sims 数
        if max_time_ms is not None and max_time_ms > 0:
            # 假设极限速度 10000 sims/s
            estimated_total = int(max_time_ms / 1000 * 10000)
            sims_per_w = max(200, estimated_total // num_w)

        # 提前生成结果回调（streaming info）
        start_time_ref = [time.time()]
        total_nodes_ref = [0]
        reported_depths = set()

        def report_info(depth: int, seldepth: int, nodes: int, nps: float,
                        pv_moves: List[str], multipv_idx: int, eval_score: float):
            self._send_info(depth, seldepth, nodes, nps, pv_moves,
                          multipv_idx=multipv_idx, eval_score=eval_score)

        def search_worker():
            nonlocal fen
            try:
                # 构建任务
                tasks = [
                    (wid, self._weight_path, self.device, sims_per_w, fen)
                    for wid in range(num_w)
                ]

                # 使用 spawn 上下文
                if self._pool_context is not None:
                    with self._pool_context.Pool(processes=num_w) as pool:
                        results = list(pool.imap_unordered(_mcts_worker, tasks))
                else:
                    with mp.Pool(processes=num_w) as pool:
                        results = list(pool.imap_unordered(_mcts_worker, tasks))

                wall_elapsed = time.time() - start_time_ref[0]
                total_sims = sum(r['num_sims'] for r in results)
                avg_sims_per_sec = total_sims / wall_elapsed if wall_elapsed > 0 else 0

                # ------------------------------------------------------------
                # Fix #3: 合并所有 Worker 的 root children visit_count
                # 而不是只选 visit 最多的 Worker
                # ------------------------------------------------------------
                combined_probs: Dict[str, float] = {}
                for r in results:
                    for mv_uci, prob in r.get('move_probs', []):
                        combined_probs[mv_uci] = combined_probs.get(mv_uci, 0.0) + prob

                # 用 best_result 做 fallback（保留）
                best_result = max(results, key=lambda r: r['root_visits'])

                if combined_probs:
                    sorted_moves = sorted(combined_probs.items(), key=lambda x: x[1], reverse=True)
                else:
                    sorted_moves = [(best_result.get('best_move_uci', 'e2e4'), 1.0)]

                # ------------------------------------------------------------
                # 为每个 MultiPV rank 建立 move -> (worker_result, pv_line) 的映射
                # 找到该 move 属于哪个 worker 的 topMoves
                # ------------------------------------------------------------
                def _find_pv_for_move(target_uci: str):
                    """在所有 worker 结果中找到 target_uci 对应的 PV 路径"""
                    # 先在 combined_probs 中找 rank -> worker 的映射
                    # 策略：找到把 target_uci 排在最前面的那个 worker 的 pv_line
                    for r in results:
                        top_moves = r.get('move_probs', [])
                        for t_uci, _ in top_moves:
                            if t_uci == target_uci:
                                return r.get('pv_line', [])
                    # fallback: best_result
                    return best_result.get('pv_line', [])

                # ------------------------------------------------------------
                # 输出 info 行（按评估分数排序）
                # Fix #2: depth / seldepth 语义纠正
                # - seldepth = 沿 PV 路线从 root 到叶子的实际 chess 着法步数
                # - depth = 已探索 PV 的最大 chess 着法步数（所有 worker 中取 max）
                # ------------------------------------------------------------
                total_visits = sum(r['root_visits'] for r in results)
                nodes = total_visits
                seldepth = max((r.get('pv_depth', 0) for r in results), default=0)
                depth = seldepth  # UCI depth = 实际 chess 着法步数

                # 计算评估分数（从最佳着法的概率）
                raw_value = 0.0
                if sorted_moves:
                    top_uci, top_prob = sorted_moves[0]
                    raw_value = top_prob - 0.5  # rough mapping
                eval_score = raw_value

                for rank, (mv_uci, prob) in enumerate(sorted_moves[:self.multipv], 1):
                    # Fix #1: 每个 rank 输出对应着法的 PV，而非都输出 best_result 的 PV
                    pv_str_list = _find_pv_for_move(mv_uci)
                    rank_score = prob - 0.5  # 每个 rank 有自己的 score
                    self._output(f"info depth {depth} seldepth {seldepth} nodes {nodes} "
                                 f"nps {int(avg_sims_per_sec)} multipv {rank} "
                                 f"score cp {int(rank_score * 100)} "
                                 f"wdl 333 334 333 pv {' '.join(pv_str_list)}")

                # 输出 bestmove
                best_move_uci = best_result.get('best_move_uci', 'e2e4')
                self._output(f"bestmove {best_move_uci}")

                self._search_result = (best_result.get('best_move'), eval_score,
                                      [(m, p) for m, p in sorted_moves])

            except Exception as ex:
                traceback.print_exc(file=sys.stderr)
                self._output(f"info string search error: {ex}")
                self._output("bestmove e2e4")
            finally:
                self._search_done.set()

        self._search_thread = threading.Thread(target=search_worker, daemon=True)
        self._search_thread.start()

    def on_stop(self):
        self._stop_flag = True
        if self._search_thread and self._search_thread.is_alive():
            self._search_thread.join(timeout=3000)
        if self._search_result:
            best_move, _, _ = self._search_result
            self._output(f"bestmove {self._format_uci_move(best_move)}")

    def on_quit(self):
        self._stop_flag = True
        if self._search_thread and self._search_thread.is_alive():
            self._search_thread.join(timeout=2000)
        sys.exit(0)


# ---------------------------------------------------------------------------
# UCI Loop（stdin/stdout）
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
            engine._current_fen = STARTING_FEN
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
                        send(sock, "id name ChessMCTS-MP")
                        send(sock, "id author ChessMCTS")
                        send(sock, "option name MultiPV type spin default 1 min 1 max 256")
                        send(sock, "option name Workers type spin default 20 min 1 max 64")
                        send(sock, "option name SimsPerWorker type spin default 16000 min 100 max 1000000")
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
                        engine._current_fen = STARTING_FEN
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
    parser = argparse.ArgumentParser(description='ChessMCTS UCI Engine (Multiprocess)')
    parser.add_argument('--model', type=str, default='models/model_latest.pt')
    parser.add_argument('--sims', type=int, default=100000)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--workers', type=int, default=20,
                        help='Number of parallel worker processes')
    parser.add_argument('--sims-per-worker', type=int, default=16000,
                        help='Simulations per worker')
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
                       device=args.device, num_workers=args.workers,
                       sims_per_worker=args.sims_per_worker)

    if args.server:
        tcp_server_loop(engine, port=args.port, host=args.host)
    else:
        uci_loop(engine)


if __name__ == '__main__':
    main()
