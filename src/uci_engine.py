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

#!/usr/bin/env python3
"""
UCI 引擎接口 - ChessMCTS (多进程并行版)

核心优化：multiprocessing Pool (spawn) + SelfPlayMCTS 两阶段批量评估
- 每个 worker 进程独立加载网络权重，独立运行 SelfPlayMCTS
- Phase 1: 收集所有模拟的未评估节点
- Phase 2: 批量 GPU 推理
- Phase 3: 反向传播
- 速度: 5000+ sims/s（相比 ThreadPoolExecutor 版 ~800 sims/s）

修复内容（相比原始版本）：
1. 添加 WDL 计算函数（三分类 Softmax）
2. 修复 eval_score 计算（使用 MCTS 均衡值）
3. 在 bestmove 前输出完整的 info（MultiPV）
4. 添加调试日志（可后续移除）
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
# WDL 计算函数
# ---------------------------------------------------------------------------

def calculate_wdl(eval_score: float, scale: float = 4.0) -> tuple:
    """三分类Softmax WDL计算（用于UCI输出）"""
    win_logit = scale * eval_score
    draw_logit = 0.0
    loss_logit = -scale * eval_score
    max_logit = max(win_logit, draw_logit, loss_logit)
    exp_w = math.exp(win_logit - max_logit)
    exp_d = math.exp(draw_logit - max_logit)
    exp_l = math.exp(loss_logit - max_logit)
    total = exp_w + exp_d + exp_l
    win = int(exp_w / total * 1000 + 0.5)
    draw = int(exp_d / total * 1000 + 0.5)
    loss = 1000 - win - draw
    if loss < 0:
        loss = 0
        if win + draw > 1000:
            draw = 1000 - win
    return win, draw, loss


# ---------------------------------------------------------------------------
# Background Sender（跨线程异步写 socket）
# ---------------------------------------------------------------------------

class BackgroundSender:
    """用独立线程持续从 queue 取消息并通过 socket 发出，解决线程阻塞导致的缓冲问题。"""
    def __init__(self, sock, engine):
        self._sock = sock
        self._engine = engine
        self._queue: List[str] = []
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def send(self, line: str):
        with self._lock:
            self._queue.append(line + '\n')
            self._cv.notify()

    def _run(self):
        error_count = 0
        max_errors = 5  # 连续失败 N 次后才退出

        while True:
            with self._lock:
                while not self._stop and not self._queue:
                    self._cv.wait()
                if self._stop and not self._queue:
                    break
                lines = self._queue[:]
                self._queue = []

            for line in lines:
                try:
                    self._sock.sendall(line.encode('utf-8'))
                    error_count = 0  # 重置错误计数
                except Exception as e:
                    error_count += 1
                    print(f"[sender] Send error (count={error_count}): {e}", file=sys.stderr)
                    if error_count >= max_errors:
                        print(f"[sender] Too many errors, exiting", file=sys.stderr)
                        return
                    continue

    def stop(self):
        with self._lock:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 多进程 Worker 函数（顶层函数，spawn 上下文可 pickle）
# ---------------------------------------------------------------------------

def _mcts_worker(args: Tuple[int, str, str, int, str]) -> Dict[str, Any]:
    """
    Worker 进程：加载网络，运行 SelfPlayMCTS，返回结果。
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

    # 获取 MCTS 均衡值（从当前走棋方视角的评估）
    eval_score = mcts.get_equilibrium_value()

    # 返回完整的着法分布（从 root.children 获取所有着法）
    all_moves_dist = []
    if mcts.root and mcts.root.children:
        total_visits = max(1, mcts.root.visit_count)
        for move, child in mcts.root.children.items():
            mv_uci = _move_uci(move)
            # 使用 visit_count / total_visits 作为概率
            prob = child.visit_count / total_visits
            all_moves_dist.append((mv_uci, float(prob)))

    # 按 visit_count 排序，获取 Top-N 着法
    sorted_children = sorted(mcts.root.children.items() if mcts.root else [],
                              key=lambda x: x[1].visit_count, reverse=True)

    # 提取多条 PV 线（对应 visit_count 最多的 N 个着法）
    # key 用 UCI 字符串，方便后续查找
    pv_lines: Dict[str, List[str]] = {}
    pv_depth = 0
    for rank, (best_move, best_child) in enumerate(sorted_children[:10]):  # 最多10条PV线
        pv_line = []
        current = best_child
        depth = 0
        for _ in range(30):  # 每条PV线最多30步
            if not current.children:
                break
            next_child = max(current.children.values(), key=lambda n: n.visit_count)
            pv_line.append(_move_uci(next_child.move))
            current = next_child
            depth += 1
        pv_lines[_move_uci(best_move)] = pv_line
        if rank == 0:  # 主PV线的深度
            pv_depth = depth

    return {
        'worker_id': worker_id,
        'elapsed': elapsed,
        'num_sims': num_sims,
        'sims_per_sec': sims_per_sec,
        'best_move_uci': best_move_uci,
        'best_move': best_move,
        'move_probs': all_moves_dist,  # 完整的着法分布
        'root_visits': mcts.root.visit_count if mcts.root else 0,
        'root_children': len(mcts.root.children) if mcts.root else 0,
        'pv_depth': pv_depth,
        'pv_lines': pv_lines,  # 多条PV线
        'eval_score': eval_score,
    }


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
        self.sims_per_worker = sims_per_worker
        self._weight_path = model_path  # workers 从此路径加载
        self._pool: Optional[mp.pool.Pool] = None
        self._pool_context = None

        # 当前局面
        self.current_state: Optional[BoardState] = None
        self._current_fen: str = STARTING_FEN

        self.multipv: int = 1

        self._search_thread: Optional[threading.Thread] = None
        self._search_result: Optional[Tuple[Move, float, List[Tuple[Move, float]]]] = None
        self._search_done = threading.Event()
        self._stop_flag = False
        self._sock = None
        self._sender: Optional[BackgroundSender] = None

        # multiprocessing spawn 上下文
        try:
            self._pool_context = mp.get_context('spawn')
        except ValueError:
            self._pool_context = None

    def set_socket(self, sock):
        self._sock = sock
        if sock:
            self._sender = BackgroundSender(sock, self)
        else:
            self._sender = None

    def _output(self, line: str):
        print(f"[debug] Sending: {line[:100]}", file=sys.stderr)
        if self._sender:
            self._sender.send(line)
        elif self._sock:
            try:
                self._sock.sendall((line + '\n').encode('utf-8'))
            except Exception as e:
                print(f"[debug] Socket send error: {e}", file=sys.stderr)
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
        self._output("id name ChessMCTS-MP")
        self._output("id author ChessMCTS")
        self._output("option name MultiPV type spin default 1 min 1 max 256")
        self._output("option name Workers type spin default 20 min 1 max 64")
        self._output("option name SimsPerWorker type spin default 16000 min 100 max 1000000")
        self._output("uciok")

    def on_isready(self):
        self._output("readyok")

    def on_setoption(self, tokens: List[str]):
        i = 0
        while i < len(tokens):
            if tokens[i] == 'name' and i + 1 < len(tokens):
                i += 1
                name = tokens[i]
                value = ''
                if i + 2 < len(tokens) and tokens[i + 1] == 'value':
                    i += 2; value = tokens[i]
                elif i + 1 < len(tokens) and tokens[i + 1] != 'value':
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

        start_time_ref = [time.time()]  # 必须在 search_worker 之前定义

        # 搜索函数
        def search_worker():
            try:
                # 输出初始信息，让 Nibbler 知道搜索已开始
                self._output(f"info depth 1 nodes 0 nps 0 string searching...")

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
                best_result = max(results, key=lambda r: r['root_visits'])

                # 汇总所有 worker 的着法分布（加权平均 visit_count）
                combined_probs: Dict[str, float] = {}
                for r in results:
                    for mv_uci, prob in r.get('move_probs', []):
                        combined_probs[mv_uci] = combined_probs.get(mv_uci, 0.0) + prob

                if combined_probs:
                    sorted_moves = sorted(combined_probs.items(), key=lambda x: x[1], reverse=True)
                else:
                    sorted_moves = [(best_result.get('best_move_uci', 'e2e4'), 1.0)]

                # 计算评估分数（使用 MCTS 均衡值的平均值）
                eval_scores = [r.get('eval_score', 0.0) for r in results if r.get('eval_score') is not None]
                avg_eval = sum(eval_scores) / len(eval_scores) if eval_scores else 0.0

                # 输出 info 行（按评估分数排序）
                total_visits = sum(r['root_visits'] for r in results)
                # seldepth 是实际 PV 深度，depth 是 UCI 命令指定的深度
                seldepth = max((r.get('pv_depth', 0) for r in results), default=0)
                depth = max_depth if max_depth is not None else seldepth

                # 计算 WDL
                win, draw, loss = calculate_wdl(avg_eval)
                pseudo_depth = min(1 + total_visits // 500, 30)

                for rank, (mv_uci, prob) in enumerate(sorted_moves[:self.multipv], 1):
                    # 从最佳结果中查找该着法对应的 PV 线
                    pv_moves = best_result.get('pv_lines', {}).get(mv_uci, [])
                    pv_str = ' '.join(pv_moves) if pv_moves else mv_uci
                    self._output(f"info depth {depth} seldepth {seldepth} nodes {total_visits} "
                              f"nps {int(avg_sims_per_sec)} multipv {rank} "
                              f"score cp {int(avg_eval * 100)} "
                              f"wdl {win} {draw} {loss} "
                              f"pv {pv_str}")

                # 输出 bestmove
                best_move_uci = best_result.get('best_move_uci', 'e2e4')
                self._output(f"bestmove {best_move_uci}")

                self._search_result = (best_result.get('best_move'), avg_eval,
                                      [(m, p) for m, p in sorted_moves])

            except Exception as ex:
                traceback.print_exc(file=sys.stderr)
                self._output(f"info string search error: {ex}")
                self._output("bestmove e2e4")
            finally:
                self._search_done.set()

        start_time_ref = [time.time()]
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
