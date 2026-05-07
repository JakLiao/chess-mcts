#!/usr/bin/env python3
"""
ChessMCTS UCI Engine - 并行 MCTS 架构

每个 Worker 进程：
  1. 从 FEN 初始化独立 MCTS 树
  2. 在本进程内完成全部 num_sims 次模拟（MCTS 循环）
  3. GPU 批量评估（每批次 EVAL_BATCH_SIZE，异步，不阻塞其他 worker）
  4. 返回根节点各着法的 visit_count 统计

主进程：
  - 并行调度多个 worker（进程池）
  - 汇总 visit counts，排序，输出 UCI bestmove
"""

import sys
import os
import math
import time
import socket
import threading
import multiprocessing as mp
from collections import defaultdict
from typing import Optional, List, Dict, Tuple

import numpy as np
import torch

from src.network_pytorch import ChessNet
from src.game_state import GameState
from src.chess_types import Move, STARTING_FEN
from src.move_encoding import index_to_move, move_to_index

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
                except Exception:
                    return

    def stop(self):
        with self._lock:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=2.0)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
PUCT_C1 = 1.5
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25
EVAL_BATCH_SIZE = 64  # 每批次 GPU 评估的节点数

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def board_to_tensor(state: GameState) -> torch.Tensor:
    """将 GameState 转为 (19, 8, 8) 神经网络输入张量。"""
    tensor = torch.zeros(19, 8, 8, dtype=torch.float32)
    board = state.board.board
    for r in range(8):
        for c in range(8):
            piece = int(board[r][c])
            if piece == 0:
                continue
            is_white = piece > 0
            ch = abs(piece)
            if ch == 1:   # King
                ch_idx = 0
            elif ch == 2: # Queen
                ch_idx = 1
            elif ch == 3: # Rook
                ch_idx = 2
            elif ch == 4: # Bishop
                ch_idx = 3
            elif ch == 5: # Knight
                ch_idx = 4
            elif ch == 6: # Pawn
                ch_idx = 5
            else:
                continue
            channel = ch_idx if is_white else ch_idx + 6
            tensor[channel, r, c] = 1.0

    tensor[12, :, :] = 1.0 if state.board.side_to_move else 0.0
    current_planes = tensor[0:6, :, :].sum(0) / 6.0
    for h in range(6):
        tensor[13 + h, :, :] = current_planes

    return tensor


def _format_uci_move(move: Move) -> str:
    if move is None:
        return "0000"
    try:
        if len(move) < 2:
            return "0000"
        from_sq, to_sq = move[0], move[1]
        cols = 'abcdefgh'
        rows = '12345678'
        uci = cols[from_sq % 8] + rows[from_sq // 8] + cols[to_sq % 8] + rows[to_sq // 8]
        if len(move) >= 3:
            promo_map = {1: 'q', 2: 'r', 3: 'b', 4: 'n', 5: 'q'}
            promo = promo_map.get(abs(move[2]), 'q')
            uci += promo
        return uci
    except Exception:
        return "0000"


# ---------------------------------------------------------------------------
# UCT Node（每个 worker 进程内独立创建，不跨进程传递）
# ---------------------------------------------------------------------------

class UCTNode:
    __slots__ = ('state', 'parent', 'move', 'prior', 'children',
                 'visit_count', 'value_sum', 'is_expanded', 'terminal_value')

    def __init__(self, state: GameState, parent: 'UCTNode' = None,
                 move: Move = None, prior: float = 0.0):
        self.state: GameState = state
        self.parent: Optional[UCTNode] = parent
        self.move: Optional[Move] = move
        self.prior: float = prior
        self.children: Dict[Move, 'UCTNode'] = {}
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.is_expanded: bool = False
        self.terminal_value: Optional[float] = None

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_terminal(self) -> bool:
        if self.terminal_value is not None:
            return True
        legal = self.state.generate_legal_moves()
        if not legal:
            self.terminal_value = 1.0 if not self.state.board.side_to_move else -1.0
            return True
        return False


def _get_terminal_value(state: GameState) -> float:
    legal = state.generate_legal_moves()
    if not legal:
        return 1.0 if not state.board.side_to_move else -1.0
    return 0.0


def _puct_select(node: UCTNode) -> Optional[Move]:
    best_score = float('-inf')
    best_move = None
    parent_visits = node.visit_count + 1
    log_parent = math.log(parent_visits) if parent_visits > 1 else 0.0
    for move, child in node.children.items():
        prior = max(child.prior, 1e-8)
        q = child.value
        u = PUCT_C1 * prior * math.sqrt(log_parent) / (1 + child.visit_count)
        score = q + u
        if score > best_score:
            best_score = score
            best_move = move
    return best_move


def _backup(node: UCTNode, value: float):
    current: Optional[UCTNode] = node
    while current is not None:
        current.visit_count += 1
        current.value_sum += value
        value = -value
        current = current.parent


# ---------------------------------------------------------------------------
# Worker 函数（每个 worker 运行完整 MCTS，返回 visit 统计）
# ---------------------------------------------------------------------------

def mcts_worker(args) -> Dict:
    """
    完整 MCTS 搜索 worker：
      - 在本进程内完成所有模拟，不与其他 worker 共享树
      - GPU 批量评估，不阻塞 MCTS 循环
      - 返回 {visits: {move_str: count}, root_visits: int, eval: float}
    """
    worker_id, fen, num_sims, model_path, device, move_to_uci = args

    # 加载模型
    net = ChessNet().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'net_state_dict' in checkpoint:
        net.load_state_dict(checkpoint['net_state_dict'])
    else:
        net.load_state_dict(checkpoint)
    net.eval()

    state = GameState(fen)
    root = UCTNode(state)
    legal_moves = root.state.generate_legal_moves()
    if not legal_moves:
        return {'worker_id': worker_id, 'visits': {}, 'root_visits': 0, 'eval': 0.0}

    # === 根节点初始评估 ===
    tensors = [board_to_tensor(state)]
    legal_list = [legal_moves]
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        policy_logits, values = net(batch)
    policy = policy_logits[0].cpu().numpy()
    value = float(values[0].item())

    if policy.sum() > 0:
        policy /= policy.sum()
    noise = np.random.dirichlet(np.full(len(legal_moves), DIRICHLET_ALPHA))
    for mi, move in enumerate(legal_moves):
        move_idx = move_to_index(move)
        prior = float(policy[move_idx]) if move_idx < len(policy) else 1e-8
        child_state = root.state.make_move(move)
        child = UCTNode(child_state, parent=root, move=move,
                       prior=(1 - DIRICHLET_EPSILON) * max(prior, 1e-8)
                       + DIRICHLET_EPSILON * noise[mi])
        root.children[move] = child
    root.is_expanded = True
    _backup(root, value)

    # === MCTS 主循环 ===
    pending: List[Tuple[UCTNode, List[Move]]] = []
    sims_done = 0

    while sims_done < num_sims:
        # --- 选择 + 展开 ---
        node = root
        while node.is_expanded and not node.is_terminal():
            move = _puct_select(node)
            if move is None:
                break
            node = node.children[move]

        if node.is_terminal():
            _backup(node, _get_terminal_value(node.state))
            sims_done += 1
            continue

        legal = node.state.generate_legal_moves()
        if not legal:
            _backup(node, _get_terminal_value(node.state))
            sims_done += 1
            continue

        pending.append((node, legal))
        sims_done += 1

        # --- 批量 GPU 评估 ---
        if len(pending) >= EVAL_BATCH_SIZE:
            # 准备批次
            fens_batch = [node.state.fen() for node, _ in pending]
            legal_batch = [lv for _, lv in pending]
            tensors = [board_to_tensor(GameState(f)) for f in fens_batch]
            batch = torch.stack(tensors).to(device)

            with torch.no_grad():
                policy_logits, evals = net(batch)
            policies = policy_logits.cpu().numpy()
            eval_values = evals.cpu().numpy().flatten()

            # --- 展开 + 反向传播 ---
            for i, (batch_node, batch_legal) in enumerate(pending):
                priors = policies[i]
                if priors.sum() > 0:
                    priors = priors / priors.sum()
                for mv in batch_legal:
                    move_idx = move_to_index(mv)
                    prior = float(priors[move_idx]) if move_idx < len(priors) else 1e-8
                    child_state = batch_node.state.make_move(mv)
                    child = UCTNode(child_state, parent=batch_node, move=mv, prior=max(prior, 1e-8))
                    batch_node.children[mv] = child
                batch_node.is_expanded = True
                _backup(batch_node, float(eval_values[i]))

            pending = []

    # 处理剩余节点
    if pending:
        fens_batch = [node.state.fen() for node, _ in pending]
        legal_batch = [lv for _, lv in pending]
        tensors = [board_to_tensor(GameState(f)) for f in fens_batch]
        batch = torch.stack(tensors).to(device)

        with torch.no_grad():
            policy_logits, evals = net(batch)
        policies = policy_logits.cpu().numpy()
        eval_values = evals.cpu().numpy().flatten()

        for i, (batch_node, batch_legal) in enumerate(pending):
            priors = policies[i]
            if priors.sum() > 0:
                priors = priors / priors.sum()
            for mv in batch_legal:
                move_idx = move_to_index(mv)
                prior = float(priors[move_idx]) if move_idx < len(priors) else 1e-8
                child_state = batch_node.state.make_move(mv)
                child = UCTNode(child_state, parent=batch_node, move=mv, prior=max(prior, 1e-8))
                batch_node.children[mv] = child
            batch_node.is_expanded = True
            _backup(batch_node, float(eval_values[i]))

    # 汇总结果（用 UCI 字符串作为 key，方便主进程直接查找）
    visit_counts = {}
    for m, child in root.children.items():
        uci = move_to_uci.get(str(m), str(m))  # 优先用 UCI 格式
        visit_counts[uci] = child.visit_count

    sorted_children = sorted(root.children.items(), key=lambda x: -x[1].visit_count)
    best_move = sorted_children[0][0] if sorted_children else None
    best_move_uci = move_to_uci.get(str(best_move), str(best_move)) if best_move else '0000'

    return {
        'worker_id': worker_id,
        'visits': visit_counts,
        'best_move_uci': best_move_uci,
        'root_visits': root.visit_count,
        'eval': root.value,
    }


# ---------------------------------------------------------------------------
# UCI Engine
# ---------------------------------------------------------------------------

class UCIEngine:
    def __init__(self, model_path: str, num_simulations: int = 100000,
                 device: str = None, num_workers: int = 4):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.model_path = model_path
        self.num_simulations = num_simulations
        self.num_workers = num_workers
        self.num_sims_per_worker = max(1000, num_simulations // max(1, num_workers))

        self.current_state: Optional[GameState] = None
        self._fen: str = STARTING_FEN
        self.multipv: int = 1
        self._sock = None
        self._sender: Optional[BackgroundSender] = None

        # 进程池
        self._ctx = mp.get_context('spawn')
        self._pool = self._ctx.Pool(processes=num_workers)

        print(f"[engine] Model: {model_path}, Workers: {num_workers}, "
              f"Sims/worker: {self.num_sims_per_worker}, Device: {device}",
              file=sys.stderr)

    def _output(self, line: str):
        if self._sender:
            self._sender.send(line)
        elif self._sock:
            try:
                self._sock.sendall((line + '\n').encode('utf-8'))
            except Exception:
                pass
        else:
            print(line, file=sys.stdout)
            sys.stdout.flush()

    def set_socket(self, sock):
        self._sock = sock

    def on_uci(self, sender=None):
        self._sender = sender
        self._output("id name ChessMCTS-MP")
        self._output("id author ChessMCTS")
        self._output("option name MultiPV type spin default 1 min 1 max 256")
        self._output("option name Threads type spin default 1 min 1 max 64")
        self._output("option name Simulations type spin default 320000 min 1000 max 10000000")
        self._output("uciok")

    def on_isready(self, sender=None):
        self._output("readyok")

    def on_setoption(self, tokens: List[str]):
        i = 0
        while i < len(tokens):
            if tokens[i] == 'name' and i + 1 < len(tokens):
                i += 1
                name = tokens[i]
                value = ''
                if i + 2 < len(tokens) and tokens[i + 1] == 'value':
                    i += 2
                    value = tokens[i]
                elif i + 1 < len(tokens) and tokens[i + 1] != 'value':
                    i += 1
                    value = tokens[i]
                if name == 'MultiPV':
                    try:
                        self.multipv = max(1, min(256, int(value)))
                    except ValueError:
                        pass
                elif name == 'Simulations':
                    try:
                        self.num_simulations = max(1000, min(10000000, int(value)))
                        self.num_sims_per_worker = max(1000, self.num_simulations // max(1, self.num_workers))
                    except ValueError:
                        pass
            i += 1

    def on_position(self, tokens: List[str]):
        if not tokens:
            return
        i = 0
        if tokens[i] == 'fen':
            fen = ' '.join(tokens[1:6])
            i = 6
        elif tokens[i] == 'startpos':
            fen = STARTING_FEN
            i = 1
        else:
            fen = STARTING_FEN

        self.current_state = GameState(fen)
        self._fen = fen

        if i < len(tokens) and tokens[i] == 'moves':
            i += 1
            while i < len(tokens):
                uci = tokens[i]
                i += 1
                # Parse UCI move using board's uci_to_move method
                parsed = self.current_state.board.uci_to_move(uci)
                if parsed is None:
                    continue
                legal = self.current_state.generate_legal_moves()
                for lm in legal:
                    if lm[0] == parsed[0] and lm[1] == parsed[1]:
                        # Handle promotion: if parsed has 3rd element, match it
                        if len(parsed) >= 3 and len(lm) >= 3 and lm[2] != parsed[2]:
                            continue
                        self.current_state = self.current_state.make_move(lm)
                        self._fen = self.current_state.fen()
                        break

    def on_go(self, tokens: List[str]):
        if self.current_state is None:
            self.current_state = GameState()
            self._fen = STARTING_FEN

        max_time_ms = None
        depth_limit = None

        i = 0
        while i < len(tokens):
            t = tokens[i]
            if t in ('wtime', 'btime', 'winc', 'binc', 'movestogo'):
                i += 2
            elif t == 'depth' and i + 1 < len(tokens):
                depth_limit = int(tokens[i + 1])
                i += 2
            elif t == 'nodes' and i + 1 < len(tokens):
                self.num_simulations = int(tokens[i + 1])
                self.num_sims_per_worker = max(1000, self.num_simulations // max(1, self.num_workers))
                i += 2
            elif t == 'movetime' and i + 1 < len(tokens):
                max_time_ms = int(tokens[i + 1])
                i += 2
            else:
                i += 1

        self._do_search(max_time_ms, depth_limit)

    def _do_search(self, max_time_ms, depth_limit):
        start_time = time.time()
        deadline = None
        if max_time_ms is not None and max_time_ms > 0:
            deadline = start_time + max_time_ms / 1000.0

        fen = self._fen
        num_sims = self.num_sims_per_worker

        # Build move-to-UCI map for current position (must be before tasks!)
        move_to_uci = {}
        if self.current_state is not None:
            for lm in self.current_state.generate_legal_moves():
                move_to_uci[str(lm)] = _format_uci_move(lm)

        # 构建任务参数（传递 move_to_uci 用于 UCI 格式化）
        tasks = [
            (wid, fen, num_sims, self.model_path, self.device, move_to_uci)
            for wid in range(self.num_workers)
        ]

        # 流式汇总（imap_unordered：每个 worker 完成后立即处理）
        all_visits: Dict[str, int] = defaultdict(int)
        total_visits = 0
        eval_sum = 0.0
        valid = 0
        workers_done = 0

        # 定期更新的共享状态（用于跨线程）
        latest_info = {
            'sorted_moves': [],
            'total_visits': 0,
            'nps': 0,
            'avg_eval': 0.0,
            'elapsed': 0.0,
        }
        stop_periodic = threading.Event()

        def periodic_updater():
            """每 0.5 秒发送一次最新 PV 信息，让 Nibbler 持续显示分析面板"""
            while not stop_periodic.wait(0.5):
                with threading.Lock():
                    sorted_moves = latest_info['sorted_moves']
                    total_visits = latest_info['total_visits']
                    nps = latest_info['nps']
                    avg_eval = latest_info['avg_eval']
                    elapsed = latest_info['elapsed']
                if not sorted_moves:
                    continue
                pseudo_depth = min(1 + total_visits // 500, 30)
                for rank, (mv_uci, visits) in enumerate(sorted_moves[:self.multipv], 1):
                    self._output(f"info depth {pseudo_depth} seldepth {pseudo_depth} "
                          f"multipv {rank} nodes {total_visits} nps {int(nps)} "
                          f"score cp {int(avg_eval * 100)} time {int(elapsed * 1000)} "
                          f"pv {mv_uci}")

        updater_thread = threading.Thread(target=periodic_updater, daemon=True)
        updater_thread.start()

        try:
            # 用 imap_unordered 流式获取结果
            for result in self._pool.imap_unordered(mcts_worker, tasks):
                workers_done += 1

                if result.get('error'):
                    print(f"[engine] Worker error: {result['error']}", file=sys.stderr)
                    continue
                valid += 1
                for mv_uci, count in result.get('visits', {}).items():
                    all_visits[mv_uci] += count
                    total_visits += count
                eval_sum += result.get('eval', 0.0)

                elapsed = time.time() - start_time
                nps = total_visits / elapsed if elapsed > 0 else 0
                avg_eval = eval_sum / valid if valid else 0.0

                # 更新共享状态
                sorted_moves = sorted(all_visits.items(), key=lambda x: -x[1])
                with threading.Lock():
                    latest_info['sorted_moves'] = sorted_moves
                    latest_info['total_visits'] = total_visits
                    latest_info['nps'] = nps
                    latest_info['avg_eval'] = avg_eval
                    latest_info['elapsed'] = elapsed

                # 立即发送当前最佳 PV（与定期更新互补）
                pseudo_depth = min(1 + total_visits // 500, 30)
                for rank, (mv_uci, visits) in enumerate(sorted_moves[:self.multipv], 1):
                    self._output(f"info depth {pseudo_depth} seldepth {pseudo_depth} "
                          f"multipv {rank} nodes {total_visits} nps {int(nps)} "
                          f"score cp {int(avg_eval * 100)} time {int(elapsed * 1000)} "
                          f"pv {mv_uci}")
        finally:
            stop_periodic.set()
            updater_thread.join(timeout=2.0)

        # 最终汇总
        elapsed = time.time() - start_time
        nps = total_visits / elapsed if elapsed > 0 else 0
        sorted_moves = sorted(all_visits.items(), key=lambda x: -x[1])
        avg_eval = eval_sum / valid if valid else 0.0

        best_move_str = sorted_moves[0][0] if sorted_moves else None

        print(f"[engine] Searched {total_visits} visits in {elapsed:.1f}s "
              f"({nps:.0f} nps), bestmove={best_move_str}",
              file=sys.stderr)
        self._output(f"bestmove {best_move_str or '0000'}")

        # Keepalive: 持续发送 info 5 秒，防止 Nibbler 收到 bestmove 后清空面板
        if self._sender:
            keepalive_start = time.time()
            while time.time() - keepalive_start < 5.0:
                time.sleep(0.5)
                elapsed_now = time.time() - start_time
                nps_now = total_visits / elapsed_now if elapsed_now > 0 else 0
                for rank, (mv_uci, visits) in enumerate(sorted_moves[:self.multipv], 1):
                    self._output(f"info string keepalive multipv {rank} "
                          f"nodes {total_visits} nps {int(nps_now)} "
                          f"score cp {int(avg_eval * 100)} time {int(elapsed_now * 1000)} "
                          f"pv {mv_uci}")

        # === Nibbler 兼容性：bestmove 后持续发送 keep-alive ===
        # Nibbler 在收到 bestmove 后会立即断开或停止解析，导致分析面板消失
        # 持续发送 info string 让 Nibbler bridge 保持活跃，分析面板不会立即消失
        keepalive_start = time.time()
        keepalive_deadline = keepalive_start + 5.0  # 保持 5 秒
        while time.time() < keepalive_deadline:
            time.sleep(0.5)
            self._output(f"info string keepalive {int((time.time() - start_time) * 1000)}ms "
                         f"nodes {total_visits} nps {int(nps)}")


# ---------------------------------------------------------------------------
# TCP 服务器
# ---------------------------------------------------------------------------

def handle_connection(sock, engine):
    sender = BackgroundSender(sock, engine)
    buf = b''
    try:
        while True:
            data = sock.recv(4096)
            if not data:
                break
            buf += data
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                line = line.decode('utf-8').strip()
                if not line:
                    continue
                tokens = line.split()
                if not tokens:
                    continue
                cmd = tokens[0]
                if cmd == 'uci':
                    engine.on_uci(sender)
                elif cmd == 'isready':
                    engine.on_isready(sender)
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
                elif cmd == 'quit':
                    break
    except Exception as e:
        print(f"[engine] Connection error: {e}", file=sys.stderr)
    finally:
        sender.stop()
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        sock.close()


def run_tcp_server(port: int, model_path: str, num_simulations: int,
                   device: str, num_workers: int):
    engine = UCIEngine(model_path, num_simulations, device, num_workers)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(('0.0.0.0', port))
    sock.listen(4)
    print(f"[server] ChessMCTS-MP on 0.0.0.0:{port}", file=sys.stderr)
    try:
        while True:
            conn, addr = sock.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[server] Connection from {addr}", file=sys.stderr)
            handle_connection(conn, engine)
    except KeyboardInterrupt:
        print("[server] Shutting down", file=sys.stderr)
    finally:
        sock.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='ChessMCTS UCI Engine')
    parser.add_argument('--model', default='models/model_latest.pt')
    parser.add_argument('--sims', type=int, default=8000)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--server', action='store_true')
    parser.add_argument('--port', type=int, default=9878)
    args = parser.parse_args()

    if args.server:
        run_tcp_server(args.port, args.model, args.sims, args.device, args.workers)
    else:
        engine = UCIEngine(args.model, args.sims, args.device, args.workers)
        while True:
            try:
                line = input()
            except EOFError:
                break
            tokens = line.strip().split()
            if not tokens:
                continue
            cmd = tokens[0]
            if cmd == 'uci':
                engine.on_uci()
            elif cmd == 'isready':
                engine.on_isready()
            elif cmd == 'setoption':
                engine.on_setoption(tokens[1:])
            elif cmd == 'position':
                engine.on_position(tokens[1:])
            elif cmd == 'go':
                engine.on_go(tokens[1:])
            elif cmd == 'quit':
                break
