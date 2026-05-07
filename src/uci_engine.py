#!/usr/bin/env python3
"""
UCI Engine - ChessMCTS (Multi-process parallel MCTS)

Core design:
- Model loaded ONCE, then FORKED to N worker processes
- Each worker has its OWN GPU context (CUDA fork = copy-on-write, memory shared)
- Each worker grows an independent MCTS tree in parallel
- GPU batch evaluation per worker (32 nodes/batch)
- Best move = move with most combined visits across all workers

Why multiprocess:
- Python GIL prevents true threading parallelism for MCTS tree traversal
- Each process runs fully independently = true parallelism
- CUDA fork: child processes share GPU memory via COW, model weights shared
"""
import sys, os, argparse, time, socket, math, traceback, multiprocessing as mp
from multiprocessing import Process, Pipe
import numpy as np
import torch
from typing import Optional, List, Tuple, Dict, Any
from collections import defaultdict

from src.network_pytorch import ChessNet, board_to_tensor
from src.chess_types import Move, STARTING_FEN, Piece
from src.move_encoding import move_to_index, index_to_move
from src.transposition_table import TranspositionTable, TT_EXACT
from src.game_state import GameState

PUCT_C1 = 1.5
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25
WORKER_BATCH_SIZE = 64  # 每个 worker 的 GPU batch 大小


# ---------------------------------------------------------------------------
# UCT Node (no shared state, each worker has its own tree)
# ---------------------------------------------------------------------------

class UCTNode:
    __slots__ = ('state', 'parent', 'move', 'prior', 'children',
                 'visit_count', 'value_sum', 'is_expanded')

    def __init__(self, state, parent=None, move=None, prior=0.0):
        self.state = state
        self.parent = parent
        self.move = move
        self.prior = prior
        self.children: Dict[Any, 'UCTNode'] = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False

    @property
    def value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_terminal(self):
        legal = self.state.generate_legal_moves()
        if not legal:
            return True
        if self.state.half_move_clock >= 100:
            return True
        return False


# ---------------------------------------------------------------------------
# Worker process: runs MCTS and accumulates visit counts
# ---------------------------------------------------------------------------

def mcts_worker(
        worker_id: int,
        model_path: str,
        device: str,
        num_sims_per_worker: int,
        state_pickle: bytes,
        result_conn,
):
    """
    每个 worker 独立运行 MCTS，返回自己的访问统计。

    工作流程:
    1. 从 pickle 重建棋盘状态
    2. 加载模型到 GPU
    3. 运行 num_sims_per_worker 次模拟
    4. 汇总根节点所有子节点的访问次数
    5. 通过 Pipe 发回结果
    """
    try:
        # 重建棋盘状态
        import pickle
        state = pickle.loads(state_pickle)

        # 加载模型（常驻 GPU，每个 worker 独立上下文）
        net = ChessNet().to(device)
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'net_state_dict' in checkpoint:
            net.load_state_dict(checkpoint['net_state_dict'])
        else:
            net.load_state_dict(checkpoint)
        net.eval()

        # 运行 MCTS
        root = UCTNode(state)
        legal_moves = root.state.generate_legal_moves()
        if not legal_moves:
            result_conn.send({'worker_id': worker_id, 'visits': {}, 'best_move': None, 'eval': 0.0})
            result_conn.close()
            return

        # 初始化：用 Dirichlet noise 扰动 prior
        eval_values = _eval_batch_single(net, device, [(root, legal_moves)])
        if eval_values:
            _backup(root, eval_values[0])

        if len(root.children) > 0:
            num_children = len(root.children)
            noise = np.random.dirichlet(np.full(num_children, DIRICHLET_ALPHA))
            for (move, child), n in zip(root.children.items(), noise):
                original_prior = max(child.prior, 1e-8)
                child.prior = (1 - DIRICHLET_EPSILON) * original_prior + DIRICHLET_EPSILON * n

        # MCTS 主循环
        pending = []
        for _ in range(num_sims_per_worker):
            node = root

            # PUCT 选择：从根沿 PUCT 分数一路选到叶节点
            while node.is_expanded and not node.is_terminal():
                move = _puct_select(node)
                if move is None:
                    break
                node = node.children[move]

            if node.is_terminal():
                value = _get_terminal_value(node.state)
                _backup(node, value)
            elif not node.is_expanded:
                legal = node.state.generate_legal_moves()
                if not legal:
                    value = _get_terminal_value(node.state)
                    _backup(node, value)
                else:
                    pending.append((node, legal))
                    if len(pending) >= WORKER_BATCH_SIZE:
                        batch_values = _eval_batch_single(net, device, pending)
                        for (p_node, _), v in zip(pending, batch_values):
                            _backup(p_node, v)
                        pending = []

        # 处理剩余 pending
        if pending:
            batch_values = _eval_batch_single(net, device, pending)
            for (p_node, _), v in zip(pending, batch_values):
                _backup(p_node, v)

        # 汇总结果
        visit_counts = {str(m): c.visit_count for m, c in root.children.items()}
        best_child = max(root.children.values(), key=lambda n: n.visit_count) if root.children else None
        best_move = best_child.move if best_child else None
        eval_score = root.value if root.visit_count > 0 else 0.0

        result_conn.send({
            'worker_id': worker_id,
            'visits': visit_counts,
            'best_move': str(best_move) if best_move else None,
            'eval': eval_score,
            'root_visits': root.visit_count,
        })
        result_conn.close()

    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        try:
            result_conn.send({'worker_id': worker_id, 'error': str(e), 'visits': {}})
            result_conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# MCTS 辅助函数
# ---------------------------------------------------------------------------

def _eval_batch_single(net, device, nodes_and_moves):
    """在 GPU 上批量评估一批节点，创建子节点，返回评估值列表。"""
    if not nodes_and_moves:
        return []
    tensors = []
    for node, _ in nodes_and_moves:
        board = node.state.board if hasattr(node.state, 'board') else node.state
        tensors.append(board_to_tensor(board))
    batch_tensor = torch.stack(tensors).to(device)
    with torch.no_grad():
        policy_logits, values = net(batch_tensor)
    policy = policy_logits.cpu().numpy()

    eval_values = []
    for i, (node, legal_moves) in enumerate(nodes_and_moves):
        for move in legal_moves:
            move_idx = move_to_index(move)
            prior = float(policy[i, move_idx]) if move_idx < policy.shape[1] else 0.0
            child_state = node.state.make_move(move)
            child = UCTNode(child_state, parent=node, move=move, prior=prior)
            node.children[move] = child
        node.is_expanded = True
        eval_values.append(float(values[i].item()))
    return eval_values


def _puct_select(node: UCTNode):
    best_score = float('-inf')
    best_move = None
    parent_visits = node.visit_count + 1
    log_parent = math.log(parent_visits) if parent_visits > 1 else 0.0
    for move, child in node.children.items():
        prior = max(child.prior, 1e-8)
        q = child.value if child.visit_count > 0 else 0.0
        u = PUCT_C1 * prior * math.sqrt(log_parent) / (1 + child.visit_count)
        score = q + u
        if score > best_score:
            best_score = score
            best_move = move
    return best_move


def _get_terminal_value(state) -> float:
    legal = state.generate_legal_moves()
    if not legal:
        if state.is_in_check(state.side_to_move):
            return -1.0 if state.side_to_move else 1.0
        else:
            return 0.0
    if state.half_move_clock >= 100:
        return 0.0
    return 0.0


def _expand_node(net, device, node: UCTNode, legal_moves: List[Move]):
    """展开一个节点：用 NN 评估并创建子节点。"""
    board = node.state.board if hasattr(node.state, 'board') else node.state
    tensors = [board_to_tensor(board)]
    batch_tensor = torch.stack(tensors).to(device)
    with torch.no_grad():
        policy_logits, values = net(batch_tensor)
    policy = policy_logits[0].cpu().numpy()
    v = float(values[0].item())

    for move in legal_moves:
        move_idx = move_to_index(move)
        prior = float(policy[move_idx]) if move_idx < len(policy) else 0.0
        child_state = node.state.make_move(move)
        child = UCTNode(child_state, parent=node, move=move, prior=prior)
        node.children[move] = child
    node.is_expanded = True
    return v


def _backup(node: UCTNode, value: float):
    """沿路径反向传播（视角翻转）。"""
    current = node
    while current is not None:
        current.visit_count += 1
        current.value_sum += value
        value = -value
        current = current.parent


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
        self.num_sims_per_worker = max(1000, num_simulations // num_workers)

        self.current_state: Optional[GameState] = None
        self.multipv: int = 1
        self._sock = None

        # 预加载一次模型到 GPU 并 fork（如果 num_workers > 1）
        self._prefork_model_if_needed()

        print(f"[engine] Model: {model_path}, Workers: {num_workers}, "
              f"Sims/worker: {self.num_sims_per_worker}, Device: {device}",
              file=sys.stderr)

    def _prefork_model_if_needed(self):
        """Fork workers before loading model to GPU.

        CUDA fork: 子进程继承父进程的 CUDA context 和 GPU 内存映射。
        每个子进程有独立的 GPU 操作上下文，权重通过 COW 共享。
        """
        if self.num_workers <= 1:
            return

        # 先 fork（此时还没有 CUDA 操作）
        self._workers: List[Process] = []
        self._worker_conns: List[Pipe] = []

        for wid in range(self.num_workers):
            parent_conn, child_conn = Pipe(duplex=False)
            p = Process(
                target=mcts_worker,
                args=(wid, self.model_path, self.device,
                      self.num_sims_per_worker,
                      b'',  # state_pickle填到搜索时
                      child_conn),
                daemon=True,
            )
            p.start()
            self._workers.append(p)
            self._worker_conns.append(parent_conn)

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
        print("id name ChessMCTS-MP", file=sys.stdout)
        print("id author ChessMCTS", file=sys.stdout)
        print("option name MultiPV type spin default 1 min 1 max 256", file=sys.stdout)
        print("option name Threads type spin default 1 min 1 max 64", file=sys.stdout)
        print("option name Simulations type spin default 320000 min 1000 max 10000000",
              file=sys.stdout)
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
                        self.num_sims_per_worker = max(1000, self.num_simulations // self.num_workers)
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

        if i < len(tokens) and tokens[i] == 'moves':
            i += 1
            while i < len(tokens):
                uci = tokens[i]
                i += 1
                move = self.current_state.board.uci_to_move(uci)
                if move:
                    legal = self.current_state.generate_legal_moves()
                    if move in legal:
                        self.current_state = self.current_state.make_move(move)
                    else:
                        for lm in legal:
                            if len(lm) > 2 and lm[:2] == move[:2]:
                                self.current_state = self.current_state.make_move(lm)
                                break

    def _format_uci_move(self, move: Move) -> str:
        return '' if self.current_state is None else self.current_state.board.move_to_uci(move)

    def _score_wdl(self, eval_score: float) -> Tuple[int, int, int, int]:
        """从 [-1,1] 评估分转换为 centipawn 和 WDL。"""
        cp = int(eval_score * 100)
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
        return cp, win, draw, loss

    def _send_info(self, depth, seldepth, nodes, nps, pv_moves, multipv_idx=1,
                  eval_score=0.0):
        uci_moves = [self._format_uci_move(m) for m in pv_moves]
        pv_str = ' '.join(uci_moves) if uci_moves else ''
        cp, win, draw, loss = self._score_wdl(eval_score)
        self._output(f"info depth {depth} seldepth {seldepth} nodes {nodes} "
                     f"nps {int(nps)} multipv {multipv_idx} "
                     f"score cp {cp} wdl {win} {draw} {loss} pv {pv_str}")

    def on_go(self, tokens: List[str]):
        if self.current_state is None:
            self.current_state = GameState(STARTING_FEN)

        max_time_ms = None
        i = 0
        while i < len(tokens):
            cmd = tokens[i]
            if cmd == 'movetime' and i + 1 < len(tokens):
                max_time_ms = int(tokens[i + 1])
                i += 2
            elif cmd == 'infinite':
                i += 1
            elif cmd in ('depth', 'nodes', 'wtime', 'btime', 'winc', 'binc', 'ponder'):
                i += 2 if i + 1 < len(tokens) else 1
            else:
                i += 1

        start_time = time.time()
        deadline = None
        if max_time_ms is not None and max_time_ms > 0:
            deadline = start_time + max_time_ms / 1000.0

        # 序列化棋盘状态（发给 worker）
        import pickle
        state_pickle = pickle.dumps(self.current_state)

        if self.num_workers <= 1:
            # 单 worker 模式：在当前进程运行
            self._run_single_search(state_pickle, start_time, deadline)
        else:
            # 多 worker 模式：启动所有 worker，等待结果
            self._run_multi_search(state_pickle, start_time, deadline)

    def _run_single_search(self, state_pickle: bytes, start_time: float, deadline):
        """单进程搜索（备用模式）。"""
        import pickle
        state = pickle.loads(state_pickle)
        net = ChessNet().to(self.device)
        checkpoint = torch.load(self.model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'net_state_dict' in checkpoint:
            net.load_state_dict(checkpoint['net_state_dict'])
        else:
            net.load_state_dict(checkpoint)
        net.eval()

        root = UCTNode(state)
        legal_moves = root.state.generate_legal_moves()
        if not legal_moves:
            self._output("bestmove 0000")
            return

        # 初始化
        eval_values = _eval_batch_single(net, self.device, [(root, legal_moves)])
        if eval_values:
            _backup(root, eval_values[0])
        if len(root.children) > 0:
            noise = np.random.dirichlet(np.full(len(root.children), DIRICHLET_ALPHA))
            for (move, child), n in zip(root.children.items(), noise):
                child.prior = (1 - DIRICHLET_EPSILON) * max(child.prior, 1e-8) + DIRICHLET_EPSILON * n

        pending = []
        last_info = start_time
        sims_done = 0

        for _ in range(self.num_sims_per_worker):
            if deadline and time.time() >= deadline:
                break
            node = root
            while node.is_expanded and not node.is_terminal():
                move = _puct_select(node)
                if move is None:
                    break
                node = node.children[move]

            if node.is_terminal():
                _backup(node, _get_terminal_value(node.state))
            elif not node.is_expanded:
                legal = node.state.generate_legal_moves()
                if not legal:
                    _backup(node, _get_terminal_value(node.state))
                else:
                    pending.append((node, legal))
                    if len(pending) >= WORKER_BATCH_SIZE:
                        vals = _eval_batch_single(net, self.device, pending)
                        for p_node, _v in zip(pending, vals):
                            _backup(p_node, _v)
                        pending = []
            sims_done += 1

            now = time.time()
            if now - last_info >= 0.5:
                elapsed = now - start_time
                nps = sims_done / elapsed if elapsed > 0 else 0
                pv = self._build_pv(root)
                self._send_info(len(pv), len(pv), root.visit_count, nps, pv, eval_score=root.value)
                last_info = now

        if pending:
            vals = _eval_batch_single(net, self.device, pending)
            for p_node, _v in zip(pending, vals):
                _backup(p_node, _v)

        self._report_and_finish(root, start_time)

    def _run_multi_search(self, state_pickle: bytes, start_time: float, deadline):
        """多进程并行搜索。"""
        import pickle

        # 启动所有 worker
        workers = []
        conns = []
        for wid in range(self.num_workers):
            parent_conn, child_conn = Pipe(duplex=False)
            p = Process(
                target=mcts_worker,
                args=(wid, self.model_path, self.device,
                      self.num_sims_per_worker, state_pickle, child_conn),
                daemon=True,
            )
            p.start()
            workers.append(p)
            conns.append(parent_conn)

        # 等待所有 worker 完成，聚合结果
        all_visits = defaultdict(int)
        total_visits = 0
        eval_sum = 0.0
        best_move = None
        best_visits = 0
        all_results = []

        for conn in conns:
            try:
                result = conn.recv()
            except Exception:
                continue
            all_results.append(result)
            if 'error' in result:
                continue
            for move_str, count in result.get('visits', {}).items():
                all_visits[move_str] += count
                total_visits += count
            eval_sum += result.get('eval', 0.0)

        # 聚合后的排序
        sorted_moves = sorted(all_visits.items(), key=lambda x: -x[1])
        avg_eval = eval_sum / len(all_results) if all_results else 0.0

        # 发送 info（多 PV）
        for rank, (move_str, visits) in enumerate(sorted_moves[:self.multipv], 1):
            # 重建 Move 对象以便格式化
            move_obj = self._find_move_by_string(move_str)
            if move_obj:
                pv = [move_obj]
                self._send_info(1, 1, total_visits, total_visits / max(0.001, time.time() - start_time),
                               pv, multipv_idx=rank, eval_score=avg_eval)

        best_move_str = sorted_moves[0][0] if sorted_moves else None
        best_move = self._find_move_by_string(best_move_str) if best_move_str else None
        bestmove_uci = self._format_uci_move(best_move) if best_move else "0000"
        self._output(f"bestmove {bestmove_uci}")

    def _find_move_by_string(self, move_str: str) -> Optional[Move]:
        """通过字符串表示查找 Move 对象。"""
        if not self.current_state:
            return None
        legal = self.current_state.generate_legal_moves()
        for m in legal:
            if str(m) == move_str:
                return m
        return legal[0] if legal else None

    def _build_pv(self, node: UCTNode, depth_limit: int = 50) -> List[Move]:
        pv = []
        current = node
        for _ in range(depth_limit):
            if not current.children:
                break
            best = max(current.children.items(), key=lambda x: x[1].visit_count)[0]
            pv.append(best)
            current = current.children[best]
        return pv

    def _report_and_finish(self, root: UCTNode, start_time: float):
        elapsed = time.time() - start_time
        nps = root.visit_count / elapsed if elapsed > 0 else 0
        sorted_children = sorted(root.children.items(),
                                 key=lambda x: -x[1].visit_count)
        for rank, (move, child) in enumerate(sorted_children[:self.multipv], 1):
            pv = [move]
            cur = child
            for _ in range(30):
                if not cur.children:
                    break
                best = max(cur.children.items(), key=lambda x: x[1].visit_count)[0]
                pv.append(best)
                cur = cur.children[best]
            self._send_info(1, 1, root.visit_count, nps, pv,
                           multipv_idx=rank, eval_score=child.value)
        bestmove = sorted_children[0][0] if sorted_children else None
        self._output(f"bestmove {self._format_uci_move(bestmove)}")

    def on_stop(self):
        pass  # 多进程模式下 stop 不好处理，先留空

    def on_quit(self):
        if hasattr(self, '_workers'):
            for w in self._workers:
                w.terminate()
        sys.exit(0)


# ---------------------------------------------------------------------------
# Entry points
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
            idx = -1
            if 'moves' in tokens:
                idx = tokens.index('moves')
            engine.on_position(tokens[1:idx] if idx > 0 else tokens[1:])
            if idx >= 0 and idx + 1 < len(tokens):
                for uci in tokens[idx + 1:]:
                    pass  # 已经通过 on_position 处理了
        elif cmd == 'go':
            engine.on_go(tokens[1:])
        elif cmd == 'stop':
            engine.on_stop()
        elif cmd == 'quit':
            engine.on_quit()
            break
        elif cmd == 'ucinewgame':
            pass


def tcp_server_loop(engine: UCIEngine, port: int = 9876, host: str = '0.0.0.0'):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(1)
    print(f"[server] ChessMCTS-MP on {host}:{port}", file=sys.stderr)

    while True:
        server.settimeout(1.0)
        try:
            conn, addr = server.accept()
        except socket.timeout:
            continue
        except Exception:
            continue

        print(f"[conn] {addr} connected", file=sys.stderr)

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
                        send(sock, "option name Simulations type spin default 320000 min 1000 max 10000000")
                        send(sock, "uciok")
                    elif cmd == 'isready':
                        send(sock, "readyok")
                    elif cmd == 'setoption':
                        engine.on_setoption(tokens[1:])
                    elif cmd == 'position':
                        idx = -1
                        if 'moves' in tokens:
                            idx = tokens.index('moves')
                        engine.on_position(tokens[1:idx] if idx > 0 else tokens[1:])
                    elif cmd == 'go':
                        engine.on_go(tokens[1:])
                    elif cmd == 'stop':
                        engine.on_stop()
                    elif cmd == 'quit':
                        break
                    elif cmd == 'ucinewgame':
                        pass
            except Exception:
                traceback.print_exc(file=sys.stderr)
            finally:
                engine.set_socket(None)
                print(f"[conn] {addr} disconnected", file=sys.stderr)

        handle(conn)
        try:
            conn.close()
        except Exception:
            pass

    server.close()


def main():
    parser = argparse.ArgumentParser(description='ChessMCTS-MP UCI Engine')
    parser.add_argument('--model', type=str, default='models/model_latest.pt')
    parser.add_argument('--sims', type=int, default=320000)
    parser.add_argument('--workers', '-w', type=int, default=4)
    parser.add_argument('--device', type=str, default=None)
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

    engine = UCIEngine(
        model_path,
        num_simulations=args.sims,
        device=args.device,
        num_workers=args.workers,
    )

    if args.server:
        tcp_server_loop(engine, port=args.port, host=args.host)
    else:
        uci_loop(engine)


if __name__ == '__main__':
    main()
