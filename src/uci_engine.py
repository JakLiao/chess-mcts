#!/usr/bin/env python3
"""
ChessMCTS UCI Engine - 多进程 GPU 加速版本

架构：
  - 主进程：运行完整 MCTS 树管理（选择、展开、反向传播）
  - Worker 进程池：只做神经网络前向传播，不碰 UCT 树
  - 所有 UCTNode 对象只在主进程创建和传递，绝不 pickle

通信：FEN 字符串（可安全 pickle）→ Worker 返回 (policy, value) → 主进程展开树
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
# 常量
# ---------------------------------------------------------------------------
PUCT_C1 = 1.5
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25
WORKER_BATCH_SIZE = 64  # GPU 批大小

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def board_to_tensor(state: GameState) -> torch.Tensor:
    """将 GameState 转为 (19, 8, 8) 神经网络输入张量。"""
    # 通道定义（与训练一致，共 19 通道）：
    # 0-5: 白方棋子(K,Q,R,B,N,P), 6-11: 黑方棋子, 12: 走子方, 13-18: 历史
    tensor = torch.zeros(19, 8, 8, dtype=torch.float32)
    board = state.board.board
    for r in range(8):
        for c in range(8):
            piece = int(board[r][c])
            if piece == 0:
                continue
            is_white = piece > 0
            ch = abs(piece)
            # King=1, Queen=2, Rook=3, Bishop=4, Knight=5, Pawn=6 → idx 0-5
            if ch == 1:
                ch_idx = 0
            elif ch == 2:
                ch_idx = 1
            elif ch == 3:
                ch_idx = 2
            elif ch == 4:
                ch_idx = 3
            elif ch == 5:
                ch_idx = 4
            elif ch == 6:
                ch_idx = 5
            else:
                continue
            channel = ch_idx if is_white else ch_idx + 6
            tensor[channel, r, c] = 1.0

    # 通道 12: 走子方（白=1，黑=0）
    tensor[12, :, :] = 1.0 if state.board.side_to_move else 0.0

    # 通道 13-18: 历史 6 步（简化：用当前局面重复填充）
    current_planes = tensor[0:6, :, :].sum(0) / 6.0
    for h in range(6):
        tensor[13 + h, :, :] = current_planes

    return tensor


def _format_uci_move(move: Move) -> str:
    """UCTNode.move 格式 -> UCI 字符串（fromsq tosq promotion）。"""
    if move is None:
        return "0000"
    try:
        return str(move)
    except Exception:
        return "0000"


# ---------------------------------------------------------------------------
# UCT Node（只在主进程使用，不跨进程传递）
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
        self.terminal_value: Optional[float] = None  # 终局value缓存

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        # 视角翻转：value_sum 总是从当前节点视角存储
        sign = 1.0
        return self.value_sum / self.visit_count

    def is_terminal(self) -> bool:
        if self.terminal_value is not None:
            return True
        legal = self.state.generate_legal_moves()
        if not legal:
            self.terminal_value = self.state.board.side_to_move and -1.0 or 1.0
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
    """沿路径反向传播（视角翻转）。"""
    current: Optional[UCTNode] = node
    while current is not None:
        current.visit_count += 1
        current.value_sum += value
        value = -value
        current = current.parent


# ---------------------------------------------------------------------------
# Worker 函数（纯函数，接收 FEN 列表，返回神经网络评估结果）
# ---------------------------------------------------------------------------

def eval_worker_init(model_path: str, device: str):
    """Worker 初始化：加载模型到 GPU（每个 Worker 调用一次）。"""
    global _worker_net, _worker_device
    _worker_device = device
    _worker_net = ChessNet().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'net_state_dict' in checkpoint:
        _worker_net.load_state_dict(checkpoint['net_state_dict'])
    else:
        _worker_net.load_state_dict(checkpoint)
    _worker_net.eval()


def eval_worker_batch(args_tuple) -> List[Tuple[np.ndarray, float]]:
    """
    Worker 函数：接收 FEN 列表，返回 [(policy, value), ...] 列表。
    只做神经网络 forward，绝不创建或传递 UCTNode。
    """
    fens, legal_moves_list = args_tuple
    global _worker_net, _worker_device

    tensors = [board_to_tensor(GameState(fen)) for fen in fens]
    batch_tensor = torch.stack(tensors).to(_worker_device)

    with torch.no_grad():
        policy_logits, values = _worker_net(batch_tensor)

    policy = policy_logits.cpu().numpy()
    values = values.cpu().numpy().flatten()

    results = []
    for i, legal_moves in enumerate(legal_moves_list):
        priors = np.zeros(policy.shape[1], dtype=np.float32)
        for move in legal_moves:
            move_idx = move_to_index(move)
            if move_idx < policy.shape[1]:
                priors[move_idx] = float(policy[i, move_idx])
        results.append((priors, float(values[i])))

    return results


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

        # 启动工作进程池（spawn 方式，CUDA 无冲突）
        # 注意：workers 只加载模型做 forward，从不碰 UCTNode
        self._ctx = mp.get_context('spawn')
        self._pool = self._ctx.Pool(
            processes=num_workers,
            initializer=eval_worker_init,
            initargs=(model_path, device),
        )
        print(f"[engine] Model: {model_path}, Workers: {num_workers}, "
              f"Sims/worker: {self.num_sims_per_worker}, Device: {device}",
              file=sys.stderr)

    def _output(self, line: str):
        if self._sock:
            try:
                self._sock.sendall((line + '\n').encode('utf-8'))
            except Exception:
                pass
        else:
            print(line, file=sys.stdout)
            sys.stdout.flush()

    def set_socket(self, sock):
        self._sock = sock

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
                legal = self.current_state.generate_legal_moves()
                for lm in legal:
                    if len(lm) > 2 and str(lm)[:2] == uci[:2]:
                        self.current_state = self.current_state.make_move(lm)
                        break

    def on_go(self, tokens: List[str]):
        if self.current_state is None:
            self.current_state = GameState()
            self._fen = STARTING_FEN

        max_time_ms = None
        depth_limit = None
        multipv = self.multipv

        i = 0
        while i < len(tokens):
            t = tokens[i]
            if t == 'wtime' and i + 1 < len(tokens):
                i += 2
            elif t == 'btime' and i + 1 < len(tokens):
                i += 2
            elif t == 'winc' and i + 1 < len(tokens):
                i += 2
            elif t == 'binc' and i + 1 < len(tokens):
                i += 2
            elif t == 'movestogo' and i + 1 < len(tokens):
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
        total_sims = self.num_workers * self.num_sims_per_worker

        # 主进程管理 MCTS 树：选择 → 收集批次 → 并行 GPU 评估 → 展开 → 反向传播
        root = UCTNode(GameState(fen))
        legal_moves = root.state.generate_legal_moves()
        if not legal_moves:
            self._output("bestmove 0000")
            return

        # 初始化根节点评估
        init_fens = [fen]
        init_legal = [legal_moves]
        init_results = self._pool.map(eval_worker_batch, [(init_fens, init_legal)])
        if init_results:
            priors, val = init_results[0][0]
            if priors.sum() > 0:
                priors /= priors.sum()
            noise = np.random.dirichlet(np.full(len(legal_moves), DIRICHLET_ALPHA))
            for mi, move in enumerate(legal_moves):
                move_idx = move_to_index(move)
                prior = float(priors[move_idx]) if move_idx < len(priors) else 1e-8
                child_state = root.state.make_move(move)
                child = UCTNode(child_state, parent=root, move=move,
                                prior=(1 - DIRICHLET_EPSILON) * max(prior, 1e-8)
                                + DIRICHLET_EPSILON * noise[mi])
                root.children[move] = child
            root.is_expanded = True
            _backup(root, val)

        sims_done = 0
        last_info = start_time

        while sims_done < total_sims:
            if deadline and time.time() >= deadline:
                break

            # 收集候选节点（叶子或未展开）
            pending: List[Tuple[UCTNode, List[Move]]] = []
            for _ in range(WORKER_BATCH_SIZE * self.num_workers):
                if sims_done >= total_sims:
                    break

                node = root
                depth = 0
                while node.is_expanded and not node.is_terminal():
                    move = _puct_select(node)
                    if move is None:
                        break
                    node = node.children[move]
                    depth += 1
                    if depth_limit and depth >= depth_limit:
                        break

                if node.is_terminal():
                    _backup(node, _get_terminal_value(node.state))
                    sims_done += 1
                elif not node.is_expanded:
                    legal = node.state.generate_legal_moves()
                    if not legal:
                        _backup(node, _get_terminal_value(node.state))
                        sims_done += 1
                    else:
                        pending.append((node, legal))
                        sims_done += 1

                if len(pending) >= WORKER_BATCH_SIZE * self.num_workers:
                    break

            if not pending:
                break

            # 并行 GPU 评估（每 worker 处理一批）
            chunk_size = max(1, len(pending) // self.num_workers)
            chunks = []
            for ci in range(0, len(pending), chunk_size):
                chunk = pending[ci:ci + chunk_size]
                fens_chunk = [node.state.fen() for node, _ in chunk]  # GameState has fen()
                legal_chunk = [legal for _, legal in chunk]
                chunks.append((fens_chunk, legal_chunk))

            # 分发到 workers（每个 chunk 一个 worker）
            results_all = self._pool.map(eval_worker_batch, chunks)

            # 主进程展开树 + 反向传播（无 pickle，无进程间 UCTNode 传递）
            result_idx = 0
            for chunk_results in results_all:
                for priors, val in chunk_results:
                    if result_idx >= len(pending):
                        break
                    node, legal = pending[result_idx]
                    result_idx += 1

                    if priors.sum() > 0:
                        priors /= priors.sum()
                    for move in legal:
                        move_idx = move_to_index(move)
                        prior = float(priors[move_idx]) if move_idx < len(priors) else 1e-8
                        child_state = node.state.make_move(move)
                        child = UCTNode(child_state, parent=node, move=move, prior=max(prior, 1e-8))
                        node.children[move] = child
                    node.is_expanded = True
                    _backup(node, val)

            # 定期发送 info
            now = time.time()
            if now - last_info >= 0.5:
                elapsed = now - start_time
                nps = root.visit_count / elapsed if elapsed > 0 else 0
                self._report_info(root, start_time, nps)
                last_info = now

        self._report_and_finish(root, start_time)

    def _report_info(self, root, start_time, nps):
        """发送 info string（多 PV）。"""
        sorted_children = sorted(root.children.values(),
                                key=lambda n: -n.visit_count)
        for rank, child in enumerate(sorted_children[:self.multipv], 1):
            pv = [child.move]
            pv_node = child
            while pv_node.is_expanded and pv_node.children:
                next_node = max(pv_node.children.values(), key=lambda n: n.visit_count)
                if next_node.move is None:
                    break
                pv.append(next_node.move)
                pv_node = next_node

            uci_moves = ' '.join(str(m) for m in pv)
            score = child.value
            print(f"info depth {len(pv)} seldepth {len(pv)} multipv {rank} "
                  f"nodes {root.visit_count} nps {int(nps)} "
                  f"score cp {int(score * 100)} time {int((time.time()-start_time)*1000)} "
                  f"pv {uci_moves}",
                  file=sys.stdout)
            sys.stdout.flush()

    def _report_and_finish(self, root, start_time):
        elapsed = time.time() - start_time
        nps = root.visit_count / elapsed if elapsed > 0 else 0

        sorted_children = sorted(root.children.values(), key=lambda n: -n.visit_count)
        best = sorted_children[0] if sorted_children else None
        bestmove = best.move if best else None
        bestmove_uci = _format_uci_move(bestmove) if bestmove else "0000"

        print(f"[engine] Searched {root.visit_count} visits in {elapsed:.1f}s "
              f"({nps:.0f} nps), bestmove={bestmove_uci}",
              file=sys.stderr)
        self._output(f"bestmove {bestmove_uci}")


# ---------------------------------------------------------------------------
# TCP 服务器（standalone 模式）
# ---------------------------------------------------------------------------

def handle_connection(sock, engine):
    engine.set_socket(sock)
    sock.settimeout(None)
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
                    pass
                elif cmd == 'quit':
                    break
                else:
                    print(f"[engine] Unknown command: {cmd}", file=sys.stderr)
    except Exception as e:
        print(f"[engine] Connection error: {e}", file=sys.stderr)
    finally:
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
        # 交互模式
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
