#!/usr/bin/env python3
"""
UCI 引擎接口 - ChessMCTS

将 PyTorch 神经网络模型包装为 UCI 引擎，支持：
- position fen <fen> / position startpos [moves ...]
- go depth <n> / go movetime <ms> / go infinite
- setoption name MultiPV value <n>
- stop / quit

输出：
- info depth X seldepth Y nodes Z nps M pv e2e4 e7e5 ...
- bestmove e2e4

用法：
    python uci_engine.py --model models/model_latest.pt
    python uci_engine.py --model models/model_latest.pt --sims 400
    python uci_engine.py --model models/model_latest.pt --server --port 9876
"""
import sys
import os
import argparse
import time
import threading
import socket
import select
import math
import traceback
import numpy as np
import torch
from typing import Optional, List, Tuple, Dict

# 项目模块
from src.network_pytorch import ChessNet, board_to_tensor
from src.chess_types import BoardState, Move, STARTING_FEN
from src.move_encoding import move_to_index

# 确保 mcts 能找到 board_to_stanley（用于 numpy 分支）
from src.network import board_to_stanley as _board_to_stanley_numpy


# ============================================================================
# MCTS for PyTorch Network (inline, minimal)
# ============================================================================

PUCT_C1 = 1.25
PUCT_C2 = 19652


class MCTSNode:
    __slots__ = ('state', 'parent', 'move', 'prior', 'children',
                 'visit_count', 'value_sum')

    def __init__(self, state: BoardState, parent: Optional['MCTSNode'] = None,
                 move: Optional[Move] = None, prior: float = 0.0):
        self.state: BoardState = state
        self.parent: Optional[MCTSNode] = parent
        self.move: Optional[Move] = move
        self.prior: float = prior
        self.children: Dict[Move, 'MCTSNode'] = {}
        self.visit_count: int = 0
        self.value_sum: float = 0.0

    @property
    def value(self) -> float:
        return 0.0 if self.visit_count == 0 else self.value_sum / self.visit_count

    def is_expanded(self) -> bool:
        return len(self.children) > 0

    def is_terminal(self) -> bool:
        legal = self.state.generate_legal_moves()
        if not legal:
            return True
        if self.state.half_move_clock >= 100:
            return True
        return False


class MCTS:
    """MCTS 搜索器（PyTorch 版）"""

    def __init__(self, network, num_simulations: int = 100, device: str = 'cpu'):
        self.network = network
        self.network.eval()
        self.num_simulations: int = num_simulations
        self.root: Optional[MCTSNode] = None
        self._stop_flag: bool = False
        self.device = device

    def _state_key(self, state: BoardState) -> str:
        parts = []
        for r in range(8):
            for c in range(8):
                parts.append(str(int(state.board[r][c])))
        parts.append('w' if state.side_to_move else 'b')
        return ','.join(parts)

    def search(self, state: BoardState,
               max_depth: Optional[int] = None,
               max_time_ms: Optional[int] = None,
               multipv: int = 1,
               callback=None) -> Tuple[Move, float, List[Tuple[Move, float]]]:
        """
        执行 MCTS 搜索。

        返回: (最佳着法, 最佳着法对应的价值, [(着法, 概率), ...])
        """
        self._stop_flag = False

        if (self.root is None or
                self._state_key(state) != self._state_key(self.root.state)):
            self.root = MCTSNode(state)

        start_time = time.time()
        depth_reached = 0

        sim = 0
        while not self._stop_flag:
            sim += 1
            depth = self._run_simulation(self.root)
            depth_reached = max(depth_reached, depth)

            elapsed_ms = (time.time() - start_time) * 1000

            if callback:
                nodes = sum(c.visit_count for c in self.root.children.values()) + 1
                nps = nodes / max(elapsed_ms / 1000, 0.001)
                callback(depth_reached, depth, nodes, nps)

            if max_depth and depth_reached >= max_depth:
                break
            if max_time_ms and elapsed_ms >= max_time_ms:
                break

        move_probs = self._get_move_probs(self.root)
        if not move_probs:
            legal = self.root.state.generate_legal_moves()
            if legal:
                return legal[0], 0.0, []
            return (0, 0), 0.0, []

        # 按 visit_count 排序（支持 MultiPV）
        move_probs_sorted = sorted(move_probs, key=lambda x: x[1], reverse=True)

        best_move = move_probs_sorted[0][0]
        best_value = self.root.children[best_move].value if best_move in self.root.children else 0.0

        return best_move, best_value, move_probs_sorted

    def _run_simulation(self, node: MCTSNode) -> int:
        """运行一次模拟，返回搜索深度"""
        depth = 0
        current = node

        while not self._stop_flag:
            if current.is_terminal():
                val = self._terminal_value(current.state)
                self._backup(current, val)
                return depth

            if not current.is_expanded():
                val = self._expand_and_evaluate(current)
                self._backup(current, val)
                return depth + 1

            move = self._puct_select(current)
            child = current.children[move]
            # 执行着法（不修改原 state）
            next_state = current.state.make_move(move)
            child.state = next_state
            current = child
            depth += 1

        return depth

    def _expand_and_evaluate(self, node: MCTSNode) -> float:
        legal = node.state.generate_legal_moves()
        if not legal:
            return self._terminal_value(node.state)

        # PyTorch forward - ensure tensor is on same device as network
        x = board_to_tensor(node.state).unsqueeze(0).to(self.device)  # [1, 18, 8, 8]
        with torch.no_grad():
            policy_logits, value = self.network(x)

        policy = torch.softmax(policy_logits[0], dim=0).cpu().numpy()
        value_scalar = float(value[0, 0].cpu().item())

        for move in legal:
            idx = move_to_index(move)
            prior = float(policy[idx]) if idx < len(policy) else 1e-8
            child_state = node.state.make_move(move)
            child = MCTSNode(child_state, parent=node, move=move, prior=prior)
            node.children[move] = child

        node.visit_count += 1
        node.value_sum += value_scalar
        return value_scalar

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

    def _backup(self, node: MCTSNode, value: float):
        current = node
        while current.parent is not None:
            current.visit_count += 1
            current.value_sum += value
            value = -value
            current = current.parent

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


# ============================================================================
# UCI Engine
# ============================================================================

class UCIEngine:
    """UCI 引擎"""

    def __init__(self, model_path: str, num_simulations: int = 100, device: str = None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device

        print(f"Loading model from {model_path} ...", file=sys.stderr)
        self.net = ChessNet().to(device)
        try:
            checkpoint = torch.load(model_path, map_location=device)
            # 支持两种格式：直接 state_dict 或 trainer checkpoint 字典
            if isinstance(checkpoint, dict) and 'net_state_dict' in checkpoint:
                state_dict = checkpoint['net_state_dict']
            else:
                state_dict = checkpoint
            self.net.load_state_dict(state_dict)
        except Exception as e:
            print(f"Error loading model: {e}", file=sys.stderr)
            raise
        self.net.eval()
        print(f"Model loaded on {device}", file=sys.stderr)

        self.mcts = MCTS(self.net, num_simulations=num_simulations, device=device)
        self.current_state: Optional[BoardState] = None

        # UCI 选项
        self.multipv: int = 1
        self.num_threads: int = 1
        self.sims_per_move: int = num_simulations

        self._search_thread: Optional[threading.Thread] = None
        self._search_result: Optional[Tuple[Move, float, List[Tuple[Move, float]]]] = None
        self._search_done = threading.Event()
        self._stop_flag = False
        self._sock = None  # TCP socket for sending responses in server mode

    def set_socket(self, sock):
        """Set the TCP socket for sending UCI responses in server mode."""
        self._sock = sock

    def _output(self, line: str):
        """Send a line to the socket if available, otherwise stdout."""
        if self._sock:
            try:
                self._sock.sendall((line + '\n').encode('utf-8'))
            except Exception:
                pass
        else:
            print(line, file=sys.stdout)
            sys.stdout.flush()

    # ------------------------------------------------------------------
    # UCI Protocol Handlers
    # ------------------------------------------------------------------

    def on_uci(self):
        print("id name ChessMCTS", file=sys.stdout)
        print("id author ChessMCTS", file=sys.stdout)
        print("option name MultiPV type spin default 1 min 1 max 256", file=sys.stdout)
        print("option name Threads type spin default 1 min 1 max 64", file=sys.stdout)
        print("option name Ponder type check default false", file=sys.stdout)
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
                if tokens[i + 1] == 'value' and i + 2 < len(tokens):
                    i += 2
                    value = tokens[i]
                elif i + 2 < len(tokens) and tokens[i + 1] != 'value':
                    i += 1
                    value = tokens[i]
                else:
                    i += 1
                    value = ''

                if name == 'MultiPV':
                    try:
                        self.multipv = max(1, min(256, int(value)))
                    except ValueError:
                        pass
                elif name == 'Threads':
                    try:
                        self.num_threads = max(1, min(64, int(value)))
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

        self.current_state = BoardState()
        self.current_state.set_from_fen(fen)

        # 处理 moves
        if i < len(tokens) and tokens[i] == 'moves':
            i += 1
            while i < len(tokens):
                uci = tokens[i]
                i += 1
                move = self.current_state.uci_to_move(uci)
                if move:
                    # 检查是否合法
                    legal = self.current_state.generate_legal_moves()
                    if move in legal:
                        self.current_state = self.current_state.make_move(move)
                    else:
                        # 尝试找配对的升变着法
                        matched = False
                        for lm in legal:
                            if len(lm) > 2 and lm[:2] == move[:2]:
                                self.current_state = self.current_state.make_move(lm)
                                matched = True
                                break
                        if not matched:
                            print(f"info string Illegal move: {uci}", file=sys.stderr)
                else:
                    break

        # 重置 MCTS
        self.mcts.root = None

    def _format_uci_move(self, move: Move) -> str:
        if self.current_state is None:
            return ''
        return self.current_state.move_to_uci(move)

    def _send_info(self, depth: int, seldepth: int, nodes: int,
                   nps: float, pv_moves: List[Move],
                   multipv_idx: int = 1, eval_score: float = 0.0):
        """发送 info 行，包含 WDL 数据"""
        uci_moves = [self._format_uci_move(m) for m in pv_moves]
        pv_str = ' '.join(uci_moves) if uci_moves else ''

        # WDL: Win/Draw/Loss 概率 (UCI 协议，整数，千分比)
        # eval_score 是 MCTS value head 输出 (白方视角, -1~1)
        # -1 = 黑必胜, 0 = 均势, +1 = 白必胜
        #
        # 策略（三个独立 sigmoid 曲线）：
        #   win_prob  = sigmoid(eval, slope=4)  — 白优时高
        #   loss_prob = sigmoid(-eval, slope=4) — 黑优时高
        #   draw_prob = (1 - max(win,loss))     — 均势时高（max=0.5时draw=0.5）
        #
        # eval=0 时：win=loss=0.5, draw=0.5 → 归一化后 win≈333 draw≈333 loss≈333
        # eval=±1 时：win 或 loss 接近 1，draw 接近 0
        slope = 4.0
        win_prob = 1.0 / (1.0 + math.exp(-slope * eval_score))
        loss_prob = 1.0 / (1.0 + math.exp(-slope * (-eval_score)))
        draw_prob = 1.0 - max(win_prob, loss_prob)
        # 归一化到千分比
        total = win_prob + draw_prob + loss_prob
        win = int(win_prob / total * 1000)
        draw = int(draw_prob / total * 1000)
        loss = 1000 - win - draw

        line = (f"info depth {depth} seldepth {seldepth} nodes {nodes} "
                 f"nps {int(nps)} multipv {multipv_idx} "
                 f"score cp {int(eval_score * 100)} "
                 f"wdl {win} {draw} {loss} "
                 f"pv {pv_str}")
        self._output(line)

    def _build_pv(self, node: MCTSNode, move: Move) -> List[Move]:
        """从根节点沿着一路着法构建 PV"""
        pv = [move]
        if move in node.children:
            child = node.children[move]
            # 找最佳子节点
            if child.children:
                best_child_move = max(child.children.items(),
                                      key=lambda x: x[1].visit_count)[0]
                pv.extend(self._build_pv(child, best_child_move))
        return pv

    def on_go(self, tokens: List[str]):
        """处理 go 命令"""
        if self.current_state is None:
            self.current_state = BoardState()
            self.current_state.set_from_fen(STARTING_FEN)

        max_depth: Optional[int] = None
        max_time_ms: Optional[int] = None
        infinite = False

        i = 0
        while i < len(tokens):
            cmd = tokens[i]
            if cmd == 'depth' and i + 1 < len(tokens):
                max_depth = int(tokens[i + 1])
                i += 2
            elif cmd == 'movetime' and i + 1 < len(tokens):
                max_time_ms = int(tokens[i + 1])
                i += 2
            elif cmd == 'infinite':
                infinite = True
                i += 1
            elif cmd == 'nodes' and i + 1 < len(tokens):
                # 不直接支持，转为 sims
                i += 2
            elif cmd == 'wtime' and i + 1 < len(tokens):
                i += 2  # 忽略
            elif cmd == 'btime' and i + 1 < len(tokens):
                i += 2  # 忽略
            elif cmd == 'winc' and i + 1 < len(tokens):
                i += 2
            elif cmd == 'binc' and i + 1 < len(tokens):
                i += 2
            elif cmd == 'ponder':
                i += 1
            else:
                i += 1

        self._stop_flag = False
        self._search_done.clear()

        best_moves_all: List[Move] = []

        def callback(depth: int, seldepth: int, nodes: int, nps: float):
            if self._stop_flag:
                return
            # 输出 top-k 着法（MultiPV）
            if self.mcts.root and self.mcts.root.children:
                probs = sorted(
                    [(m, self.mcts.root.children[m].visit_count)
                     for m in self.mcts.root.children if m in self.mcts.root.children],
                    key=lambda x: x[1], reverse=True
                )
                for rank, (move, _) in enumerate(probs[:self.multipv], 1):
                    pv = self._build_pv(self.mcts.root, move)
                    child = self.mcts.root.children[move]
                    # child.value is stored from the perspective of the player who made the move
                    # to reach this child node. Since root = side to move at search start,
                    # root's children = opponent to move. UCI WDL expects white's perspective,
                    # so we must negate child.value to convert from opponent's POV.
                    raw_value = child.value if child else 0.0
                    eval_score = -raw_value
                    self._send_info(depth, seldepth, nodes, nps, pv,
                                   multipv_idx=rank, eval_score=eval_score)

                    if rank == 1:
                        best_moves_all = [move]

        # 在搜索线程中运行
        def search_worker():
            result = self.mcts.search(
                self.current_state,
                max_depth=max_depth,
                max_time_ms=max_time_ms,
                multipv=self.multipv,
                callback=callback  # Always enable - outputs info lines during search
            )
            self._search_result = result
            self._search_done.set()

            if not self._stop_flag:
                best_move, _, _ = result
                uci = self._format_uci_move(best_move)
                print(f"bestmove {uci}", file=sys.stdout)
                sys.stdout.flush()

        self._search_thread = threading.Thread(target=search_worker, daemon=True)
        self._search_thread.start()

    def on_stop(self):
        self._stop_flag = True
        self.mcts.stop()
        # Wait for search thread to finish
        if self._search_thread and self._search_thread.is_alive():
            self._search_thread.join(timeout=5000)
        # Send bestmove if available
        if self._search_result:
            best_move, _, _ = self._search_result
            uci = self._format_uci_move(best_move)
            self._output(f"bestmove {uci}")

    def on_ponderhit(self):
        # 收到 ponderhit 表示对方走了我们正在ponder的着法，停止思考
        pass

    def on_quit(self):
        self._stop_flag = True
        self.mcts.stop()
        if self._search_thread and self._search_thread.is_alive():
            self._search_thread.join(timeout=2000)
        sys.exit(0)


# ============================================================================
# Stdin / Stdout UCI Loop
# ============================================================================

def uci_loop(engine: UCIEngine):
    """在主线程处理 stdin UCI 命令"""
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
            # position 命令可能包含 "moves" 等，需要特殊处理
            if 'moves' in tokens:
                fen_end = tokens.index('moves')
                engine.on_position(tokens[1:fen_end] + ['moves'] + tokens[fen_end + 1:])
            else:
                engine.on_position(tokens[1:])
        elif cmd == 'go':
            engine.on_go(tokens[1:])
        elif cmd == 'stop':
            engine.on_stop()
            # 输出 bestmove
            if engine._search_done.is_set() and engine._search_result:
                best_move, _, _ = engine._search_result
                uci = engine._format_uci_move(best_move)
                print(f"bestmove {uci}", file=sys.stdout)
                sys.stdout.flush()
        elif cmd == 'ponderhit':
            engine.on_ponderhit()
        elif cmd == 'quit':
            engine.on_quit()
        elif cmd == 'ucinewgame':
            engine.mcts.root = None
        elif cmd == 'debug':
            pass
        elif cmd == 'd':
            pass
        else:
            print(f"info string Unknown command: {cmd}", file=sys.stdout)
            sys.stdout.flush()


# ============================================================================
# TCP Server Mode (for remote connections)
# ============================================================================

def tcp_server_loop(engine: UCIEngine, port: int = 9876, host: str = '0.0.0.0'):
    """TCP 服务器模式，接收来自 Nibbler 等 GUI 的连接"""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(1)
    print(f"UCI server listening on {host}:{port}", file=sys.stderr)
    sys.stderr.flush()

    while True:
        # Outer loop: protect accept() from killing the server
        try:
            server.settimeout(1.0)
            try:
                conn, addr = server.accept()
            except socket.timeout:
                continue
        except Exception:
            print("[conn] ERROR in accept loop:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            continue

        print(f"[conn] New connection from {addr}", file=sys.stderr)
        sys.stderr.flush()

        # 用 socket 替代 stdin/stdout
        def recv_line(sock):
            buf = b''
            while True:
                try:
                    ch = sock.recv(1)
                except Exception:
                    print("[recv] ERROR in sock.recv:", file=sys.stderr)
                    traceback.print_exc(file=sys.stderr)
                    sys.stderr.flush()
                    return None
                if not ch:
                    return None
                if ch == b'\n':
                    break
                buf += ch
            return buf.decode('utf-8', errors='replace')

        def send_data(sock, data: str):
            try:
                sock.sendall((data + '\n').encode('utf-8'))
                print(f"[send] {data}", file=sys.stderr)
                sys.stderr.flush()
            except Exception:
                print(f"[send] ERROR sending {data!r}:", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                raise

        # 每行一个 UCI 命令
        def handle_client(sock):
            """Handle a single client connection. All exceptions are caught and logged."""
            client_addr = addr  # capture for nested function
            engine.set_socket(sock)  # enable engine._output() to send to this socket
            try:
                while True:
                    line = recv_line(sock)
                    if line is None:
                        print(f"[conn] Client {client_addr} disconnected (recv returned None)", file=sys.stderr)
                        sys.stderr.flush()
                        break
                    line = line.strip()
                    if not line:
                        continue

                    print(f"[recv] {line}", file=sys.stderr)
                    sys.stderr.flush()

                    tokens = line.split()
                    cmd = tokens[0]

                    try:
                        # 所有 UCI 命令通过 socket 转发
                        # 拦截 setoption / position / go / stop / quit
                        if cmd == 'uci':
                            # 直接通过 socket 发送，不要调用 on_uci()（它写 stdout）
                            send_data(sock, "id name ChessMCTS")
                            send_data(sock, "id author ChessMCTS")
                            send_data(sock, "option name MultiPV type spin default 1 min 1 max 256")
                            send_data(sock, "option name Threads type spin default 1 min 1 max 64")
                            send_data(sock, "option name Ponder type check default false")
                            send_data(sock, "uciok")
                        elif cmd == 'isready':
                            send_data(sock, "readyok")
                        elif cmd == 'setoption':
                            engine.on_setoption(tokens[1:])
                        elif cmd == 'position':
                            if 'moves' in tokens:
                                fen_end = tokens.index('moves')
                                engine.on_position(tokens[1:fen_end] + ['moves'] + tokens[fen_end + 1:])
                            else:
                                engine.on_position(tokens[1:])
                        elif cmd == 'go':
                            engine.on_go(tokens[1:])
                        elif cmd == 'stop':
                            engine.on_stop()  # sends bestmove via self._output() -> socket
                        elif cmd == 'quit':
                            # Stop search but DON'T exit the server process
                            engine._stop_flag = True
                            engine.mcts.stop()
                            break  # Close this client connection, server stays alive
                        elif cmd == 'ucinewgame':
                            engine.mcts.root = None
                        else:
                            send_data(sock, f"info string Unknown: {cmd}")
                    except Exception:
                        print(f"[cmd] ERROR handling command {cmd!r}:", file=sys.stderr)
                        traceback.print_exc(file=sys.stderr)
                        sys.stderr.flush()
            except Exception:
                print(f"[conn] ERROR in handle_client for {client_addr}:", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
            finally:
                engine.set_socket(None)  # clear socket reference
                print(f"[conn] Client {addr} disconnected", file=sys.stderr)
                sys.stderr.flush()

        handle_client(conn)
        try:
            conn.close()
        except Exception:
            print(f"[conn] ERROR closing connection {addr}:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='ChessMCTS UCI Engine')
    parser.add_argument('--model', type=str, default='models/model_latest.pt',
                        help='Path to PyTorch model file (.pt)')
    parser.add_argument('--sims', type=int, default=100,
                        help='Default number of MCTS simulations per move')
    parser.add_argument('--device', type=str, default=None,
                        help='Device: cpu or cuda')
    parser.add_argument('--server', action='store_true',
                        help='Run as TCP server instead of stdin/stdout')
    parser.add_argument('--port', type=int, default=9876,
                        help='TCP server port (default: 9876)')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                        help='TCP server bind address (default: 0.0.0.0)')
    args = parser.parse_args()

    model_path = args.model
    if not os.path.exists(model_path):
        # 尝试相对于脚本目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(script_dir, model_path)
        if os.path.exists(alt_path):
            model_path = alt_path

    engine = UCIEngine(model_path, num_simulations=args.sims, device=args.device)

    if args.server:
        tcp_server_loop(engine, port=args.port, host=args.host)
    else:
        uci_loop(engine)


if __name__ == '__main__':
    main()
