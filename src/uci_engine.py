#!/usr/bin/env python3
"""
UCI Engine - ChessMCTS (Single-process persistent GPU version)

Core design:
- Model loaded once at startup, stays on GPU - no repeated load/unload
- Single-tree standard AlphaZero MCTS: each sim does select->expand->evaluate->backup
- Batched GPU inference: collect leaf nodes, evaluate together
- Search depth grows naturally: Q-values update in real-time guiding search deeper
"""
import sys, os, argparse, time, threading, socket, math, traceback
import numpy as np
import torch
from typing import Optional, List, Tuple, Dict, Any
from collections import defaultdict

from src.network_pytorch import ChessNet, board_to_tensor
from src.chess_types import BoardState, Move, STARTING_FEN, Piece
from src.move_encoding import move_to_index, index_to_move
from src.transposition_table import TranspositionTable, TT_EXACT
from src.game_state import GameState

PUCT_C1 = 1.5
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25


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


class UCIEngine:
    def __init__(self, model_path: str, num_simulations: int = 100000,
                 device: str = None, num_workers: int = 1,
                 sims_per_worker: int = 16000):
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
        print(f"Model loaded on {device}, GPU memory persistent", file=sys.stderr)

        self.num_simulations = num_simulations
        self._tt = TranspositionTable(size_mb=256)

        self.current_state: Optional[BoardState] = None
        self._current_fen: str = STARTING_FEN
        self.multipv: int = 1

        self._search_thread: Optional[threading.Thread] = None
        self._search_result = None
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

    def _piece_char(self, piece: Piece) -> str:
        piece_map = {
            Piece.W_PAWN: 'P', Piece.W_KNIGHT: 'N', Piece.W_BISHOP: 'B',
            Piece.W_ROOK: 'R', Piece.W_QUEEN: 'Q', Piece.W_KING: 'K',
            Piece.B_PAWN: 'p', Piece.B_KNIGHT: 'n', Piece.B_BISHOP: 'b',
            Piece.B_ROOK: 'r', Piece.B_QUEEN: 'q', Piece.B_KING: 'k',
        }
        return piece_map.get(piece, '.')

    def _board_state_to_fen(self, bs: BoardState) -> str:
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
        side = 'w' if bs.side_to_move else 'b'
        cr = ''
        if bs.castling_rights[0]: cr += 'K'
        if bs.castling_rights[1]: cr += 'Q'
        if bs.castling_rights[2]: cr += 'k'
        if bs.castling_rights[3]: cr += 'q'
        if not cr: cr = '-'
        ep = '-'
        if bs.en_passant_square is not None:
            col = bs.en_passant_square % 8
            row_idx = bs.en_passant_square // 8
            ep = 'abcdefgh'[col] + '87654321'[row_idx]
        half = bs.half_move_clock
        full = bs.full_move_number
        return ' '.join(['/'.join(rows), side, cr, ep, str(half), str(full)])

    def on_uci(self):
        print("id name ChessMCTS", file=sys.stdout)
        print("id author ChessMCTS", file=sys.stdout)
        print("option name MultiPV type spin default 1 min 1 max 256", file=sys.stdout)
        print("option name Threads type spin default 1 min 1 max 1", file=sys.stdout)
        print("option name Simulations type spin default 320000 min 1000 max 10000000", file=sys.stdout)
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
                elif name == 'Simulations':
                    try: self.num_simulations = max(1000, min(10000000, int(value)))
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

        self._current_fen = self._board_state_to_fen(self.current_state)

    def _format_uci_move(self, move: Move) -> str:
        return '' if self.current_state is None else self.current_state.move_to_uci(move)

    def _eval_batch(self, nodes_and_moves):
        if not nodes_and_moves:
            return []
        tensors = []
        for node, legal_moves in nodes_and_moves:
            tensors.append(board_to_tensor(node.state))
        batch_tensor = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            policy_logits, values = self.net(batch_tensor)
        policy = policy_logits.cpu().numpy()
        values = values.cpu().numpy().flatten()

        eval_values = []
        for i, (node, legal_moves) in enumerate(nodes_and_moves):
            for move in legal_moves:
                move_idx = move_to_index(move)
                prior = float(policy[i, move_idx]) if move_idx < len(policy[i]) else 0.0
                child_state = node.state.make_move(move)
                child = UCTNode(child_state, parent=node, move=move, prior=prior)
                node.children[move] = child
            node.is_expanded = True
            v = float(values[i])
            eval_values.append(v)

            if self._tt is not None:
                best_move_for_tt = None
                if policy[i] is not None and len(policy[i]) > 0:
                    best_idx = int(policy[i].argmax())
                    best_move_for_tt = index_to_move(best_idx)
                self._tt.store(
                    node.state.zobrist_key, depth=1,
                    value=v, flag=TT_EXACT,
                    best_move=best_move_for_tt
                )

        return eval_values

    def _puct_select(self, node: UCTNode):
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

    def _get_terminal_value(self, state: BoardState) -> float:
        legal_moves = state.generate_legal_moves()
        if len(legal_moves) == 0:
            if state.is_in_check(state.side_to_move):
                return -1.0 if state.side_to_move else 1.0
            else:
                return 0.0
        if state.half_move_clock >= 100:
            return 0.0
        return 0.0

    def _backup(self, node: UCTNode, value: float):
        current = node
        while current is not None:
            current.visit_count += 1
            current.value_sum += value
            value = -value
            current = current.parent

    def _build_pv(self, node: UCTNode, depth_limit: int = 50) -> List[Move]:
        pv = []
        current = node
        for _ in range(depth_limit):
            if not current.children:
                break
            best_move = max(current.children.items(), key=lambda x: x[1].visit_count)[0]
            pv.append(best_move)
            current = current.children[best_move]
        return pv

    def _send_info(self, depth, seldepth, nodes, nps, pv_moves, multipv_idx=1, eval_score=0.0):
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

    def on_go(self, tokens: List[str]):
        if self.current_state is None:
            self.current_state = BoardState()
            self.current_state.set_from_fen(STARTING_FEN)

        max_depth = None
        max_time_ms = None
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

        num_sims = self.num_simulations
        deadline = None
        if max_time_ms is not None and max_time_ms > 0:
            deadline = time.time() + max_time_ms / 1000.0

        def search_worker():
            try:
                root = UCTNode(self.current_state)

                legal_moves = root.state.generate_legal_moves()
                if not legal_moves:
                    self._output("bestmove 0000")
                    return

                eval_values = self._eval_batch([(root, legal_moves)])
                if eval_values:
                    self._backup(root, eval_values[0])

                if len(root.children) > 0:
                    num_children = len(root.children)
                    noise = np.random.dirichlet(np.full(num_children, DIRICHLET_ALPHA))
                    for (move, child), n in zip(root.children.items(), noise):
                        original_prior = max(child.prior, 1e-8)
                        child.prior = (1 - DIRICHLET_EPSILON) * original_prior + DIRICHLET_EPSILON * n

                start_time = time.time()
                BATCH_SIZE = 32
                pending = []
                last_info_time = start_time
                sims_done = 0

                for sim_idx in range(num_sims):
                    if self._stop_flag:
                        break
                    if deadline is not None and time.time() >= deadline:
                        break

                    node = root

                    while node.is_expanded and not node.is_terminal():
                        move = self._puct_select(node)
                        if move is None:
                            break
                        node = node.children[move]

                    if node.is_terminal():
                        value = self._get_terminal_value(node.state)
                        self._backup(node, value)
                    elif not node.is_expanded:
                        legal = node.state.generate_legal_moves()
                        if not legal:
                            value = self._get_terminal_value(node.state)
                            self._backup(node, value)
                        else:
                            pending.append((node, legal))

                            if len(pending) >= BATCH_SIZE:
                                batch_values = self._eval_batch(pending)
                                for (p_node, _), v in zip(pending, batch_values):
                                    self._backup(p_node, v)
                                pending = []

                    sims_done += 1

                    now = time.time()
                    if now - last_info_time >= 1.0 or sim_idx == num_sims - 1:
                        elapsed = now - start_time
                        nps = sims_done / elapsed if elapsed > 0 else 0
                        pv_moves = self._build_pv(root)
                        seldepth = len(pv_moves)
                        depth = seldepth
                        eval_score = root.value if root.visit_count > 0 else 0.0
                        self._send_info(depth, seldepth, root.visit_count, nps,
                                       pv_moves, multipv_idx=1, eval_score=eval_score)
                        last_info_time = now

                if pending:
                    batch_values = self._eval_batch(pending)
                    for (p_node, _), v in zip(pending, batch_values):
                        self._backup(p_node, v)
                    pending = []

                elapsed = time.time() - start_time
                nps = sims_done / elapsed if elapsed > 0 else 0

                sorted_children = sorted(root.children.items(),
                                        key=lambda x: x[1].visit_count, reverse=True)

                pv_moves = self._build_pv(root)
                seldepth = len(pv_moves)
                depth = seldepth
                eval_score = root.value if root.visit_count > 0 else 0.0

                for rank, (move, child) in enumerate(sorted_children[:self.multipv], 1):
                    child_pv = [move]
                    current = child
                    for _ in range(30):
                        if not current.children:
                            break
                        best_child_move = max(current.children.items(),
                                             key=lambda x: x[1].visit_count)[0]
                        child_pv.append(best_child_move)
                        current = current.children[best_child_move]

                    child_eval = child.value if child.visit_count > 0 else 0.0
                    self._send_info(depth, seldepth, root.visit_count, nps,
                                   child_pv, multipv_idx=rank, eval_score=child_eval)

                if sorted_children:
                    best_move = sorted_children[0][0]
                    self._output(f"bestmove {self._format_uci_move(best_move)}")
                    self._search_result = (best_move, eval_score,
                                          [(m, c.visit_count / root.visit_count)
                                           for m, c in sorted_children])
                else:
                    self._output("bestmove 0000")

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
            self._search_thread.join(timeout=5000)
        if self._search_result:
            best_move, _, _ = self._search_result
            self._output(f"bestmove {self._format_uci_move(best_move)}")

    def on_quit(self):
        self._stop_flag = True
        if self._search_thread and self._search_thread.is_alive():
            self._search_thread.join(timeout=2000)
        sys.exit(0)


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
                        send(sock, "id name ChessMCTS")
                        send(sock, "id author ChessMCTS")
                        send(sock, "option name MultiPV type spin default 1 min 1 max 256")
                        send(sock, "option name Threads type spin default 1 min 1 max 1")
                        send(sock, "option name Simulations type spin default 320000 min 1000 max 10000000")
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
    parser = argparse.ArgumentParser(description='ChessMCTS UCI Engine')
    parser.add_argument('--model', type=str, default='models/model_latest.pt')
    parser.add_argument('--sims', type=int, default=320000)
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

    engine = UCIEngine(model_path, num_simulations=args.sims, device=args.device)

    if args.server:
        tcp_server_loop(engine, port=args.port, host=args.host)
    else:
        uci_loop(engine)


if __name__ == '__main__':
    main()
