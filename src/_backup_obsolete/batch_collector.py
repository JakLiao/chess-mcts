"""
BatchCollectorNB - non-blocking async batch GPU inference collector

Fixes the batch_size=1 GPU inference problem in multi-threaded MCTS.
Collects all pending nodes, batches them, sends to GPU once.
"""
import threading
import time
import torch
import numpy as np
from typing import Optional, Tuple, List, Dict
from src.network_pytorch import board_to_tensor
from src.move_encoding import NUM_MOVES


class BatchCollectorNB:
    def __init__(self, network, device='cpu', batch_size=64, max_wait_ms=5.0):
        self.network = network
        self.device = device
        self.batch_size = batch_size
        self.max_wait_s = max_wait_ms / 1000.0
        self.pending = {}
        self.results = {}
        self.lock = threading.Lock()
        self._running = False
        self._thread = None
        self.total_batches = 0
        self.total_evals = 0
        self.avg_batch_size = 0.0

    @staticmethod
    def _make_key(mcts_id, state):
        board = state.board
        parts = [str(int(board[r][c])) for r in range(8) for c in range(8)]
        parts.append('w' if state.side_to_move else 'b')
        return str(mcts_id) + ':' + ','.join(parts)

    def add(self, mcts_id, state, legal_moves):
        key = self._make_key(mcts_id, state)
        with self.lock:
            if key in self.pending or key in self.results:
                return False
            t = board_to_tensor(state).unsqueeze(0)
            self.pending[key] = (mcts_id, state, t)
            return True

    def get_result_noblock(self, mcts_id, state):
        key = self._make_key(mcts_id, state)
        with self.lock:
            return self.results.pop(key, None)

    def wait_result(self, mcts_id, state, timeout=5.0):
        key = self._make_key(mcts_id, state)
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if key in self.results:
                    return self.results.pop(key)
            time.sleep(0.0001)
        return None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._batch_worker, daemon=True, name='GPU-Batch')
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _batch_worker(self):
        last_flush = time.time()
        while self._running:
            batch_items = []
            with self.lock:
                for key, (mcts_id, state, tensor) in list(self.pending.items()):
                    if len(batch_items) >= self.batch_size:
                        break
                    batch_items.append((key, mcts_id, state, tensor))
                    del self.pending[key]
                if not batch_items and self.pending:
                    if time.time() - last_flush >= self.max_wait_s:
                        for key, (mcts_id, state, tensor) in list(self.pending.items()):
                            if len(batch_items) >= self.batch_size:
                                break
                            batch_items.append((key, mcts_id, state, tensor))
                            del self.pending[key]
            if not batch_items:
                time.sleep(0.0005)
                continue
            keys = [item[0] for item in batch_items]
            tensors = [item[3] for item in batch_items]
            batch = torch.cat(tensors, dim=0).to(self.device)
            with torch.no_grad():
                pol, val = self.network(batch)
            pol_np = pol.cpu().numpy()
            pol_softmax = self._batch_softmax(pol_np)
            val_np = val.cpu().numpy()
            with self.lock:
                for i, key in enumerate(keys):
                    self.results[key] = (pol_softmax[i], float(val_np[i, 0]))
            self.total_batches += 1
            self.total_evals += len(batch_items)
            self.avg_batch_size = self.total_evals / max(self.total_batches, 1)
            last_flush = time.time()

    @staticmethod
    def _batch_softmax(x):
        x_max = x.max(axis=1, keepdims=True)
        e_x = np.exp(x - x_max)
        return e_x / e_x.sum(axis=1, keepdims=True)

    @property
    def stats(self):
        with self.lock:
            return {
                'pending': len(self.pending),
                'results': len(self.results),
                'total_batches': self.total_batches,
                'total_evals': self.total_evals,
                'avg_batch_size': round(self.avg_batch_size, 1),
            }