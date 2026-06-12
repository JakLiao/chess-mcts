# src/_backup_obsolete/

Archive of obsolete modules that are no longer part of the active self-play
pipeline but kept around for reference / archaeology.

## batch_collector.py (BatchCollectorNB)

**Archived on**: 2026-06-12
**Original commit range**: <= f3b5851 (pre-entry refactor)
**Mover**: 码灵 (subagent) under task C of the entry/main.py refactor
**Replacement**: `src/self_play.py::BatchEvaluator` + `SelfPlayMCTS` two-phase
batch MCTS in the single-orchestrator, multi-process self-play pipeline.

### Why it was archived

`BatchCollectorNB` was a non-blocking async batch GPU inference collector
designed for the old *multi-threaded* MCTS pipeline, where many MCTS threads
shared a single GPU. It worked by:

1. MCTS threads calling `add(mcts_id, state, legal_moves)` to enqueue
   pending states
2. A background thread batching them and calling `network(...)` once
3. Threads calling `wait_result(...)` to get policy/value back

The `entry/main.py` refactor (commit `10edf5c test: entry/main.py 重构后正确性验证 (L1-L6)`)
replaced the multi-threaded tree-of-trees design with a clean
multi-process pipeline:

- **1 process per self-play game** (multiprocessing.Pool)
- **2-phase batch MCTS in a single thread** (`_collect_simulation` /
  `_backup_simulation` in `SelfPlayMCTS`)
- **No shared GPU state** — each worker loads its own net from a
  weight file and calls `net(tensor)` directly

In the new design, the only GPU consumer is a single process at a time
(no per-step contention), and the BatchEvaluator inside `SelfPlayMCTS`
serves the same batching role. There is no longer a need for an
async collector.

### Why the old design was problematic

1. **Lock contention** — the old `pending` dict was guarded by a
   `threading.Lock`, and many MCTS threads competed for it
2. **Deadlock risk** — `wait_result` polled in a tight loop; if the
   background thread died, every MCTS thread would block for `timeout=5s`
3. **`_state_key` collisions** — the old key was a string concat of the
   board's 64 squares + side-to-move, which is *not* a proper zobrist
   key (different board states can hash to the same string and
   silently share policy/value)
4. **No actual batching benefit** under CUDA streams — `torch.no_grad()`
   on a stacked tensor already saturates the GPU; the extra thread
   layer only added overhead
5. **Combined with double-sims bug** — the old NumPy MCTS's
   `root.visit_count = 1` (only root got +1, children swallowed
   sims). The new `SelfPlayMCTS._backup_simulation` updates both
   `visit_count` and `value_sum` for *every* node on the path
   (see `tests/test_entry_correctness.py::TestL2VisitCount` for the
   regression test)

### What is still here (NOT touched, per task boundary)

- `entry/main.py:19,86` — comments mentioning `BatchCollectorNB` as
  historical context. Left intact.
- `src/mcts.py:84,93` — `MCTS.__init__(..., batch_collector=None, **kwargs)`
  parameter and `self._collector` attribute. The NumPy MCTS class still
  *exposes* the option to inject a collector, but the entry/main.py
  pipeline no longer passes one. The collector attribute is a
  no-op in current usage. Out of scope to remove (mcts.py was marked
  "don't touch" in the task).
- `src/game_state.py:142` — comment that `board_array` is what
  `BatchCollectorNB._state_key` reads. The comment is harmless and
  informative for anyone reading the file.

### Verification

```bash
# After archive, the public import path is gone:
$ python -c "from src.batch_collector import BatchCollectorNB"
ModuleNotFoundError: No module named 'src.batch_collector'

# The new pipeline still works:
$ python -m pytest tests/ -v
# 137 passed
```

### If you need to revive

The file is at `src/_backup_obsolete/batch_collector.py` and is
self-contained (only depends on `src.network_pytorch.board_to_tensor` and
`src.move_encoding.NUM_MOVES`). Copy it back to `src/` if you ever need
the old async-collector behaviour for a different research direction.
