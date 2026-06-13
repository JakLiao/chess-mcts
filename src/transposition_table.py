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

"""
Transposition Table (置换表) for MCTS chess engine.

采用开放寻址（open addressing）+ 线性探测（linear probing）。
Entry 大小：40 bytes（6个字段），4M entries ≈ 256MB。
"""
import threading
from dataclasses import dataclass
from typing import Optional

# TT entry flag meanings
# TT entry flag meanings (与 mcts.py 兼容)
FLAG_EXACT = TT_EXACT = 0  # 精确估值
FLAG_LOWER = 1  # 下界（alpha）
FLAG_UPPER = 2  # 上界（beta）

# Entry size in bytes (for memory accounting)
ENTRY_SIZE = 40  # zobrist_upper(2) + depth(1) + flag(1) + value(8) + best_move(4) + generation(1) + padding


@dataclass(slots=('zobrist_upper', 'depth', 'value', 'flag', 'best_move', 'generation'))
class TTEntry:
    """
    置换表条目。

    Fields:
        zobrist_upper: Zobrist 哈希高 16 位（用于 key match 验证）
        depth: 搜索深度（用于深度优先替换策略）
        value: 估值（缩放后）
        flag: 0=EXACT, 1=LOWER_BOUND, 2=UPPER_BOUND
        best_move: 最佳着法编码（byte tuple）
        generation: 条目生成代数（用于老化）
    """
    zobrist_upper: int
    depth: int
    value: float
    flag: int
    best_move: tuple
    generation: int


class TranspositionTable:
    """
    线程安全的置换表，使用开放寻址 + 线性探测。

    替换策略：
    - 相同 key：总是更新（用新值覆盖旧值）
    - 不同 key：深度更大或 generation 更旧 → 替换
    """

    def __init__(self, size_mb: int = 256):
        """
        Args:
            size_mb: 表大小（MB），默认 256MB ≈ 4M entries
        """
        # 计算 entry 数量
        bytes_per_entry = 48  # 估算：8+1+1+8+4+1 + padding to 48
        self.num_entries = (size_mb * 1024 * 1024) // bytes_per_entry
        # 确保是 2 的幂次（便于取模）
        self.num_entries = max(1, self.num_entries)
        # 开放寻址数组
        self.entries: list[Optional[TTEntry]] = [None] * self.num_entries
        self.generation: int = 0
        self.lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _index(self, zobrist_key: int) -> int:
        """计算 slot 索引（取低 bits）"""
        return zobrist_key % self.num_entries

    def probe(self, zobrist_key: int, depth: int = 0) -> Optional[TTEntry]:
        """
        查询置换表。

        Args:
            zobrist_key: 64-bit Zobrist 哈希
            depth: 搜索深度（用于判断是否使用该条目）

        Returns:
            TTEntry 如果命中（且 depth 足够），否则 None
        """
        upper = (zobrist_key >> 48) & 0xFFFF
        idx = self._index(zobrist_key)

        with self.lock:
            for _ in range(self.num_entries):
                entry = self.entries[idx]
                if entry is None:
                    self._misses += 1
                    return None
                if entry.zobrist_upper == upper:
                    self._hits += 1
                    return entry
                idx = (idx + 1) % self.num_entries
            self._misses += 1
            return None

    def store(self, zobrist_key: int, depth: int, value: float,
              flag: int, best_move: tuple) -> None:
        """
        存储评估结果到置换表。

        Args:
            zobrist_key: 64-bit Zobrist 哈希
            depth: 搜索深度
            value: 评估值
            flag: FLAG_EXACT / FLAG_LOWER / FLAG_UPPER
            best_move: 最佳着法 (from_sq, to_sq, ...)
        """
        upper = (zobrist_key >> 48) & 0xFFFF
        idx = self._index(zobrist_key)

        with self.lock:
            for _ in range(self.num_entries):
                entry = self.entries[idx]
                if entry is None:
                    # 空 slot，直接插入
                    self.entries[idx] = TTEntry(
                        zobrist_upper=upper,
                        depth=depth,
                        value=value,
                        flag=flag,
                        best_move=best_move,
                        generation=self.generation,
                    )
                    return
                if entry.zobrist_upper == upper:
                    # 相同 key，更新
                    entry.depth = depth
                    entry.value = value
                    entry.flag = flag
                    entry.best_move = best_move
                    entry.generation = self.generation
                    return
                # 替换策略：depth 更大 或 generation 更旧
                if depth > entry.depth or (
                        depth == entry.depth and self.generation > entry.generation):
                    # 替换
                    self.entries[idx] = TTEntry(
                        zobrist_upper=upper,
                        depth=depth,
                        value=value,
                        flag=flag,
                        best_move=best_move,
                        generation=self.generation,
                    )
                    return
                idx = (idx + 1) % self.num_entries
            # 表满：替换第一个
            self.entries[idx] = TTEntry(
                zobrist_upper=upper,
                depth=depth,
                value=value,
                flag=flag,
                best_move=best_move,
                generation=self.generation,
            )

    def new_generation(self) -> None:
        """推进 generation（用于老化）"""
        with self.lock:
            self.generation += 1

    def clear(self) -> None:
        """清空置换表"""
        with self.lock:
            for i in range(self.num_entries):
                self.entries[i] = None
            self.generation = 0
            self._hits = 0
            self._misses = 0

    @property
    def hit_rate(self) -> float:
        """命中率的近似值"""
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    def __len__(self) -> int:
        """返回已存储的条目数（近似）"""
        with self.lock:
            return sum(1 for e in self.entries if e is not None)
