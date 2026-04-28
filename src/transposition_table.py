"""
置换表（Transposition Table）
使用开放寻址 + 简单老化策略
"""
import threading
from typing import Optional, Tuple
from src.chess_types import Move

# TT Flag 类型
TT_EXACT = 0      # 精确分数
TT_LOWER = 1      # 下界（beta cut）
TT_UPPER = 2     # 上界（alpha cut)


class TTEntry:
    __slots__ = ('zobrist_upper', 'depth', 'value', 'flag', 'best_move', 'generation')

    def __init__(self):
        self.zobrist_upper = 0     # Zobrist key 高位（用于碰撞检测）
        self.depth = 0            # 搜索深度
        self.value = 0.0          # 评估值
        self.flag = TT_EXACT      # EXACT/LOWER/UPPER
        self.best_move: Optional[Move] = None
        self.generation = 0       # 代数（用于替换策略）


class TranspositionTable:
    """
    MCTS 专用置换表。

    使用开放寻址（open addressing），用 zobrist key 高位做 hash 索引。
    当发生碰撞时，用 generation 做简单替换（保留新 entry）。

    Entry 数量：size_mb / sizeof(TTEntry)
    256MB ≈ 4M entries（每个 entry 约 64 bytes）
    """

    def __init__(self, size_mb: int = 256):
        # 每个 entry 约 64 bytes（6 个字段）
        num_entries = (size_mb * 1024 * 1024) // 64
        # 找最近的 2^n
        self.size = 1
        while self.size < num_entries:
            self.size <<= 1
        self.mask = self.size - 1
        self.entries: list = [TTEntry() for _ in range(self.size)]
        self.generation = 0
        self.lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _index(self, zobrist_key: int) -> int:
        """计算 slot 索引"""
        return (zobrist_key ^ (zobrist_key >> 32)) & self.mask

    def probe(self, zobrist_key: int, depth: int) -> Optional[Tuple[float, Move]]:
        """
        查找 TT 中是否有可用 entry。

        返回 (value, best_move) 或 None。
        要求：depth >= entry.depth（否则忽略）
        """
        idx = self._index(zobrist_key)
        entry = self.entries[idx]

        # 验证：高位必须匹配（开放寻址可能冲突）
        upper = zobrist_key >> 48
        if entry.zobrist_upper != upper:
            self.misses += 1
            return None

        if entry.depth < depth:
            # 深度不够，不适用
            self.misses += 1
            return None

        self.hits += 1

        # 用 flag 做_bounds check（简化版：MCTS 中我们直接存 NN 评估值，flag 不严格用）
        return entry.value, entry.best_move

    def store(self, zobrist_key: int, depth: int, value: float,
               flag: int, best_move: Optional[Move]):
        """
        写入 TT。

        flag: TT_EXACT / TT_LOWER / TT_UPPER
        """
        idx = self._index(zobrist_key)
        entry = self.entries[idx]

        upper = zobrist_key >> 48

        # 替换策略：有内容且 generation 更老 → 替换；或者 entry 较老
        should_replace = (
            entry.zobrist_upper == 0 or  # 空 slot
            entry.generation < self.generation or
            entry.depth <= depth
        )

        if not should_replace:
            return

        entry.zobrist_upper = upper
        entry.depth = depth
        entry.value = value
        entry.flag = flag
        entry.best_move = best_move
        entry.generation = self.generation

    def new_generation(self):
        """推进 generation（用于替换策略），每轮搜索结束时调用"""
        with self.lock:
            self.generation += 1

    def stats(self) -> dict:
        """返回命中率统计"""
        total = self.hits + self.misses
        hit_rate = self.hits / max(total, 1) * 100
        return {
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': f'{hit_rate:.1f}%',
            'size': self.size,
        }

    def clear(self):
        """清空 TT（保留 generation）"""
        with self.lock:
            self.entries = [TTEntry() for _ in range(self.size)]
            self.hits = 0
            self.misses = 0
