"""
蒙特卡洛树搜索 (MCTS) 模块
使用 PUCT (Polynomial Upper Confidence Trees) 选点算法
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
import math

from src.chess_types import BoardState, Move, Piece
from src.network import board_to_stanley, move_to_index, index_to_move, NUM_MOVES, ChessNet
from src.transposition_table import TranspositionTable, TT_EXACT

# MCTS 超参数
PUCT_C1 = 1.25  # PUCT 常数，控制探索
PUCT_C2 = 19652  # PUCT 常数，控制先验影响

# 默认模拟次数
DEFAULT_NUM_SIMULATIONS = 100

# 最大搜索深度
DEFAULT_MAX_DEPTH = 30


class MCTSNode:
    """MCTS 树节点"""
    
    def __init__(self, state: BoardState, parent: Optional['MCTSNode'] = None, move: Optional[Move] = None, prior: float = 0.0):
        self.state = state  # 节点对应的棋盘状态
        self.parent = parent  # 父节点
        self.move = move  # 从父节点到本节点的着法
        self.prior = prior  # 神经网络的先验概率
        
        self.children: Dict[Move, 'MCTSNode'] = {}  # 子节点
        self.visit_count: int = 0  # 访问次数
        self.value_sum: float = 0.0  # 累计价值
        self.policy_logits: float = prior  # 策略 logits
        
    @property
    def value(self) -> float:
        """计算平均价值"""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def is_expanded(self) -> bool:
        """检查是否已展开"""
        return len(self.children) > 0
    
    def is_terminal(self) -> bool:
        """检查是否为终端节点 (游戏结束)"""
        # 检查是否被将死
        legal_moves = self.state.generate_legal_moves()
        if len(legal_moves) == 0:
            return True
        # 50 步规则
        if self.state.half_move_clock >= 100:
            return True
        return False


class MCTS:
    """
    蒙特卡洛树搜索
    
    使用 PUCT 算法选择节点:
    U(s,a) = Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
    
    其中:
    - Q(s,a): 平均动作价值
    - P(s,a): 先验概率 (来自神经网络)
    - N(s): 父节点访问次数
    - N(s,a): 当前节点访问次数
    - c_puct: 探索常数
    """
    
    def __init__(self, network, num_simulations: int = DEFAULT_NUM_SIMULATIONS, max_depth: int = DEFAULT_MAX_DEPTH,
                 tt: Optional[TranspositionTable] = None):
        self.network = network
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.tt = tt  # 置换表（共享时多个 MCTS 共用）
        self.root: Optional[MCTSNode] = None
        self._cache: Dict[str, int] = {}  # zobrist_key -> node id（去重）
        self._node_counter = 0
        
    def _get_state_key(self, state: BoardState) -> int:
        """用 Zobrist key 做状态唯一键"""
        return state.zobrist_key
        
    def search(self, state: BoardState) -> Tuple[Move, float, List[Tuple[Move, float]]]:
        """
        执行 MCTS 搜索
        
        返回: (最佳着法, 价值评估, [(着法, 概率), ...])
        """
        # 初始化根节点
        if self.root is None or self._get_state_key(state) != self._get_state_key(self.root.state):
            self.root = MCTSNode(state)
            
        # 执行模拟
        for _ in range(self.num_simulations):
            self._run_simulation(self.root)
            
        # 获取根节点的着法分布
        move_probs = self._get_move_probs(self.root)
        
        # 选择最佳着法
        if len(move_probs) == 0:
            return (0, 0), 0.0, []
            
        best_move, best_prob = max(move_probs, key=lambda x: x[1])
        best_value = self.root.children[best_move].value if best_move in self.root.children else 0.0
        
        return best_move, best_value, move_probs
        
    def _run_simulation(self, node: MCTSNode, depth: int = 0) -> float:
        """
        运行一次模拟
        
        返回: 叶节点的价值
        """
        # 如果是终端节点，直接返回价值
        if node.is_terminal():
            return self._get_terminal_value(node.state)

        # 达到深度限制，停止递归，用神经网络评估当前节点
        if depth >= self.max_depth:
            return self._expand_and_evaluate(node)

        # 如果节点未展开，先展开
        if not node.is_expanded():
            return self._expand_and_evaluate(node)

        # PUCT 选择
        move = self._puct_select(node)
        child = node.children[move]

        # 递归模拟（depth + 1）
        value = self._run_simulation(child, depth + 1)

        # 反向传播更新
        self._backup(node, value)

        return value
        
    def _expand_and_evaluate(self, node: MCTSNode) -> float:
        """
        展开节点并用神经网络评估
        
        返回: 叶节点的价值
        """
        # 获取当前状态的着法
        legal_moves = node.state.generate_legal_moves()
        
        if len(legal_moves) == 0:
            # 无合法着法，游戏结束
            return self._get_terminal_value(node.state)
        
        # TT 查找（优先复用已知结果）
        key = node.state.zobrist_key
        best_move_for_tt = None
        if self.tt is not None:
            result = self.tt.probe(key, depth=1)
            if result is not None:
                value_from_tt, best_move_for_tt = result
                node.visit_count += 1
                node.value_sum += value_from_tt
                # 仍然展开节点（用于后续搜索），但直接用 TT 的 value
                state_planes = board_to_stanley(node.state)[np.newaxis, ...]
                policy, value = self.network(state_planes, training=False)
                policy = policy[0].numpy() if hasattr(policy, 'numpy') else policy[0]
                value = value[0].numpy() if hasattr(value, 'numpy') else value[0]
                value_scalar = float(value.flatten()[0]) if hasattr(value, 'flatten') else float(value)
                for move in legal_moves:
                    move_idx = move_to_index(move, node.state)
                    prior = policy[move_idx] if move_idx < len(policy) else 0.0
                    new_state = node.state.make_move(move)
                    child = MCTSNode(new_state, parent=node, move=move, prior=prior)
                    node.children[move] = child
                return value_scalar
            
        # 神经网络评估
        state_planes = board_to_stanley(node.state)[np.newaxis, ...]  # 添加 batch 维度
        policy, value = self.network(state_planes, training=False)
        
        # 转换为 numpy
        policy = policy[0].numpy() if hasattr(policy, 'numpy') else policy[0]
        value = value[0].numpy() if hasattr(value, 'numpy') else value[0]
        
        # 找最佳着法（用于 TT）
        best_move_for_tt = None
        if len(policy) > 0:
            best_idx = int(policy.argmax())
            best_move_for_tt = index_to_move(best_idx, node.state)
        
        # 创建子节点
        for move in legal_moves:
            move_idx = move_to_index(move, node.state)
            prior = policy[move_idx] if move_idx < len(policy) else 0.0
            
            new_state = node.state.make_move(move)
            child = MCTSNode(new_state, parent=node, move=move, prior=prior)
            node.children[move] = child
            
        # 更新节点统计
        node.visit_count += 1
        # 处理 value 可能是 numpy 数组的情况
        value_scalar = float(value.flatten()[0]) if hasattr(value, 'flatten') else float(value)
        node.value_sum += value_scalar
        
        # TT 写入
        if self.tt is not None:
            self.tt.store(key, depth=1, value=value_scalar,
                         flag=TT_EXACT, best_move=best_move_for_tt)
        
        return value_scalar
        
    def _puct_select(self, node: MCTSNode) -> Move:
        """
        PUCT 选择算法
        
        U(s,a) = c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
        Q(s,a) = W(s,a) / N(s,a)
        score = Q(s,a) + U(s,a)
        """
        best_score = float('-inf')
        best_move = None
        
        # 总访问次数 (用于探索项)
        parent_visits = node.visit_count + 1
        log_parent_visits = math.log(parent_visits) if parent_visits > 1 else 0
        
        for move, child in node.children.items():
            # 先验概率
            prior = child.prior if child.prior > 0 else 1e-8
            
            # Q 值 (平均价值)
            if child.visit_count > 0:
                q = child.value
            else:
                q = 0.0  # 未访问过的节点价值为 0
                
            # U 值 (探索项)
            # 使用 AlphaZero 的 PUCT 公式变体
            u = PUCT_C1 * prior * math.sqrt(log_parent_visits) / (1 + child.visit_count)
            
            # 总分
            score = q + u
            
            if score > best_score:
                best_score = score
                best_move = move
                
        return best_move
        
    def _backup(self, node: MCTSNode, value: float):
        """反向传播更新节点统计"""
        current = node
        while current.parent is not None:
            current.visit_count += 1
            current.value_sum += value
            value = -value  # 对方视角的价值
            current = current.parent
            
    def _get_terminal_value(self, state: BoardState) -> float:
        """获取终端状态的价值"""
        legal_moves = state.generate_legal_moves()
        
        if len(legal_moves) == 0:
            # 被将死
            if state.is_in_check(state.side_to_move):
                # 当前方被将死，输棋
                return -1.0 if state.side_to_move else 1.0
            else:
                # 无子力可动但未被将军，和棋
                return 0.0
                
        # 50 步规则和棋
        if state.half_move_clock >= 100:
            return 0.0
            
        return 0.0
        
    def _get_move_probs(self, node: MCTSNode, temperature: float = 1.0) -> List[Tuple[Move, float]]:
        """获取着法概率分布"""
        moves = []
        counts = []
        
        for move, child in node.children.items():
            moves.append(move)
            counts.append(child.visit_count)
            
        if len(moves) == 0:
            return []
            
        counts = np.array(counts, dtype=np.float32)
        
        # 应用温度参数
        if temperature == 0:
            # 选择最大概率
            probs = np.zeros_like(counts)
            probs[np.argmax(counts)] = 1.0
        else:
            # 温度 Softmax
            counts = counts / temperature
            exp_counts = np.exp(counts - np.max(counts))
            probs = exp_counts / np.sum(exp_counts)
            
        return [(m, float(p)) for m, p in zip(moves, probs)]
        
    def reset(self):
        """重置搜索树"""
        self.root = None
        self._cache.clear()

