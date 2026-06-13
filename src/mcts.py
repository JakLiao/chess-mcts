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
蒙特卡洛树搜索 (MCTS) 模块
使用 PUCT (Polynomial Upper Confidence Trees) 选点算法
"""
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
import math

from src.chess_types import BoardState, Move, Piece
from src.network_pytorch import board_to_tensor, ChessNet
from src.move_encoding import move_to_index, index_to_move, NUM_MOVES
from src.transposition_table import TranspositionTable, TT_EXACT, FLAG_EXACT

# MCTS 超参数
PUCT_C1 = 1.5  # PUCT 常数，控制探索（增大促进探索）
PUCT_C2 = 19652  # PUCT 常数，控制先验影响

# Dirichlet 噪声参数（AlphaZero 风格）
DIRICHLET_ALPHA = 0.3  # 噪声强度（0.3 是 AlphaZero 的值）
DIRICHLET_EPSILON = 0.25  # 噪声混合比例（0.25 是 AlphaZero 的值）

# 默认模拟次数
DEFAULT_NUM_SIMULATIONS = 128000  # 128k 次模拟，支持深度 30+ 搜索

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
                 tt: Optional[TranspositionTable] = None, device: str = 'cpu',
                 batch_collector=None, **kwargs):
        self.network = network
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.tt = tt
        self.device = device  # 保存设备信息
        self.root: Optional[MCTSNode] = None
        self._cache: Dict[str, int] = {}
        self._node_counter = 0
        self._collector = batch_collector  # BatchCollectorNB for async GPU eval
        self._mcts_id = id(self)  # unique ID for this MCTS instance (used by collector)

    @staticmethod
    def _state_key(state: BoardState) -> str:
        """Compute a string key for state (for collector mapping)."""
        board_arr = getattr(state, 'board_array', state.board)
        parts = [str(int(board_arr[r][c])) for r in range(8) for c in range(8)]
        parts.append('w' if state.side_to_move else 'b')
        return ','.join(parts)
        
    def _get_state_key(self, state: BoardState) -> int:
        """用 Zobrist key 做状态唯一键"""
        return state.zobrist_key
        
    def search(self, state: BoardState) -> Tuple[Move, float, List[Tuple[Move, float]]]:
        """
        执行 MCTS 搜索
        
        返回: (最佳着法, 价值评估, [(着法, 概率), ...])
        """
        # 初始化根节点
        is_new_root = False
        if self.root is None or self._get_state_key(state) != self._get_state_key(self.root.state):
            self.root = MCTSNode(state)
            is_new_root = True
            
        # 如果是新根节点，先展开它并添加 Dirichlet 噪声
        if is_new_root and not self.root.is_expanded():
            # 运行一次模拟展开根节点
            self._run_simulation(self.root)
            # 添加 Dirichlet 噪声（AlphaZero 风格）
            if len(self.root.children) > 0:
                self._add_dirichlet_noise(self.root)
        
        # 执行剩余模拟
        sims_to_run = self.num_simulations - (1 if is_new_root else 0)
        for _ in range(max(0, sims_to_run)):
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
        
        # TT 查找（优先复用已知结果，跳过 NN 评估以提速）
        key = node.state.zobrist_key
        tt_entry = None
        tt_hit = False
        if self.tt is not None:
            tt_entry = self.tt.probe(key)
            if tt_entry is not None:
                # TT 命中：跳过 NN，直接用 TT value
                node.visit_count += 1
                node.value_sum += tt_entry.value
                # 如果有最佳着法，直接创建该子节点
                if tt_entry.best_move is not None and tt_entry.best_move in legal_moves:
                    child_state = node.state.make_move(tt_entry.best_move)
                    child = MCTSNode(child_state, parent=node, move=tt_entry.best_move, prior=1.0)
                    node.children[tt_entry.best_move] = child
                # 其他子节点仍需展开（用统一先验）
                for move in legal_moves:
                    if move not in node.children:
                        child_state = node.state.make_move(move)
                        child = MCTSNode(child_state, parent=node, move=move, prior=0.0)
                        node.children[move] = child
                return tt_entry.value
            
        # 神经网络评估（优先用 collector 批量 GPU 评估）
        policy_np, value_scalar = None, 0.0

        if self._collector is not None:
            # 批量评估：提交到 collector，然后等待 batch 完成
            # add() 返回 False 表示其他线程已提交，不影响——我们仍然等待结果
            self._collector.add(self._mcts_id, node.state, legal_moves)

            # 尝试非阻塞获取（可能已被其他线程提交并完成）
            result = self._collector.get_result_noblock(self._mcts_id, node.state)
            if result is not None:
                policy_np, value_scalar = result
            else:
                # 结果未就绪，阻塞等待（评估线程正在凑 batch）
                result = self._collector.wait_result(self._mcts_id, node.state, timeout=5.0)
                if result is not None:
                    policy_np, value_scalar = result
                else:
                    # 超时：降级到同步评估
                    with torch.no_grad():
                        t = board_to_tensor(node.state).unsqueeze(0).to(self.device)
                        pol, val = self.network(t)
                    policy_np = torch.softmax(pol[0], dim=0).cpu().numpy()
                    value_scalar = float(val[0, 0].cpu().item())
        else:
            # 无 collector，降级为同步评估
            with torch.no_grad():
                t = board_to_tensor(node.state).unsqueeze(0).to(self.device)
                pol, val = self.network(t)
            policy_np = torch.softmax(pol[0], dim=0).cpu().numpy()
            value_scalar = float(val[0, 0].cpu().item())

        # 找最佳着法（用于TT）
        best_move_for_tt = None
        if policy_np is not None and len(policy_np) > 0:
            best_idx = int(policy_np.argmax())
            best_move_for_tt = index_to_move(best_idx)  # returns Move object

        # 创建子节点
        for move in legal_moves:
            move_idx = move_to_index(move)
            prior = float(policy_np[move_idx]) if policy_np is not None and move_idx < len(policy_np) else 0.0

            new_state = node.state.make_move(move)
            child = MCTSNode(new_state, parent=node, move=move, prior=prior)
            node.children[move] = child

        # 更新节点统计
        node.visit_count += 1
        node.value_sum += value_scalar

        # TT 写入
        if self.tt is not None:
            self.tt.store(key, depth=1, value=value_scalar,
                         flag=TT_EXACT, best_move=best_move_for_tt)

        return value_scalar
        
    def _add_dirichlet_noise(self, node: MCTSNode):
        """添加 Dirichlet 噪声到根节点的先验概率（AlphaZero 风格）"""
        if len(node.children) == 0:
            return
            
        import numpy as np
        num_children = len(node.children)
        # Dirichlet 噪声，alpha=0.3（AlphaZero 使用的值）
        noise = np.random.dirichlet(np.full(num_children, DIRICHLET_ALPHA))
        
        # 混合原始先验和噪声：prior = (1 - eps) * original_prior + eps * noise
        for i, (move, child) in enumerate(node.children.items()):
            original_prior = max(child.prior, 1e-8)
            child.prior = (1 - DIRICHLET_EPSILON) * original_prior + DIRICHLET_EPSILON * noise[i]
        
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

    def stop(self):
        """停止后台 collector 的批处理线程"""
        if self._collector is not None:
            self._collector.stop()

    def reset(self):
        """重置搜索树"""
        self.root = None
        self._cache.clear()

