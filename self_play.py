"""
自对弈数据生成

从当前网络生成训练数据:
1. 使用 MCTS 搜索选择着法
2. 记录每一步的 (棋盘, 策略, 价值)
3. 终局时反向传播价值
"""
import torch
import numpy as np
from typing import List, Tuple, Dict, Optional
import random

from chess_types import BoardState, STARTING_FEN, Move
from game_state import GameState, mirror_board_state, mirror_move
from network_pytorch import ChessNet, board_to_tensor


# MCTS 超参数
PUCT_C1 = 1.25  # PUCT 探索常数
DEFAULT_SIMULATIONS = 400  # 每次决策的模拟次数


class MCTSNode:
    """MCTS 树节点"""
    
    def __init__(self, state: GameState, parent: Optional['MCTSNode'] = None, 
                 move: Optional[Move] = None, prior: float = 0.0):
        self.state = state
        self.parent = parent
        self.move = move
        self.prior = prior
        
        self.children: Dict[Move, 'MCTSNode'] = {}
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        
    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def is_expanded(self) -> bool:
        return len(self.children) > 0
    
    def is_terminal(self) -> bool:
        is_over, _, _ = self.state.is_game_over()
        return is_over


class SelfPlayMCTS:
    """自对弈用的 MCTS"""
    
    def __init__(self, net: ChessNet, device: torch.device, simulations: int = DEFAULT_SIMULATIONS):
        self.net = net
        self.device = device
        self.simulations = simulations
        self.root: Optional[MCTSNode] = None
        
    def search(self, state: GameState) -> Tuple[Move, List[Tuple[Move, float]]]:
        """
        执行 MCTS 搜索
        
        Returns:
            (best_move, move_probs)
            best_move: 最佳着法
            move_probs: 所有着法的访问概率
        """
        # 初始化根节点
        self.root = MCTSNode(state)
        
        # 执行模拟
        for _ in range(self.simulations):
            self._run_simulation(self.root)
            
        # 获取着法分布 (基于访问次数)
        move_probs = self._get_move_probs(self.root)
        
        # 选择最佳着法 (访问次数最多的)
        if move_probs:
            best_move = max(move_probs, key=lambda x: x[1])[0]
        else:
            # 无合法着法 (理论上不会发生)
            best_move = state.get_legal_moves()[0] if state.get_legal_moves() else None
            
        return best_move, move_probs
    
    def _run_simulation(self, node: MCTSNode) -> float:
        """运行一次模拟"""
        import math
        
        # 终端节点
        if node.is_terminal():
            return self._get_terminal_value(node.state)
            
        # 未展开节点
        if not node.is_expanded():
            return self._expand_and_evaluate(node)
            
        # PUCT 选择
        move = self._puct_select(node)
        child = node.children[move]
        
        # 递归
        value = self._run_simulation(child)
        
        # 反向传播
        self._backup(node, value)
        
        return value
        
    def _expand_and_evaluate(self, node: MCTSNode) -> float:
        """展开节点并用神经网络评估"""
        legal_moves = node.state.get_legal_moves()
        
        if len(legal_moves) == 0:
            return self._get_terminal_value(node.state)
            
        # 神经网络评估
        state_tensor = board_to_tensor(node.state.board).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            policy_logits, value = self.net(state_tensor)
            
        policy = policy_logits[0].cpu().numpy()
        
        # 创建子节点
        for move in legal_moves:
            move_idx = self._move_to_index(move)
            prior = float(policy[move_idx]) if move_idx < len(policy) else 0.0
            
            new_state = node.state.make_move(move)
            child = MCTSNode(new_state, parent=node, move=move, prior=prior)
            node.children[move] = child
            
        # 更新根节点统计
        node.visit_count += 1
        value_scalar = float(value[0, 0].cpu().numpy())
        node.value_sum += value_scalar
        
        return value_scalar
        
    def _puct_select(self, node: MCTSNode) -> Move:
        """PUCT 选择算法"""
        import math
        
        best_score = float('-inf')
        best_move = None
        
        parent_visits = node.visit_count + 1
        log_parent = math.log(parent_visits)
        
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
        """反向传播"""
        current = node
        while current.parent is not None:
            current.visit_count += 1
            current.value_sum += value
            value = -value  # 对方视角
            current = current.parent
    
    def _get_terminal_value(self, state: GameState) -> float:
        """获取终端状态的价值"""
        _, result, value = state.is_game_over()
        if result == "checkmate":
            # 被将死的一方输棋，价值已经在 is_game_over 中处理好
            return value
        return 0.0
        
    def _get_move_probs(self, node: MCTSNode, temperature: float = 1.0) -> List[Tuple[Move, float]]:
        """获取着法概率分布"""
        moves = []
        counts = []
        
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
            counts = counts / temperature
            exp_counts = np.exp(counts - np.max(counts))
            probs = exp_counts / np.sum(exp_counts)
            
        return [(m, float(p)) for m, p in zip(moves, probs)]
    
    def _move_to_index(self, move: Move) -> int:
        """将着法转换为网络输入索引"""
        from_sq, to_sq = move
        return from_sq * 64 + to_sq


class SelfPlayGame:
    """一局自对弈"""
    
    def __init__(self, net: ChessNet, device: torch.device, 
                 simulations: int = DEFAULT_SIMULATIONS,
                 max_moves: int = 400,
                 data_augmentation: bool = True):
        self.mcts = SelfPlayMCTS(net, device, simulations)
        self.max_moves = max_moves
        self.data_augmentation = data_augmentation
        
        self.states: List[np.ndarray] = []  # 棋盘状态
        self.policies: List[np.ndarray] = []  # 策略
        self.values: List[float] = []  # 价值 (终局后填充)
        self.mirror_flags: List[bool] = []  # 是否镜像
        
        self.state = GameState()
        
    def play(self) -> Tuple[List[Dict], float]:
        """
        播放一局游戏
        
        Returns:
            (game_data, result)
            game_data: 每一步的数据
            result: 游戏结果 (白方视角)
        """
        game_data = []
        
        while True:
            # 检查游戏是否结束
            is_over, result, game_result = self.state.is_game_over()
            if is_over:
                break
                
            # 检查最大步数
            if len(self.states) >= self.max_moves:
                break
                
            # MCTS 搜索
            best_move, move_probs = self.mcts.search(self.state)
            
            if best_move is None:
                break
                
            # 记录数据 (原始和镜像)
            state_np = board_to_tensor(self.state.board).numpy()
            
            # 转换为策略数组
            policy = np.zeros(1792, dtype=np.float32)
            for move, prob in move_probs:
                idx = self._move_to_index(move)
                if idx < len(policy):
                    policy[idx] = prob
                    
            # 归一化
            if policy.sum() > 0:
                policy = policy / policy.sum()
                
            self.states.append(state_np)
            self.policies.append(policy)
            self.mirror_flags.append(False)
            
            # 数据增强: 添加镜像数据
            if self.data_augmentation:
                mirror_state = mirror_board_state(self.state.board)
                state_mirror_np = board_to_tensor(mirror_state).numpy()
                
                mirror_policy = np.zeros(1792, dtype=np.float32)
                mirror_move_idx = self._move_to_index(mirror_move(best_move))
                # 找到原始着法在镜像后的索引
                for move, prob in move_probs:
                    m_move = mirror_move(move)
                    idx = self._move_to_index(m_move)
                    if idx < len(mirror_policy):
                        mirror_policy[idx] = prob
                        
                if mirror_policy.sum() > 0:
                    mirror_policy = mirror_policy / mirror_policy.sum()
                    
                self.states.append(state_mirror_np)
                self.policies.append(mirror_policy)
                self.mirror_flags.append(True)
            
            # 执行着法
            self.state = self.state.make_move(best_move)
            
        # 终局价值
        game_result = self.state.get_result()
        
        # 反向传播价值
        # 对于白方获胜的局面，白方每一步的价值是 +1，黑方是 -1
        # 对于黑方获胜的局面，白方每一步的价值是 -1，黑方是 +1
        # 对于和棋，所有价值都是 0
        
        self.values = [0.0] * len(self.states)
        
        # 简化处理: 所有状态都用终局结果作为价值
        # 更精确的做法是从终局往回传播
        for i in range(len(self.states)):
            # 奇数步是黑方走棋，偶数步是白方走棋
            if i % 2 == 0:  # 白方视角
                self.values[i] = game_result
            else:  # 黑方视角
                self.values[i] = -game_result
                
        # 构建 game_data
        for i in range(len(self.states)):
            game_data.append({
                'state': self.states[i],
                'policy': self.policies[i],
                'value': self.values[i],
                'mirror': self.mirror_flags[i]
            })
            
        return game_data, game_result
    
    def _move_to_index(self, move: Move) -> int:
        from_sq, to_sq = move
        return from_sq * 64 + to_sq


def generate_self_play_data(net: ChessNet, device: torch.device,
                           num_games: int = 100,
                           simulations: int = DEFAULT_SIMULATIONS,
                           max_moves: int = 400,
                           data_augmentation: bool = True,
                           verbose: bool = True) -> Tuple[List[Dict], Dict]:
    """
    生成自对弈训练数据
    
    Args:
        net: 神经网络
        device: CUDA 设备
        num_games: 生成的游戏局数
        simulations: 每步的 MCTS 模拟次数
        max_moves: 每局最大步数
        data_augmentation: 是否使用数据增强
        
    Returns:
        (all_game_data, stats)
        all_game_data: 所有游戏的数据列表
        stats: 统计信息
    """
    all_game_data = []
    stats = {
        'total_games': 0,
        'white_wins': 0,
        'black_wins': 0,
        'draws': 0,
        'total_steps': 0
    }
    
    for game_idx in range(num_games):
        game = SelfPlayGame(net, device, simulations, max_moves, data_augmentation)
        game_data, result = game.play()
        
        all_game_data.extend(game_data)
        stats['total_games'] += 1
        stats['total_steps'] += len(game_data)
        
        if result > 0:
            stats['white_wins'] += 1
        elif result < 0:
            stats['black_wins'] += 1
        else:
            stats['draws'] += 1
            
        if verbose and (game_idx + 1) % 10 == 0:
            print(f"  Completed {game_idx + 1}/{num_games} games "
                  f"(W:{stats['white_wins']} B:{stats['black_wins']} D:{stats['draws']})")
            
    return all_game_data, stats


if __name__ == "__main__":
    import torch
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 创建网络
    net = ChessNet().to(device)
    net.eval()
    
    print("Testing self-play with random network...")
    
    # 播放一局
    game = SelfPlayGame(net, device, simulations=50, max_moves=50)
    game_data, result = game.play()
    
    print(f"\nGame completed!")
    print(f"  Steps: {len(game_data)}")
    print(f"  Result: {'White wins' if result > 0 else 'Black wins' if result < 0 else 'Draw'}")
    print(f"  Data samples: {len(game_data)}")
    
    if game_data:
        sample = game_data[0]
        print(f"\nSample data:")
        print(f"  State shape: {sample['state'].shape}")
        print(f"  Policy shape: {sample['policy'].shape}")
        print(f"  Policy sum: {sample['policy'].sum():.4f}")
        print(f"  Value: {sample['value']}")
