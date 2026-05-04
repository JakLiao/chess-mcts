# Chess MCTS 项目教训记录

## 2026-04-29 今日优化教训

### 🔴 严重 Bug：数据增强镜像时棋子颜色未翻转
- **文件**：`src/game_state.py`
- **问题**：`mirror_board_state()` 只翻了行，没有翻转棋子颜色（黑棋变白棋）
- **后果**：每局 50% 的镜像数据是颜色错乱的负样本，训练数据实际只有 50% 有效
- **修复**：新增 `_flip_piece_color()` 函数，mirror_board_state 和 mirror_move promotion 均已处理
- **教训**：数据增强的每一层变换都必须保持游戏语义不变，要逐一验证

### P0 性能优化：动态批量阈值
- **问题**：全部节点跑完才评估 GPU，利用率低
- **解决**：每 64 个节点评估一次（EVAL_THRESHOLD），GPU batch 更均衡
- **效果**：batch 30-60，GPU 利用率显著提升

### P0 性能优化：两阶段批量 MCTS
- **Phase1**：多次模拟，收集所有未评估节点
- **Phase2**：GPU 一次性批量评估（batch 30-60）
- **Phase3**：带真实 value 的反向传播模拟
- **注意**：三阶段顺序不能乱，Phase2 必须等 Phase1 收集完成

### P1：threading vs multiprocessing
- **结论**：Python MCTS 禁止用 threading（GIL），必须用 multiprocessing spawn
- **验证**：threading 版本 150s vs 单进程 117s（更慢）
- **教训**：CPU-bound 并行任务不要碰 threading

### P1：workers 默认 16
- workers=16 时，GPU 4.2GB/16GB，无 OOM
- 默认配置已改为 workers=16

### ⚠️ 重要教训

1. **WSL GPU 临时掉线**：nvidia-smi 报 "GPU access blocked" 不一定是真故障，多试几次
2. **SIGKILL 不一定是 OOM**：exec 工具本身超时也会触发 SIGKILL，进程可能还活着
3. **import 路径必须准确**：`src.self_play_parallel` 改名后所有引用都要同步更新
4. **UCI engine 启动必须加 `PYTHONPATH=.`**：否则 `src.network_pytorch` 等模块找不到
5. **commit 后验证**：每次 commit 记录改动，验证通过后再继续

### 模块合并记录
- `self_play_parallel.py` → 合并入 `self_play.py`
- `self_play_threaded.py` → 删除（已验证 threading 无效）
- 合并后统一 import：`from src.self_play import generate_parallel_games, generate_self_play_data`

### UCI 默认 sims
- **训练时**：有限 sims（如 400-800）
- **Engine 运行时**：不限时间，等 GUI 发指令，sims=100000
- **注意**：两者是不同场景，不能混淆

### UCI Engine 日志记录
- **启动命令**：必须加 `--server` 参数，否则进交互模式
- **日志方式**：stderr 和 stdout 一起重定向到文件
```bash
cd /home/xiaoduo/.openclaw/workspace-coding/chess-mcts-prototype
source venv/bin/activate
python -m src.uci_engine --model models/model_iter_3.pt --server --port 9876 2>&1 | tee uci_$(date +%Y%m%d_%H%M%S).log
```
