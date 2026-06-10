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

## 2026-06-10 今日教训

### 🔴 严重 Bug：镜像增强的 value 视角错位（AlphaZero 经典陷阱）
- **文件**：`src/self_play.py:525`（已修复）
- **Bug**：`is_white_to_move = (i % 2 == 0) if not mirror_flags[i] else (i % 2 != 0)`
  - 用样本索引 `i` 的奇偶 + mirror 标志算 to-move，**没考虑 step_idx 奇偶**
  - 实际 3/6 判断错：i=1, 2, 5
- **后果**：5/7 训练 0% 白胜的直接原因。100% 镜像样本（数据增强的 50%）value 标签全错
- **修复**：
  ```python
  step_idx = i // 2
  is_white_to_move = ((step_idx % 2 == 0) != self.mirror_flags[i])
  ```
  同时把分配逻辑抽到 `_assign_values()` 方法便于测试
- **关键洞察**：数据增强不能改变 to-move 标签。镜像翻转棋盘 = 翻转走棋方（白→黑、黑→白），所以镜像样本的 value = -对应原始样本的 value。**和 step_idx 的奇偶有关**，不是"镜像永远是 -game_result"
- **为什么测试没抓到**：`test_value_perspective.py` 和 `test_wdl_labels.py` 用 mock 数据自我验证，**从来没真正调过 SelfPlayGame 代码**。bug 写进 mock 里，bug 验证 bug
- **教训**：
  1. **mock-based 测试 = 文档，不是回归测试**。必须加至少一个白盒测试（直接调 production 代码）
  2. **数据增强的视角问题容易掩盖**：和棋时 value=0 翻转还是 0，bug 被和棋掩盖
  3. **训练异常的诊断**：5/7 那次 0/640 白胜太异常，但当时没人深究"为什么白方 0 胜"。下次遇到统计上不可能的结果，必须立即查数据生成层
  4. **新加的 4 个回归测试**（`test_assign_values_*`）现在会抓任何回归
  5. **重构 + 测试一起做**：把 value 分配抽到独立方法后，5 行测试代码就能完整覆盖

### P2 性能教训：max_moves 太短导致测试失真
- 8 局测试用 max_moves=128：8/8 截断 + 0% 白胜
- 原因：模型 1 iter 训练后基本是噪声，不会将杀
- 修正：用 max_moves=400 + 16 局（更接近真实分布）
- 教训：**冒烟测试的 max_moves 应该用真实训练时的值**（256 或 400），不要随便调小省时间

### 文档维护教训
- README 写 18 通道、128 通道、2.6M 参数、2048 维——**全是 5 周前的旧值**
- 真实代码：19 通道、168 通道、4.38M 参数、2000 维
- 教训：**重要项目每次重大 commit 后都应该 grep 一遍 README 数字 vs 实际代码**
