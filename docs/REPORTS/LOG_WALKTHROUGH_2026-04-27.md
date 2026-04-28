# 围棋 AI 自训练项目走弯路日志

> 日期：2026-04-27
> 项目：chess-mcts-prototype
> 目的：记录今天开发过程中走的弯路，沉淀经验教训

---

## 一、WDL 胜率计算 Bug（多轮才定位根因）

### 现象
Nibbler GUI 显示 `wdl 4 1 995`（白方初始局面显示 99.5% 输），完全荒谬。

### 走过的弯路

1. **第一轮**（commit `abaa3c0`）：加了 WDL 字段输出到 UCI info，以为修好了
2. **第二轮**（commit `e25eeb5`）：改了 WDL 计算公式（用 `1.0/(1+exp(-4*score))` 等），还是不对
3. **最终定位**（WDL_FIX_REPORT.md）：根因根本不在公式，而在 `child.value` 存储的是**黑方视角**的值，但传给 WDL 计算时没有取反

### 经验

| 教训 | 说明 |
|------|------|
| **修 bug 要验证整个链路，不只是局部公式** | 一开始盯着 WDL 公式改了三遍，但真正的问题在公式上游——MCTS backup 的符号翻转约定和 UCI WDL 的白方视角需求之间的 mismatch |
| **commit 信息写清楚"修了什么"** | `fix: add WDL field` → `fix: proper WDL calculation` → 事后分不清哪个 commit 做了什么 |
| **** | 今天的 WDL 问题最后仍没完全解决，MEMO 怀疑是引擎进程没重启导致跑的还是旧代码 |

---

## 二、着法编码完全重写（架构级改动）

### 现象
发现 `move_encoding.py` 的 1792 维编码完全无法处理：
- 兵的升变（4 种升变目标混为 1 种）
- 吃过路兵（无法和普通吃子区分）
- 王车易位（索引和普通着法冲突）

### 走过的弯路

1. **误判范围**：最初以为只需修 `move_encoding.py`
2. **实际影响**：需要改 `chess_types.py`（Move 类型）、`network_pytorch.py`（NUM_MOVES）、`self_play.py`（policy 数组）、`game_state.py`（mirror_move）
3. **验证后才行动**：先用 python-chess 对比验证了所有 94 种着法的编码映射，确认覆盖后才改代码

### 经验

| 教训 | 说明 |
|------|------|
| **数据结构有洞时，先评估影响范围再动手** | 这次改了一个文件才发现要改四个文件；如果先完整分析影响面，可以少走回头路 |
| **用成熟库做参照验证** | 用 python-chess 验证自研编码的正确性，是正确的方法——不要凭脑子想象着法数量 |

---

## 三、Nibbler Windows 引擎异常（跨环境 Debug）

### 现象
WSL 里 TCP bridge 测试正常，Nibbler（Windows）却报"引擎异常"。

### 走过的弯路

1. **第一轮**：怀疑 C# 桥接器的 TCP 连接逻辑，一通优化TCP参数
2. **第二轮**：加了大量异常日志（try/except traceback 全覆盖）
3. **最终方案**：放弃 C#，用 Python asyncio 重写桥接器（`tcp_bridge.py`），用 `sys.stdout.buffer.write()` 绕过 Windows pipe 缓冲问题

### 经验

| 教训 | 说明 |
|------|------|
| **Windows stdout pipe 有缓冲语义差异** | Python 的 `sys.stdout.buffer.write()` + `flush()` 在 Windows pipe 场景下比 C# `Console.WriteLine()` 更可靠——跨平台 Debug 时要考虑 stdio 缓冲语义 |
| **先确认问题在哪一层** | 花了大量时间优化 C# 的 TCP 参数，但真正问题是 stdout 转发层——如果先隔离"TCP 是否通"和"stdout 是否通"，可以更快定位 |
| **简单方案比复杂方案先试** | asyncio Python 桥接器比 C# 方案简单得多，也更早应该尝试 |

---

## 四、UCI 引擎实现中的细节遗漏

### 多次修补的细节

1. **MultiPV 时的 socket 路由**：`go infinite` 和 `go depth` 用了不同的 callback 注册方式，MultiPV 时多次输出到同一个 socket 导致粘包
2. **`quit` 不关闭服务器**：TCP 模式下 `on_quit()` 调用了 `sys.exit(0)`，但这只会退出子进程，不退出 TCP server——需要分离 stdio 和 TCP 模式
3. **`position` 升变着法匹配**：当前实现只按 `(from_sq, to_sq)` 匹配，不区分升变类型——同格升变着法可能匹配错误

### 经验

| 教训 | 说明 |
|------|------|
| **协议实现要区分 stdio 模式和 TCP 模式** | 两种模式下的生命周期管理完全不同，不能简单共用同一套逻辑 |
| **每个边界条件单独测** | UCI 的 `position startpos moves e7e8q`（升变）、`go infinite`（中断）等边界条件都要单独写测试用例 |

---

## 五、预训练数据调研 vs 实际实现

### 调研了 6 个数据源
Lichess Eval DB（3.69亿）、Lichess Puzzle DB（588万）、Lichess Standard Games（76.8亿）、Syzygy 残局表（5子内）、Polgar 4462、Ches.com API

### 最终实际用上的
只有 Polgar 4462（4462 题，最容易获取，GitHub 直链）

### 经验

| 教训 | 说明 |
|------|------|
| **调研不等于实现** | 花了大量时间写 PRETRAIN_OPENINGS_REPORT.md、PRETRAIN_POLGAR_REPORT.md、PRETRAIN_ENDGAMES_REPORT.md，但最后只实现了 Polgar 一个数据源——应该先做最小化验证，再做全面调研 |
| **选最容易的先跑通** | Polgar 4462 只有 4462 题，数据量最小，最快能验证 pretrain pipeline 是否 work |

---

## 六、多进程自对弈

### 关键决策
- **用 spawn 不用 fork**：WSL2 + CUDA 环境下 fork 会导致 "Cannot re-initialize CUDA" 错误
- **用临时文件分发权重** 而不是 `torch.cuda.share_memory_()`：避免 CUDA IPC pickle 问题

### 经验

| 教训 | 说明 |
|------|------|
| **multiprocessing 的 start method 在不同环境下行为不同** | 这次踩了 fork 的坑；涉及 CUDA 时默认用 spawn 更安全 |
| **CPU-bound 任务和 GPU batch 推理分开** | MCTS 是 CPU-bound，在 worker 进程跑；只在主进程做 GPU 批量评估——架构分离清晰 |

---

## 七、通用的"走弯路"模式总结

### 1. 多轮 Debug 才能定位根因的特征
- 现象和根因不在同一层（如 WDL 公式错，但问题在 perspective）
- 修完没验证就 commit，导致"修好了"的假象
- 引擎进程不重启导致代码改了白改

### 2. 架构改动的影响面预估方法
```
步骤1：找到需要修改的核心数据结构（如 Move 类型）
步骤2：用成熟实现（python-chess）做 Ground Truth 验证
步骤3：列出所有使用该数据结构的模块
步骤4：按依赖顺序修改（从底层到上层）
```

### 3. 跨环境 Debug 策略
```
步骤1：隔离层——TCP 通了没？stdout 通了没？
步骤2：用最简单方式验证每个假设（C# vs Python vs 直接 nc）
步骤3：优先试简单方案，再试复杂方案
```

---

## 八、今日 commit 序列（回头看）

| commit | 内容 | 备注 |
|--------|------|------|
| `2de68ae` | 实现轻量级国际象棋神经网络推理原型 | 起点 |
| `33ab28d` | 完成 PyTorch 训练版本 | |
| `4af134b` | feat: batch MCTS inference optimization | 方案3，commit 信息没写清楚 |
| `a2e531b` | feat: 修复着法编码，扩展为2048维 | 架构级改动 |
| `fbbc60b` | feat: 多进程自对弈 + 预训练数据加载器 | |
| `dff567a` | docs: update README and add MIT license | |
| `586be64` | feat: add UCI engine interface | ~650行新文件 |
| `91bb59c` | docs: add product page and technical documentation | |
| `02f58f9` | feat: add UCI TCP bridge | 第一版 C# bridge |
| `47e6598` | fix: TCP mode quit/stdout routing | 修了一个 bug |
| `abaa3c0` | fix: add WDL field | 第一次修 WDL |
| `e25eeb5` | fix: proper WDL calculation | 第二次修 WDL，仍未根治 |

---

_Last updated: 2026-04-27 22:50 GMT+8_
