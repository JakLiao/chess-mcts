# 波尔加习题集数据源报告

> 调研时间：2026-04-27
> 目标用途：AlphaZero 风格神经网络预训练数据

---

## 数据源 1：Polgar 4462 杀王习题集（joelcato/chess_puzzles2）

- **内容**：拉斯洛·波尔加《Chess: 5334 Problems, Combinations and Games》中提取的**杀王战术题目**（Mate in 1/2/3）
- **题目数量**：4,462 题
- **格式**：JSON（含两种变体）
  - **变体 A** — `src/assets/polgar.json`（1.4MB）：按章节组织，含章节目录
  - **变体 B** — `scripts/data/problems.json`（847KB）：扁平列表
- **难度**：初级 ~ 中级（覆盖杀一、杀二、杀三）
- **数据格式示例**：
  ```json
  {
    "problemid": 1,
    "first": "White to Move",
    "type": "Mate in One",
    "fen": "3q1rk1/5pbp/5Qp1/8/8/2B5/5PPP/6K1 w - - 0 1",
    "moves": "f6-g7"
  }
  ```
  或嵌套格式（polgar.json 章节版）：
  ```json
  {
    "puzzle_id": "1",
    "fen": "3q1rk1/5pbp/5Qp1/8/8/2B5/5PPP/6K1 w - - 0 1",
    "moves": [["f6g7"]],
    "first": "White to Move",
    "type": "Mate in One"
  }
  ```
- **章节分布**：
  | 章节 | 题数 |
  |------|------|
  | Mate in One | 306 |
  | Mate in Two - White to Move | 144 |
  | Mate in Two - Combinations - White to Move | 804 |
  | Mate in Two - Combinations - Black to Move | 216 |
  | Mate in Two - Compositions - White to Move | 2,044 |
  | Mate in Two - Combination Compositions - White to Move | 204 |
  | Mate in Three - Combinations - White to Move | 420 |
  | Mate in Three - Combinations - Black to Move | 324 |
- **下载方式**：
  - `scripts/data/problems.json`（扁平，最适合程序解析）：
    ```
    https://raw.githubusercontent.com/joelcato/chess_puzzles2/main/scripts/data/problems.json
    ```
  - `src/assets/polgar.json`（含章节结构）：
    ```
    https://raw.githubusercontent.com/joelcato/chess_puzzles2/main/src/assets/polgar.json
    ```
- **推荐度**：★★★★☆（结构清晰，难度渐进，但仅有杀王题，缺一般战术）

---

## 数据源 2：Polgar 4462 习题集（steven-terrana/chess-puzzles）

- **内容**：同上的 Polgar 杀王题目另一个实现，数据完全一致
- **题目数量**：4,462 题
- **格式**：JSON，扁平列表结构
  ```json
  {
    "book": "Chess by László Polgár",
    "attribution": { ... },
    "problems": [ {problemid, first, type, fen, moves}, ... ]
  }
  ```
- **难度**：初级 ~ 中级
- **下载方式**：
  ```
  https://raw.githubusercontent.com/steven-terrana/chess-puzzles/main/public/problems.json
  ```
- **推荐度**：★★★★☆（与数据源 1 等价，格式略有差异但可统一处理）

---

## 数据源 3：Lichess 战术习题库（最大免费题库）

- **内容**：Lichess 官方战术题库，由 Stockfish NNUE 分析 6 亿局游戏后生成，所有题目均经过 Glicko2 评分
- **题目数量**：**5,882,680 题**（约 588 万）
- **格式**：CSV（压缩为 .zst，需解压）
- **数据格式**：
  ```
  PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags
  ```
  示例：
  ```
  00sHx,q3k1nr/1pp1nQpp/3p4/1P2p3/4P3/B1PP1b2/B5PP/5K2 b k - 0 17,e8d7 a2e6 d7d8 f7f8,1760,80,83,72,mate mateIn2 middlegame short,https://lichess.org/yyznGmXs/black#34,Italian_Game
  ```
  - `Moves`：UCI 格式，第一步是"题目前置步"（展示给玩家前的那个走法），第二步起才是解法
  - `Rating`：Glicko2 评分，范围约 600 ~ 3000
  - `Themes`：战术类型标签（mate, fork, pin, skewer, sacrifice 等 100+ 主题）
  - `Popularity`：受欢迎程度 100（最好）到 -100（最差）
- **难度**：入门到高级全覆盖（Rating 600~3000）
- **下载方式**：
  ```
  https://database.lichess.org/lichess_db_puzzle.csv.zst
  ```
  文件大小约 **280MB**（压缩），解压后约数 GB
  ```bash
  # 解压方式（需安装 zstandard）
  curl -O https://database.lichess.org/lichess_db_puzzle.csv.zst
  zstd -d lichess_db_puzzle.csv.zst
  ```
- **推荐度**：★★★★★（题量最大、难度分布广、带评分和标签，是神经网络预训练的首选数据源）

---

## 数据源 4：Lichess Mating Patterns（精选杀王 100 例）

- **内容**：Lichess 精选杀王模式题，按主题和难度分级
- **题目数量**：100 题
- **格式**：JSON
- **难度**：初级 ~ 中级
- **下载方式**：
  ```
  https://raw.githubusercontent.com/joelcato/chess_puzzles2/main/src/assets/lichess_mating_patterns.json
  ```
  或详细版（按主题组织）：
  ```
  https://raw.githubusercontent.com/joelcato/chess_puzzles2/main/scripts/data/mating_patterns_100_by_theme.json
  ```
- **推荐度**：★★★☆☆（适合作为补充/验证集，题量偏小）

---

## 数据源 5：Chess.com Puzzle API（需账号）

- **内容**：Chess.com 官方战术题库，难度分级（难度 1~10）
- **题目数量**：数百万题（规模与 Lichess 相当）
- **格式**：JSON（需通过 API 获取）
- **API 端点**：
  ```
  https://api.chess.com/pub/puzzle
  https://api.chess.com/pub/puzzle/{id}
  ```
- **难度**：入门到大师级
- **获取方式**：
  - 需要 Chess.com 付费 API Key（免费版有频率限制）
  - 或通过第三方爬取（需遵守服务条款）
- **推荐度**：★★★☆☆（数据质量高，但获取有门槛，适合作为补充数据）

---

## 数据源 6：其他战术习题集（公开资源）

| 名称 | 题数 | 格式 | 特点 |
|------|------|------|------|
| **CCCG** (Computer Chess Championship Tactics) | ~5,000 | PGN | 高难度，机器对局产生的战术 |
| **Short Chess Puzzles** (SCP) | ~10,000 | JSON | 短时间（<10秒）内解决的战术题 |
| **Chess.com Daily Puzzle** | 每日更新 | JSON API | 每日精选 1 题 |

**搜索关键词**（可自行在 GitHub 搜索）：
- `chess puzzle dataset json fen`
- `lichess puzzle csv zst`
- `tactical chess puzzle training data`

---

## 推荐预训练方案

### 方案 A（推荐）：Lichess 588万题库 + Polgar 精选（最高性价比）

```
第一阶段：Polgar 4462 杀王题（数据源 1/2）
  - 目的：让网络快速学习基本杀王模式
  - 格式：JSON → 转换为 {fen, moves[]} 结构
  - 训练轮次：~10 epochs（数据量小，可过拟合）

第二阶段：Lichess 588万题库（数据源 3）
  - 目的：大规模预训练，掌握多样化战术模式
  - 格式：CSV → 筛选/转换
  - 可按 Rating 筛选：Rating 1000~2000（入门~中级）优先
  - 可按 Theme 筛选：优先 tactical 类主题
```

### 方案 B（极简）：仅 Polgar 4462

若计算资源有限，先用 Polgar 4462 题验证 pipeline 正确性，再扩展到 Lichess。

### 数据转换格式（建议统一格式）

```python
# AlphaZero 风格训练数据格式
{
    "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "moves": ["e2e4", "e7e5"],  # UCI 格式完整着法序列
    "rating": 1500,             # 可选，用于课程学习
    "themes": ["opening", "mate"],  # 可选
}
```

### 转换脚本参考

```bash
# 下载 Polgar 数据（直接可用）
curl -O https://raw.githubusercontent.com/joelcato/chess_puzzles2/main/scripts/data/problems.json

# 下载 Lichess 题库
curl -O https://database.lichess.org/lichess_db_puzzle.csv.zst
zstd -d lichess_db_puzzle.csv.zst
```

---

## 数据源汇总表

| # | 数据源 | 题数 | 格式 | 难度 | 推荐度 | 备注 |
|---|--------|------|------|------|--------|------|
| 1 | Polgar 4462（扁平版）| 4,462 | JSON | 初级~中级 | ★★★★☆ | 最容易获取，直接可用 |
| 2 | Polgar 4462（章节版）| 4,462 | JSON | 初级~中级 | ★★★★☆ | 含分类结构 |
| 3 | **Lichess 588万题库** | 5,882,680 | CSV.zst | 全级别 | ★★★★★ | 预训练首选 |
| 4 | Lichess Mating Patterns | 100 | JSON | 初级~中级 | ★★★☆☆ | 补充用 |
| 5 | Chess.com API | 数百万 | JSON | 全级别 | ★★★☆☆ | 需 API Key |

---

## 数据质量说明

- **Lichess 题库**：由真实游戏分析 + Stockfish NNUE 评估生成，每题有评分（Glicko2）和投票数据，质量可靠
- **Polgar 4462**：来自经典教科书，所有题目经过人工验证，质量极高，但仅覆盖杀王战术
- **Lichess Mating Patterns**：由 Lichess 社区投票筛选，题目质量较高
