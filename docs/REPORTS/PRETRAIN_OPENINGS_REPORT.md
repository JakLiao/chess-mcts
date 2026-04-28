# 开局棋谱数据源报告

> 调研时间：2026-04-27
> 目标用途：AlphaZero 风格神经网络预训练 —— 需要 **FEN + 最佳着法** 格式

---

## 数据源 1: Lichess Evaluation Database（强烈推荐）

- **地址**: https://database.lichess.org/
- **文件**: `lichess_db_eval.jsonl.zst`
- **格式**: JSONL（每行一个 JSON，含 `fen` + `evals`）
- **规模**: **3.69 亿个局面**，每个局面含 Stockfish 深度评估 + 多条 PV（主要变例）
- **可用性**: ✅ 直链可访问（无代理，无注册）
- **数据大小**: ~20 GB（压缩）
- **许可证**: CC0（公共领域，可商用）

### 数据格式示例

```json
{
  "fen": "2bq1rk1/pr3ppn/1p2p3/7P/2pP1B1P/2P5/PPQ2PB1/R3R1K1 w - -",
  "evals": [
    {
      "pvs": [{ "cp": 311, "line": "g2e4 f7f5 e4b7 c8b7 f2f3 b7f3 ..." }],
      "knodes": 206765,
      "depth": 36
    }
  ]
}
```

### 用于预训练的转换方式

每行取出 `fen` + `evals[0].pvs[0].line.split(' ')[0]`（第一着法）= **FEN + 最佳着法**

**推荐度**: ★★★★★

**优点**：
- 规模大（3.69 亿），覆盖全面
- FEN + Stockfish 评估 + PV 直接可用
- CC0 无版权问题
- 单文件，下载简单（有 torrent 备用）

**缺点**：
- 20GB 压缩包，需要解压处理
- 部分局面深度不足（不同评估深度混合）
- 不包含人类高手着法，仅是引擎评估

---

## 数据源 2: Lichess Puzzle Database

- **地址**: https://database.lichess.org/
- **文件**: `lichess_db_puzzle.csv.zst`
- **格式**: CSV（`PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags`）
- **规模**: **588 万道谜题**（已评级、带标签）
- **可用性**: ✅ 直链可访问
- **数据大小**: ~280 MB（压缩）
- **许可证**: CC0

### 数据格式示例

```
PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags
00sHx,q3k1nr/1pp1nQpp/3p4/1P2p3/4P3/B1PP1b2/B5PP/5K2 b k - 0 17,e8d7 a2e6 d7d8 f7f8,1760,80,83,72,mate mateIn2 middlegame short,https://lichess.org/yyznGmXs/black#34,Italian_Game Italian_Game_Classical_Variation
```

`Moves` 字段是人类实际走法（UCI 格式），可直接作为"最佳着法"。

**推荐度**: ★★★★☆

**优点**：
- Moves 字段是人类实战着法（非引擎），更适合模仿学习
- 带 OpeningTags（开局名称），便于分类
- 文件小（~280MB），容易处理
- Rating 字段可按质量过滤

**缺点**：
- 规模相对较小（588万 vs 3.69亿评估）
- 每道谜题只截取关键局面，非完整开局树

---

## 数据源 3: Lichess Standard Games（PGN）

- **地址**: https://database.lichess.org/standard
- **文件**: `lichess_db_standard_rated_YYYY-MM.pgn.zst`（按月分片）
- **格式**: PGN（标准国际象棋对局格式）
- **规模**: **总计 76.8 亿局**，每月约 9,000 万局（每文件 ~30GB 压缩）
- **可用性**: ✅ 直链可访问（有 .torrent 备用）
- **数据大小**: 每月 ~30GB，历史数据跨度超过 10 年
- **许可证**: CC0

### 数据格式示例

```
[Event "rated rapid game"]
[Site "https://lichess.org/il7lj5x5"]
[Date "2011.04.30"]
[WhiteElo "1683"]
[BlackElo "1500"]
[ECO "B01"]
1. e4 d5 2. exd5 Qxd5 3. Nc3 Qa5 ...
```

**推荐度**: ★★★☆☆

**优点**：
- 规模最大（76.8 亿局）
- 包含完整对局，可提取任意深度的开局着法序列
- ECO 标签可用于开局分类

**缺点**：
- 需要从 PGN 中解析每一步的 FEN 和着法（处理量大）
- 非结构化数据，需要额外解析步骤
- 质量参差不齐（含大量低 Rating 对局）
- 月度文件单独下载，总量极大

---

## 数据源 4: Lichess Chess Openings（GitHub）

- **地址**: https://github.com/lichess-org/chess-openings
- **文件**: `a.tsv`, `b.tsv`, `c.tsv`, `d.tsv`, `e.tsv`（ECO 分类）
- **格式**: TSV（`eco\tname\tpgn`）
- **规模**: ~500 个开局分类，约 3000+ 变例
- **可用性**: ✅ GitHub 直链可访问
- **许可证**: CC0

### 数据格式示例

```
eco    name                                    pgn
A00    Amar Opening                            1. Nh3
A00    Amar Opening: Paris Gambit              1. Nh3 d5 2. g3 e5 3. f4
A00    Grob Opening                            1. g4
E00    Catalan Opening: Closed                1. d4 Nf6 2. c4 e6 3. g3
```

**推荐度**: ★★☆☆☆

**优点**：
- 开局命名标准化（ECO 分类）
- 适合作为开局识别标签
- 体积极小，易于使用

**缺点**：
- 仅含开局序列（无 FEN，无实战数据）
- 不能直接用于训练，需配合其他数据源

---

## 数据源 5: Chess.com 历史对局

- **地址**: https://www.chess.com/（无公开 bulk download）
- **格式**: 需通过 API 或爬取
- **规模**: 不详（估计数十亿局）
- **可用性**: ⚠️ 无公开下载链接，需注册 + API
- **许可证**: Chess.com 专有

**推荐度**: ★★☆☆☆

**说明**: Chess.com 没有类似 Lichess 的公开数据库下载页面。虽有一些第三方导出的数据集（如 Chess.com game archives），但版权归属不明确，不建议用于商业预训练。

---

## 数据源 6: Caissa's Reposition

- **地址**: http://caissas.co（502 Bad Gateway，无法访问）
- **状态**: ❌ 当前不可用

**推荐度**: ☆☆☆☆☆

---

## 综合推荐方案

### 🥇 最佳方案（用于 AlphaZero 预训练）

| 数据源 | 用途 | 规模 | 推荐理由 |
|--------|------|------|---------|
| **Lichess Eval DB** (`lichess_db_eval.jsonl.zst`) | 主训练数据 | 3.69 亿 FEN+评估 | FEN+最佳着法格式，Stockfish 质量高，CC0 无版权问题 |
| **Lichess Puzzle DB** (`lichess_db_puzzle.csv.zst`) | 补充人类着法 | 588 万 | 人类实战着法，开局标签丰富，文件小易处理 |

### 快速下载命令

```bash
# 评估数据（3.69亿 Stockfish 评估局面）
wget https://database.lichess.org/lichess_db_eval.jsonl.zst

# 谜题数据（588万人类实战局面）
wget https://database.lichess.org/lichess_db_puzzle.csv.zst

# 顶级对局（按月，可选）
wget https://database.lichess.org/lichess_db_standard_rated_2026-03.pgn.zst

# 备用 Torrent
# https://database.lichess.org/lichess_db_eval.jsonl.zst.torrent
```

### 转换为 FEN + 最佳着法 的处理思路

**Lichess Eval DB → 训练集**：
```python
import zstandard as zstd
import json

dctx = zstd.ZstdDecompressor()
with open('lichess_db_eval.jsonl.zst', 'rb') as fh:
    with dctx.stream_reader(fh) as reader:
        for line in reader:
            obj = json.loads(line)
            fen = obj['fen']
            best_move = obj['evals'][0]['pvs'][0]['line'].split()[0]  # 第一着法
            # yield (fen, best_move, obj['evals'][0]['pvs'][0].get('cp') or obj['evals'][0]['pvs'][0].get('mate'))
```

**Lichess Puzzle DB → 训练集**：
```python
# Moves 第一位着法即为最佳
# FEN 是对局前状态（需应用第一着法得到实际局面）
```

---

## 数据源对比总览

| 数据源 | 格式 | 规模 | FEN+最佳着法 | 需要注册 | 版权 | 推荐度 |
|--------|------|------|:-----------:|:---------:|------|:------:|
| Lichess Eval DB | JSONL | 3.69 亿 | ✅ 直接 | ❌ | CC0 | ★★★★★ |
| Lichess Puzzle DB | CSV | 588 万 | ✅ 直接 | ❌ | CC0 | ★★★★☆ |
| Lichess Standard Games | PGN | 76.8 亿 | ⚠️ 需解析 | ❌ | CC0 | ★★★☆☆ |
| Lichess Openings (GitHub) | TSV | ~3000 | ❌ 无FEN | ❌ | CC0 | ★★☆☆☆ |
| Chess.com | API | 不详 | ⚠️ 需爬取 | ✅ | 专有 | ★★☆☆☆ |
| Caissa's Reposition | — | — | — | — | — | ☆☆☆☆☆ |
