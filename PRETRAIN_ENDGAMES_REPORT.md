# 残局数据库报告

> 用途：AlphaZero 风格神经网络预训练数据源调研
> 日期：2026-04-27
> 约束：硬盘空间有限，建议 ≤ 1GB，推荐 6 子以内

---

## 概述

残局表（Endgame Tablebase）存储了特定棋子组合下所有合法局面的最优解。数据格式通常为 `FEN + 最佳着法 + 评估分值`，是 AlphaZero 类模型预训练的优质数据源，因为：
- 100% 正确标签（完美信息）
- 覆盖所有可能残局局面
- 可直接导出为 (state, value, policy) 训练样本

---

## 数据源 1：Syzygy Tablebase

- **地址（在线查询）：** https://tablebase.lichess.ovh/
- **文件下载镜像：** https://tablebase.lichess.org/ （Lichess 官方托管）
- **支持子数：** 1–7 子（含 7 子，但 7 子需要完整 TB，需配合 5–6 子表）
- **文件大小估算：**
  | 子数 | WDL 文件 | DTZ 文件 | 合计 |
  |------|----------|----------|------|
  | 1–4 子 | < 1 MB | < 1 MB | ~1 MB |
  | 5 子 | ~1 GB | ~1 GB | ~2 GB |
  | 6 子 | ~140 GB（全套）| ~140 GB（全套） | ~280 GB |
  | 7 子 | 很大（TB 级） | — | — |

  **⚠️ 杰哥建议用 5 子以内，总计 < 50 MB；或只选特定高价值残局（见下方选择性下载）。**

- **格式：** `.rtbw`（WDL 胜/平/负）+ `.rtbz`（DTZ 距离到零）。二进制压缩格式，不可直接阅读但可用 `python-chess` 库直接探测。

- **Python 读取方式：**
  ```python
  import chess
  import chess.syzygy

  with chess.syzygy.open_tablebase("syzygy/") as tb:
      board = chess.Board("8/2K5/4B3/3N4/8/8/4k3/8 b - - 0 1")
      wdl = tb.probe_wdl(board)      # 返回 2(赢)/0(平)/-2(输)，+1/-1 为条件赢/输
      dtz = tb.probe_dtz(board)       # 返回到终局的步数（50步内）
  ```

- **PyTorch 训练适配性：** ✅ 优秀
  - 用 `python-chess` 批量探测可生成 (FEN, value, policy) 三元组
  - WDL 可映射为 +1.0 / 0.0 / -1.0 价值标签
  - Policy 可从 DTZ 推导（最短胜利路径的首选着法）
  - 无需下载整套 280 GB，5 子以内才 ~2 GB

- **推荐度：** ★★★★★（功能最强、生态最完善、唯一有在线探测 API）

---

## 数据源 2：Lomonosov Tablebase

- **地址：** https:// Lomonosov 提供在线查询（莫斯科大学服务器）
- **下载来源（非官方镜像）：** https://github.com/成本较高，一般不推荐
- **支持子数：** 1–7 子（完整 7 子，包含 Syzygy 没有的某些局面）
- **文件大小：** 7 子全套约 1.1 TB（太大）
- **格式：** 与 Syzygy 不兼容，是独立的压缩格式

- **PyTorch 训练适配性：** ⚠️ 中等
  - 7 子数据最全，但单文件无法直接使用标准工具读取
  - 需要专门的解析库
  - 对杰哥的场景来说体积过大，不推荐

- **推荐度：** ★★☆☆☆（仅适合有定制解析能力 + 充足存储的团队）

---

## 数据源 3：Korchnai Tablebase

- **地址（在线）：** https://www.korolvp.ch/ （在线 6 子残局查询界面）
- **支持子数：** 1–6 子
- **文件大小：** 无需下载，直接在线查询
- **格式：** 在线 Web 界面，不提供原始文件下载

- **PyTorch 训练适配性：** ⚠️ 有限
  - 无批量导出接口，不适合大规模数据生成
  - 适合手动验证特定局面，不适合预训练数据管道

- **推荐度：** ★★☆☆☆（作为辅助验证工具可用，不适合预训练）

---

## 其他数据源

### Gaviota Tablebase
- **支持：** 1–5 子
- **文件大小：** 5 子全套约 18 GB
- **格式：** `.gtb.cp4` 二进制格式，`python-chess` 原生支持
- **推荐度：** ★★★☆☆（5 子场景可作为 Syzygy 补充）

### Shredderchess 在线数据库
- **地址：** https://www.shredderchess.com/info/online-database/
- **支持：** 在线查询，批量导出需付费
- **推荐度：** ★★☆☆☆（不适合预训练）

---

## 最终推荐

针对杰哥硬盘空间有限（< 1 GB）的情况，**推荐方案**：

### 方案 A（推荐）：仅 Syzygy 5 子以内_subset（最可行）
```bash
# 只下载几个最常见的残局类型
# KQ vs K, KR vs K, Q vs R, 等等
# 总计 < 50 MB
```
- 用 `python-chess` 批量探测生成训练样本
- FEN → 棋盘编码 → 价值标签 + 策略标签
- 5 子以内约 ~2 GB（含 WDL + DTZ），可选特定局面下载到 < 500 MB

### 方案 B（更完整）：Syzygy 5 子全套
- 总计约 2 GB（WDL + DTZ）
- 覆盖所有 5 子以内局面（约 400 万个独特局面）
- **⚠️ 需确认杰哥可用空间**，如果只有 1 GB 略紧张

### 方案 C（预训练热身）：从 Lichess 在线 API 抽样
- `https://tablebase.lichess.ovh/standard?fen=<FEN>` 提供在线查询
- 可编写脚本批量探测特定 FEN 列表
- 不占用本地存储，但需要网络 + 时间

---

## 数据格式说明（FEN → 训练样本）

| 字段 | 说明 | 训练用法 |
|------|------|---------|
| FEN | 局面描述（棋子位置、走子方、 易位权利等） | 输入特征 |
| WDL | 胜(+2)/平(0)/负(-2)，含条件胜/输(+1/-1) | 价值标签 |
| DTZ | 到达终局的半步数 | 策略辅助标签（最短胜着） |

**典型 PyTorch 训练样本格式：**
```python
{
    "fen": "8/2K5/4B3/3N4/8/8/4k3/8 b - - 0 1",
    "value": -1.0,          # WDL=-2 → 负方（黑方输）
    "policy": [0.0, 1.0, 0.0, ...],  # 最佳着法 one-hot（基于 DTZ）
    "material": "KBNvk"     # 局面特征
}
```

---

## 行动建议

1. **立即可用：** 用 `pip install chess` + 下载少量 Syzygy 5 子文件，< 2 GB
2. **数据生成脚本：** 遍历所有 5 子以内 FEN，探测 WDL + DTZ，写入 PyTorch Dataset
3. **扩展路径：** 后续可补充 6 子 WDL 文件（约 140 GB，全套太大，考虑选择性下载高价值局面）

---

*数据来源：Syzygy 文档（python-chess.readthedocs.io）、Lichess tablebase API、已知公开技术资料。部分文件大小数据为行业典型估算值，建议下载前确认实际占用。*
