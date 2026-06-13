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
预训练数据加载器 - 接入监督学习数据

支持的数据源:
- Polgar 4462 杀王习题集 (JSON)
- Lichess Puzzle Database (CSV, 588万题)
- Syzygy Tablebase (残局库, 本地文件)

训练数据格式 (与 self_play.py 保持一致):
    {
        'state': np.ndarray,  # [18, 8, 8] 斯坦利表示法
        'policy': np.ndarray,  # [NUM_MOVES] 策略概率分布
        'value': float,       # +1.0/-1.0/0.0 (终局结果)
    }

用法:
    # 加载波尔加习题
    puzzles = load_polgar_puzzles('https://.../problems.json')
    puzzles = load_polgar_puzzles('data/problems.json')  # 本地文件

    # 加载 Lichess 谜题
    puzzles = load_lichess_puzzles('lichess_db_puzzle.csv')

    # 生成训练样本 (用当前网络推理 policy)
    samples = generate_training_samples(puzzles, net, device)
"""
import os
import json
import gzip
import requests
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

from src.chess_types import BoardState, Move, Piece
from src.move_encoding import move_to_index
from src.network_pytorch import ChessNet, board_to_tensor, NUM_MOVES


# =============================================================================
# 数据类型定义
# =============================================================================

@dataclass
class PuzzleSample:
    """战术习题样本 (原始格式)"""
    fen: str              # FEN 局面描述
    moves: List[str]      # UCI 着法序列 (解题步骤)
    rating: int = 0       # 难度评分 (如果有)
    themes: List[str] = field(default_factory=list)  # 战术标签
    color_to_move: str = ""  # "white" / "black"


@dataclass
class EndgameSample:
    """残局库样本"""
    fen: str          # FEN 局面描述
    wdl: int          # Win/Draw/Loss: +1/-1/0
    dtz: int          # Distance to Zero (最佳着法后的半步数)
    best_move: str = ""  # UCI 最佳着法 (如果有)


# =============================================================================
# Polgar 习题加载
# =============================================================================

def load_polgar_puzzles(url_or_path: str, max_puzzles: Optional[int] = None) -> List[PuzzleSample]:
    """
    加载 Polgar 4462 杀王习题集

    支持:
    - 本地 JSON 文件路径
    - GitHub/Gist URL (自动下载)

    数据格式 (joelcato/chess_puzzles2):
        {
            "problemid": 1,
            "first": "White to Move",
            "type": "Mate in One",
            "fen": "3q1rk1/5pbp/5Qp1/8/8/2B5/5PPP/6K1 w - - 0 1",
            "moves": "f6g7"
        }

    Returns:
        List[PuzzleSample]: 加载的习题列表
    """
    puzzles: List[PuzzleSample] = []

    # 判断是 URL 还是本地文件
    if url_or_path.startswith('http://') or url_or_path.startswith('https://'):
        # URL: 尝试下载
        local_path = Path("data") / "polgar_puzzles.json"
        content = _fetch_url(url_or_path, local_path)
    else:
        # 本地文件
        path = Path(url_or_path)
        if not path.exists():
            raise FileNotFoundError(f"Polgar puzzles file not found: {path}")
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()

    data = json.loads(content)

    # 兼容两种格式:
    # A) {"problems": [...]}  (steven-terrana 格式)
    # B) [ {...}, ... ]       (扁平列表)
    # C) {...} 章节嵌套格式    (polgar.json 章节版)

    if isinstance(data, dict):
        if "problems" in data:
            items = data["problems"]
        elif "chapters" in data:
            # 章节嵌套格式: 展开
            items = []
            for chapter in data.get("chapters", []):
                items.extend(chapter.get("problems", []))
        else:
            # 可能是按章节 key 组织的格式
            items = []
            for key, value in data.items():
                if isinstance(value, list):
                    items.extend(value)
                elif isinstance(value, dict) and "problems" in value:
                    items.extend(value["problems"])
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError(f"Unknown Polgar data format: {type(data)}")

    count = 0
    for item in items:
        if max_puzzles is not None and count >= max_puzzles:
            break

        fen = item.get("fen", "")
        if not fen:
            continue

        # 解析着法
        moves_raw = item.get("moves", "")
        if isinstance(moves_raw, str):
            # UCI 格式可能是 "e2e4 e7e5" (空格分隔)
            # 或 "f6-g7" (连字符分隔，Polgar 格式)
            raw_list = moves_raw.strip().split()
            moves = []
            for m in raw_list:
                # 去掉可能的连字符: "f6-g7" -> "f6g7"
                m = m.replace('-', '')
                if len(m) >= 4:
                    moves.append(m)
        elif isinstance(moves_raw, list):
            # [["e2e4", "e7e5"]] 或 ["e2e4", "e7e5"]
            if moves_raw and isinstance(moves_raw[0], list):
                moves_raw = moves_raw[0]
            moves = [str(m).replace('-', '') for m in moves_raw]
        else:
            moves = []

        if not moves:
            continue

        # 解析颜色
        first = item.get("first", "")
        color_to_move = "white" if "white" in first.lower() else "black"

        puzzle = PuzzleSample(
            fen=fen,
            moves=moves,
            rating=item.get("rating", 0),
            themes=[item.get("type", "")],
            color_to_move=color_to_move
        )
        puzzles.append(puzzle)
        count += 1

    return puzzles


# =============================================================================
# Lichess 谜题数据库加载
# =============================================================================

def load_lichess_puzzles(
    path: str,
    max_puzzles: Optional[int] = None,
    min_rating: int = 0,
    max_rating: int = 9999,
    themes_filter: Optional[List[str]] = None,
) -> List[PuzzleSample]:
    """
    加载 Lichess 战术谜题数据库

    数据格式 (CSV):
        PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags

    Args:
        path: CSV 文件路径 (.csv 或 .csv.zst)
        max_puzzles: 最大加载题数 (None = 全部)
        min_rating: 最低评分过滤
        max_rating: 最高评分过滤
        themes_filter: 只保留包含指定标签的题目

    Returns:
        List[PuzzleSample]: 加载的习题列表
    """
    puzzles: List[PuzzleSample] = []

    # 处理压缩文件
    if path.endswith('.zst'):
        import zstandard as zstd
        opener = lambda: open(path, 'rb')
    else:
        opener = lambda: open(path, 'r', encoding='utf-8', errors='replace')

    # 检测文件是否存在
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Lichess puzzle file not found: {path}")

    count = 0
    with opener() as f:
        if path.endswith('.zst'):
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(f) as reader:
                # 用 TextIOWrapper 包装，否则 stream_reader 不支持 readline()
                import io as _io
                text_reader = _io.TextIOWrapper(reader, encoding='utf-8', errors='replace')
                # 跳过标题行
                header = text_reader.readline()
                while True:
                    line = text_reader.readline()
                    if not line:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    puzzle = _parse_lichess_line(line)
                    if puzzle is None:
                        continue
                    # 评分过滤
                    if not (min_rating <= puzzle.rating <= max_rating):
                        continue
                    # 标签过滤
                    if themes_filter:
                        if not any(t in puzzle.themes for t in themes_filter):
                            continue
                    puzzles.append(puzzle)
                    count += 1
                    if max_puzzles is not None and count >= max_puzzles:
                        break
        else:
            # 普通 CSV
            lines = f.readlines()
            if not lines:
                return puzzles
            # 跳过标题行
            for line in lines[1:]:
                line = line.strip()
                if not line:
                    continue
                puzzle = _parse_lichess_line(line)
                if puzzle is None:
                    continue
                if not (min_rating <= puzzle.rating <= max_rating):
                    continue
                if themes_filter:
                    if not any(t in puzzle.themes for t in themes_filter):
                        continue
                puzzles.append(puzzle)
                count += 1
                if max_puzzles is not None and count >= max_puzzles:
                    break

    return puzzles


def _parse_lichess_line(line: str) -> Optional[PuzzleSample]:
    """解析 Lichess CSV 单行"""
    try:
        parts = line.split(',')
        if len(parts) < 4:
            return None

        fen = parts[1]
        moves_str = parts[2]
        rating = int(parts[3]) if parts[3] else 0
        themes_str = parts[7] if len(parts) > 7 else ""
        themes = themes_str.split() if themes_str else []

        moves = moves_str.split()

        # 判断题目前置步的颜色
        # FEN 中的 side_to_move 字段: 'w' or 'b'
        fen_parts = fen.split()
        side = fen_parts[1] if len(fen_parts) > 1 else 'w'
        color_to_move = "white" if side == 'w' else "black"

        return PuzzleSample(
            fen=fen,
            moves=moves,
            rating=rating,
            themes=themes,
            color_to_move=color_to_move
        )
    except (ValueError, IndexError):
        return None


# =============================================================================
# Syzygy 残局库加载
# =============================================================================

def load_syzygy_endgames(
    tablebase_dir: str,
    max_samples: Optional[int] = None,
    max_pieces: int = 6,
) -> List[EndgameSample]:
    """
    加载 Syzygy 残局库

    Syzygy 格式文件 (.rtbw / .rtbz):
    - 每个文件代表特定棋子数量的残局
    - WDL 文件: 胜负平结果
    - DTZ 文件: 距离零步数

    注意: Syzygy 是二进制格式，需要使用 python-chess 或 lczero 自定义解析器。
    这里提供一个简化版: 解析 FEN 文件名和目录结构。

    更完整的实现需要: pip install chess
        import chess
        import chess.syzygy

    Args:
        tablebase_dir: Syzygy .rtbw/.rtbz 文件所在目录
        max_samples: 最大加载样本数
        max_pieces: 最大棋子数 (不含国王，5 表示 K+Qs vs K+Q 等)

    Returns:
        List[EndgameSample]: 加载的残局样本列表
    """
    samples: List[EndgameSample] = []

    tb_dir = Path(tablebase_dir)
    if not tb_dir.exists():
        return samples

    try:
        import chess
        import chess.syzygy
    except ImportError:
        print("Warning: python-chess not installed, Syzygy loading is limited")
        print("  Install with: pip install python-chess")
        return _load_syzygy_from_fen_files(tb_dir, max_samples, max_pieces)

    # 使用 python-chess 读取 Syzygy
    with chess.syzygy.open_tablebase(tb_dir) as tb:
        # 遍历所有可用的残局类型
        for wc in range(1, max_pieces + 1):
            for bc in range(0, wc + 1):
                # 白方 wc 棋子，黑方 bc 棋子
                try:
                    # 获取该残局类型的全部 FEN
                    # SyzygyTablebase 提供了 probe_wdl / probe_dtz
                    # 但不直接提供所有局面列表，需要通过遍历
                    pass
                except Exception:
                    continue

    # 简化: 通过目录中的 .rtbw/.rtbz 文件名推断残局类型
    samples = _load_syzygy_from_fen_files(tb_dir, max_samples, max_pieces)
    return samples


def _load_syzygy_from_fen_files(
    tb_dir: Path,
    max_samples: Optional[int],
    max_pieces: int,
) -> List[EndgameSample]:
    """
    从 Syzygy 文件列表生成样本 (简化版)

    Syzygy 文件命名规则:
        KRvK.rtbw (白方 K+R vs 黑方 K)
        QRRvKB.rtbw (白方 Q+R+R vs 黑方 K+B)
    """
    samples: List[EndgameSample] = []

    rtb_files = list(tb_dir.glob("*.rtbw")) + list(tb_dir.glob("*.rtbz"))
    count = 0

    for rtb_file in rtb_files:
        if max_samples is not None and count >= max_samples:
            break

        # 从文件名解析残局类型 (简化)
        name = rtb_file.stem  # e.g., "KRvK"
        # 不做完整解析，直接添加一个占位样本
        # 完整实现需要解析 Syzygy 二进制格式

    # 返回空列表（完整实现需要 python-chess + syzygy 路径表）
    return samples


# =============================================================================
# 训练样本生成
# =============================================================================

def generate_training_samples(
    puzzle_samples: List[PuzzleSample],
    net: ChessNet,
    device,
    batch_size: int = 256,
    mirror_augment: bool = True,
) -> List[Dict]:
    """
    将习题样本转换为训练格式

    流程:
    1. 解析每个 FEN 局面
    2. 用当前网络推理每个局面，得到 prior policy
    3. 将专家着法转换为 one-hot policy 目标
    4. value = 1.0 (解题成功) 或 0.0 (解题失败)

    Args:
        puzzle_samples: 原始习题列表
        net: 当前神经网络
        device: 计算设备
        batch_size: 批处理大小
        mirror_augment: 是否做镜像数据增强

    Returns:
        List[Dict]: 训练数据，格式同 self_play.generate_self_play_data
            {
                'state': np.ndarray,  # [18, 8, 8]
                'policy': np.ndarray,  # [NUM_MOVES]
                'value': float,
            }
    """
    import torch

    net.eval()
    training_samples: List[Dict] = []

    # 按 batch 处理
    batch_states: List[np.ndarray] = []
    batch_indices: List[Tuple[int, bool]] = []  # (sample_idx, is_mirror)

    for idx, sample in enumerate(puzzle_samples):
        board = BoardState()
        if not board.set_from_fen(sample.fen):
            continue

        state_tensor = board_to_tensor(board).numpy()
        batch_states.append(state_tensor)
        batch_indices.append((idx, False))

        if mirror_augment:
            # 镜像翻转
            from src.game_state import mirror_board_state
            mirrored_board = mirror_board_state(board)
            mirror_tensor = board_to_tensor(mirrored_board).numpy()
            batch_states.append(mirror_tensor)
            batch_indices.append((idx, True))

        # 达到 batch 大小时处理
        if len(batch_states) >= batch_size:
            batch_tensor = torch.from_numpy(np.stack(batch_states)).float().to(device)

            with torch.no_grad():
                policy_logits, _ = net(batch_tensor)

            policies = policy_logits.cpu().numpy()

            # 生成训练样本
            for j, (orig_idx, is_mirror) in enumerate(batch_indices):
                puzzle = puzzle_samples[orig_idx]
                policy_target = np.zeros(NUM_MOVES, dtype=np.float32)

                # 将专家着法转换为 one-hot
                first_move = puzzle.moves[0]
                move_uci = first_move  # e.g., "e2e4"

                # UCI -> Move
                # 注意: 镜像时着法也要镜像
                if is_mirror:
                    from src.game_state import mirror_move
                    # 需要先转换 UCI -> Move
                    # 用 BoardState 的 uci_to_move
                    board_orig = BoardState()
                    board_orig.set_from_fen(puzzle.fen)
                    move = board_orig.uci_to_move(move_uci)
                    if move is not None:
                        move = mirror_move(move)
                else:
                    board_orig = BoardState()
                    board_orig.set_from_fen(puzzle.fen)
                    move = board_orig.uci_to_move(move_uci)

                if move is not None:
                    move_idx = move_to_index(move)
                    if 0 <= move_idx < NUM_MOVES:
                        policy_target[move_idx] = 1.0

                if policy_target.sum() == 0:
                    # 着法编码失败，使用网络预测的 policy
                    policy_target = policies[j]
                else:
                    # 归一化
                    policy_target = policy_target / (policy_target.sum() + 1e-8)

                training_samples.append({
                    'state': batch_states[j],
                    'policy': policy_target,
                    'value': 1.0,  # 专家解题成功 = 正样本
                    'mirror': is_mirror,
                })

            batch_states = []
            batch_indices = []

    # 处理剩余样本
    if batch_states:
        batch_tensor = torch.from_numpy(np.stack(batch_states)).float().to(device)
        with torch.no_grad():
            policy_logits, _ = net(batch_tensor)
        policies = policy_logits.cpu().numpy()

        for j, (orig_idx, is_mirror) in enumerate(batch_indices):
            puzzle = puzzle_samples[orig_idx]
            policy_target = np.zeros(NUM_MOVES, dtype=np.float32)

            first_move = puzzle.moves[0]
            move_uci = first_move

            if is_mirror:
                from src.game_state import mirror_move
                board_orig = BoardState()
                board_orig.set_from_fen(puzzle.fen)
                move = board_orig.uci_to_move(move_uci)
                if move is not None:
                    move = mirror_move(move)
            else:
                board_orig = BoardState()
                board_orig.set_from_fen(puzzle.fen)
                move = board_orig.uci_to_move(move_uci)

            if move is not None:
                move_idx = move_to_index(move)
                if 0 <= move_idx < NUM_MOVES:
                    policy_target[move_idx] = 1.0

            if policy_target.sum() == 0:
                policy_target = policies[j]
            else:
                policy_target = policy_target / (policy_target.sum() + 1e-8)

            training_samples.append({
                'state': batch_states[j],
                'policy': policy_target,
                'value': 1.0,
                'mirror': is_mirror,
            })

    return training_samples


# =============================================================================
# 数据检查 / 自动下载
# =============================================================================

def ensure_puzzle_data(data_dir: str = "data") -> bool:
    """
    检查/下载必要的预训练数据

    优先使用 Polgar 4462 杀王习题集 (1.4MB, 容易获取)

    Returns:
        bool: 数据是否就绪
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    polgar_path = data_path / "polgar_puzzles.json"

    # Polgar JSON 优先
    polgar_urls = [
        "https://raw.githubusercontent.com/joelcato/chess_puzzles2/main/scripts/data/problems.json",
        "https://raw.githubusercontent.com/steven-terrana/chess-puzzles/main/public/problems.json",
    ]

    if polgar_path.exists():
        # 检查文件大小 (至少 10KB)
        if polgar_path.stat().st_size > 10_000:
            print(f"[pretrain_data] Found Polgar puzzles: {polgar_path}")
            return True
        else:
            print(f"[pretrain_data] Polgar file too small, re-downloading...")

    # 尝试下载
    for url in polgar_urls:
        try:
            print(f"[pretrain_data] Trying: {url}")
            content = _fetch_url(url, polgar_path)
            data = json.loads(content)
            # 验证格式
            if isinstance(data, dict) and "problems" in data:
                print(f"[pretrain_data] Downloaded Polgar puzzles: {len(data['problems'])} problems")
                return True
            elif isinstance(data, list) and len(data) > 100:
                print(f"[pretrain_data] Downloaded Polgar puzzles: {len(data)} problems")
                return True
        except Exception as e:
            print(f"[pretrain_data] Failed: {e}")
            continue

    print("[pretrain_data] Warning: No puzzle data available.")
    print("  Manual download:")
    print("    mkdir -p data")
    print("    curl -o data/polgar_puzzles.json \\")
    print("      https://raw.githubusercontent.com/joelcato/chess_puzzles2/main/scripts/data/problems.json")
    return False


def _fetch_url(url: str, dest_path: Path) -> str:
    """
    下载 URL 到本地文件 (支持断点续传)

    Args:
        url: 下载 URL
        dest_path: 目标文件路径

    Returns:
        str: 下载的文件内容
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    headers = {}
    mode = 'wb'

    if dest_path.exists():
        # 断点续传: 检查已有文件大小
        existing_size = dest_path.stat().st_size
        headers['Range'] = f'bytes={existing_size}-'
        mode = 'ab'

    print(f"[pretrain_data] Downloading: {url}")
    print(f"[pretrain_data]   -> {dest_path} (resume={dest_path.exists()})")

    response = requests.get(url, headers=headers, stream=True, timeout=60)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    downloaded = 0

    with open(dest_path, mode) as f:
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)

    return dest_path.read_text(encoding='utf-8', errors='replace')


# =============================================================================
# 统计信息
# =============================================================================

def print_statistics(samples: List[Dict]) -> None:
    """打印训练样本统计信息"""
    if not samples:
        print("[pretrain_data] No samples to analyze")
        return

    total = len(samples)
    mirrored = sum(1 for s in samples if s.get('mirror', False))
    values = [s['value'] for s in samples]

    # Policy 稀疏度
    non_zero_policies = sum(
        1 for s in samples
        if (s['policy'] > 0).sum() > 0
    )

    print(f"[pretrain_data] Statistics:")
    print(f"  Total samples:  {total}")
    print(f"  Mirror samples: {mirrored} ({100*mirrored/total:.1f}%)")
    print(f"  Value=+1.0:      {sum(1 for v in values if v > 0)}")
    print(f"  Value=0.0:      {sum(1 for v in values if v == 0)}")
    print(f"  Value=-1.0:     {sum(1 for v in values if v < 0)}")


# =============================================================================
# PGN 格式人类对局加载
# =============================================================================

import chess
import chess.pgn


def _chess_board_to_state(chess_board: chess.Board):
    """将 python-chess Board 转换为 BoardState"""
    from src.chess_types import BoardState

    board = [[Piece.EMPTY for _ in range(8)] for _ in range(8)]

    for square in chess.SQUARES:
        piece = chess_board.piece_at(square)
        if piece:
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)

            pt = type(piece)
            color = piece.color

            if pt == chess.PAWN:
                p = Piece.W_PAWN if color == chess.WHITE else Piece.B_PAWN
            elif pt == chess.KNIGHT:
                p = Piece.W_KNIGHT if color == chess.WHITE else Piece.B_KNIGHT
            elif pt == chess.BISHOP:
                p = Piece.W_BISHOP if color == chess.WHITE else Piece.B_BISHOP
            elif pt == chess.ROOK:
                p = Piece.W_ROOK if color == chess.WHITE else Piece.B_ROOK
            elif pt == chess.QUEEN:
                p = Piece.W_QUEEN if color == chess.WHITE else Piece.B_QUEEN
            elif pt == chess.KING:
                p = Piece.W_KING if color == chess.WHITE else Piece.B_KING
            else:
                p = Piece.EMPTY

            board[row][col] = p

    castling = [
        chess_board.has_kingside_castling_rights(chess.WHITE),
        chess_board.has_queenside_castling_rights(chess.WHITE),
        chess_board.has_kingside_castling_rights(chess.BLACK),
        chess_board.has_queenside_castling_rights(chess.BLACK),
    ]

    # Convert en passant square to integer (column 0-7, or None)
    # This matches the format expected by board_to_tensor (col % 8)
    pass_sq = chess_board.ep_square
    if pass_sq is not None:
        en_passant_int = chess.square_file(pass_sq)  # 0-7 column
    else:
        en_passant_int = None

    state = BoardState()
    state.board = board
    state.castling_rights = tuple(castling)
    state.en_passant_square = en_passant_int

    return state


def load_pgn_games(pgn_path: str, max_games: int = 10000, max_moves_per_game: int = 20) -> List[Dict]:
    """
    加载 PGN 文件，转换为训练格式

    Args:
        pgn_path: PGN 文件路径
        max_games: 最多加载多少局
        max_moves_per_game: 每局最多取前多少步

    Returns:
        List[Dict]: [{'state': np.ndarray, 'policy': np.ndarray, 'value': float}, ...]
    """
    games = []
    count = 0

    print(f"Loading PGN from {pgn_path}...")

    if not os.path.exists(pgn_path):
        print(f"WARNING: {pgn_path} not found, returning empty list")
        return games

    with open(pgn_path, encoding='utf-8', errors='replace') as f:
        while count < max_games:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            result = game.headers.get('Result', '*')
            if result == '1-0':
                game_value = 1.0
            elif result == '0-1':
                game_value = -1.0
            else:
                game_value = 0.0

            board = chess.Board()
            move_count = 0

            for node in game.mainline():
                if move_count >= max_moves_per_game:
                    break

                move = node.move
                if move is None:
                    continue

                state = _chess_board_to_state(board)
                state_tensor = board_to_tensor(state).numpy()

                # 均匀策略（PGN 没有着法概率）
                policy = np.ones(NUM_MOVES, dtype=np.float32) / NUM_MOVES

                games.append({
                    'state': state_tensor,
                    'policy': policy,
                    'value': game_value
                })

                board.push(move)
                move_count += 1

            count += 1
            if count % 1000 == 0 and count > 0:
                print(f"  Loaded {count} games...")

    print(f"Total: {len(games)} samples from {count} games")
    return games


# =============================================================================
# Lichess Broadcasts PGN 加载
# =============================================================================

import re
import math
import subprocess
import tempfile


# 评估提取正则
_EVAL_PATTERN = re.compile(r'\[%eval ([^\]]+)\]')


def _eval_to_value(eval_str: str) -> float:
    """
    将 Lichess 评估字符串转为 [-1, 1] 局面价值

    Args:
        eval_str: 评估字符串，如 "0.17", "2.35", "-1.05", "#-4", "#4"

    Returns:
        float: 局面价值，+1.0 表示白优，-1.0 表示黑优
    """
    eval_str = eval_str.strip()

    if eval_str.startswith('#'):
        # 杀棋评估: #-N 表示白方 N 步杀，#N 表示黑方 N 步杀
        mate_in = int(eval_str[1:])
        # 步数越少价值越高，最大值 1.0
        # 白方杀棋为正，黑方杀棋为负
        sign = 1.0 if mate_in < 0 else -1.0
        return sign * (1.0 - abs(mate_in) / 100.0)
    else:
        # 兵值评估，100cp ≈ 1兵
        cp = float(eval_str)
        # tanh 压缩到 [-1, 1]，100cp ≈ 0.76
        return math.tanh(cp / 100.0)


def load_broadcast_pgn(
    pgn_path: str,
    max_games: int = 50000,
    min_elo: int = 2000,
    max_moves_per_game: int = 30,
) -> List[Dict]:
    """
    加载 Lichess Broadcasts PGN 数据

    支持压缩格式 (.pgn.zst)，自动检测并流式解压。

    数据格式 (Broadcasts PGN 特有):
    - 内嵌评估: 1. d4 { [%eval 0.17] [%clk 1:30:50] }
    - 评估格式: [%eval 2.35] (白优 2.35 兵), [%eval #-4] (白 4 步杀)
    - 玩家信息: [WhiteElo "2469"], [BlackElo "1885"]
    - 结果: 1-0 (白胜), 0-1 (黑胜), 1/2-1/2 (平局)

    Args:
        pgn_path: PGN 或 .pgn.zst 文件路径（自动检测后缀）
        max_games: 最多加载多少局
        min_elo: 最低 ELO 筛选（只保留 ELO >= min_elo 的对局）
        max_moves_per_game: 每局最多取前多少步

    Returns:
        List[Dict]: 训练样本列表，格式:
            {
                'state': np.ndarray,  # [18, 8, 8] 斯坦利表示法
                'policy': np.ndarray,  # [NUM_MOVES] 均匀分布
                'value': float,       # [-1, 1] 局面评估
                'elo': int,           # 对局平均 ELO
            }
    """
    samples: List[Dict] = []

    path_obj = Path(pgn_path)
    if not path_obj.exists():
        # 尝试加上 .zst 后缀
        zst_path = Path(pgn_path + '.zst')
        if zst_path.exists():
            path_obj = zst_path
        else:
            print(f"[load_broadcast_pgn] File not found: {pgn_path} or {zst_path}")
            return samples

    is_zst = str(path_obj).endswith('.zst')

    print(f"[load_broadcast_pgn] Loading from {path_obj} (zst={is_zst}, max_games={max_games}, min_elo={min_elo})")

    # 打开文件（压缩或普通）
    try:
        import io as _io

        if is_zst:
            # 尝试 zstdcat 或 pzstd
            import shutil as _shutil
            if _shutil.which('zstdcat'):
                zstd_cmd = 'zstdcat'
            elif _shutil.which('pzstd'):
                zstd_cmd = 'pzstd -dc'
            else:
                # 降级到 python 的 zstandard
                try:
                    import zstandard as _zstd
                    print("[load_broadcast_pgn] Using python-zstandard (slower)")
                    with open(path_obj, 'rb') as f:
                        dctx = _zstd.ZstdDecompressor()
                        pgn_io = _io.TextIOWrapper(
                            dctx.stream_reader(f), encoding='utf-8', errors='replace'
                        )
                        _stream_pgn(
                            pgn_io, samples, max_games, min_elo, max_moves_per_game
                        )
                    return samples
                except ImportError:
                    print("[load_broadcast_pgn] ERROR: No zstd decompressor found.")
                    print("  Install: apt install zstd (Linux) or brew install zstd (macOS)")
                    print("  Or: pip install zstandard")
                    return samples

            proc = subprocess.Popen(
                zstd_cmd.split() + [str(path_obj)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            pgn_io = _io.TextIOWrapper(
                proc.stdout, encoding='utf-8', errors='replace'
            )
        else:
            pgn_io = open(path_obj, 'r', encoding='utf-8', errors='replace')

        try:
            _stream_pgn(pgn_io, samples, max_games, min_elo, max_moves_per_game)
        finally:
            # 确保清理资源
            try:
                pgn_io.close()
            except Exception:
                pass
            if is_zst:
                # 终止子进程
                try:
                    proc.terminate()
                except Exception:
                    pass

    except Exception as e:
        print(f"[load_broadcast_pgn] Error: {e}")
        return samples

    print(f"[load_broadcast_pgn] Loaded {len(samples)} samples from {path_obj}")
    return samples


def _stream_pgn(
    pgn_io,
    samples: List[Dict],
    max_games: int,
    min_elo: int,
    max_moves_per_game: int,
) -> None:
    """
    流式解析 PGN，填充 samples 列表

    Args:
        pgn_io: 文件对象（文本模式）
        samples: 输出列表（就地修改）
        max_games: 最多加载多少局
        min_elo: 最低 ELO
        max_moves_per_game: 每局最多取前多少步
    """
    # 用 chess.pgn 解析
    game_count = 0
    sample_count = 0

    while game_count < max_games:
        try:
            game = chess.pgn.read_game(pgn_io)
        except Exception as e:
            # 跳过格式错误的游戏（如 0-0 而非 O-O 的非标准易位记法）
            # chess.pgn.read_game() 读到异常时已消费了部分内容，
            # 下一行即下一个游戏的开头，直接继续即可
            print(f"  [WARN] Skipping game due to parse error: {e}")
            continue
        if game is None:
            break

        # 提取 ELO
        try:
            white_elo_str = game.headers.get('WhiteElo', '0')
            black_elo_str = game.headers.get('BlackElo', '0')
            white_elo = int(white_elo_str) if white_elo_str.isdigit() else 0
            black_elo = int(black_elo_str) if black_elo_str.isdigit() else 0
        except (ValueError, AttributeError):
            white_elo = 0
            black_elo = 0

        # ELO 过滤
        avg_elo = (white_elo + black_elo) // 2
        if avg_elo < min_elo:
            game_count += 1
            continue

        # 提取结果
        result_str = game.headers.get('Result', '*')
        if result_str == '1-0':
            game_value = 1.0
        elif result_str == '0-1':
            game_value = -1.0
        elif result_str == '1/2-1/2':
            game_value = 0.0
        else:
            game_value = 0.0  # 未结束的对局视为平局

        # 遍历每一步，提取评估
        board = chess.Board()
        move_count = 0

        for node in game.mainline():
            if move_count >= max_moves_per_game:
                break

            # 提取当前局面的评估（来自上一个节点的注释）
            eval_value = 0.0
            comment = node.comment if node.comment else ''
            if comment:
                eval_matches = _EVAL_PATTERN.findall(comment)
                if eval_matches:
                    # 取最后一个评估（最新）
                    try:
                        eval_value = _eval_to_value(eval_matches[-1])
                    except (ValueError, IndexError):
                        eval_value = 0.0

            # 生成训练样本（当前局面，走出这步之前的评估）
            state = _chess_board_to_state(board)
            state_tensor = board_to_tensor(state).numpy()

            # One-hot policy from the actual move played in the game
            # (broadcasts don't have move probabilities, but we have the actual move!)
            policy_target = np.zeros(NUM_MOVES, dtype=np.float32)
            move = node.move
            if move is not None:
                uci = move.uci()  # e.g. "e2e4" or "e7e8q"
                board_state = _chess_board_to_state(board)
                chess_move = board_state.uci_to_move(uci)
                if chess_move is not None:
                    move_idx = move_to_index(chess_move)
                    if 0 <= move_idx < NUM_MOVES:
                        policy_target[move_idx] = 1.0

            if policy_target.sum() == 0:
                # Fallback: uniform if move encoding failed
                policy_target = np.ones(NUM_MOVES, dtype=np.float32) / NUM_MOVES
            else:
                policy_target = policy_target / policy_target.sum()

            samples.append({
                'state': state_tensor,
                'policy': policy_target,
                'value': game_value,  # Game outcome (1/0/-1), not eval comment
                'elo': avg_elo,
            })
            sample_count += 1

            # 推进局面
            move = node.move
            if move is None:
                break
            board.push(move)
            move_count += 1

        game_count += 1
        if game_count % 5000 == 0 and game_count > 0:
            print(f"  Processed {game_count} games, {sample_count} samples...")

    print(f"  Finished: {game_count} games, {sample_count} samples")


# ============================================================================
# __main__
# ============================================================================

if __name__ == "__main__":
    import argparse
    import torch

    parser = argparse.ArgumentParser(description="预训练数据加载器")
    parser.add_argument("--data", type=str, default="data/polgar_puzzles.json",
                        help="数据文件路径或 URL")
    parser.add_argument("--max", type=int, default=None,
                        help="最大加载题数")
    parser.add_argument("--test-network", action="store_true",
                        help="用网络推理测试")
    args = parser.parse_args()

    # 测试加载
    print(f"Testing load_polgar_puzzles: {args.data}")
    try:
        puzzles = load_polgar_puzzles(args.data, max_puzzles=args.max or 100)
        print(f"Loaded {len(puzzles)} puzzles")
        if puzzles:
            p = puzzles[0]
            print(f"  First: FEN={p.fen[:60]}..., moves={p.moves[:3]}")
    except Exception as e:
        print(f"Error: {e}")

    # 测试网络推理
    if args.test_network:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\nTesting network inference on device: {device}")
        net = ChessNet().to(device)
        samples = generate_training_samples(puzzles[:10], net, device, batch_size=4)
        print(f"Generated {len(samples)} training samples")
        print_statistics(samples)
