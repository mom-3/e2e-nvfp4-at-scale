"""Build a pinned, split-disjoint pilot payload from the released chess data."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import urllib.request

import chess
import chess.engine
import chess.pgn
import numpy as np
import pyarrow.parquet as pq

from llm_tokens.chess.lan_tokenizer import LanTokenizer
from llm_tokens.chess.lan_tokenizer_sft import LanTokenizerSFT


CORPUS = "pretrain_v1_54B/resolve/81064f21579377904e99259e07c2bd40ffc54805"
POOLS = "chess_puzzle_training_datasets/resolve/fee1968d069cdc7f1a79d96654982dbe9384638c"
BENCH = "chess_puzzle_benchmark/resolve/56ca4a68faf0eac0a2963d0ca4382a079ef35458"
CONFIG = {"include_move_numbers": False, "include_black_tripledots": False, "include_env_tokens": True}
TOKENIZER = LanTokenizerSFT(CONFIG)
VOCAB = TOKENIZER.get_vocab()
MOVE = re.compile(r"^[KQRBNP]([a-h][1-8])x?([a-h][1-8])(?:=([QRBN]))?[+#]?$")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(directory, remote):
    path = directory / remote.rsplit("/", 1)[-1]
    if path.exists():
        return path
    tail = path.with_suffix(".partial")
    for attempt in range(3):
        try:
            url = f"https://huggingface.co/datasets/pavelslab-nyu/{remote}?download=true"
            with urllib.request.urlopen(url, timeout=30) as response, tail.open("wb") as output:
                shutil.copyfileobj(response, output)
            tail.replace(path)
            return path
        except OSError:
            if attempt == 2:
                raise


def board_key(board):
    return board._transposition_key()


def game_key(url):
    return url.split("#", 1)[0].split("/")[3]


def replay_start(pgn):
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None or game.errors:
        raise ValueError("Invalid puzzle PGN")
    return game.end().board()


def eligible(row, excluded):
    board = chess.Board(row["FEN"])
    ply = row["Moves"].split()
    if len(ply) < 2 or len(ply) % 2:
        return None
    key_before = board_key(board)
    board.push(board.parse_uci(ply[0]))
    key_after = board_key(board)
    keys = (row["PuzzleId"], game_key(row["GameUrl"]), key_before, key_after)
    if any(key in excluded for key in keys):
        return None
    return keys


def puzzle(row):
    raw = chess.Board(row["FEN"])
    board = replay_start(row["ctx"])
    if board_key(raw) != board_key(board):
        raise ValueError("Puzzle PGN does not match raw FEN")
    ply = row["Moves"].split()
    board.push(board.parse_uci(ply[0]))
    game = chess.pgn.Game.from_board(board)
    pgn = game.accept(chess.pgn.StringExporter(headers=False, comments=False, variations=False))
    tokens = TOKENIZER.encode(pgn)[:-1]
    replay = board.copy()
    for move in ply[1:]:
        replay.push(replay.parse_uci(move))
    return {"id": row["PuzzleId"], "fen": board.fen(), "prompt": tokens, "line": ply[1:]}


def move_ids(board, move):
    san = board.san(move)
    suffix = san[-1] if san.endswith(("+", "#")) else ""
    if board.is_castling(move):
        codes = [san.rstrip("+#")]
    else:
        piece = board.piece_at(move.from_square)
        codes = [piece.symbol().upper(), chess.square_name(move.from_square)]
        if board.is_capture(move):
            codes.append("x")
        codes.append(chess.square_name(move.to_square))
        if move.promotion:
            codes += ["=", chess.piece_symbol(move.promotion).upper()]
    if suffix:
        codes.append(suffix)
    return [VOCAB[code] for code in codes]


def trace(item, engine):
    board = chess.Board(item["fen"])
    tokens = list(item["prompt"])
    supervised = [False] * len(tokens)
    for ply, uci in enumerate(item["line"]):
        move = board.parse_uci(uci)
        target = move_ids(board, move)
        if ply % 2 == 0:
            pv = engine.analyse(board, chess.engine.Limit(nodes=256))["pv"][:3]
            view = board.copy()
            thought = []
            for suggestion in pv:
                thought.extend(move_ids(view, suggestion))
                view.push(suggestion)
            added = [VOCAB["<T>"]] + thought + [VOCAB["</T>"]] + target + [VOCAB["<call_env>"]]
            target = added
        tokens.extend(target)
        supervised.extend([ply % 2 == 0] * len(target))
        board.push(move)
    tokens.append(VOCAB["<eos>"])
    supervised.append(True)
    return tokens, supervised


def select_puzzles(files, benchmark, sft_count, rl_count):
    excluded = set()
    evaluation = []
    for path in benchmark:
        for row in pq.read_table(path).to_pylist():
            extra = row["extra_info"]
            excluded.update((extra["PuzzleId"], game_key(extra["GameUrl"])))
            excluded.update(board_key(chess.Board(extra[field])) for field in ("FEN", "original_FEN"))
            prompt = row["prompt"]
            if not isinstance(prompt, str):
                prompt = prompt[0]["content"]
            pgn = prompt.removesuffix("<T>").strip()
            if board_key(replay_start(pgn)) != board_key(chess.Board(extra["FEN"])):
                raise ValueError("Invalid benchmark solve position")
            evaluation.append({
                "id": extra["PuzzleId"], "fen": extra["FEN"], "prompt": TOKENIZER.encode(pgn)[:-1],
                "line": extra["Moves"].split()[1:], "tier": path.stem[-2:],
            })
    pools = []
    for path, source, count in zip(files, ("existing_sft", "existing_rl"), (sft_count, rl_count)):
        with path.open() as handle:
            candidates = [r for r in csv.DictReader(handle) if r["_source"] == source]
        candidates.sort(key=lambda r: hashlib.sha256(r["PuzzleId"].encode()).digest())
        picked = []
        length_counts = {True: 0, False: 0}
        for row in candidates:
            single_move = len(row["Moves"].split()) == 2
            limit = count // 2 if single_move else count - count // 2
            if source == "existing_rl" and length_counts[single_move] >= limit:
                continue
            keys = eligible(row, excluded)
            if keys is None:
                continue
            item = puzzle(row)
            if len(item["prompt"]) > 288 or len(item["line"]) > 7:
                continue
            excluded.update(keys)
            picked.append(item)
            length_counts[single_move] += 1
            if len(picked) == count:
                break
        if len(picked) != count:
            raise RuntimeError(f"Insufficient puzzles for {source}")
        pools.append(picked)
    return (*pools, evaluation, {key for key in excluded if isinstance(key, tuple)})


def interpret_lan(board, text):
    castle = text.rstrip("+#")
    if castle in ("O-O", "O-O-O"):
        return board.parse_san(castle)
    match = MOVE.fullmatch(text)
    if match is None:
        raise ValueError(text)
    start, end, promote = match.groups()
    move = board.parse_uci(start + end + (promote or "").lower())
    if chess.piece_symbol(board.piece_type_at(move.from_square)).upper() != text[0]:
        raise ValueError(text)
    return move


def clean_shard(args):
    path, excluded = args
    ids = np.load(path, allow_pickle=False)
    tok = LanTokenizer(CONFIG)
    starts = np.flatnonzero(ids == 0)
    retained = []
    rejected = 0
    for start, end in zip(starts, [*starts[1:], len(ids)]):
        game = ids[start:end]
        if game[-1] != 1 or 2 in game:
            rejected += 1
            continue
        board = chess.Board()
        try:
            for text in tok.decode(game.tolist()).split():
                board.push(interpret_lan(board, text))
                if board_key(board) in excluded:
                    raise ValueError("held-out position")
        except ValueError:
            rejected += 1
            continue
        retained.append(game.astype(np.uint16))
    print(path.name, len(retained), "retained games,", rejected, "filtered", flush=True)
    return np.concatenate(retained) if retained else np.empty(0, dtype=np.uint16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=12)
    parser.add_argument("--sft-count", type=int, default=2048)
    parser.add_argument("--rl-count", type=int, default=1024)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    benchmark_urls = [f"{BENCH}/think/test_B{i}.parquet" for i in range(1, 6)]
    pool_urls = [f"{POOLS}/sft/sft_dataset.csv", f"{POOLS}/rl/rl_dataset_easy_skewed.csv"]
    dataset, _, revision = CORPUS.split("/")
    url = f"https://huggingface.co/api/datasets/pavelslab-nyu/{dataset}/tree/{revision}/shard_0000?limit=100"
    with urllib.request.urlopen(url, timeout=30) as response:
        shard_paths = [item["path"] for item in json.load(response) if item["path"].endswith(".npy")]
    if len(shard_paths) < args.shards:
        raise ValueError("Requested more shards than are visible in the pinned tree page")
    shard_urls = [f"{CORPUS}/{path}" for path in shard_paths[:args.shards]]
    with ThreadPoolExecutor(max_workers=8) as executor:
        files = list(executor.map(lambda url: fetch(args.cache, url), benchmark_urls + pool_urls + shard_urls))
    sft, rl, evaluation, excluded = select_puzzles(files[5:7], files[:5], args.sft_count, args.rl_count)
    with ProcessPoolExecutor(max_workers=8) as executor:
        cleaned = list(executor.map(clean_shard, ((path, excluded) for path in files[7:])))
    ids = np.concatenate(cleaned)
    if len(ids) < 6_300_000:
        raise RuntimeError(f"Only {len(ids)} clean tokens. Increase --shards.")
    np.save(args.output / "pretrain.npy", ids)
    with chess.engine.SimpleEngine.popen_uci(str(args.stockfish)) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        examples = [trace(item, engine) for item in sft]
    for name, data in (("sft.json", examples), ("rl.json", rl), ("evaluation.json", evaluation)):
        (args.output / name).write_text(json.dumps(data))
    manifest = {
        "stockfish_sha256": digest(args.stockfish), "pretrain_tokens": len(ids),
        "sft_puzzle_ids": [item["id"] for item in sft],
        "sources": {url: digest(path) for url, path in zip(benchmark_urls + pool_urls + shard_urls, files)},
        "payload": {name: digest(args.output / name) for name in ("pretrain.npy", "sft.json", "rl.json", "evaluation.json")},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
