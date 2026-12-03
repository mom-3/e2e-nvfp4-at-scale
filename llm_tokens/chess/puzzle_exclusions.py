"""Match released train puzzles against a benchmark by ID, game and position."""

import glob
from pathlib import Path
from urllib.parse import urlparse

import chess
import pandas as pd


def position_keys(row, *, raw=False):
    row = row.get("extra_info") or row
    positions = set()
    fen = row.get("FEN") or row.get("fen")
    if isinstance(fen, str) and fen:
        board = chess.Board(fen)
        positions.add(tuple(board.fen().split()[:4]))
        if raw and isinstance(row.get("Moves"), str) and row["Moves"].strip() and not isinstance(row.get("original_FEN"), str):
            board.push_uci(str(row["Moves"]).split()[0])
            positions.add(tuple(board.fen().split()[:4]))
    if isinstance(row.get("original_FEN"), str) and row["original_FEN"]:
        positions.add(tuple(chess.Board(row["original_FEN"]).fen().split()[:4]))
    return positions


def puzzle_keys(row, *, raw=False):
    data = row.get("extra_info") or row
    keys = {("fen", position) for position in position_keys(row, raw=raw)}
    if isinstance(data.get("PuzzleId"), str) and data["PuzzleId"]:
        keys.add(("id", str(data["PuzzleId"])))
    if isinstance(data.get("GameUrl"), str) and data["GameUrl"]:
        path = urlparse(data["GameUrl"]).path.strip("/").split("/")
        if path and path[0]:
            keys.add(("game", path[0]))
    return keys


def read_puzzles(patterns):
    if isinstance(patterns, (str, Path)):
        patterns = [str(patterns)]
    for pattern in patterns:
        filenames = sorted(glob.glob(str(pattern)))
        if not filenames:
            raise FileNotFoundError(f"No puzzle files match {pattern}")
        for filename in filenames:
            path = Path(filename)
            if path.suffix == ".csv":
                frame = pd.read_csv(path)
            elif path.suffix == ".parquet":
                frame = pd.read_parquet(path)
            else:
                raise ValueError(f"Unknown puzzle format: {path}")
            yield from frame.to_dict("records")


def benchmark_keys(patterns):
    keys = set()
    for row in read_puzzles(patterns):
        keys.update(puzzle_keys(row, raw=not bool(row.get("extra_info"))))
    if not keys:
        raise ValueError("No keys found in benchmark")
    return keys
