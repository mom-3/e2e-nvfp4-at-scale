"""Reapply the deployed exclusion rule to the materialized RL train and benchmark files."""

import collections
import json
import sys

import pyarrow.parquet as pq

from fetch import CACHE, ROOT

sys.path.insert(0, str(CACHE / "s1"))
from llm_tokens.chess.puzzle_exclusions import puzzle_keys


def inventory(rows):
    seen = collections.Counter()
    records = []
    for row in rows:
        keys = puzzle_keys(row)
        seen.update(keys)
        records.append(keys)
    counts = {}
    for kind in ("id", "game", "fen"):
        values = [n for (k, _), n in seen.items() if k == kind]
        counts[kind] = dict(
            distinct=len(values),
            occurrences=sum(values),
            duplicated_keys=sum(n > 1 for n in values),
        )
    return records, counts


if __name__ == "__main__":
    data = CACHE / "data"
    benchmark = [
        row
        for f in sorted((data / "benchmark").glob("*.parquet"))
        for row in pq.read_table(f, columns=["extra_info"]).to_pylist()
    ]
    test_keys, test_stats = inventory(benchmark)
    excluded = set().union(*test_keys)
    train_keys, train_stats = inventory(
        pq.read_table(data / "rl-train.parquet", columns=["extra_info"]).to_pylist()
    )
    matches = sum(bool(row & excluded) for row in train_keys)
    out = dict(
        benchmark_rows=len(test_keys),
        train_rows=len(train_keys),
        excluded_train_rows=matches,
        benchmark=test_stats,
        train=train_stats,
    )
    (ROOT / "results/forensics/overlap.json").write_text(json.dumps(out, indent=2) + "\n")
