"""Recount Appendix D nonpadding SFT input tokens from the shared-cot-long tar."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile

from extract import ROOT, OUT, write_csv

sys.path.insert(0, str(ROOT))
from llm_tokens.chess.lan_tokenizer_sft import LanTokenizerSFT


def count(job):
    path, shard = job
    tok = LanTokenizerSFT(
        dict(
            include_env_tokens=True,
            include_move_numbers=False,
            include_black_tripledots=False,
            keep_result=False,
        )
    )
    with tarfile.open(path, "r:") as tar:
        raw = tar.extractfile(shard["file"]).read()
    assert hashlib.sha256(raw).hexdigest() == shard["sha256"]
    rows = json.loads(raw)["results"]
    assert len(rows) == shard["emitted_examples"]
    examples = tokens = 0
    for r in rows:
        prompt = r.get("pgn", "").replace("\n", " ").strip()
        trace = r["cot_by_method"]["trajectory_sep"]["cot_format_no_labels"].strip()
        if not prompt or not trace:
            continue
        # SFTDataset strips prompt EOS and response BOS, rejects overlength inputs,
        # then drops the last token to construct shifted input_ids and labels.
        a, b = tok.encode(prompt)[:-1], tok.encode(trace)[1:]
        if b and b[0] != tok.get_vocab()["<T>"] and b[-1] == tok.eos_id():
            b = b[:-1]
        length = len(a) + len(b)
        if length <= 3072:
            examples += 1
            tokens += length - 1
    return dict(
        file=shard["file"], sha256=shard["sha256"], emitted=len(rows), used=examples, input_tokens=tokens
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    args = ap.parse_args()
    with tarfile.open(args.archive, "r:") as tar:
        manifest = json.load(tar.extractfile("cot-long-manifest.json"))
    shards = [v for v in manifest["shards"] if v["split"] == "train"]
    assert len(shards) == 85
    with ProcessPoolExecutor(4) as executor:
        rows = list(executor.map(count, [(args.archive, r) for r in shards]))
    n = sum(r["used"] for r in rows)
    assert 3 * math.ceil(n / 64) == 1572, n
    write_csv(OUT / "sft_token_counts.csv", rows)
    print(n, "examples per epoch,", 3 * sum(r["input_tokens"] for r in rows), "input tokens in 3 epochs")


if __name__ == "__main__":
    main()
