"""Extract the fixed validation examples and compare observed first moves across learner versions.

Stage 2 console logs are under GCS neon-chess-h100-50m/20261209/stage2-async-lag/<run>/train.log.
Lag-zero uses the Stage 1 log beside its terminal evaluation. The optional legacy directory holds
twelve older GCS receipts named {grpo-160,grpo-long-160}_{bf16,nvfp4}_{sft,0,64}.json.
"""

import argparse
import ast
import csv
import hashlib
import json
import re
import subprocess
import tarfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from time import gmtime, strftime

ROOT = Path(__file__).resolve().parents[2]
LAGS = [0, 2, 4, 8, 16, 32, 64]


def dump(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_panel(path):
    """Keep only scheduled evaluations on the terminal lineage, following restart step records."""
    result, pending = {}, []
    key = None
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("[prompt] "):
                key = hashlib.sha256(
                    line.removeprefix("[prompt] ").strip().encode()
                ).hexdigest()
            elif line.startswith("[score] "):
                row = ast.literal_eval(line.removeprefix("[score] "))
                assert key and row["data_source"] in ("test_B3", "test_B4")
                pending.append(
                    {
                        "prompt_sha256": key,
                        "tier": row["data_source"][5:],
                        "target": row["target_moves"],
                        "moves": row["extracted_moves"],
                        "first_correct": int(row["first_move_score"]),
                        "first_legal": int(row["first_move_legality_score"]),
                        "win": int(row["score"]),
                    }
                )
                key = None
            elif match := re.match(r"step:(\d+) ", line):
                step = int(match[1])
                if "training/global_step" not in line:
                    if step == 0:
                        result.clear()
                    else:
                        result = {s: x for s, x in result.items() if s <= step}
                        pending = []
                        continue
                if step <= 600 and "val-core/test_B3/reward" in line:
                    # Some restarts interrupt printing before a complete scored evaluation.
                    # The most recent ten records belong to the ten batches of this evaluation.
                    full = pending[-10:]
                    assert (
                        len(full) == len({row["prompt_sha256"] for row in full}) == 10
                    ), (path, step)
                    assert sum(row["tier"] == "B3" for row in full) == 5
                    result[step] = full
                pending = []
    assert sorted(result) == list(range(0, 601, 50)), path
    return result


def summaries(precision, lag, origin, target):
    groups = defaultdict(list)
    for row in target:
        groups[row["prompt_sha256"]].append(row)
    counts = defaultdict(int)
    for key, rows in groups.items():
        counts["puzzle_versions"] += len(rows)
        for row in rows:
            counts["wins"] += row["win"]
            counts["correct_firsts"] += row["first_correct"]
            counts["legal_firsts"] += row["first_legal"]
        firsts = [r["moves"].split(",")[0] for r in rows]
        counts["distinct_first_legal_summed"] += len(
            {f for f, r in zip(firsts, rows, strict=True) if r["first_legal"]}
        )
        counts["covered_across_versions"] += int(any(r["win"] for r in rows))
        counts["covered_first_across_versions"] += int(
            any(r["first_correct"] for r in rows)
        )
        for a, b in combinations(rows, 2):
            counts["pairs"] += 1
            am, bm = a["moves"].split(",")[0], b["moves"].split(",")[0]
            if a["first_legal"] and b["first_legal"]:
                counts["both_legal"] += 1
                counts["both_legal_same_first"] += int(am == bm)
            if am and bm:
                counts["both_parsed"] += 1
                counts["both_parsed_same_first"] += int(am == bm)
        baseline = origin[key]["moves"].split(",")[0]
        counts["first_agrees_with_SFT_draw"] += sum(
            bool(baseline) and first == baseline for first in firsts
        )
    return {"precision": precision, "lag": lag, **counts}


def legacy_receipts(directory):
    rows = []
    for recipe in ("grpo-160", "grpo-long-160"):
        for precision in ("bf16", "nvfp4"):
            for state in ("sft", "0", "64"):
                raw = (directory / f"{recipe}_{precision}_{state}.json").read_bytes()
                receipt = json.loads(raw)
                assert receipt["samples_per_puzzle"] == 8
                assert receipt["checkpoint_step"] == (0 if state == "sft" else 160)
                metrics = receipt["metrics"]
                wins = covered = 0
                for t in ("B3", "B4"):
                    n = metrics[f"val-chess/{t}/puzzles"]
                    wins += round(8 * n * metrics[f"val-chess/{t}/pass@1"])
                    covered += round(n * metrics[f"val-chess/{t}/pass@8"])
                loc = (
                    f"sft-baseline/{precision}"
                    if state == "sft"
                    else f"{precision}/lag-{state}/seed-42"
                )
                url = f"gs://memorylayers/neon-chess-h100-50m/20261204/{recipe}/{loc}/full_eval.json"
                rows.append(
                    {
                        "recipe": recipe,
                        "precision": precision,
                        "lag": state,
                        "step": receipt["checkpoint_step"],
                        "response_length": receipt.get("response_length"),
                        "batch_size": receipt.get("batch_size"),
                        "b34_wins": wins,
                        "b34_covered": covered,
                        "source": url,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
    return rows


def benchmark_ids(directory, panel):
    """Identify the printed examples from a unique tier and ground-truth sequence."""
    import pyarrow.parquet as pq

    matches = defaultdict(list)
    for tier in ("B3", "B4"):
        [file] = directory.glob(f"test_{tier}*.parquet")
        dataset = pq.read_table(file, columns=["reward_model", "extra_info"])
        for index, row in enumerate(dataset.to_pylist()):
            target = ",".join(ast.literal_eval(row["reward_model"]["ground_truth"]))
            matches[tier, target].append((index, row["extra_info"]["PuzzleId"]))
    rows = []
    for prompt_sha256, tier, target in sorted(panel):
        [(index, puzzle_id)] = matches[tier, target]
        rows.append(
            {
                "puzzle_id": puzzle_id,
                "tier": tier,
                "benchmark_row_zero_based": index,
                "prompt_sha256": prompt_sha256,
                "target": target,
            }
        )
    return rows


def source_inventory(archives):
    """Check current object names, all grid SFT archive members, and the W&B SFT table."""
    import wandb

    base = "gs://memorylayers/neon-chess-h100-50m/"
    account = "tpu-runner@memory-layers.iam.gserviceaccount.com"
    listing = subprocess.check_output(
        ["/snap/bin/gcloud", "storage", "ls", base + "**", "--account=" + account],
        text=True,
    )
    urls = sorted(listing.splitlines())
    matching = [
        u for u in urls if "/20261208/sft/" in u and u.endswith("/sft_final.tar")
    ]
    member_names = Counter()
    for url in matching:
        archive = archives / url.split("/")[-2] / "sft" / "sft_final.tar"
        with tarfile.open(archive, "r:") as stream:
            member_names.update(Path(m.name).name for m in stream if m.isfile())
    project = "johnzhang2366-columbia-university/e2e-nvfp4"
    runs = list(wandb.Api(timeout=45).runs(project, per_page=100))
    [sft] = [r for r in runs if r.name == "sft_18_baselines"]
    [table] = [
        a
        for a in sft.logged_artifacts()
        if "sft_and_rl_summary.table.json" in a.manifest.entries
    ]
    summary = table.get("sft_and_rl_summary")
    return {
        "observed_utc_date": strftime("%Y-%m-%d", gmtime()),
        "gcs_object_query": base + "**",
        "gcs_current_objects": len(urls),
        "sha256_newline_terminated_sorted_urls": hashlib.sha256(
            ("\n".join(urls) + "\n").encode()
        ).hexdigest(),
        "historical_sft_full_evals": [
            u for u in urls if "/sft-baseline/" in u and u.endswith("/full_eval.json")
        ],
        "matching_sft_archives": len(matching),
        "matching_sft_archive_member_basenames": dict(sorted(member_names.items())),
        "stage2_run_object_basenames": dict(
            sorted(
                Counter(
                    u.split("/")[-1]
                    for u in urls
                    if "/stage2-async-lag/" in u and u.count("/") > 6
                ).items()
            )
        ),
        "wandb_project": project,
        "wandb_run_count_by_group": dict(
            sorted(Counter(r.group for r in runs).items())
        ),
        "wandb_sft_run_id": sft.id,
        "wandb_sft_table_columns": summary.columns,
        "wandb_sft_table_rows": len(summary.data),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--console-root", type=Path, default=ROOT / "results/stage2_async_lag"
    )
    parser.add_argument(
        "--stage1-root", type=Path, default=ROOT / "results/stage1_sync_rl"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/forensics/stage2_mechanism"
    )
    parser.add_argument("--legacy-receipts", type=Path)
    parser.add_argument("--benchmark-dir", type=Path)
    parser.add_argument(
        "--audit-sft-archive-root",
        type=Path,
        help="Also inventory GCS, W&B and the local grid SFT archives",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    panel, metrics = [], []
    puzzle_info = set()
    for precision in ("bf16", "nvfp4"):
        for lag in LAGS:
            source = (
                args.console_root / f"50m_{precision}_lag{lag}"
                if lag
                else args.stage1_root / f"50m_9.2B_{precision}"
            )
            by_step = read_panel(source / "train.log")
            origin = {r["prompt_sha256"]: r for r in by_step[0]}
            for step, rows in by_step.items():
                ids = {(r["prompt_sha256"], r["tier"], r["target"]) for r in rows}
                if not puzzle_info:
                    puzzle_info = ids
                assert ids == puzzle_info, (source, step)
                panel += [
                    dict(precision=precision, lag=lag, step=step, **r) for r in rows
                ]
            for lo, hi in [(50, 300), (350, 600), (50, 600)]:
                rows = [
                    row
                    for step, batch in by_step.items()
                    if lo <= step <= hi
                    for row in batch
                ]
                metrics.append(
                    dict(lo=lo, hi=hi, **summaries(precision, lag, origin, rows))
                )
    dump(args.output / "scheduled_prompt_panel.csv", panel)
    dump(args.output / "scheduled_prompt_diversity.csv", metrics)
    if args.audit_sft_archive_root:
        (args.output / "baseline_inventory.json").write_text(
            json.dumps(source_inventory(args.audit_sft_archive_root), indent=2) + "\n"
        )
    if args.benchmark_dir:
        dump(
            args.output / "scheduled_prompt_ids.csv",
            benchmark_ids(args.benchmark_dir, puzzle_info),
        )
    if args.legacy_receipts:
        dump(
            args.output / "historical_baselines.csv",
            legacy_receipts(args.legacy_receipts),
        )


if __name__ == "__main__":
    main()
