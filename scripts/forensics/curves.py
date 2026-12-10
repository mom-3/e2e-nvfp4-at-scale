"""Rebuild all scalar trajectories on the final checkpoint lineage from console + JSONL."""

import json
import sys

import pandas as pd

from fetch import CACHE, ROOT

sys.path.insert(0, str(ROOT / "scripts/pavel_repro"))
from extract import STEP, FIELD, extract

OUT = ROOT / "results/forensics"
OUT.mkdir(parents=True, exist_ok=True)


def variance_bounds(mixed, wins):
    """Unbiased within-group reward variance, averaged over all 16 groups."""
    if mixed == 0:
        assert wins == 0
        return 0.0, 0.0
    assert mixed <= wins <= 7 * mixed
    q, r = divmod(wins, mixed)
    equal = [q] * (mixed - r) + [q + 1] * r
    n7, rem = divmod(wins - mixed, 6)
    extreme = [7] * n7 + ([1 + rem] if rem else [])
    extreme += [1] * (mixed - len(extreme))
    return tuple(sum(k * (8 - k) for k in ks) / (56 * 16) for ks in (extreme, equal))


def history(folder, end):
    steps, val, precise = {}, {}, {}
    for line in (folder / "metrics.jsonl").read_bytes().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        precise[int(row.pop("step"))] = row
    log = folder / "train.log"
    if not log.exists():
        log = CACHE / "stage1" / folder.name / "train.log"
    for m in STEP.finditer(log.read_bytes()):
        s = int(m[1])
        v = {k: float(x) for k, x in FIELD.findall(m[2].decode())}
        if "perf/total_num_tokens" not in v:
            if s == 0:
                steps.clear()
                val.clear()
            else:
                steps = {k: x for k, x in steps.items() if k <= s}
                val = {k: x for k, x in val.items() if k <= s}
                continue
        elif s <= end:
            assert s == len(steps) + 1, (folder, s)
            none, all_ = [
                round(v["training/ref_solve_" + a + "_ratio"] * 16) for a in ("none", "all")
            ]
            mixed = 16 - none - all_
            v["zero_group"] = (none + all_) / 16
            wins = round(v["critic/score/mean"] * 128) - 8 * all_
            v["var_lo"], v["var_hi"] = variance_bounds(mixed, wins)
            steps[s] = v
        if s % 50 == 0 and s <= end:
            val[s] = {k: v[k] for k in v if k.startswith("val-")}
    assert set(steps) == set(range(1, end + 1))
    for s, v in steps.items():
        assert precise[s]["rollout_corr/policy_tokens"] == v["rollout_corr/policy_tokens"], (
            folder,
            s,
        )
        v.update(precise[s])
    return steps, val


def main():
    histories, ends, validations, windows = [], [], [], []
    for stage, path in [(1, ROOT / "results/stage1_sync_rl"), (2, CACHE / "stage2")]:
        for d in sorted(path.iterdir()):
            if not (d / "complete.json").exists():
                continue
            fe = json.loads((d / "full_eval.json").read_bytes())
            end = fe["checkpoint_step"]
            if stage == 1 and (d / "train.log").exists():
                extract(d, fe["precision"])  # independent receipt, versions and token checks
            steps, val = history(d, end)
            df = pd.DataFrame.from_dict(steps, orient="index").rename_axis("step").reset_index()
            df.insert(0, "stage", stage)
            df.insert(1, "name", d.name)
            histories.append(df)
            for s, row in val.items():
                validations.append(dict(name=d.name, stage=stage, step=s, **row))
            for start in range(0, end, 50):
                subset = df.iloc[start : start + 50]
                windows.append(
                    dict(
                        name=d.name,
                        stage=stage,
                        end_step=start + 50,
                        **subset.drop(columns=["stage", "step"]).mean(numeric_only=True),
                    )
                )
            e = dict(name=d.name, stage=stage, steps=end)
            for k in [1, 8]:
                for tier in ["B1", "B2", "B3", "B4", "B5", "overall"]:
                    e[f"{tier}_p{k}"] = fe["metrics"][f"val-chess/{tier}/pass@{k}"]
                e[f"B34_p{k}"] = (267 * e[f"B3_p{k}"] + 288 * e[f"B4_p{k}"]) / 555
            e["initial_B34"] = (
                sum(
                    round(val[0][f"val-core/test_{t}/reward/mean@1"] * n)
                    for t, n in (("B3", 267), ("B4", 287))
                )
                / 554
            )
            ends.append(e)
    combined = pd.concat(histories, ignore_index=True)
    combined.to_pickle(CACHE / "histories.pkl")
    combined.to_csv(
        OUT / "step_metrics.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    for data, name in [(ends, "endpoints"), (validations, "online"), (windows, "windows")]:
        pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
