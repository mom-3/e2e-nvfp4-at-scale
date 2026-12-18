"""Replay the public CSV summaries with the Python standard library."""
from pathlib import Path
import csv
import statistics

root = Path(__file__).resolve().parents[1] / "results" / "dashboard"

def read(filename):
    with (root / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))

steps = read("rl.csv")
solves = read("paired.csv")
validation = read("validation.csv")
assert len(steps) == 1800
assert len(solves) == len({q["index"] for q in solves}) == 1484
print("run     gen_s  actor_s  total_s  peak_GiB  solved  Pass@8  vocab_diff")
for name in ("BF16", "Mixed", "FP4"):
    rows = [row for row in steps if row["run"] == name]
    assert [int(row["step"]) for row in rows] == list(range(1,601))
    times = [statistics.mean(float(row[k]) for row in rows)
             for k in ("gen_s", "actor_s", "step_s")]
    peak = max(float(row["peak_gib"]) for row in rows)
    assert all(q[name] in ("0","1") for q in solves)
    count = sum(int(q[name]) for q in solves)
    recorded, = [float(row["value"]) for row in validation
                 if row["run"] == name and row["metric"] == "val-chess/overall/pass@8"]
    assert abs(count/len(solves) - recorded) < 1e-10
    diff = sum(int(row["vocab_diff"]) for row in rows)
    print(f"{name:6} {times[0]:6.2f} {times[1]:8.2f} {times[2]:8.2f}"
          f" {peak:9.2f} {count:7} {recorded:7.2%} {diff:11}")

print("\nMetric                         BF16    Mixed      FP4   FP4 minus BF16")
for label, field, aggregate in (
    ("Mean step (s)", "step_s", statistics.mean),
    ("Median step (s)", "step_s", statistics.median),
    ("Responses/s", "step_s", lambda x: 128 / statistics.mean(x)),
    ("Generation (s)", "gen_s", statistics.mean),
    ("Actor update (s)", "actor_s", statistics.mean),
    ("Peak allocated (GiB)", "peak_gib", max),
    ("Pass@8 (%)", None, lambda x: 100 * statistics.mean(x)),
):
    values = []
    for run in ("BF16", "Mixed", "FP4"):
        samples = ([float(r[field]) for r in steps if r["run"] == run]
                   if field else [int(q[run]) for q in solves])
        values.append(aggregate(samples))
    print(f"{label:26}" + "".join(f"{x:9.2f}" for x in values)
          + f"{values[-1]-values[0]:+12.2f}")

# Recompute the quantities displayed alongside the presentation figures.
import json
from collections import Counter

forward = read("forward.csv")
mismatch = [float(r["reward"]) for r in forward if r["run"] == "Mismatch"]
assert len(mismatch) == 600
for run in ("BF16", "Mixed"):
    rewards = [float(r["reward"]) for r in forward if r["run"] == run]
    assert rewards == [float(r["reward"]) for r in steps if r["run"] == run]
tokens = sum(int(r["probe_tokens"]) for r in steps if r["run"] == "Mixed")
print(f"\nMismatch reward, first 10 and last 100: {statistics.mean(mismatch[:10]):.2%}, "
      f"{statistics.mean(mismatch[-100:]):.2%}")
print(f"Mixed token positions: {tokens:,}")
cross = Counter((r["BF16"], r["FP4"]) for r in solves)
print("Both, BF16 only, FP4 only, neither:",
      *(cross[k] for k in (("1","1"), ("1","0"), ("0","1"), ("0","0"))))
loss = {r["run"]: float(r["ce"]) for r in read("pretraining.csv")
        if r["step"] == "1024" and r["phase"] == "val"}
print(f"Validation loss, FP4 vs BF16: {loss['FP4']/loss['BF16']-1:+.2%}")
fit = json.loads((root.parent / "audit3/common_fit_45997_45998.json").read_text())
ratio = fit["pooled_fixed_floor"]["N_eff_over_N"]
print(f"Fitted effective parameter ratio: {ratio:.3f}. Reciprocal: {1/ratio:.2f}x")
