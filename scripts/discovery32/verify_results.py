"""Recompute the public Discovery32 comparison from strict per-puzzle counts."""
import csv
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results/discovery32"
ARMS = ("sft", "lag0", "lag64", "bf16", "A05", "A12")


def pass8(hits):
    return 1 - math.comb(64 - hits, 8) / math.comb(64, 8)


def main():
    panel = json.loads((HERE / "panel.json").read_text())
    ids = [p["id"] for p in panel]
    assert len(set(ids)) == 32
    assert [p["tier"] for p in panel] == ["B3"] * 16 + ["B4"] * 16
    data = json.loads((RESULTS / "coverage.json").read_text())
    with (RESULTS / "comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert tuple(r["arm"] for r in rows) == ARMS
    rates = {}
    solved = {}
    for row in rows:
        arm = row["arm"]
        summary = data[arm]
        assert set(summary["by_puzzle"]) == set(ids)
        hits = [summary["by_puzzle"][i] for i in ids]
        assert all(type(n) is int and 0 <= n <= 64 for n in hits)
        assert sum(hits) == summary["counts"]["exact"]
        assert sum(summary["counts"].values()) == 2048
        rates[arm] = [pass8(n) for n in hits]
        solved[arm] = {i for i, n in zip(ids, hits) if n}
        covered = len(solved[arm])
        assert int(row["covered_of_32"]) == covered
        metrics = (sum(hits) / 2048, sum(rates[arm]) / 32, covered / 32)
        for key, value in zip(("pass1", "pass8", "pass64"), metrics):
            assert math.isclose(value, float(row[key])) and math.isclose(value, summary[key])
        print(arm, f"{metrics[0]:.2%}", f"{metrics[1]:.2%}", f"{covered}/32")

    rng = random.Random(42)
    draws = [rng.choices(range(16), k=16) + rng.choices(range(16, 32), k=16)
             for _ in range(10000)]
    contrasts = {}
    for pair, record in data["paired"].items():
        x, y = pair.split("-to-")
        assert set(record["newly_observed"]) == solved[y] - solved[x]
        assert set(record["no_longer_observed"]) == solved[x] - solved[y]
        assert record["retained"] == len(solved[x] & solved[y])
        delta = [b - a for a, b in zip(rates[x], rates[y])]
        assert math.isclose(sum(delta) / 32, record["pass8_delta"])
        contrasts[pair] = delta
    ppo = contrasts["lag0-to-lag64"]
    tis = contrasts["A05-to-A12"]
    contrasts["TIS2 minus PPO lag effect"] = [t - p for t, p in zip(tis, ppo)]
    for name, delta in contrasts.items():
        samples = sorted(sum(delta[i] for i in draw) / 32 for draw in draws)
        low, high = samples[249], samples[9749]
        if name in data["paired"]:
            expected = data["paired"][name]["paired_bootstrap_95"]
            assert math.isclose(low, expected[0], abs_tol=1e-14)
            assert math.isclose(high, expected[1], abs_tol=1e-14)
        print(f"{name}  {100 * sum(delta) / 32:+.2f} pp  [{100 * low:+.2f}, {100 * high:+.2f}]")


if __name__ == "__main__":
    main()
