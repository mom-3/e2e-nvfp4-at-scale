"""Summarize frozen trainer logs and HF segment traces. Standard library only."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import correlation, mean, median, quantiles
import tarfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    def total(key):
        return sum(row.get(key, 0) for row in rows)
    gen = total("timing_s/gen")
    step = total("timing_s/step")
    return dict(n=len(rows), generation_share=gen / step, policy_per_gen_s=total("rollout_corr/policy_tokens") / gen,
                mean_seconds={k[9:]: total(k) / len(rows) for k in rows[0] if k.startswith("timing_s/")},
                gen_p95_s=quantiles([r["timing_s/gen"] for r in rows], n=100, method="inclusive")[94],
                val_s=total("timing_s/testing"), save_s=total("timing_s/save_checkpoint"))


def observations(log, metrics):
    rows = []
    for line in log.read_text().splitlines():
        if "timing_s/gen:" in line:
            fields = {k: float(v) for k, v in re.findall(r"([\w/]+):(-?[\d.]+)(?= |$)", line)}
            assert fields["step"] == len(rows) + 1
            rows.append(fields)
    diag = [json.loads(line) for line in metrics.read_text().splitlines()]
    diag = [r for r in diag if "rollout_corr/kl_k3" in r]
    assert len(rows) == len(diag)
    compact = []
    for a, b in zip(rows, diag, strict=True):
        assert a["step"] == b["step"] and a["rollout_corr/policy_tokens"] == b["rollout_corr/policy_tokens"]
        assert b["actor/learner_version"] - b["actor/behavior_version"] == b["actor/policy_lag"]
        compact.append({**{k: v for k, v in a.items() if k.startswith("timing_s/") or k in
                           ("step", "rollout_corr/policy_tokens", "response_length/max", "prompt_length/max")},
                        **{k: b[k] for k in ("rollout_corr/kl_k3", "actor/policy_lag")}})
    return dict(files={p.name: digest(p) for p in [log, metrics]}, rows=compact)


def trainer(observation):
    rows = observation["rows"]
    ordinary = [r for r in rows if r["step"] > 1 and "timing_s/testing" not in r and "timing_s/save_checkpoint" not in r]
    quartiles = {}
    for key in ("response_length/max", "prompt_length/max"):
        ordered = sorted(ordinary, key=lambda r: r[key])
        n = len(ordered) // 4
        quartiles[key] = [[mean(r[key] for r in g), mean(r["timing_s/gen"] for r in g),
                           sum(r["rollout_corr/policy_tokens"] for r in g) / sum(r["timing_s/gen"] for r in g)]
                          for g in (ordered[:n], ordered[-n:])]
    return dict(files=observation["files"], metrics_rows=len(rows), lower_upper_quartiles=quartiles,
                all=summarize(rows), ordinary=summarize(ordinary), common=summarize([r for r in ordinary if r["step"] <= 19]),
                median_k3=median(r["rollout_corr/kl_k3"] for r in rows),
                by_lag={str(lag): median(r["rollout_corr/kl_k3"] for r in rows if r["actor/policy_lag"] == lag)
                        for lag in (0, 64) if any(r["actor/policy_lag"] == lag for r in rows)})


def traces(archive, phase):
    def read(variant, member):
        return archive.extractfile(f"matched/{variant}/{phase}/{member}").read()
    raw = read("baseline", "segments.jsonl")
    assert raw == read("candidate", "segments.jsonl")
    rows = [json.loads(line) for line in raw.splitlines()]
    groups = defaultdict(list)
    extent = Counter()
    batches = []
    for row in rows:
        batch, width = row["input_shape"]
        b, draws = row["responses"][1]
        assert b == batch
        first = (batch == 128 and width <= 512 if phase == "train" else batch in (88, 176, 256) and width <= 656)
        if first:
            batches.append([])
        batches[-1].append((b, width, draws))
        groups["first" if first else "later"].append((b, width, draws))
        for k in range(width + 1, width + draws):
            extent[(k - 1) // 512] += b * k
    assert len(groups["first"]) == (8 if phase == "train" else 48)
    out = {}
    for name, group in groups.items():
        out[name] = dict(n=len(group), ticks=sum(d for b,w,d in group), slots=sum(b*d for b,w,d in group),
                         median_b=median(b for b,w,d in group), median_w=median(w for b,w,d in group),
                         median_draws=median(d for b,w,d in group), prefill_slots=sum(b*w for b,w,d in group))
    out["cat_read_write_TiB"] = sum(extent.values()) * 2 * 24576 / 2**40
    out["decode_expanded_output_TiB"] = sum(extent.values()) * 2 * 24576 / 2**40
    out["decode_byte_fraction_per_512_keys"] = [extent[i]/sum(extent.values()) for i in range(4)]
    if phase == "train":
        steps = json.loads(read("baseline", "steps.json"))
        out["policy_per_physical_slot"] = sum(s["rollout_corr/policy_tokens"] for s in steps) / sum(out[g]["slots"] for g in groups)
    else:
        base, candidate = (json.loads(read(v, "batches.json")) for v in ("baseline", "candidate"))
        assert len(base) == len(candidate) == len(batches)
        by_first = defaultdict(list)
        observations = []
        for batch, old, new in zip(batches, base, candidate, strict=True):
            rows, _, draws = batch[0]
            if rows == 256:
                by_first["at_cap" if draws == 1024 else "below_cap"].append((old, new))
            observations.append(dict(baseline=old, candidate=new, saved=old-new,
                                     rows=rows, draws=draws,
                                     key_positions=sum(b*(d-1)*(w+d/2) for b,w,d in batch),
                                     ticks=sum(d for b,w,d in batch),
                                     sample_slots=sum(b*d for b,w,d in batch),
                                     prefill_slots=sum(b*w for b,w,d in batch)))
        out["time_correlations"] = {}
        for selection, group in (("all", observations), ("full_first_turn", [
            row for row in observations if row["rows"] == 256 and row["draws"] == 1024
        ])):
            out["time_correlations"][selection] = {
                x: {y: correlation([r[x] for r in group], [r[y] for r in group])
                    for y in ("baseline", "candidate", "saved")}
                for x in ("key_positions", "ticks", "sample_slots", "prefill_slots")
            }
        out["wall_by_first_turn_256_rows"] = {k: dict(n=len(v), baseline=mean(a for a,b in v),
                                                      candidate=mean(b for a,b in v)) for k,v in by_first.items()}
    return out


def windows(path):
    with tarfile.open(path) as archive:
        stream = archive.extractfile("final/candidate/train/memory_windows.jsonl")
        groups = defaultdict(list)
        for row in map(json.loads, stream):
            if row["operation"] == "_generate_hf":
                b, w = row["input_shape"]
                groups["first" if b == 128 and w <= 512 else "later"].append(row["host_elapsed_s"])
        return {k: [len(v), sum(v)] for k,v in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp/q4prog"))
    parser.add_argument("--a05", type=Path)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("results/perf_bitexact_a100/evidence.tar.gz"))
    parser.add_argument("--read-snapshot", type=Path)
    parser.add_argument("--write-snapshot", type=Path)
    args = parser.parse_args()
    if args.read_snapshot:
        with gzip.open(args.read_snapshot, "rt") as f:
            samples = json.load(f)
    else:
        samples = {}
        for arm in ("BF", "B01", "B03", "B02", "A11", "A13"):
            folder = args.root / arm
            samples[arm] = observations(folder / "train.log", folder / "metrics.jsonl")
            samples[arm]["files"].update({p.name: digest(p) for p in folder.glob("*")
                                          if p.name in ("config.yaml", "status.json")})
        if args.a05:
            samples["A05"] = observations(args.a05 / "A05-train.log", args.a05 / "A05-training-metrics.jsonl")
        if args.windows:
            samples["windows"] = windows(args.windows)
        if args.write_snapshot:
            data = json.dumps(samples, separators=(",", ":"), sort_keys=True).encode()
            args.write_snapshot.write_bytes(gzip.compress(data, mtime=0))
    times = samples.pop("windows", None)
    output = {arm: trainer(obs) for arm, obs in samples.items()}
    with tarfile.open(args.archive) as archive:
        output["matched_W4A4"] = {phase: traces(archive, phase) for phase in ("train", "eval")}
    if times:
        output["preliminary_candidate_segment_seconds"] = times
    print(json.dumps(output, indent=2, sort_keys=True))
