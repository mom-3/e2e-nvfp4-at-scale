"""Compare the two completed phases, preserving separate parity, time and memory gates."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def summary(values):
    values = sorted(values)
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=values[0], maximum=values[-1])


def compare(root, phase):
    sides = [root / name / phase for name in ("baseline", "candidate")]
    if not all((s / "done").is_file() for s in sides):
        raise ValueError(f"Missing completed {phase} phases")
    records = [read(p / "result.json") for p in sides]
    exact = records[0] == records[1]
    memory = []
    for side in sides:
        telemetry = read(side / "memory.json")
        p = read(side / "process.json")
        assert telemetry["status"] == 0 and not telemetry["other_gpu_pids"] and p["pid"] == telemetry["pid"]
        memory.append({**telemetry, "allocated": p["allocated"], "reserved": p["reserved"],
                       "phase_seconds": p["elapsed"], "cpu_segment_trace": p.get("cpu_segment_trace")})
    memory_ok = (memory[1]["accounting_max_bytes"] is not None and
                 max(memory[1][k] for k in ("accounting_max_bytes", "nvml_sampled_bytes", "reserved", "allocated")) < 25*2**30)
    proof = {}
    if phase == "probe":
        proof["cases"] = [dict(case=c["case"], draws=len(c["raw_scores"]), rows=c["rows"], width=c["width"],
                               raw_logit_values=sum(item[1][0]*85 for item in c["raw_scores"]))
                          for c in records[0]]
        for a, b in zip(*records):
            for key in a:
                if a[key] != b.get(key):
                    proof["first_difference"] = [a["case"], key]
                    if key in ("raw_scores", "transformed"):
                        proof["first_different_draw"] = next((i for i, (x,y) in enumerate(zip(a[key], b[key])) if x != y), None)
                    break
            if "first_difference" in proof:
                break
    else:
        logs = [p / "segments.jsonl" for p in sides]
        if all(p.is_file() for p in logs):
            lines = [p.read_bytes().splitlines() for p in logs]
            segment_ok = lines[0] == lines[1] and bool(lines[0])
            proof.update(segment_exact=segment_ok, n_segments=[len(l) for l in lines],
                         trace_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in logs])
            if not segment_ok:
                proof["first_different_segment"] = next((i for i,(a,b) in enumerate(zip(*lines)) if a != b),
                                                        min(len(l) for l in lines))
            exact = exact and segment_ok
        elif not any(p.exists() for p in logs) and all(
            read(p/"command.json").get("capture_segments") == "0" for p in sides
        ):
            proof["segment_exact"] = None  # Uninstrumented timing replay.
        else:
            raise ValueError("Missing or asymmetric segment trace")
        if phase == "train":
            logs = [[json.loads(line) for line in (side/"metrics.jsonl").read_text().splitlines()]
                    for side in sides]
            proof["per_step_metrics_exact"] = logs[0] == logs[1] and bool(logs[0])
            exact = exact and proof["per_step_metrics_exact"]
            proof["checkpoint_fields"] = {key: records[0][key] == records[1].get(key) for key in records[0]}
        else:
            proof["puzzles"] = sum(len(t) for t in records[0]["per_puzzle"].values())
            proof["binary_outcomes"] = proof["puzzles"] * 8
    times = None
    speed_ok = None
    if phase in ("train", "eval"):
        if phase == "train":
            steps = [read(p / "steps.json") for p in sides]
            assert len(steps[0]) == len(steps[1]) and all(len(rows) >= 4 for rows in steps)
            timings = [[r["timing_s/step"] for r in rows[1:-1]] for rows in steps]
            proof["all_step_times"] = [[r["timing_s/step"] for r in rows] for rows in steps]
            proof["step_sample"] = "middle steps (excludes first warm-up and final checkpoint save)"
        else:
            timings = [read(p / "batches.json") for p in sides]
            count = records[0].get("eval_batches", 48)
            assert all(len(x) == count for x in timings)
            proof["complete_terminal_eval"] = count == 48
        times = [summary(values) for values in timings]
        speed_ok = times[1]["mean"] < times[0]["mean"]
    report = dict(phase=phase, exact=exact, memory_gate_passed=memory_ok, faster=speed_ok, times=times,
                  proof=proof, memory=dict(zip(("baseline","candidate"),memory)))
    path = root / f"compare-{phase}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    # Run through parity-preserving but slow/over-budget variants to collect the complete evidence.
    # A parity failure invalidates all downstream checkpoint and throughput comparisons.
    if not exact:
        raise SystemExit(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("phase", choices=("probe","train","eval","all"))
    args = parser.parse_args()
    if args.phase == "all":
        for phase in ("probe", "train", "eval"):
            compare(args.result_root,phase)
        reports = [read(args.result_root / f"compare-{p}.json") for p in ("probe","train","eval")]
        if any(r["proof"].get("segment_exact") is not True for r in reports[1:]):
            raise SystemExit("A full proof requires matching rollout segment and RNG digests")
        if reports[-1]["proof"].get("complete_terminal_eval") is not True:
            raise SystemExit("Full 48-batch terminal eval is required for acceptance")
        if not all(r["exact"] and r["memory_gate_passed"] and r["faster"] is not False for r in reports):
            raise SystemExit(4)
    else:
        compare(args.result_root,args.phase)
