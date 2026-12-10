"""Choose one measured decode schedule for all five math arms of a revision."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from arms import ROOT
from worker_state import storage

MATH_ARMS = ("A08", "A09", "A10", "A11", "A13")
SFT_SHA = "980f2d0c0345208b7daad8c9edfef5df99050d5bd6501d9aeb236c0e67b0af81"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def trial(vote, arm, commit):
    if (vote["arm"], vote["commit"], vote["sft_sha256"]) != (arm, commit, SFT_SHA):
        raise ValueError("Wrong benchmark identity")
    if not str(vote["instance_id"]).isdigit() or type(vote["probe"]["fast_ok"]) is not bool:
        raise ValueError("Invalid benchmark result")
    return vote["probe"]["fast_ok"]


def decide(votes, commit):
    """An early rejection permanently retains pilot. Promotion needs five passes."""
    if set(votes) - set(MATH_ARMS):
        raise ValueError("Unexpected math arm")
    passed = {arm: trial(vote, arm, commit) for arm, vote in votes.items()}
    if all(passed.values()) and len(votes) < len(MATH_ARMS):
        return None
    return dict(commit=commit, sft_sha256=SFT_SHA, tiling="bounded" if all(passed.values()) else "pilot",
                votes={arm: digest(vote) for arm, vote in votes.items()})


def read(remote, name, directory):
    target = directory / f"read-{name}.json"
    if storage("cp", f"{remote}/{name}.json", target, optional=True):
        return json.loads(target.read_text())
    return None


def put_once(remote, name, value, directory):
    path = directory / f"new-{name}.json"
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    try:
        storage("cp", "--if-generation-match=0", path, f"{remote}/{name}.json")
    except RuntimeError as exc:
        if not any(s in str(exc).lower() for s in ("precondition", "412", "conditionnotmet")):
            raise


def validate_decision(decision, read_vote, commit):
    evidence = {}
    for arm, checksum in decision["votes"].items():
        if arm not in MATH_ARMS:
            raise ValueError("Invalid vote in shared decision")
        evidence[arm] = read_vote(arm)
        if evidence[arm] is None or digest(evidence[arm]) != checksum:
            raise ValueError("Shared decision evidence changed")
    if decide(evidence, commit) != decision:
        raise ValueError("Inconsistent shared decode schedule")
    return decision["tiling"]


def benchmark(args):
    output = args.work_dir / "decode_parity.json"
    output.unlink(missing_ok=True)
    command = [sys.executable, str(Path(__file__).with_name("check_decode_cuda.py")),
               "--model-dir", str(args.model_dir), "--output", str(output)]
    # A wedged or unavailable candidate cannot promote a numerical change.
    try:
        with (args.work_dir / "probe.log").open("w") as log:
            rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240).returncode
        if rc or not output.exists():
            return {"fast_ok": False, "reason": f"probe exited {rc}, output present={output.exists()}"}
        probe = json.loads(output.read_text())
        if type(probe.get("fast_ok")) is not bool:
            raise ValueError("Missing pass/fail")
        return probe
    except (ValueError, subprocess.TimeoutExpired) as exc:
        return {"fast_ok": False, "reason": str(exc)}


def choose(args):
    commit, arm, directory = args.commit, args.arm, args.work_dir
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Invalid code commit")
    directory.mkdir(parents=True, exist_ok=True)
    remote = f"{ROOT}/_cohort/{commit}/math-gate"
    existing = read(remote, arm, directory)
    if existing is None:
        result = benchmark(args)
        vote = dict(arm=arm, commit=commit, instance_id=os.environ["INSTANCE_ID"],
                    sft_sha256=SFT_SHA, probe=result)
        trial(vote, arm, commit)
        put_once(remote, arm, vote, directory)
        log = directory / "probe.log"
        if log.exists():
            storage("cp", log, f"{remote}/logs/{arm}-{vote['instance_id']}.log")
    else:
        trial(existing, arm, commit)
    votes = {}
    while True:
        decision = read(remote, "decision", directory)
        if decision is not None:
            choice = validate_decision(decision, lambda a: read(remote, a, directory), commit)
            (directory / "decision.json").write_text(json.dumps(decision, sort_keys=True) + "\n")
            return choice
        for candidate in MATH_ARMS:
            if candidate not in votes:
                vote = read(remote, candidate, directory)
                if vote is not None:
                    votes[candidate] = vote
        proposal = decide(votes, commit)
        if proposal is not None:
            put_once(remote, "decision", proposal, directory)
        else:
            time.sleep(12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=MATH_ARMS)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    print(choose(parser.parse_args()), flush=True)
