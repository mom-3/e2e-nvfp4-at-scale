"""Preserve one committed Stage 2 checkpoint across deletion of a Spot boot disk."""
import argparse
import fcntl
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

GCLOUD = ["/snap/bin/gcloud", "--quiet", "--project=memorylayers", "storage"]
MARKER = "latest_checkpointed_iteration.txt"
CONFIG = "hydra/.hydra/config.yaml"


def remote(uri):
    result = subprocess.run(GCLOUD + ["objects", "describe", uri, "--format=json(generation,custom_fields,metadata)"],
                            text=True, capture_output=True)
    if result.returncode == 0:
        obj = json.loads(result.stdout)
        fields = obj.get("custom_fields") or obj.get("metadata", {})
        return int(fields["step"]), str(obj["generation"])
    if any(x in result.stderr.lower() for x in ("404", "not found", "matched no objects", "no urls matched")):
        return 0, "0"
    raise RuntimeError(result.stderr)


def fields(step):
    if not (0 < step <= 600 and step % 50 == 0):
        raise ValueError(f"Invalid scheduled checkpoint {step}")
    folder = f"global_step_{step}"
    return [f"{folder}/actor/learner.pt", f"{folder}/data.pt", f"{folder}/prompt_filter.pt",
            CONFIG, "metrics.jsonl", "train.log", MARKER]


def check_rows(text, step, lag):
    lines = text.splitlines(keepends=True)[:step]
    if len(lines) < step or not lines[-1].endswith("\n"):
        return None
    for version, line in enumerate(lines):
        row = json.loads(line)
        if (row["step"], row["actor/learner_version"], row["actor/behavior_version"], row["actor/policy_lag"]) != (
                version + 1, version, max(0, version - lag), min(version, lag)):
            raise ValueError(f"Invalid behavior provenance at learner {version}")
    return "".join(lines)


def pack(run, temp, step, lag):
    metrics = check_rows((run / "metrics.jsonl").read_text(), step, lag)
    if metrics is None:
        return None  # Trainer publishes its checkpoint immediately before its metrics row.
    (temp / "metrics.jsonl").write_text(metrics)
    end = f"step:{step} - ".encode()
    with (run / "train.log").open("rb") as source, (temp / "train.log").open("wb") as target:
        for line in source:
            target.write(line)
            if line.startswith(end):
                break
        else:
            return None  # tee may still be draining the console output.
    (temp / MARKER).write_text(str(step))
    archive = temp / "checkpoint.tar"
    with tarfile.open(archive, "w") as out:
        for name in fields(step):
            item = temp / name if name in (MARKER, "metrics.jsonl", "train.log") else run / name
            out.add(item, arcname=name, recursive=False)
    return archive


def save(run, uri, lag):
    if not (run / MARKER).is_file():
        return
    step = int((run / MARKER).read_text())
    receipt = run / ".spot_uploaded_step"
    if receipt.exists() and int(receipt.read_text()) >= step:
        return
    previous, generation = remote(uri)
    if previous >= step:
        receipt.write_text(str(previous))
        return
    with tempfile.TemporaryDirectory(dir=run.parent) as staging:
        archive = pack(run, Path(staging), step, lag)
        if archive is None:
            return
        # Composite uploads apply the destination generation precondition to new components.
        env = {**os.environ, "CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED": "false"}
        subprocess.run(GCLOUD + ["cp", f"--if-generation-match={generation}",
                                 f"--custom-metadata=step={step}", str(archive), uri], check=True, env=env)
        print(f"Published Spot checkpoint {step}", flush=True)
        receipt.write_text(str(step))


def restore(run, uri, lag):
    step, generation = remote(uri)
    if not step:
        return
    with tempfile.TemporaryDirectory(dir=run.parent) as staging:
        temp = Path(staging)
        archive = temp / "checkpoint.tar"
        subprocess.run(GCLOUD + ["cp", f"{uri}#{generation}", str(archive)], check=True)
        with tarfile.open(archive) as inp:
            members = inp.getmembers()
            if [m.name for m in members] != fields(step) or not all(m.isfile() and m.size > 0 for m in members):
                raise ValueError("Unexpected recovery archive contents")
            inp.extractall(temp, members=members)
        if int((temp / MARKER).read_text()) != step or check_rows((temp / "metrics.jsonl").read_text(), step, lag) is None:
            raise ValueError("Checkpoint and metrics disagree")
        for name in fields(step):  # Commit the marker last.
            target = run / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (temp / name).replace(target)
        (run / ".spot_uploaded_step").write_text(str(step))
        print(f"Restored Spot checkpoint {step}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("save", "restore"))
    parser.add_argument("run", type=Path)
    parser.add_argument("uri")
    parser.add_argument("lag", type=int, choices=(0, 64))
    args = parser.parse_args()
    with (args.run / ".spot_archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (save if args.action == "save" else restore)(args.run, args.uri, args.lag)
