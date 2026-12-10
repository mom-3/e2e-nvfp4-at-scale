"""Publish auditable GPU health and complete, restartable training checkpoints."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
from threading import Event

from arms import ARMS, ROOT, lag

SNAPSHOT_STEPS = (1, 49, 50, 199, 200, 599, 600)


def storage(*args, optional=False):
    result = subprocess.run(["gcloud", "--quiet", "--project=memorylayers", "storage", *map(str, args)],
                            capture_output=True, text=True)
    if result.returncode:
        message = result.stderr.lower()
        if optional and any(t in message for t in ("not found", "404", "no urls matched", "matched no objects")):
            return False
        raise RuntimeError(f"storage {args[0]} failed: {result.stderr.strip()}")
    return True


def write_json(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, allow_nan=False) + "\n")
    staged.replace(path)


def committed_step(run):
    marker = run / "latest_checkpointed_iteration.txt"
    if not marker.exists():
        return 0
    step = int(marker.read_text().strip())
    if not 1 <= step <= 600 or step % 50:
        raise ValueError(f"Unexpected checkpoint step {step}")
    return step


def metric_prefix(run, step):
    file = run / "metrics.jsonl"
    lines = []
    if file.exists():
        with file.open() as handle:
            for line in handle:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row["step"] != len(lines) + 1:
                    raise ValueError(f"Nonconsecutive metric at {row['step']}")
                lines.append(line)
                if len(lines) == step:
                    break
    return lines


class Worker:
    def __init__(self):
        self.arm = os.environ["ARM"]
        self.name = ARMS[self.arm]
        self.run = Path(os.environ["RUN_DIR"])
        self.remote = f"{ROOT}/{self.arm}"
        self.commit = os.environ["CODE_COMMIT"]
        self.identity = dict(arm=self.arm, condition=self.name, commit=self.commit, seed=42,
                             instance_id=os.environ["INSTANCE_ID"])

    def status(self, gpu_stats):
        steps = metric_prefix(self.run, 600)
        row = json.loads(steps[-1]) if steps else {}
        if row:
            version = row["step"] - 1
            age = min(version, lag(self.arm))
            if (row["actor/learner_version"], row["actor/behavior_version"], row["actor/policy_lag"]) != (
                version, version-age, age
            ):
                raise ValueError(f"Unexpected learner/behavior ages at {version}: {row}")
        state = dict(self.identity, utc=time.time(), last_step=row.get("step", 0),
                     startup_passed=(self.run / "startup_ok.json").exists(), gpu=gpu_stats)
        write_json(self.run / "status.json", state)
        storage("cp", self.run / "status.json", self.remote + "/status.json")

    def _stop_request(self):
        stop = Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        return stop

    def heartbeat(self):
        stop = self._stop_request()
        last_files = {}
        while not stop.is_set():
            try:
                field = "name,uuid,utilization.gpu,memory.used,memory.total"
                gpu = subprocess.check_output(["nvidia-smi", f"--query-gpu={field}",
                                               "--format=csv,noheader,nounits"], text=True).strip()
                self.status(gpu)
                for filename in ("metrics.jsonl", "train.log", "full_eval.progress.pt"):
                    path = self.run / filename
                    if path.exists() and path.stat().st_size:
                        stamp = path.stat().st_mtime_ns
                        if stamp != last_files.get(filename):
                            storage("cp", path, self.remote + "/" + filename)
                            last_files[filename] = stamp
            except Exception as err:
                print(f"Heartbeat retry: {err}", flush=True)
            stop.wait(25)

    def publish_snapshots(self, *, required_step=0):
        receipt = self.run / "snapshot_receipts.json"
        sizes = json.loads(receipt.read_text()) if receipt.exists() else {}
        for version in SNAPSHOT_STEPS:
            name = f"step_{version}.pt"
            if name in sizes:
                continue
            path = self.run / "forensics" / name
            if path.exists():
                size = path.stat().st_size
                if not size:
                    raise ValueError(f"Empty master-weight snapshot: {path}")
                storage("cp", path, f"{self.remote}/forensics/{name}")
                sizes[name] = size
                write_json(receipt, sizes)
            elif version <= required_step:
                raise RuntimeError(f"Waiting for master-weight snapshot at version {version}")
        return sizes

    def backup(self):
        # A final synchronous publication may overlap the periodic uploader.
        with (self.run / ".checkpoint-upload.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._backup_locked()

    def _backup_locked(self):
        step = committed_step(self.run)
        snapshots = self.publish_snapshots(required_step=step)
        local = self.run / "last_upload.json"
        previous = json.loads(local.read_text()) if local.exists() else {}
        if not step or previous.get("step", 0) >= step:
            return
        lines = metric_prefix(self.run, step)
        if len(lines) < step:
            return  # The trainer publishes the checkpoint marker before its matching metric.
        directory = f"global_step_{step}"
        slot = "resume/slot-1.tar" if previous.get("slot") == "resume/slot-0.tar" else "resume/slot-0.tar"
        with tempfile.TemporaryDirectory(dir=self.run) as temporary:
            tmp = Path(temporary)
            # Hard links keep files alive if the trainer prunes its oldest completed checkpoint.
            shutil.copytree(self.run / directory, tmp / directory, copy_function=os.link)
            for f in ("actor/learner.pt", "data.pt", "prompt_filter.pt"):
                if not (tmp / directory / f).is_file():
                    raise ValueError(f"Incomplete checkpoint {directory}/{f}")
            (tmp / "metrics.jsonl").write_text("".join(lines))
            (tmp / "latest_checkpointed_iteration.txt").write_text(str(step))
            shutil.copyfile(self.run / "train.log", tmp / "train.log")
            tar = tmp / "bundle.tar"
            subprocess.run(["tar", "--format=posix", "-cf", tar, "-C", tmp, directory, "metrics.jsonl",
                            "latest_checkpointed_iteration.txt", "train.log"], check=True)
            storage("cp", tar, f"{self.remote}/{slot}")
            generation = subprocess.check_output(
                ["gcloud", "--quiet", "--project=memorylayers", "storage", "objects", "describe",
                 f"{self.remote}/{slot}", "--format=value(generation)"], text=True
            ).strip()
            if not generation.isdigit():
                raise RuntimeError("Checkpoint upload did not yield a GCS generation")
            # A replacement can replay a different later trajectory after the committed step.
            committed = {f"step_{v}.pt": snapshots[f"step_{v}.pt"] for v in SNAPSHOT_STEPS if v <= step}
            receipt = dict(self.identity, step=step, slot=slot, generation=generation, bytes=tar.stat().st_size,
                           snapshots=committed)
            write_json(tmp / "current.json", receipt)
            storage("cp", tmp / "current.json", self.remote + "/resume/current.json")
            write_json(local, receipt)

    def backups(self):
        stop = self._stop_request()
        while not stop.is_set():
            try:
                self.backup()
            except Exception as err:
                print(f"Checkpoint upload retry: {err}", flush=True)
            stop.wait(25)

    def restore(self):
        # Resume only from the last fully uploaded checkpoint and its matching metric history.
        with tempfile.TemporaryDirectory(dir=self.run) as temporary:
            tmp = Path(temporary)
            if not storage("cp", self.remote + "/resume/current.json", tmp / "current.json", optional=True):
                if committed_step(self.run) or (self.run / "metrics.jsonl").exists():
                    raise RuntimeError("Local training history already exists without a published resume pointer")
                return
            info = json.loads((tmp / "current.json").read_text())
            step = info["step"]
            if (info["arm"], info["condition"], info["commit"], info["seed"]) != (self.arm, self.name, self.commit, 42):
                raise ValueError("Resume pointer belongs to a different experiment")
            slot, generation = info["slot"], info["generation"]
            if (step not in range(50, 601, 50) or slot not in ("resume/slot-0.tar", "resume/slot-1.tar")
                    or not str(generation).isdigit()):
                raise ValueError(f"Invalid resume pointer {info}")
            bundle = tmp / "bundle.tar"
            storage("cp", f"{self.remote}/{slot}#{generation}", bundle)
            if bundle.stat().st_size != info["bytes"]:
                raise ValueError("Checkpoint transfer size mismatch")
            subprocess.run(["tar", "-xf", bundle, "-C", self.run], check=True)
            if committed_step(self.run) != step or len(metric_prefix(self.run, step)) != step:
                raise ValueError(f"Checkpoint and metrics disagree for {step}")
            write_json(self.run / "last_upload.json", info)
            write_json(self.run / "snapshot_receipts.json", info["snapshots"])
            if step == 600:
                storage("cp", self.remote + "/full_eval.progress.pt", self.run / "full_eval.progress.pt", optional=True)

    def finish(self):
        if committed_step(self.run) != 600 or len(metric_prefix(self.run, 600)) != 600:
            raise ValueError("Cannot complete without 600 successful updates")
        data = json.loads((self.run / "full_eval.json").read_text())
        if (data["checkpoint_step"], data["batch_size"], data["seed"], data["samples_per_puzzle"],
            data["precision"], data["rollout_precision"], data["lag"]) != (
                600, 32, 42, 8, "nvfp4", "nvfp4", lag(self.arm)
        ) or not data["metrics"]:
            raise ValueError("Final benchmark identity mismatch")
        self.backup()
        if json.loads((self.run / "last_upload.json").read_text())["step"] != 600:
            raise RuntimeError("Final learner backup not yet published")
        snapshot_sizes = self.publish_snapshots(required_step=600)
        for name, expected_size in snapshot_sizes.items():
            result = subprocess.check_output(
                ["gcloud", "--quiet", "--project=memorylayers", "storage", "objects", "describe",
                 f"{self.remote}/forensics/{name}", "--format=value(size)"], text=True
            )
            if int(result.strip()) != expected_size:
                raise RuntimeError(f"Remote master-weight snapshot size mismatch for {name}")
        artifacts = {}
        for name in ("full_eval.json", "metrics.jsonl", "train.log", "config.yaml"):
            file = self.run / name
            artifacts[name] = {"bytes": file.stat().st_size, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
            storage("cp", file, self.remote + "/" + name)
        write_json(self.run / "complete.json", dict(self.identity, utc=time.time(), steps=600, artifacts=artifacts,
                                                   snapshots=snapshot_sizes))
        storage("cp", self.run / "complete.json", self.remote + "/complete.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("restore", "backup", "backups", "heartbeat", "finish"))
    getattr(Worker(), parser.parse_args().action)()
