"""Publish auditable GPU health and complete, restartable training checkpoints."""
import argparse
from functools import cached_property
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import tarfile
import time
from threading import Event

if __package__:
    from .arms import ARMS, ROOT, lag
else:
    from arms import ARMS, ROOT, lag

SNAPSHOT_STEPS = (1, 49, 50, 199, 200, 599, 600)


def storage(*args, optional=False):
    result = subprocess.run(["gcloud", "--quiet", "--project=memorylayers", "storage", *map(str, args)],
                            capture_output=True, text=True)
    if result.returncode:
        message = result.stderr.lower()
        denied = any(token in message for token in ("403", "401", "permission denied", "forbidden", "access denied"))
        if optional and not denied and any(t in message for t in ("not found", "404", "no urls matched", "matched no objects")):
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


def recovery_hashes(root, step):
    directory = root / f"global_step_{step}"
    result = {}
    for name in ("actor/learner.pt", "data.pt", "prompt_filter.pt"):
        digest = hashlib.sha256()
        with (directory / name).open("rb") as source:
            for chunk in iter(lambda: source.read(8 << 20), b""):
                digest.update(chunk)
        result[name] = digest.hexdigest()
    return result


class Worker:
    def __init__(self, *, condition=None, canonical=None, policy_lag=None):
        self.arm = os.environ["ARM"]
        self.name = ARMS[self.arm] if condition is None else condition
        self.policy_lag = lag(self.arm) if policy_lag is None else policy_lag
        self.run = Path(os.environ["RUN_DIR"])
        self.canonical = f"{ROOT}/{self.arm}" if canonical is None else canonical
        self.commit = os.environ["CODE_COMMIT"]
        self.remote = f"{self.canonical}/_revisions/{self.commit}"
        self.identity = dict(arm=self.arm, condition=self.name, commit=self.commit, seed=42,
                             instance_id=os.environ["INSTANCE_ID"])

    @cached_property
    def treatment(self):
        from omegaconf import OmegaConf
        from llm_tokens.chess.rl_identity import checkpoint_identity, treatment_sha256
        path = self.run / "config.yaml"
        job = OmegaConf.load(path)
        actual = checkpoint_identity(job.actor_rollout_ref)
        boot = json.loads((self.run / "startup_ok.json").read_text())
        digest = treatment_sha256(actual)
        if (actual["arm"] != self.arm or boot.get("arm") != self.arm or boot.get("treatment_identity") != actual
                or boot.get("treatment_sha256") != digest or boot.get("commit") != self.commit
                or str(boot.get("instance_id")) != self.identity["instance_id"]):
            raise ValueError("Boot identity differs from the configured worker")
        return dict(treatment_identity=actual, treatment_sha256=digest, loss_mode=actual["loss_mode"],
                    backward_precision=actual["backward_precision"],
                    config_sha256=treatment_sha256(OmegaConf.to_container(job, resolve=True)))

    def verify_inner(self, path, step):
        import torch
        from llm_tokens.chess.rl_identity import validate_checkpoint_identity
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(self.run / "config.yaml").actor_rollout_ref
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        actual = validate_checkpoint_identity(state, cfg, expected_step=step)
        if actual != self.treatment["treatment_identity"]:
            raise ValueError("Inner learner policy identity differs from the live treatment")

    def require_receipt(self, receipt):
        for key, value in {**self.treatment, "arm": self.arm, "condition": self.name,
                           "commit": self.commit, "seed": 42}.items():
            if receipt.get(key) != value:
                raise ValueError(f"Resume pointer treatment mismatch: {key}")


    def status(self, gpu_stats, *, gpu_processes=None):
        steps = metric_prefix(self.run, 600)
        row = json.loads(steps[-1]) if steps else {}
        if row:
            version = row["step"] - 1
            age = min(version, self.policy_lag)
            if (row["actor/learner_version"], row["actor/behavior_version"], row["actor/policy_lag"]) != (
                version, version-age, age
            ):
                raise ValueError(f"Unexpected learner/behavior ages at {version}: {row}")
        state = dict(self.identity, **self.treatment, utc=time.time(), last_step=row.get("step", 0),
                     startup_passed=(self.run / "startup_ok.json").exists(), gpu=gpu_stats)
        if gpu_processes is not None:
            state["gpu_processes"] = gpu_processes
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
        if previous:
            self.require_receipt(previous)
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
            self.verify_inner(tmp / directory / "actor/learner.pt", step)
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
            receipt = dict(self.identity, **self.treatment, step=step, slot=slot, generation=generation,
                           bytes=tar.stat().st_size, files=recovery_hashes(tmp, step), snapshots=committed)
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
            self.require_receipt(info)
            slot, generation = info["slot"], info["generation"]
            if (step not in range(50, 601, 50) or slot not in ("resume/slot-0.tar", "resume/slot-1.tar")
                    or not str(generation).isdigit()):
                raise ValueError(f"Invalid resume pointer {info}")
            bundle = tmp / "bundle.tar"
            storage("cp", f"{self.remote}/{slot}#{generation}", bundle)
            if bundle.stat().st_size != info["bytes"]:
                raise ValueError("Checkpoint transfer size mismatch")
            self.install_staged(bundle, tmp, step, expected_hashes=info["files"])
            write_json(self.run / "last_upload.json", info)
            write_json(self.run / "snapshot_receipts.json", info["snapshots"])
            if step == 600:
                storage("cp", self.remote + "/full_eval.progress.pt", self.run / "full_eval.progress.pt", optional=True)

    def install_staged(self, bundle, tmp, step, *, expected_hashes):
        directory = f"global_step_{step}"
        regular = {f"{directory}/actor/learner.pt", f"{directory}/data.pt", f"{directory}/prompt_filter.pt",
                   "metrics.jsonl", "train.log", "latest_checkpointed_iteration.txt"}
        folders = {directory, directory + "/actor"}
        candidate = tmp / "staged"
        candidate.mkdir()
        # No archive entry can alias an outer path. Preserve original nanosecond timestamps for eval resume.
        with tarfile.open(bundle, "r:") as reader:
            files = set()
            for entry in reader:
                if entry.isdir() and entry.name.rstrip("/") in folders:
                    continue
                if not entry.isfile() or entry.name not in regular or entry.name in files:
                    raise ValueError(f"Unexpected entry in resume bundle: {entry.name}")
                files.add(entry.name)
            if files != regular:
                raise ValueError("Resume bundle does not contain the complete training state")
        subprocess.run(["tar", "-xf", bundle, "-C", candidate], check=True)
        if not expected_hashes or recovery_hashes(candidate, step) != expected_hashes:
            raise ValueError("Archived learner or dataloader bytes differ from recovery receipt")
        self.verify_inner(candidate / directory / "actor/learner.pt", step)
        if committed_step(candidate) != step or len(metric_prefix(candidate, step)) != step:
            raise ValueError(f"Checkpoint and metrics disagree for {step}")
        # Publish the marker last. A failed validation above leaves the original run untouched.
        for name in (directory, "metrics.jsonl", "train.log", "latest_checkpointed_iteration.txt"):
            source = candidate / name
            dest = self.run / name
            if dest.exists() and source.is_dir():
                dest.rename(tmp / "previous")
            os.replace(source, dest)

    def finish(self):
        if committed_step(self.run) != 600 or len(metric_prefix(self.run, 600)) != 600:
            raise ValueError("Cannot complete without 600 successful updates")
        data = json.loads((self.run / "full_eval.json").read_text())
        if (
            data["checkpoint_step"],
            data["batch_size"],
            data["seed"],
            data["samples_per_puzzle"],
            data["precision"],
            data["rollout_precision"],
            data["lag"],
        ) != (600, 32, 42, 8, "nvfp4", "nvfp4", self.policy_lag) or not data["metrics"]:
            raise ValueError("Final benchmark identity mismatch")
        for key in ("treatment_identity", "treatment_sha256", "loss_mode", "backward_precision"):
            if data.get(key) != self.treatment[key]:
                raise ValueError(f"Terminal evaluator treatment mismatch: {key}")
        if data.get("attention") != self.treatment["treatment_identity"]["attention"]:
            raise ValueError("Wrong final attention treatment")
        tiers = {"B1", "B2", "B3", "B4", "B5"}
        if set(data.get("per_puzzle", {})) != tiers or set(data.get("benchmark", {})) != tiers:
            raise ValueError("Terminal evidence must contain all five per-puzzle tiers")
        ids = set()
        for tier in sorted(tiers):
            rows = data["per_puzzle"][tier]
            if not rows or len(rows) != data["benchmark"][tier]["puzzles"]:
                raise ValueError(f"Incomplete terminal tier {tier}")
            for entry in rows:
                pid, scores = entry["puzzle_id"], entry["outcomes"]
                if (
                    not isinstance(pid, str)
                    or not pid
                    or pid in ids
                    or len(scores) != 8
                    or any(s not in (0, 1) for s in scores)
                ):
                    raise ValueError(f"Invalid terminal observations in {tier}")
                ids.add(pid)
        self.backup()
        final_pointer = json.loads((self.run / "last_upload.json").read_text())
        self.require_receipt(final_pointer)
        if (
            final_pointer["step"] != 600
            or data.get("learner_sha256") != final_pointer["files"]["actor/learner.pt"]
        ):
            raise ValueError("Final benchmark and published step-600 learner digest disagree")
        snapshot_sizes = self.publish_snapshots(required_step=600)
        for name, expected_size in snapshot_sizes.items():
            result = subprocess.check_output(
                [
                    "gcloud",
                    "--quiet",
                    "--project=memorylayers",
                    "storage",
                    "objects",
                    "describe",
                    f"{self.remote}/forensics/{name}",
                    "--format=value(size)",
                ],
                text=True,
            )
            if int(result.strip()) != expected_size:
                raise RuntimeError(f"Remote master-weight snapshot size mismatch for {name}")
        artifacts = {}
        for name in ("full_eval.json", "metrics.jsonl", "train.log", "config.yaml"):
            file = self.run / name
            artifacts[name] = {
                "bytes": file.stat().st_size,
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            }
            storage("cp", file, self.remote + "/" + name)
            storage("cp", file, self.canonical + "/" + name)
        write_json(
            self.run / "complete.json",
            dict(
                self.identity,
                **self.treatment,
                utc=time.time(),
                steps=600,
                learner_sha256=data["learner_sha256"],
                artifacts=artifacts,
                snapshots=snapshot_sizes,
            ),
        )
        # Canonical receipt follows all root outputs. The controller acts only on the final revision receipt.
        storage("cp", self.run / "complete.json", self.canonical + "/complete.json")
        storage("cp", self.run / "complete.json", self.remote + "/complete.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("restore", "backup", "backups", "heartbeat", "finish"))
    getattr(Worker(), parser.parse_args().action)()
