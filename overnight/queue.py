"""Run two bounded, resumable Spot queues from a persistent local process."""

import argparse
import concurrent.futures
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import tarfile
import threading
import time


LAGS = (0, 4, 16)
LANES = (("bf16", "nvfp4"), ("e4m3", "e4m6"))
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).with_name("worker.sh")
TERMINAL = {"FAILED", "SUSPENDED", "CANCELLED"}
DISAPPEARED = ("not_found", "was not found", "could not be found", "not found", "code=404", "code: 404")
TRANSIENT = ("already_exists", "deadline_exceeded", "unavailable", "resource_exhausted", "429", "502", "503", "504")
REPORT_LOCK = threading.Lock()
STOP = threading.Event()


@dataclasses.dataclass(frozen=True)
class Cell:
    stage: str
    mode: str
    lag: int = 0

    @property
    def key(self):
        return f"{self.mode}/{self.stage}/{self.lag}"

    @property
    def parent(self):
        return {"pretrain": "", "sft": "pretrain", "rl": "sft"}[self.stage]


def cells(lane):
    for mode in LANES[lane]:
        yield Cell("pretrain", mode)
        yield Cell("sft", mode)
        yield from (Cell("rl", mode, lag) for lag in LAGS)


def run_cmd(argv, *, timeout=90, checked=True):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if checked and result.returncode:
        raise RuntimeError(f"{shlex.join(argv[:5])} failed: {result.stderr.strip()}")
    return result


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def bundle(data, state):
    path = state / "bundle.tar.gz"
    if path.exists():
        return path, file_sha(path)
    manifest = json.loads((data / "manifest.json").read_text())
    for name, expected in manifest["payload"].items():
        if file_sha(data / name) != expected:
            raise RuntimeError(f"Payload checksum mismatch: {name}")
    if manifest["pretrain_tokens"] < 192 * 32 * 1024 + 1:
        raise RuntimeError("Pretrain input cannot satisfy the fixed token budget")
    temp = path.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as tar:
        for directory in ("overnight", "llm_tokens"):
            for file in sorted((ROOT / directory).rglob("*.py")):
                tar.add(file, arcname=str(file.relative_to(ROOT)))
        tar.add(SCRIPT, arcname="overnight/worker.sh")
        for name in ["manifest.json", *manifest["payload"]]:
            tar.add(data / name, arcname=f"data/{name}")
    temp.replace(path)
    return path, file_sha(path)


class Spot:
    def __init__(self, args, name, deadline):
        self.args = args
        self.name = name
        self.flags = [f"--project={args.project}", f"--zone={args.zone}", "--quiet"]
        self.deadline = deadline
        self.queued = ["gcloud", "compute", "tpus", "queued-resources"]
        self.vm = ["gcloud", "compute", "tpus", "tpu-vm"]

    def cmd(self, base, verb, *rest, checked=True, timeout=90):
        return run_cmd([*base, verb, self.name, *self.flags, *rest], checked=checked, timeout=timeout)

    def describe(self):
        result = self.cmd(self.queued, "describe", "--format=json", checked=False)
        if result.returncode == 0:
            obj = json.loads(result.stdout)
            spec = obj["tpu"]["nodeSpec"]
            if (len(spec) != 1 or spec[0]["nodeId"] != self.name or
                    spec[0]["node"]["acceleratorType"] != "v6e-4" or "spot" not in obj):
                raise RuntimeError(f"Refusing to manage resource with unexpected spec: {self.name}")
            return obj["state"]["state"]
        if any(token in result.stderr.casefold() for token in DISAPPEARED):
            return None
        raise RuntimeError(result.stderr.strip())

    def ensure(self):
        while not STOP.is_set() and time.time() < self.deadline:
            state = self.describe()
            if state == "ACTIVE":
                return True
            if state in TERMINAL:
                self.delete()
            elif state is None:
                until = dt.datetime.fromtimestamp(self.deadline, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                try:
                    created = self.cmd(self.queued, "create", f"--node-id={self.name}", "--spot",
                                       "--accelerator-type=v6e-4", f"--runtime-version={self.args.runtime_version}",
                                       "--scopes=https://www.googleapis.com/auth/cloud-platform",
                                       f"--valid-until-time={until}", "--async", checked=False)
                except subprocess.TimeoutExpired:
                    print(f"{self.name} create response timed out. Checking the same resource name before retry.", flush=True)
                    STOP.wait(25)
                    continue
                if created.returncode == 0:
                    print(self.name, "Spot capacity requested", flush=True)
                elif any(token in created.stderr.casefold() for token in TRANSIENT):
                    print(self.name, "Spot request retry:", created.stderr.splitlines()[0], flush=True)
                else:
                    raise RuntimeError(created.stderr.strip())
            STOP.wait(25)
        return False

    def delete(self):
        state = self.describe()
        if state is not None and state != "DELETING":
            deleted = self.cmd(self.queued, "delete", "--force", "--async", timeout=90, checked=False)
            if deleted.returncode and not any(token in deleted.stderr.casefold() for token in DISAPPEARED):
                raise RuntimeError(deleted.stderr.strip())
            print(self.name, "cleanup requested", flush=True)

    def run(self, script, log):
        command = [*self.vm, "ssh", self.name, *self.flags, "--worker=0",
                   f"--command={script}", "--ssh-flag=-oBatchMode=yes", "--ssh-flag=-oServerAliveInterval=15",
                   "--ssh-flag=-oServerAliveCountMax=4"]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1, start_new_session=True)
        cancel = threading.Event()

        def signal_ssh(sig):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass

        def watch():
            while not cancel.wait(5):
                if STOP.is_set() or time.time() >= self.deadline:
                    signal_ssh(signal.SIGTERM)
                    if not cancel.wait(10):
                        signal_ssh(signal.SIGKILL)
                    return

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        result = None
        try:
            with log.open("a", buffering=1) as handle:
                for line in proc.stdout:
                    handle.write(f"{self.name} {line}")
                    if line.startswith("RESULT "):
                        result = json.loads(line[len("RESULT "):])
                    if line.strip() == "TPU_READY":
                        print(self.name, "passed four-chip TPU checks", flush=True)
            return proc.wait(), result
        finally:
            cancel.set()
            if proc.poll() is None:
                signal_ssh(signal.SIGKILL)
                proc.wait()


def report(state, report_path, *, record=None):
    with REPORT_LOCK:
        ledger = state / "ledger.jsonl"
        records = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
        if record is not None:
            if any(x["cell"] == record["cell"] for x in records):
                return
            records.append(record)
            temp = ledger.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(row) + "\n" for row in records))
            temp.replace(ledger)
        lines = [
            "# Overnight chess pilot", "",
            "Queue order is BF16 → NVFP4 on slice 1 and E4M3 → optional E4M6 on slice 2.",
            "Each precision gets one pretrain and one SFT run, then GRPO at lags 0, 4 and 16.",
            "FP32 master weights and AdamW, fixed BF16/FP32 backward. NVFP4 and E4M3 use numerical emulation.",
            "GRPO samples bounded thoughts and constrains committed moves to the current board's legal moves.",
            "", "| Slice | Forward | Stage | Lag | Updates | Train reward or mean loss | Eval pass@1 / pass@8 | Completed UTC |",
            "|---:|---|---|---:|---:|---:|---:|---|",
        ]
        for row in records:
            run = row["result"]["run"]
            metrics = row["result"]["metrics"]
            evaluation = list(row["result"].get("evaluation", {}).values())
            score = metrics["solved"] / metrics["episodes"] if metrics.get("episodes") else metrics["loss_sum"] / metrics["updates"]
            benchmark = (" / ".join(f"{sum(x[k] for x in evaluation) / len(evaluation):.3f}"
                                    for k in ("pass_at_1", "pass_at_8")) if evaluation else "—")
            lines.append(f'| {row["lane"]} | {run["mode"]} | {run["stage"]} | {run["lag"]} | '
                         f'{metrics["updates"]} | {score:.5f} | {benchmark} | {row["utc"]} |')
        lines += ["", f"Raw metrics and worker logs are in `{state}`.", ""]
        temp = report_path.with_suffix(".tmp")
        temp.write_text("\n".join(lines))
        temp.replace(report_path)


def cell_script(cell, blob, sha, run_uri, steps):
    args = [blob, sha, cell.stage, cell.mode, str(cell.lag), str(steps[cell.stage]), run_uri, cell.parent]
    return "bash -s -- " + shlex.join(args) + " <<'NEON_WORKER'\n" + SCRIPT.read_text() + "\nNEON_WORKER"


def check_result(result, cell, sha, steps):
    actual = result["run"]
    expected = {"mode": cell.mode, "stage": cell.stage, "lag": cell.lag, "code": sha,
                "backend": "xla", "steps": steps[cell.stage], "tiny": False}
    if any(actual[k] != value for k, value in expected.items()) or result["metrics"]["updates"] != steps[cell.stage]:
        raise RuntimeError(f"Result failed verification: {actual}")


def lane(args, index, state, blob, sha, uri, deadline):
    spot = Spot(args, f"neon-chess-{args.session}-{index + 1}", deadline)
    steps = {"pretrain": 192, "sft": 256, "rl": 48}
    log = state / f"slice-{index + 1}.log"
    report_path = ROOT / "docs/experiments/overnight-results.md"
    try:
        for cell in cells(index):
            if STOP.is_set() or time.time() >= deadline:
                break
            if cell.mode == "e4m6" and cell.stage == "pretrain" and deadline - time.time() < 2 * 3600:
                print(spot.name, "optional E4M6 skipped with less than two hours remaining", flush=True)
                break
            print(spot.name, "starting", cell.key, flush=True)
            failures = 0
            while spot.ensure():
                code, result = spot.run(cell_script(cell, blob, sha, uri, steps), log)
                if code == 0 and result is not None:
                    check_result(result, cell, sha, steps)
                    report(state, report_path, record={"cell": cell.key, "lane": index + 1, "result": result,
                                                       "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")})
                    print(spot.name, "completed", cell.key, flush=True)
                    break
                status = spot.describe()
                if status != "ACTIVE":
                    failures = 0
                    print(spot.name, "interrupted with cloud state", status, flush=True)
                else:
                    failures += 1
                    if code in (75, 255):
                        STOP.wait(20)
                if failures >= 3:
                    raise RuntimeError(f"{spot.name} {cell.key} failed {failures} times, latest exit {code}. See {log}")
                if STOP.is_set() or time.time() >= deadline:
                    return
            else:
                break
    finally:
        spot.delete()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--zone", required=True)
    parser.add_argument("--runtime-version", default="v6e-ubuntu-2204")
    parser.add_argument("--bucket-prefix", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-z0-9-]{1,24}", args.session) or not 0 < args.hours <= 12:
        parser.error("Session must be a short resource-name suffix and hours must be in (0,12]")
    if not re.fullmatch(r"gs://[a-z0-9._/-]+", args.bucket_prefix):
        parser.error("A durable gs:// prefix is required")
    if not args.execute:
        print(json.dumps([[dataclasses.asdict(c) for c in cells(i)] for i in range(2)], indent=2))
        return
    args.state.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: STOP.set())
    with (ROOT / ".git" / "neon-overnight.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        uri = f"{args.bucket_prefix.rstrip('/')}/{args.session}"
        control_path = args.state / "control.json"
        if control_path.exists():
            control = json.loads(control_path.read_text())
            if (control["project"], control["zone"], control["session"], control["uri"]) != (
                    args.project, args.zone, args.session, uri):
                raise RuntimeError("Controller identity differs from persisted state")
        else:
            control = {"deadline": time.time() + args.hours * 3600, "project": args.project,
                       "zone": args.zone, "session": args.session, "uri": uri}
            control_path.write_text(json.dumps(control))
        deadline = control["deadline"]
        path, sha = bundle(args.data, args.state)
        blob = f"{uri}/bundle-{sha}.tar.gz"
        existing = run_cmd(["gcloud", "compute", "tpus", "queued-resources", "list",
                            f"--project={args.project}", f"--zone={args.zone}", "--quiet", "--format=value(name)"])
        owned = {f"neon-chess-{args.session}-{i + 1}" for i in range(len(LANES))}
        names = {line.rsplit("/", 1)[-1] for line in existing.stdout.splitlines()}
        if any(name.startswith("neon-chess-") and name not in owned for name in names):
            raise RuntimeError("An earlier Neon queued resource still exists in this zone")
        if time.time() < deadline:
            run_cmd(["gcloud", "storage", "cp", "--quiet", str(path), blob], timeout=400)
        report(args.state, ROOT / "docs/experiments/overnight-results.md")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(lane, args, i, args.state, blob, sha, uri, deadline) for i in range(2)]
            for future in concurrent.futures.as_completed(futures):
                future.result()


if __name__ == "__main__":
    main()
