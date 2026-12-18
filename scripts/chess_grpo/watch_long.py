"""Launch, monitor, verify and clean up the Long-CoT CUDA GRPO sweep."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

import yaml

from metrics import validate_rows


ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
BASE = "gs://memorylayers/neon-chess-h100-50m/20261204"
PREFIX = f"{BASE}/grpo-long-160"
PRIMARY, FALLBACK = "memorylayers", "memory-layers"
FALLBACK_BASE = "gs://memory-layers-training-usc1/neon-chess-h100-50m/20261204"
FALLBACK_PREFIX = f"{FALLBACK_BASE}/grpo-long-160"
ZONES = ("us-central1-a", "us-central1-c", "us-central1-b", "us-central1-f")
LAGS = (0, 2, 4, 8, 16, 32, 64)
GROUPS = {"bf16": LAGS, "e4m3": LAGS, "nvfp4": LAGS, "rollout-nvfp4": (0, 4, 16, 64)}
HELPER_LAGS = {"bf16": (64,), "e4m3": (16, 32, 64), "nvfp4": (16, 32, 64)}
HELPER_NODES = {"bf16-b": (64,), "e4m3-b": (16, 32), "e4m3-c": (64,),
                "nvfp4-b": (16, 32), "nvfp4-c": (64,)}
CUTOVER_LAGS = {"bf16": (0, 2, 4, 8), "e4m3": (0, 2), "nvfp4": (0, 2)}
NODES = {**GROUPS, **HELPER_NODES}
for _group, _delegated in HELPER_LAGS.items():
    NODES[_group] = tuple(lag for lag in GROUPS[_group] if lag not in _delegated)
PUZZLES = {"overall": 1484, "B1": 310, "B2": 299, "B3": 267, "B4": 288, "B5": 320}
CAPACITY_ERRORS = (
    "QUOTA", "RESOURCE_POOL_EXHAUSTED", "ZONE_RESOURCE_POOL_EXHAUSTED", "DOES NOT HAVE ENOUGH RESOURCES",
    "RESOURCE EXHAUSTED", "INSUFFICIENT RESOURCES",
)


def gcloud(*args, timeout=90):
    return subprocess.run(
        ["gcloud", *args, f"--account={ACCOUNT}", "--quiet"],
        capture_output=True, check=True, text=True, timeout=timeout,
    ).stdout


def error_text(error):
    return (getattr(error, "stderr", "") or str(error)).strip()


def objects(pattern, *flags):
    try:
        return set(gcloud("storage", "ls", *flags, pattern).splitlines())
    except subprocess.CalledProcessError as error:
        if "One or more URLs matched no objects" in error.stderr:
            return set()
        raise


def vm_name(node):
    return f"neon-grpo-long-{node}"


def group_for(node):
    return node.rsplit("-", 1)[0] if node in HELPER_NODES else node


def needs_baseline(node):
    return node in HELPER_LAGS


def eval_gate(group):
    return f"{group}/training-verified.json"


def learner(group):
    return "bf16" if group == "rollout-nvfp4" else group


def behavior(group):
    return "nvfp4" if group == "rollout-nvfp4" else group


def input_archive(group):
    return f"{BASE}/{learner(group)}/sft-long.tar"


def read_json(path):
    return json.loads(gcloud("storage", "cat", path))


def read_live_metrics(path):
    for attempt in range(3):
        try:
            return gcloud("storage", "cat", path)
        except subprocess.CalledProcessError as error:
            if "404" not in error.stderr or attempt == 2:
                raise


def verify_eval(data, group, lag):
    expected = (0 if lag is None else 160, learner(group), behavior(group), lag, 42, 8, 32, 1024, 2048)
    fields = ("checkpoint_step", "precision", "rollout_precision", "lag", "seed", "samples_per_puzzle",
              "batch_size", "response_length", "max_model_len")
    actual = tuple(data.get(field) for field in fields)
    if actual != expected:
        raise ValueError(f"{group} lag {lag}: evaluation settings {actual} differ from {expected}")
    for tier, count in PUZZLES.items():
        metrics = data["metrics"]
        prefix = f"val-chess/{tier}"
        if (metrics[f"{prefix}/puzzles"] != count
                or tier != "overall" and data["benchmark"][tier]["puzzles"] != count
                or not 0 <= metrics[f"{prefix}/pass@1"] <= metrics[f"{prefix}/pass@8"] <= 1):
            raise ValueError(f"{group} lag {lag}: invalid benchmark counts or scores for {tier}")


def verify_config(config, group, lag):
    actor = config["actor_rollout_ref"]
    rollout = actor["rollout"]
    data = config["data"]
    trainer = config["trainer"]
    actual = (trainer["total_training_steps"], trainer["test_freq"], trainer["save_freq"],
              data["train_batch_size"], data["val_batch_size"], data["max_response_length"],
              actor["actor"]["ppo_mini_batch_size"], rollout["n"],
              actor["actor"]["ppo_micro_batch_size_per_gpu"], actor["ref"]["log_prob_micro_batch_size_per_gpu"],
              rollout["log_prob_micro_batch_size_per_gpu"], actor["actor"]["optim"]["lr"],
              actor["actor"]["kl_loss_coef"], rollout["response_length"], rollout["max_model_len"],
              actor["model"]["forward_precision"], rollout["forward_precision"] or learner(group),
              rollout["policy_lag"], rollout["seed"])
    expected = (160, 8, 32, 16, 20, 1024, 16, 8, 8, 16, 16, 1e-5, 0.001, 1024, 2048,
                learner(group), behavior(group), lag, 42)
    if actual != expected:
        raise ValueError(f"{group} lag {lag}: archived training settings {actual} differ from {expected}")


class Sweep:
    def __init__(self, args):
        self.args = args
        self.completed = {}
        self.baselines = {}
        self.retry_after = {}
        self.progress = {}
        self.trained = set()
        self.pending_service_start = set()

    def instances(self, project):
        names = "|".join(vm_name(node) for node in NODES)
        rows = json.loads(gcloud("compute", "instances", "list", f"--project={project}",
                                 f"--filter=name~'^({names})$'", "--format=json"))
        for item in rows:
            item["project"] = project
        if len({item["name"] for item in rows}) != len(rows):
            raise ValueError(f"Duplicate Long-CoT VM names in {project}")
        return {item["name"]: item for item in rows}

    def bundle_for(self, node):
        if node in HELPER_NODES:
            return self.args.helper_bundle
        return self.args.primary_bundle if node in HELPER_LAGS else self.args.bundle

    def assert_owned(self, node, vm):
        group = group_for(node)
        metadata = {row["key"]: row.get("value") for row in vm["metadata"]["items"]}
        known_bundles = {self.bundle_for(node)}
        if node in HELPER_LAGS:
            known_bundles.add(self.args.bundle)
        if (vm["scheduling"]["provisioningModel"] != "SPOT" or metadata.get("grpo-prefix") != PREFIX
                or metadata.get("grpo-artifact-precision") != group
                or metadata.get("grpo-node", group) != node or metadata.get("grpo-bundle") not in known_bundles):
            raise ValueError(f"{vm_name(node)} is not attached to this Long-CoT deployment")
        return metadata

    def vm_command(self, node, vm, command, *args):
        self.assert_owned(node, vm)
        return gcloud("compute", "instances", command, vm_name(node), f"--project={vm['project']}",
                      f"--zone={vm['zone'].rsplit('/', 1)[-1]}", *args, timeout=180)

    def launch(self, node):
        group = group_for(node)
        learner_mode = learner(group)
        bundle_uri = self.bundle_for(node)
        startup = self.args.startup if node == "rollout-nvfp4" else self.args.partition_startup
        last_error = ""
        for project in (PRIMARY, FALLBACK):
            extra_metadata = {}
            if project == FALLBACK:
                bundle = f"{FALLBACK_PREFIX}/input/{bundle_uri.rsplit('/', 1)[-1]}"
                source = f"{FALLBACK_BASE}/{learner_mode}/sft-long.tar"
                gcloud("storage", "cp", "--no-clobber", bundle_uri, bundle, timeout=300)
                gcloud("storage", "cp", "--no-clobber", input_archive(group), source, timeout=300)
                extra_metadata = {"grpo-model-prefix": FALLBACK_BASE,
                                  "grpo-storage-prefix": FALLBACK_PREFIX, "grpo-storage-bundle": bundle}
            for zone in ZONES:
                metadata = {
                    "grpo-precision": learner_mode,
                    "grpo-artifact-precision": group,
                    "grpo-rollout-precision": behavior(group),
                    "grpo-model-archive": "sft-long.tar",
                    "grpo-model-prefix": BASE,
                    "grpo-prefix": PREFIX,
                    "grpo-bundle": bundle_uri,
                    "grpo-node": node,
                    "grpo-lags": " ".join(map(str, NODES[node])),
                }
                if group in HELPER_LAGS:
                    metadata["grpo-eval-gate"] = eval_gate(group)
                metadata.update(extra_metadata)
                try:
                    gcloud(
                        "compute", "instances", "create", vm_name(node), f"--project={project}", f"--zone={zone}",
                        "--machine-type=a2-highgpu-1g", "--accelerator=type=nvidia-tesla-a100,count=1",
                        "--provisioning-model=SPOT", "--instance-termination-action=STOP",
                        "--maintenance-policy=TERMINATE", "--no-address", "--boot-disk-size=240GB",
                        "--boot-disk-type=pd-balanced", "--scopes=https://www.googleapis.com/auth/devstorage.read_write",
                        "--image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580",
                        "--image-project=deeplearning-platform-release",
                        "--metadata=" + ",".join(f"{key}={value}" for key, value in metadata.items()),
                        f"--metadata-from-file=startup-script={startup}", timeout=180,
                    )
                    print(f"Launched {vm_name(node)} in {project}/{zone}", flush=True)
                    return f"Starting in {project}/{zone}"
                except subprocess.CalledProcessError as error:
                    last_error = error_text(error)
                    print(f"{node} create in {project}/{zone}: {last_error}", flush=True)
                    if not any(term in last_error.upper() for term in CAPACITY_ERRORS):
                        raise
        self.retry_after[node] = time.monotonic() + 60
        return f"Spot capacity retry ({last_error.splitlines()[0]})"

    def sync_fallback(self, group):
        paths = [group] if group == "rollout-nvfp4" else [group, f"sft-baseline/{group}"]
        for path in paths:
            origin = f"{FALLBACK_PREFIX}/{path}/"
            if objects(origin, "--recursive"):
                gcloud("storage", "rsync", "--recursive", "--checksums-only", origin,
                       f"{PREFIX}/{path}/", timeout=300)

    def arm(self, group, lag, archived):
        key = (group, lag)
        if key in self.completed:
            return self.completed[key]
        root = f"{PREFIX}/{group}/lag-{lag}/seed-42"
        metrics = f"{root}/metrics.jsonl"
        marker = f"{root}/complete.json"
        full_eval = f"{root}/full_eval.json"
        rows = []
        if metrics in archived:
            payload = read_live_metrics(metrics)
            rows = [json.loads(line) for line in payload.splitlines(keepends=True) if line.endswith("\n")]
            validate_rows(rows, lag, steps=160, test_freq=8, require_k3=True)
        full = None
        if marker in archived:
            if len(rows) != 160 or read_json(marker) != {"steps": 160, "lag": lag, "seed": 42}:
                raise ValueError(f"{group} lag {lag}: completion marker or metrics failed validation")
            verify_config(yaml.safe_load(gcloud("storage", "cat", f"{root}/config.yaml")), group, lag)
            self.trained.add(key)
            if full_eval in archived:
                full = read_json(full_eval)
                verify_eval(full, group, lag)
                self.completed[key] = (len(rows), full)
        return len(rows), full

    def baseline(self, group, archived):
        if group == "rollout-nvfp4":
            return None
        path = f"{PREFIX}/sft-baseline/{group}/full_eval.json"
        if group not in self.baselines and path in archived:
            result = read_json(path)
            verify_eval(result, group, None)
            self.baselines[group] = result
        return self.baselines.get(group)

    def inspect(self, group, archived):
        arms = {lag: self.arm(group, lag, archived) for lag in GROUPS[group]}
        return arms, self.baseline(group, archived)

    def group_training_verified(self, group, archived):
        return all(
            (group, lag) in self.trained and f"{PREFIX}/{group}/lag-{lag}/seed-42/complete.json" in archived
            for lag in GROUPS[group]
        )

    def publish_eval_gate(self, group, archived, fallback):
        if group not in HELPER_LAGS or not self.group_training_verified(group, archived):
            return
        gate = eval_gate(group)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as marker:
            json.dump({"lags": GROUPS[group], "seed": 42, "steps": 160}, marker)
            marker.flush()
            canonical = f"{PREFIX}/{gate}"
            if canonical not in archived:
                gcloud("storage", "cp", "--if-generation-match=0", marker.name, canonical)
                print(f"Verified all {group} training arms and opened the full-evaluation gate", flush=True)
            if fallback:
                gcloud("storage", "cp", "--no-clobber", marker.name, f"{FALLBACK_PREFIX}/{gate}")

    def change_assignment(self, node, vm, removed, bundle):
        zone = vm["zone"].rsplit("/", 1)[-1]
        project = vm["project"]
        service = "google-startup-scripts.service"

        def ssh(command):
            gcloud("compute", "ssh", vm_name(node), f"--project={project}", f"--zone={zone}",
                   "--internal-ip", f"--command={command}", timeout=110)

        if vm["status"] == "RUNNING":
            root = f"/var/lib/neon-chess-grpo-long/grpo-long-160/runs/{learner(group_for(node))}"
            guard = " && ".join(f"test ! -d {shlex.quote(f'{root}/lag-{lag}')}" for lag in removed)
            stop = f"{guard} && (systemctl kill --kill-who=all --signal=TERM {service} || true) && systemctl stop {service}"
            ssh(f"sudo -n bash -c {shlex.quote(stop)}")
        metadata = {"grpo-bundle": bundle, "grpo-node": node, "grpo-eval-gate": eval_gate(group_for(node)),
                    "grpo-lags": " ".join(map(str, NODES[node]))}
        if project == FALLBACK:
            replica = f"{FALLBACK_PREFIX}/input/{bundle.rsplit('/', 1)[-1]}"
            gcloud("storage", "cp", "--no-clobber", bundle, replica)
            metadata["grpo-storage-bundle"] = replica
        self.vm_command(node, vm, "add-metadata",
                        "--metadata=" + ",".join(f"{key}={value}" for key, value in metadata.items()),
                        f"--metadata-from-file=startup-script={self.args.partition_startup}")
        if vm["status"] == "RUNNING":
            self.pending_service_start.add(node)
            self.start_worker_service(node, vm)
        print(f"Assigned {vm_name(node)} lags {NODES[node]}", flush=True)

    def start_worker_service(self, node, vm):
        gcloud("compute", "ssh", vm_name(node), f"--project={vm['project']}",
               f"--zone={vm['zone'].rsplit('/', 1)[-1]}", "--internal-ip",
               "--command=sudo -n systemctl start --no-block google-startup-scripts.service", timeout=110)
        self.pending_service_start.discard(node)

    def act(self, node, vm, inputs, archived, inspected):
        group = group_for(node)
        arms, baseline = inspected
        done = all(arms[lag][1] is not None for lag in NODES[node]) and (not needs_baseline(node) or baseline is not None)
        if vm is not None:
            metadata = self.assert_owned(node, vm)
            if done:
                self.vm_command(node, vm, "delete")
                print(f"Deleted {vm_name(node)} after verifying all its archived results", flush=True)
                return "Deleted", True
            status = vm["status"]
            if status == "RUNNING" and node in self.pending_service_start:
                self.start_worker_service(node, vm)
                return "Worker service restarting", False
            if (node in CUTOVER_LAGS and metadata.get("grpo-bundle") == self.args.bundle
                    and status in {"RUNNING", "TERMINATED"}
                    and all((group, lag) in self.trained for lag in CUTOVER_LAGS[node])):
                self.change_assignment(node, vm, HELPER_LAGS[node], self.args.primary_bundle)
                return "Partition configured", False
            if (node in {"e4m3-b", "nvfp4-b"} and status in {"RUNNING", "TERMINATED"}
                    and "64" in metadata.get("grpo-lags", "").split()):
                self.change_assignment(node, vm, (64,), self.args.helper_bundle)
                return "Partition configured", False
            if (metadata.get("grpo-eval-gate") and all((group, lag) in self.trained for lag in NODES[node])
                    and not self.group_training_verified(group, archived)):
                if status == "RUNNING":
                    self.vm_command(node, vm, "stop")
                    print(f"Parked {vm_name(node)} after its assigned training arms were verified", flush=True)
                return "Waiting for remaining training", False
            if status == "TERMINATED" and time.monotonic() > self.retry_after.get(node, 0):
                self.retry_after[node] = time.monotonic() + 60
                self.vm_command(node, vm, "start")
                print(f"Resumed {vm_name(node)} after Spot stop", flush=True)
                return "Restarting after Spot stop", False
            status_file = f"worker-status-{node}.json" if node in HELPER_NODES else "worker-status.json"
            worker = f"{PREFIX}/{group}/{status_file}"
            if status == "RUNNING" and worker in archived:
                event = read_json(worker)
                if event["status"] == "exited" and event["exit_code"]:
                    return f"Worker exited with status {event['exit_code']}", False
            return f"{status} in {vm['project']}", False
        if done:
            return "Deleted", True
        if input_archive(group) not in inputs:
            return "Waiting for SFT archive", False
        if time.monotonic() <= self.retry_after.get(node, 0):
            return "Waiting for Spot capacity", False
        self.retry_after[node] = time.monotonic() + 60
        return self.launch(node), False

    def refresh(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            inputs_job = pool.submit(objects, f"{BASE}/*/sft-long.tar")
            primary_job = pool.submit(self.instances, PRIMARY)
            fallback_job = pool.submit(self.instances, FALLBACK)
            inputs = inputs_job.result()
            primary = primary_job.result()
            fallback = fallback_job.result()
            duplicate = primary.keys() & fallback.keys()
            if duplicate:
                raise ValueError(f"Duplicate Long-CoT VM names across projects: {sorted(duplicate)}")
            instances = primary | fallback
            fallback_groups = {group_for(node) for node in NODES if vm_name(node) in fallback}
            mirror_jobs = {group: pool.submit(self.sync_fallback, group) for group in fallback_groups}
            for group, mirror in mirror_jobs.items():
                try:
                    mirror.result()
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    print(f"{group} fallback archive sync: {error_text(error)}", flush=True)
            archived = objects(f"{PREFIX}/", "--recursive")
            inspections = {group: pool.submit(self.inspect, group, archived) for group in GROUPS}
            results, states = self.progress.copy(), {}
            actions = {}
            for group, future in inspections.items():
                try:
                    results[group] = future.result()
                    self.progress[group] = results[group]
                except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
                    for node in NODES:
                        if group_for(node) == group:
                            states[node] = f"Verification retry ({error_text(error)})", False
                    print(f"{group}: {error_text(error)}", flush=True)
                else:
                    try:
                        self.publish_eval_gate(group, archived, group in fallback_groups)
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        print(f"{group} full-evaluation gate: {error_text(error)}", flush=True)
                    for node in NODES:
                        if group_for(node) == group:
                            actions[node] = pool.submit(self.act, node, instances.get(vm_name(node)), inputs,
                                                        archived, results[group])
            for node, action in actions.items():
                try:
                    states[node] = action.result()
                except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
                    states[node] = f"Cloud retry ({error_text(error).splitlines()[0]})", False
                    print(f"{node}: {error_text(error)}", flush=True)
        self.render(inputs, states, results)
        return all(done for _, done in states.values())

    def render(self, inputs, states, results):
        lines = [
            "# Long-CoT GRPO sweep", "",
            f"Last checked {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}.",
            "",
            "Training uses base commit `6532415`, seed 42, 160 updates, validation every 8 updates, "
            "and checkpoints every 32. The response budget is 1,024 tokens and model context is 2,048 tokens. "
            "Each Spot A100 runs up to two training arms under CUDA MPS.",
            "",
            "Training and validation prompt batches are 16 and 20. Each PPO minibatch contains all 128 rollouts "
            "from 16 training prompts with eight samples each. PPO microbatches are 8, and reference and rollout "
            "log-prob microbatches are 16. Learning rate is 1e-5 and the KL coefficient is 0.001.",
            "",
            "Each VM finishes training before it starts full B1–B5 evaluation. Evaluations run serially at batch "
            "size 32 with eight samples per puzzle. Each baseline uses its Stage 1 export at step 0.",
            "",
            f"Artifacts are under `{PREFIX}/`. The helper bundle includes fused Triton activation quantization. "
            "The primaries and helpers train disjoint lag assignments and wait for all lags in their precision "
            "group to finish before evaluating. VMs that finish their assignments early are stopped with their "
            "checkpoint disks retained until evaluation can start.",
            "",
            "| VM | Assigned lags | SFT archive | VM status | Verified final evaluations | Step-0 baseline |",
            "|---|---|---|---|---:|---|",
        ]
        for node, lags in NODES.items():
            group = group_for(node)
            arms, baseline = results.get(group, ({}, None))
            verified = sum(arms.get(lag, (0, None))[1] is not None for lag in lags)
            status = states[node][0].splitlines()[0].replace("|", "/")
            ready = "Ready" if input_archive(group) in inputs else "Pending"
            baseline_state = ("Verified" if baseline else "Pending") if needs_baseline(node) else "—"
            assigned = ", ".join(map(str, lags))
            lines.append(f"| `{vm_name(node)}` | {assigned} | {ready} | {status} | {verified}/{len(lags)} | {baseline_state} |")
        lines += ["", "| Group | Lag | Archived updates | Overall Pass@1 / Pass@8 | B1 | B2 | B3 | B4 | B5 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for group, lags in GROUPS.items():
            arms, baseline = results.get(group, ({}, None))
            for lag in lags:
                step, full = arms.get(lag, (0, None))
                lines.append(f"| {group} | {lag} | {step}/160 | {self.scores(full)} |")
            if group != "rollout-nvfp4":
                lines.append(f"| {group} | SFT baseline | 0 | {self.scores(baseline)} |")
        self.args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.args.report.with_suffix(".tmp")
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(self.args.report)

    @staticmethod
    def scores(full):
        if full is None:
            return " | ".join("—" for _ in PUZZLES)
        metrics = full["metrics"]
        return " | ".join(
            f"{metrics[f'val-chess/{tier}/pass@1']:.2%} / {metrics[f'val-chess/{tier}/pass@8']:.2%}"
            for tier in PUZZLES
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--startup", type=Path, required=True)
    parser.add_argument("--primary-bundle", required=True)
    parser.add_argument("--helper-bundle", required=True)
    parser.add_argument("--partition-startup", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("docs/experiments/grpo-long-sweep.md"))
    parser.add_argument("--poll", type=int, default=25)
    args = parser.parse_args()
    if args.poll < 1:
        parser.error("--poll must be positive")
    sweep = Sweep(args)
    while True:
        try:
            if sweep.refresh():
                print("Verified all Long-CoT arms and SFT baselines in GCS and deleted all Spot VMs", flush=True)
                return
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
            print(error_text(error), flush=True)
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
