"""Offline controller/checkpoint tests. GCS and Compute calls use local fakes."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import launch
import worker_state
from arms import ROOT, vm_name


COMMIT = "f" * 40
MISSING = "ERROR: (gcloud.storage.cp) The following URLs matched no objects or files:\ngs://bucket/item"


def cli(output="", error="", code=0):
    return subprocess.CompletedProcess([], code, stdout=output, stderr=error)


class ObjectStore:
    """Record monotonically versioned bytes, including uncommitted checkpoint slots."""

    def __init__(self):
        self.versions = {}
        self.history = []
        self.interrupt_pointer = False

    def put(self, uri, data):
        self.versions.setdefault(uri, []).append(bytes(data))
        self.history.append(uri)

    def copy(self, command, source, target, optional=False):
        assert command == "cp"
        if str(target).startswith("gs://"):
            assert str(target).startswith(ROOT + "/")
            if self.interrupt_pointer and str(target).endswith("/resume/current.json"):
                raise ConnectionError("Simulated preemption before committing new pointer")
            self.put(str(target), Path(source).read_bytes())
        else:
            uri, _, generation = str(source).partition("#")
            if uri not in self.versions:
                if optional:
                    return False
                raise FileNotFoundError(uri)
            versions = self.versions[uri]
            Path(target).write_bytes(versions[int(generation) - 1 if generation else -1])
        return True

    def describe(self, command, **kwargs):
        assert command[0] == "gcloud" and command[3:6] == ["storage", "objects", "describe"]
        versions = self.versions[command[6]]
        if command[7] == "--format=value(size)":
            return str(len(versions[-1])) + "\n"
        assert command[7] == "--format=value(generation)"
        return str(len(versions)) + "\n"


class DeployTests(unittest.TestCase):
    def test_missing_gcs_object_and_denied(self):
        for error in (MISSING, "ERROR: (gcloud.storage.cp) HTTPError 404: No such object: bucket/object"):
            with patch.object(launch, "gc", return_value=cli(error=error, code=1)):
                self.assertIsNone(launch.artifact("A07", "status.json"))
            with patch.object(worker_state.subprocess, "run", return_value=cli(error=error, code=1)):
                self.assertFalse(worker_state.storage("cp", "gs://bucket/object", "/tmp/object", optional=True))
        denied = cli(error="ERROR: HTTPError 403: Permission storage.objects.get denied", code=1)
        with patch.object(launch, "gc", return_value=denied), self.assertRaises(RuntimeError):
            launch.artifact("A07", "status.json")
        with patch.object(worker_state.subprocess, "run", return_value=denied), self.assertRaises(RuntimeError):
            worker_state.storage("cp", "gs://bucket/object", "/tmp/object", optional=True)

    def test_ownership_and_spot_lifecycle(self):
        name = vm_name("A07")
        labels = dict(experiment=launch.LABEL, revision=COMMIT, arm="a07")
        row = dict(name=name, id="123", zone="zones/us-central1-b", status="RUNNING", labels=labels)
        with patch.object(launch, "gc", return_value=cli(json.dumps([row]))):
            vm = launch.fleet(COMMIT)[name]
        for changed in (dict(name="claude-dev"), dict(name="pilot50m-sft"), dict(zone="zones/us-east1-a"),
                        dict(labels={**labels, "revision": "wrong"}), dict(labels={**labels, "arm": "a09"})):
            with patch.object(launch, "gc", return_value=cli(json.dumps([{**row, **changed}]))), self.assertRaises(RuntimeError):
                launch.fleet(COMMIT)
        for bad in ("claude-dev", "vm4-a100-v2-train", "mihir-jump-ew4", "A02"):
            with patch.object(launch, "gc") as gcloud, self.assertRaises((KeyError, ValueError)):
                launch.delete_worker(bad, vm, COMMIT)
            gcloud.assert_not_called()
        recast = cli(json.dumps(dict(id="456", labels=labels)))
        with patch.object(launch, "gc", return_value=recast) as gcloud, self.assertRaises(RuntimeError):
            launch.delete_worker("A07", vm, COMMIT)
        self.assertEqual(len(gcloud.call_args_list), 1)
        self.assertIn("describe", gcloud.call_args.args)
        with (patch.object(launch, "artifact", return_value=None),
              patch.object(launch, "create") as create, patch.object(launch, "delete_worker") as delete):
            launch.reconcile("A07", COMMIT, {name: vm}, Path("startup"), "x", 0)
            create.assert_not_called()
            delete.assert_not_called()
            dead = {**vm, "status": "TERMINATED"}
            launch.reconcile("A07", COMMIT, {name: dead}, Path("startup"), "x", 1)
            delete.assert_called_once_with("A07", dead, COMMIT)
            launch.reconcile("A07", COMMIT, {}, Path("startup"), "x", 2)
            create.assert_called_once()

    def test_create_flags_and_zone_fallback(self):
        unavailable = cli(error="ZONE_RESOURCE_POOL_EXHAUSTED", code=1)
        with patch.object(launch, "gc", side_effect=[unavailable, cli()]) as gcloud, redirect_stdout(io.StringIO()):
            launch.create("A07", COMMIT, Path("startup.sh"), "a" * 64, 0)
        self.assertEqual(gcloud.call_count, 2)
        zones = []
        for call in gcloud.call_args_list:
            args = tuple(map(str, call.args))
            self.assertEqual(args[:4], ("compute", "instances", "create", vm_name("A07")))
            self.assertIn("--no-address", args)
            self.assertIn("--provisioning-model=SPOT", args)
            self.assertIn("--accelerator=type=nvidia-tesla-a100,count=1", args)
            self.assertIn("--scopes=https://www.googleapis.com/auth/devstorage.read_write", args)
            self.assertFalse(any(a.startswith("--service-account") for a in args))
            zones.append(next(a.removeprefix("--zone=") for a in args if a.startswith("--zone=")))
        self.assertTrue(set(zones).issubset(launch.ZONES))
        self.assertEqual(len(set(zones)), 2)

    def test_bundle_uses_commit(self):
        # A dirty working copy must never leak an uncommitted startup action onto the VM.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, dest = root / "repo", root / "bundle"
            repo.mkdir()
            dest.mkdir()
            startup_rel = "scripts/ablation_50m_m1m2/startup.sh"
            script = repo / startup_rel
            script.parent.mkdir(parents=True)
            script.write_text("committed bootstrap\n")
            subprocess.run(["git", "init", "-q", repo], check=True)
            subprocess.run(["git", "-C", repo, "add", "."], check=True)
            subprocess.run(["git", "-C", repo, "-c", "user.name=CPU test", "-c", "user.email=test@invalid",
                            "commit", "-qm", "fixture"], check=True)
            commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
            script.write_text("dirty bootstrap\n")
            with patch.object(launch, "REPO", repo), patch.object(launch, "PATHS", (startup_rel,)), \
                 patch.object(launch, "gc", return_value=cli()) as upload:
                startup, sha = launch.bundle(commit, dest)
            self.assertEqual(startup.read_text(), "committed bootstrap\n")
            self.assertEqual(subprocess.check_output(["tar", "-xOzf", dest/"code.tar.gz", startup_rel]), startup.read_bytes())
            self.assertEqual(hashlib.sha256((dest/"code.tar.gz").read_bytes()).hexdigest(), sha)
            self.assertIn(f"{ROOT}/_code/{commit}-{sha}.tar.gz", upload.call_args.args)

    def make_worker(self, directory, ident="123"):
        directory.mkdir(exist_ok=True)
        with patch.dict(os.environ, ARM="A12", CODE_COMMIT=COMMIT, INSTANCE_ID=ident, RUN_DIR=str(directory)):
            worker = worker_state.Worker()
            # The separate check_checkpoint_identity suite exercises the genuine torch inner state validator.
            treatment = launch.expected_treatment("A12","pilot")
            digest = hashlib.sha256(json.dumps(treatment, sort_keys=True, separators=(",",":")).encode()).hexdigest()
            worker.treatment = dict(treatment_identity=treatment,treatment_sha256=digest,loss_mode="tis2",
                                    backward_precision="bf16",config_sha256="c"*64)
            def verify(path,step):
                if path.read_bytes() != f"actor/learner.pt at step {step}".encode():
                    raise ValueError("Unexpected fixture inner payload")
            worker.verify_inner = verify
            return worker

    def training_state(self, worker, step):
        snapshots = worker.run / "forensics"
        snapshots.mkdir(exist_ok=True)
        for version in worker_state.SNAPSHOT_STEPS:
            if version <= step:
                (snapshots / f"step_{version}.pt").write_bytes(f"weights at {version}".encode())
        ck = worker.run / f"global_step_{step}"
        (ck / "actor").mkdir(parents=True)
        for name in ("actor/learner.pt", "data.pt", "prompt_filter.pt"):
            (ck/name).write_bytes(f"{name} at step {step}".encode())
        (worker.run/"latest_checkpointed_iteration.txt").write_text(str(step))
        (worker.run/"train.log").write_text(f"through {step}\n")
        (worker.run/"metrics.jsonl").write_text("".join(
            json.dumps({"step": s, "actor/learner_version": s - 1, "actor/policy_lag": min(s - 1, 64),
                        "actor/behavior_version": max(s - 1 - 64, 0)}) + "\n" for s in range(1, step + 1)))

    def test_preemption_and_completion(self):
        store = ObjectStore()
        with (tempfile.TemporaryDirectory() as td, patch.object(worker_state, "storage", store.copy),
              patch.object(worker_state.subprocess, "check_output", store.describe)):
            root = Path(td)
            a = self.make_worker(root / "first")
            a.restore()
            self.training_state(a, 50)
            a.backup()
            pointer = a.remote + "/resume/current.json"
            data = json.loads(store.versions[pointer][-1])
            self.assertEqual(data["step"], 50)
            self.training_state(a, 100)
            store.interrupt_pointer = True
            with self.assertRaises(ConnectionError):
                a.backup()
            self.assertEqual(json.loads(store.versions[pointer][-1]), data)
            # A spot replacement recovers exactly step 50 and its stream state.
            # Replacing the unversioned object must not change the restore.
            store.put(f"{a.remote}/{data['slot']}", b"not the committed generation")
            b = self.make_worker(root / "second", "456")
            old = store.versions[pointer][-1]
            for key, changed in (("treatment_sha256", "0"*64), ("loss_mode", "raw_pg"), ("backward_precision", "fp32")):
                store.put(pointer,json.dumps({**data,key:changed}).encode())
                with self.assertRaises(ValueError):
                    b.restore()
                self.assertFalse((b.run/"latest_checkpointed_iteration.txt").exists())
            store.put(pointer,json.dumps({**data,"files":{**data["files"],"actor/learner.pt":"0"*64}}).encode())
            with self.assertRaises(ValueError):
                b.restore()
            self.assertFalse((b.run/"global_step_50").exists())
            store.put(pointer,old)
            b.restore()
            ck = "global_step_50/actor/learner.pt"
            self.assertEqual((a.run/ck).read_bytes(), (b.run/ck).read_bytes())
            self.assertEqual((a.run/ck).stat().st_mtime_ns, (b.run/ck).stat().st_mtime_ns)
            self.assertEqual(len((b.run/"metrics.jsonl").read_text().splitlines()), 50)
            store.interrupt_pointer = False
            self.training_state(b, 100)
            b.backup()
            updated = json.loads(store.versions[pointer][-1])
            self.assertNotEqual(data["slot"], updated["slot"])
            self.assertEqual(updated["step"], 100)
            self.training_state(b, 600)
            (b.run/"config.yaml").write_text("verified test config\n")
            eval_data = dict(checkpoint_step=600, batch_size=32, seed=42, samples_per_puzzle=8,
                             precision="nvfp4", rollout_precision="nvfp4", lag=64,
                             attention=dict(backend="native", compute_dtype="native", key_extent=0),
                             metrics={"B3-B4/pass@1": .12})
            eval_data["learner_sha256"]=hashlib.sha256((b.run/"global_step_600/actor/learner.pt").read_bytes()).hexdigest()
            eval_data.update({k:v for k,v in b.treatment.items() if k!="config_sha256"})
            eval_data.update(per_puzzle={f"B{i}":[dict(puzzle_id=f"p{i}",outcomes=[0]*8)] for i in range(1,6)},
                             benchmark={f"B{i}":{"puzzles":1} for i in range(1,6)})
            for key,value in (("loss_mode","raw_pg"),("backward_precision","fp32"),("per_puzzle",{}),("learner_sha256","f"*64)):
                (b.run/"full_eval.json").write_text(json.dumps({**eval_data,key:value}))
                with self.assertRaises(ValueError):
                    b.finish()
            (b.run/"full_eval.json").write_text(json.dumps({**eval_data, "batch_size": 16}))
            with self.assertRaises(ValueError):
                b.finish()
            (b.run/"full_eval.json").write_text(json.dumps(eval_data))
            b.finish()
            receipt = json.loads(store.versions[b.remote + "/complete.json"][-1])
            self.assertEqual(store.history[-1], b.remote + "/complete.json")
            self.assertEqual(receipt["instance_id"], "456")
            self.assertEqual(set(receipt["snapshots"]), {f"step_{s}.pt" for s in worker_state.SNAPSHOT_STEPS})
            for name, props in receipt["artifacts"].items():
                contents = store.versions[b.remote + "/" + name][-1]
                self.assertEqual(len(contents), props["bytes"])
                self.assertEqual(hashlib.sha256(contents).hexdigest(), props["sha256"])
            with (
                patch.object(launch, "artifact", return_value=receipt),
                patch.object(launch, "verified_final", return_value=eval_data),
            ):
                self.assertEqual(launch.reconcile("A12", COMMIT, {}, None, "", 0), "complete")
                newer = dict(id="998877", zone="us-central1-b", status="RUNNING")
                with patch.object(launch, "delete_worker") as release:
                    self.assertEqual(
                        launch.reconcile("A12", COMMIT, {vm_name("A12"): newer}, None, "", 0), "complete"
                    )
                    release.assert_called_once_with("A12", newer, COMMIT)
                wrong = {**receipt["treatment_identity"], "loss_mode": "token_is"}
                with self.assertRaises(ValueError):
                    launch.verify_completion(
                        "A12",
                        COMMIT,
                        {
                            **receipt,
                            "treatment_identity": wrong,
                            "treatment_sha256": launch.signature(wrong),
                            "loss_mode": "token_is",
                        },
                    )
                with self.assertRaises(ValueError):
                    launch.verify_completion("A12", COMMIT, {**receipt, "snapshots": {}})
            with (
                patch.object(
                    launch, "verified_final", return_value={**eval_data, "backward_precision": "fp32"}
                ),
                self.assertRaises(ValueError),
            ):
                launch.verify_completion("A12", COMMIT, receipt)
            for wrong in (
                dict(arm="A13"),
                dict(seed=43),
                dict(commit="bad"),
                dict(steps=599),
                dict(artifacts={}),
                dict(condition="n4-pg"),
                dict(instance_id=""),
            ):
                with (
                    patch.object(launch, "artifact", return_value={**receipt, **wrong}),
                    self.assertRaises(ValueError),
                ):
                    launch.reconcile("A12", COMMIT, {}, None, "", 0)

    def test_actual_published_bytes(self):
        originals = {
            "full_eval.json": b'{"metrics":{"win":0.25}}',
            "metrics.jsonl": b'{"step":600}',
            "config.yaml": b"arm: A05",
            "train.log": b"complete",
        }
        files = {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in originals.items()
        }

        def copy(*args):
            self.assertEqual(args[:2], ("storage", "cp"))
            for uri in args[2:-1]:
                name = uri.rsplit("/", 1)[-1]
                self.assertEqual(uri, f"{ROOT}/A05/_revisions/{COMMIT}/{name}")
                (Path(args[-1]) / name).write_bytes(originals[name])

        with patch.object(launch, "gc", side_effect=copy):
            self.assertEqual(launch.verified_final("A05", COMMIT, files)["metrics"]["win"], 0.25)
            originals["train.log"] = b"bad data"
            with self.assertRaises(ValueError):
                launch.verified_final("A05", COMMIT, files)

    def test_telemetry_identity(self):
        store = ObjectStore()
        with tempfile.TemporaryDirectory() as td, patch.object(worker_state, "storage", store.copy):
            w = self.make_worker(Path(td) / "vm")
            self.training_state(w, 100)
            (w.run / "startup_ok.json").write_text(json.dumps(w.identity))
            w.status("NVIDIA A100, GPU-123, 78, 14040, 40960")
            value = json.loads(store.versions[w.remote + "/status.json"][-1])
            self.assertEqual((value["arm"], value["instance_id"], value["last_step"]), ("A12", "123", 100))
            self.assertTrue(value["startup_passed"])
            with patch.object(launch, "artifact", return_value=value):
                stale = launch.status("A12", COMMIT, {vm_name("A12"): dict(id="456")})
            self.assertIsNone(stale["health"])
            self.assertFalse(stale["startup_ok"])


if __name__ == "__main__":
    unittest.main()
