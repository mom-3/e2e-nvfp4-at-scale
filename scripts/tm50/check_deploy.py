"""Local assertions for exact spot placement, recovery routing and benchmark cleanup."""
import hashlib
import json
import os
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

from scripts.tm50 import launch
from scripts.tm50.arms import ARMS, ROOT, vm_name
from scripts.tm50.worker import TMWorker

COMMIT = "a" * 40


def result(stdout="", stderr="", rc=0):
    return CompletedProcess([], rc, stdout=stdout, stderr=stderr)


class DeployChecks(unittest.TestCase):
    def test_private_spot_creates_and_three_zones(self):
        for arm in ARMS:
            with patch.object(launch, "gcloud", side_effect=[
                result(stderr="ZONE_RESOURCE_POOL_EXHAUSTED", rc=1), result(stderr="unavailable quota", rc=1),
                result(),
            ]) as cli:
                launch.create(arm, COMMIT, Path("startup.sh"), "e" * 64, 0)
            zones = set()
            for call in cli.call_args_list:
                flags = call.args
                self.assertEqual(flags[:4], ("compute", "instances", "create", vm_name(arm)))
                for flag in ("--no-address", "--provisioning-model=SPOT", "--instance-termination-action=DELETE",
                             "--machine-type=a2-highgpu-1g", "--accelerator=type=nvidia-tesla-a100,count=1",
                             "--scopes=https://www.googleapis.com/auth/devstorage.read_write"):
                    self.assertIn(flag, flags)
                self.assertFalse(any(str(x).startswith("--service-account") for x in flags))
                zones.add(next(x.partition("=")[2] for x in flags if x.startswith("--zone=")))
            self.assertEqual(zones, set(launch.ZONES))
        with patch.object(launch, "gcloud") as cli, self.assertRaises(ValueError):
            launch.create("pilot50m-any", COMMIT, Path("startup"), "e"*64, 0)
        cli.assert_not_called()

    def test_release_rechecks_live_identity(self):
        arm = "T04"
        row = dict(name="tm50-t04", id="200", zone="zones/us-central1-c", status="RUNNING",
                   labels=launch.labels(arm, COMMIT))
        live = launch.owned(arm, row, COMMIT)
        for changed in ({"id": "300"}, {"labels": {}}, {"name": "abl50-a03"}, {"zone": "zones/us-east1-b"}):
            with patch.object(launch, "gcloud", return_value=result(json.dumps({**row, **changed}))) as cli:
                with self.assertRaises(ValueError):
                    launch.release(arm, live, COMMIT)
                self.assertEqual(len(cli.call_args_list), 1)
                self.assertIn("describe", cli.call_args.args)
        with patch.object(launch, "gcloud", side_effect=[result(json.dumps(row)), result()]) as cli:
            launch.release(arm, live, COMMIT)
            self.assertEqual(cli.call_args.args, ("compute", "instances", "delete", "tm50-t04", "--zone=us-central1-c"))

    def test_replacement_and_current_health(self):
        vm = dict(name="tm50-t03", zone="us-central1-b", id="123", status="RUNNING")
        with patch.object(launch, "artifact", return_value=None), patch.object(launch, "create") as create, \
                patch.object(launch, "release") as release:
            launch.reconcile("T03", COMMIT, vm, Path("startup"), "x", 4)
            create.assert_not_called()
            release.assert_not_called()
            launch.reconcile("T03", COMMIT, {**vm, "status": "TERMINATED"}, Path("startup"), "x", 4)
            release.assert_called_once()
            launch.reconcile("T03", COMMIT, None, Path("startup"), "x", 5)
            create.assert_called_once()
        self.assertIsNone(launch.current_receipt(dict(arm="T03", commit=COMMIT, instance_id="old"), "T03", vm, COMMIT))

    def test_resume_namespaces(self):
        for arm, slug in ARMS.items():
            with patch.dict(os.environ, ARM=arm, CODE_COMMIT=COMMIT, RUN_DIR="/tmp/example", INSTANCE_ID="501"):
                worker = TMWorker()
            self.assertEqual(worker.canonical, f"{ROOT}/{slug}")
            self.assertEqual(worker.remote, f"{ROOT}/{slug}/_revisions/{COMMIT}")
            self.assertEqual(worker.identity, dict(arm=arm, condition=slug, seed=42, instance_id="501", commit=COMMIT))
            self.assertEqual(worker.policy_lag, 64 if arm == "B03" else 0)
        self.assertFalse(launch.missing("403 permission denied: not found"))
        self.assertTrue(launch.missing("The following URLs matched no objects or files"))

    def test_terminal_integrity_and_batch_size(self):
        arm = "T02"
        identity = dict(arm=arm, lag=0, precision="nvfp4", rollout_precision="nvfp4", loss_mode="vanilla",
                        backward_precision="bf16", rope_theta=1000000, decoded_backward=False, act_four_over_six=True,
                        tm_layout=False)
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        receipt = dict(arm=arm, condition=ARMS[arm], steps=600, seed=42, commit=COMMIT, learner_sha256="b"*64,
                       treatment_identity=identity, treatment_sha256=digest)
        report = dict(treatment_identity=identity, treatment_sha256=digest, learner_sha256="b"*64,
                      checkpoint_step=600, seed=42, batch_size=32, samples_per_puzzle=8)
        for batch in (32, 16):
            data = {"metrics.jsonl": b"metric", "train.log": b"train", "config.yaml": b"config",
                    "full_eval.json": json.dumps({**report, "batch_size": batch}).encode()}
            receipt["artifacts"] = {k: dict(bytes=len(v), sha256=hashlib.sha256(v).hexdigest()) for k,v in data.items()}

            def provide(*args):
                for uri in args[2:-1]:
                    key = uri.split("/")[-1]
                    self.assertEqual(uri, f"{ROOT}/{ARMS[arm]}/_revisions/{COMMIT}/{key}")
                    (Path(args[-1])/key).write_bytes(data[key])

            with patch.object(launch, "gcloud", side_effect=provide):
                if batch == 32:
                    launch.verify_completion(arm, COMMIT, receipt)
                else:
                    with self.assertRaises(ValueError):
                        launch.verify_completion(arm, COMMIT, receipt)


if __name__ == "__main__":
    unittest.main()
