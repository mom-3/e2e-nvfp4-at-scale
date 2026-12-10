"""Copy one already-saved low-lag learner to local scratch with the existing SSH key."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
import zipfile

from fetch import CACHE
from fetch import GC, PREFIX


def copy(precision, step):
    zone = {"bf16": "us-central1-c", "nvfp4": "us-central1-a"}[precision]
    vm = f"s2lag-50m-{precision}-lag2"
    run = f"50m_{precision}_lag2"
    relative = Path(f"global_step_{step}", "actor", "learner.pt")
    source = f"underfrog@{vm}:/var/lib/stage2-lag/run/{relative}"
    dest = CACHE / "stage2_learners" / run / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".pt.part")
    if not dest.exists():
        # --plain skips project/instance key provisioning. Limit reads to ~24 MiB/s.
        args = [
            "/snap/bin/gcloud",
            "compute",
            "scp",
            "--plain",
            "--internal-ip",
            "--account=tpu-runner@memory-layers.iam.gserviceaccount.com",
            "--project=memorylayers",
            f"--zone={zone}",
            "--quiet",
        ]
        flags = [
            "-i",
            str(Path.home() / ".ssh/google_compute_engine"),
            "-oBatchMode=yes",
            "-oIdentitiesOnly=yes",
            "-oStrictHostKeyChecking=accept-new",
            "-oConnectTimeout=12",
            "-oConnectionAttempts=1",
            "-l",
            "200000",
        ]
        # This SDK's direct --plain/--internal-ip route dereferences options=None
        # in PreliminarilyVerifyInstance. Execute the exact SCP command it renders.
        rendered = subprocess.check_output(
            [*args, "--dry-run", *["--scp-flag=" + f for f in flags], source, str(partial)],
            text=True,
        )
        command = shlex.split(rendered.strip())
        assert Path(command[0]).name == "scp" and command[-1] == str(partial)
        subprocess.run(command, check=True)
        with zipfile.ZipFile(partial) as checkpoint:
            if not any(entry.endswith("/data.pkl") for entry in checkpoint.namelist()):
                raise ValueError(f"Missing model pickle in {partial}")
            bad = checkpoint.testzip()
            if bad is not None:
                raise ValueError(f"CRC failure for {bad}")
        partial.replace(dest)
    sha = hashlib.sha256()
    with dest.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            sha.update(block)
    receipt = dict(
        run=run,
        step=step,
        zone=zone,
        source=source,
        bytes=dest.stat().st_size,
        sha256=sha.hexdigest(),
        copy="inbound scp, plain, internal IP, existing key",
    )
    dest.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=("bf16", "nvfp4"))
    parser.add_argument("step", type=int, choices=range(50, 601, 50))
    parser.add_argument(
        "--wait-for-metric",
        action="store_true",
        help="Wait locally for the published GCS metrics to reach this checkpoint.",
    )
    args = parser.parse_args()
    if args.wait_for_metric:
        name = f"50m_{args.precision}_lag2"
        monitor = CACHE / "stage2_learners" / "receipts" / f"{name}.latest.jsonl"
        monitor.parent.mkdir(exist_ok=True, parents=True)
        failures = 0
        while True:
            received = subprocess.run(
                [
                    *GC,
                    "cp",
                    "--quiet",
                    f"{PREFIX}/20261209/stage2-async-lag/{name}/metrics.jsonl",
                    str(monitor),
                ],
                capture_output=True,
                text=True,
            )
            if received.returncode:
                failures += 1
                if failures >= 3:
                    raise RuntimeError(received.stderr)
                time.sleep(8)
                continue
            failures = 0
            steps = [
                json.loads(line)["step"]
                for line in monitor.read_text().splitlines()
                if line.endswith("}")
            ]
            if steps and steps[-1] >= args.step:
                break
            time.sleep(60)
    copy(args.precision, args.step)
