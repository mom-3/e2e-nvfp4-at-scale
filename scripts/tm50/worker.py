"""Publish treatment-bound health, recovery checkpoints and terminal benchmark receipts."""
import argparse
import os
import subprocess

from scripts.ablation_50m_m1m2.worker_state import Worker
from scripts.tm50.arms import ARMS, ROOT, lag


class TMWorker(Worker):
    def __init__(self):
        arm = os.environ["ARM"]
        slug = ARMS[arm]
        super().__init__(condition=slug, canonical=f"{ROOT}/{slug}", policy_lag=lag(arm))

    def status(self, gpu_stats):
        # The PIDs prove that the real rollout/learner owns GPU memory during this sample.
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
             "--format=csv,noheader,nounits"], text=True,
        ).strip().splitlines()
        super().status(gpu_stats, gpu_processes=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("restore", "backups", "heartbeat", "finish"))
    getattr(TMWorker(), parser.parse_args().action)()
