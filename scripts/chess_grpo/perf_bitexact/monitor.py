"""Run one isolated GPU process. Retain NVML samples and driver accounting peak."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import pynvml as nv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    if nv.nvmlDeviceGetComputeRunningProcesses(device):
        raise RuntimeError("GPU already has an active compute process")
    cmd = args.command
    if cmd[0] == "--":
        cmd = cmd[1:]
    proc = subprocess.Popen(cmd)
    peak = 0
    samples = 0
    other_pids = set()
    accounting = None
    accounting_error = None
    try:
        while proc.poll() is None:
            for row in nv.nvmlDeviceGetComputeRunningProcesses(device):
                if row.pid != proc.pid:
                    other_pids.add(row.pid)
                elif row.usedGpuMemory is not None and 0 <= row.usedGpuMemory < 2**45:
                    peak = max(peak, row.usedGpuMemory)
                    samples += 1
            time.sleep(.05)
        try:
            memory = nv.nvmlDeviceGetAccountingStats(device, proc.pid).maxMemoryUsage
            if 0 < memory < 2**45:
                accounting = memory
        except nv.NVMLError as exc:
            accounting_error = str(exc)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        nv.nvmlShutdown()
        record = dict(pid=proc.pid, status=proc.returncode, samples=samples,
                      nvml_sampled_bytes=peak, accounting_max_bytes=accounting,
                      accounting_error=accounting_error, other_gpu_pids=sorted(other_pids))
        args.output.write_text(json.dumps(record, indent=2) + "\n")
    if other_pids or samples == 0:
        raise RuntimeError("A dedicated compute process and nonempty NVML samples are required")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
