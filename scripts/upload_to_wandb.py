#!/usr/bin/env python3
"""Upload Pretraining, SFT, and Stage 1 Sync RL curves to W&B project `e2e-nvfp4`."""

import json
import re
from pathlib import Path
import wandb

ROOT = Path("/home/underfrog/pre2post-chess")
PROJECT = "e2e-nvfp4"
N_MAP = {"5m": 5e6, "10m": 10e6, "20m": 20e6, "50m": 47.24e6}


def upload_pretrain():
    # 1. E2E NVFP4 (17 pts grouped by size)
    by_size = {}
    for fn in ("summary_5m10m.json", "summary_20m.json", "summary_50m.json"):
        for r in json.loads((ROOT / "results" / fn).read_text()):
            if r.get("sched") == "1-sqrt":
                continue
            by_size.setdefault(r["size"], []).append(r)
    for sz, rows in sorted(by_size.items()):
        rows.sort(key=lambda x: float(x["tokens"].rstrip("B")))
        run = wandb.init(project=PROJECT, group="pretrain", name=f"pretrain_{sz}_nvfp4",
                         tags=["pretrain", "nvfp4", sz], config={"size": sz, "precision": "nvfp4"}, reinit=True)
        for r in rows:
            tok_b = float(r["tokens"].rstrip("B"))
            flops = 6.0 * N_MAP[sz] * tok_b * 1e9
            wandb.log({"pretrain/tokens_B": tok_b, "pretrain/flops": flops, "pretrain/val_loss": r["val_loss"]},
                      step=int(round(tok_b * 1000)))
        run.finish()

    # 2. Pavel BF16 (27 pts grouped by size)
    pv_by_size = {}
    for r in json.loads((ROOT / "results" / "pavel_bf16_val_loss_27.json").read_text()):
        pv_by_size.setdefault(r["size"], []).append(r)
    for sz, rows in sorted(pv_by_size.items()):
        def to_b(t):
            return float(t[:-1]) if t.endswith("B") else float(t[:-1]) / 1000.0
        rows.sort(key=lambda x: to_b(x["tokens"]))
        run = wandb.init(project=PROJECT, group="pretrain", name=f"pretrain_{sz}_bf16",
                         tags=["pretrain", "bf16", sz], config={"size": sz, "precision": "bf16"}, reinit=True)
        for r in rows:
            tok_b = to_b(r["tokens"])
            flops = 6.0 * N_MAP[sz] * tok_b * 1e9
            wandb.log({"pretrain/tokens_B": tok_b, "pretrain/flops": flops, "pretrain/val_loss": r["val_loss"]},
                      step=int(round(tok_b * 1000)))
        run.finish()


def upload_sft_and_rl():
    summary = json.loads((ROOT / "results" / "stage1_sync_rl_summary.json").read_text())

    api = wandb.Api()
    existing = {r.name for r in api.runs(PROJECT)}
    print(f"Existing W&B runs in {PROJECT}: {len(existing)}", flush=True)

    # SFT summary table run
    if "sft_18_baselines" not in existing:
        sft_run = wandb.init(project=PROJECT, group="sft", name="sft_18_baselines",
                             tags=["sft", "baseline"], config={"n_ckpts": len(summary["runs"])}, reinit=True)
        cols = ["name", "size", "precision", "L_pt", "R0_b3b4_p1", "final_b3b4_p1", "final_overall_p1", "R_ref", "Slope_B", "A_inf"]
        table = wandb.Table(columns=cols)
        for r in summary["runs"]:
            table.add_data(r["name"], r["size"], r["precision"], r["L_pt"], r["R0"],
                           r["final_b3b4_p1"], r["final_overall_p1"], r["R_ref"], r["B"], r["A_inf"])
        wandb.log({"sft_and_rl_summary": table})
        sft_run.finish()

    # 18 individual Stage 1 Sync RL runs
    for r in summary["runs"]:
        name = r["name"]
        if f"s1rl_{name}" in existing:
            print(f"Skipping existing s1rl_{name}", flush=True)
            continue
        d = ROOT / "results" / "stage1_sync_rl" / name
        run = wandb.init(
            project=PROJECT, group="stage1-sync-rl", name=f"s1rl_{name}",
            tags=["stage1-sync-rl", r["precision"], r["size"]],
            config={
                "size": r["size"], "precision": r["precision"], "N": r["N"], "T": r["T"],
                "L_pt": r["L_pt"], "R0_b3b4": r["R0"], "R_ref": r["R_ref"], "Slope_B": r["B"], "A_inf": r["A_inf"],
            },
            reinit=True,
            settings=wandb.Settings(init_timeout=120),
        )
        # Index B3-B4 eval points by step
        val_by_step = {p["step"]: p for p in r["traj"]}
        if r["R0"] is not None:
            wandb.log({"val/b3b4_pass@1": r["R0"]}, step=0)

        # Deduplicate metrics.jsonl by step (keep latest entry per step)
        by_step = {}
        for line in (d / "metrics.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            by_step[int(m.get("step", 0))] = m

        for step in sorted(by_step.keys()):
            m = by_step[step]
            payload = {k: v for k, v in m.items() if k != "step" and isinstance(v, (int, float))}
            if step in val_by_step:
                payload["val/b3b4_pass@1"] = val_by_step[step]["b3b4"]
                payload["rl/C_rl_flops"] = val_by_step[step]["C_rl"]
                payload["rl/log10_C_rl"] = val_by_step[step]["log10_C"]
            wandb.log(payload, step=step)

        # Summary final B1-B5 eval
        for k, v in r["full_eval"].items():
            run.summary[f"final/{k}"] = v
        run.summary["final/b3b4_pass@1"] = r["final_b3b4_p1"]
        run.finish()


if __name__ == "__main__":
    upload_sft_and_rl()
    print("ALL_WANDB_UPLOADS_COMPLETE")
