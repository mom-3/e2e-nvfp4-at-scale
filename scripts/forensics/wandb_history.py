"""Export full unsampled W&B history, linked tables, file and artifact inventories."""

import json
from pathlib import Path
import wandb

PROJECT = "johnzhang2366-columbia-university/e2e-nvfp4"
OUT = Path("/tmp/forensics_ckpts/wandb")
OUT.mkdir(exist_ok=True, parents=True)
api = wandb.Api(timeout=120)
manifest = []
for run in api.runs(PROJECT, per_page=100):
    path = OUT / run.id
    path.mkdir(exist_ok=True)
    keys = set()
    n = 0
    with (path / "history.jsonl").open("w") as out:
        for row in run.scan_history(page_size=500):
            print(json.dumps(row, default=str), file=out)
            keys.update(row)
            n += 1
    files = [f.name for f in run.files()]
    for f in files:
        if "table" in f and f.endswith(".json"):
            run.file(f).download(root=str(path), replace=True)
    artifacts = []
    for a in run.logged_artifacts():
        entries = list(a.manifest.entries)
        artifacts.append(dict(name=a.name, type=a.type, entries=entries))
        for e in entries:
            if e.endswith(".table.json"):
                a.get_entry(e).download(root=str(path))
    manifest.append(
        dict(
            id=run.id,
            name=run.name,
            group=run.group,
            state=run.state,
            rows=n,
            keys=sorted(keys),
            files=files,
            artifacts=artifacts,
            config=run.config,
            summary=dict(run.summary),
        )
    )
    print(run.name, n, flush=True)
    (OUT / "runs.json").write_text(json.dumps(manifest, indent=2, default=str))
