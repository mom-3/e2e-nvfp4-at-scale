"""Compare same-step WSD snapshots exported before and after a restart."""

import json
import tarfile

import torch

from pretrain_archive_inventory import OUT, rows, write
from pretrain_transition import Archive, run_pair


def main():
    torch.set_num_threads(1)
    objects = rows(OUT / "pretrain_archives.csv")
    all_members = rows(OUT / "pretrain_archive_members.csv")
    resumed = {}
    for size, steps in [("20m", [2098, 4196, 6294]), ("50m", [1754, 3508, 5262])]:
        branch = [
            a
            for a in objects
            if a["stage"] == "wsd" and ("neon-wsd-" + size + "-nvfp4") in a["object"]
        ]
        (primary,) = [a for a in branch if "-4x/final.tar" in a["object"]]
        for s in steps:
            label = "step_" + str(s)
            (base,) = [
                m
                for m in all_members
                if m["object"] == primary["object"] and m["directory"] == label
            ]
            for alt in branch:
                if alt == primary:
                    continue
                (other,) = [
                    m
                    for m in all_members
                    if m["object"] == alt["object"] and m["directory"] == label
                ]
                name = (
                    size
                    + "_"
                    + label
                    + "_"
                    + alt["object"].split("/")[-2].removeprefix("neon-wsd-")
                )
                resumed[name] = (s, primary, alt, base, other)
    detail = OUT / "pretrain_resume_layers.csv"
    summary = OUT / "pretrain_resume_summary.csv"
    detail.write_text("")
    summary.write_text("")
    audit = []
    for name, (step, primary, alt, a, b) in resumed.items():
        same = a["sha256"] == b["sha256"]
        with tarfile.open(alt["archive_path"], "r:") as t:
            receipt = next(m for m in t if m.name.endswith("latest/training_state.json"))
            latest_step = json.load(t.extractfile(receipt))["step"]
        audit.append(
            dict(
                name=name,
                step=step,
                resume_receipt_step=latest_step,
                beyond_receipt=step > latest_step,
                source=primary["object"] + "#" + primary["generation"],
                other=alt["object"] + "#" + alt["generation"],
                source_member=a["member"],
                other_member=b["member"],
                identical_export=same,
                source_sha=a["sha256"],
                other_sha=b["sha256"],
            )
        )
        if not same:
            run_pair(
                Archive(primary["archive_path"]).model("step_" + str(step)),
                Archive(alt["archive_path"]).model("step_" + str(step)),
                dict(
                    experiment="same_step_restart",
                    name=name,
                    precision="nvfp4",
                    start_step=step,
                    duration=0,
                    val_loss="",
                ),
                detail,
                summary,
            )
    write("pretrain_resume_lineage.csv", audit)


if __name__ == "__main__":
    main()
