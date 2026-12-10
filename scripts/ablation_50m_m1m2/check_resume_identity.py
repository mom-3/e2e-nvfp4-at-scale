"""Exercise the real spot-worker restore gate with genuine serialized mixed-arm checkpoints."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from omegaconf import OmegaConf

from check_checkpoint_identity import tiny_worker
from check_cpu import composed_matrix
from llm_tokens.chess.rl_identity import checkpoint_identity, treatment_sha256
from worker_state import Worker, recovery_hashes

DIGEST = "a" * 40


def check(sft):
    configs = dict(composed_matrix(sft))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        run = root / "run"
        run.mkdir()
        config = configs["A05"]
        OmegaConf.save(config, run / "config.yaml", resolve=True)
        treatment = checkpoint_identity(config.actor_rollout_ref)
        (run / "startup_ok.json").write_text(
            json.dumps(
                dict(
                    arm="A05",
                    commit=DIGEST,
                    instance_id="100",
                    treatment_identity=treatment,
                    treatment_sha256=treatment_sha256(treatment),
                )
            )
        )
        with patch.dict(os.environ, ARM="A05", CODE_COMMIT=DIGEST, RUN_DIR=str(run), INSTANCE_ID="100"):
            process = Worker()
        signature = dict(process.identity, **process.treatment)
        process.require_receipt(signature)
        for key in (
            "treatment_identity",
            "loss_mode",
            "backward_precision",
            "treatment_sha256",
            "config_sha256",
        ):
            try:
                process.require_receipt({**signature, key: "cross-arm"})
            except ValueError:
                pass
            else:
                raise AssertionError(key)
        for arm in ("A07", "A05"):
            staging = root / arm
            folder = staging / "global_step_50"
            folder.mkdir(parents=True)
            tiny_worker(configs[arm].actor_rollout_ref).save_checkpoint(folder / "actor", None, 50)
            (folder / "data.pt").write_bytes(b"state")
            (folder / "prompt_filter.pt").write_bytes(b"state")
            (staging / "train.log").write_text("fixture\n")
            (staging / "metrics.jsonl").write_text(
                "".join(json.dumps({"step": n}) + "\n" for n in range(1, 51))
            )
            (staging / "latest_checkpointed_iteration.txt").write_text("50")
            archive = root / (arm + ".tar")
            subprocess.run(
                [
                    "tar",
                    "-cf",
                    archive,
                    "-C",
                    staging,
                    "global_step_50",
                    "train.log",
                    "metrics.jsonl",
                    "latest_checkpointed_iteration.txt",
                ],
                check=True,
            )
            with TemporaryDirectory(dir=run) as tmp:
                try:
                    process.install_staged(
                        archive, Path(tmp), 50, expected_hashes=recovery_hashes(staging, 50)
                    )
                except ValueError:
                    if arm == "A05":
                        raise
                    assert (
                        not (run / "global_step_50").exists()
                        and not (run / "latest_checkpointed_iteration.txt").exists()
                    )
                else:
                    assert arm == "A05" and (run / "latest_checkpointed_iteration.txt").read_text() == "50"
    print(
        "PASS: genuine A05 recovery; same-precision A07 substitution and corrupt outer signatures rejected before state installation"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", type=Path, required=True)
    check(parser.parse_args().sft)
