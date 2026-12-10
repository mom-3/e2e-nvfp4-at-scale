"""Check terminal puzzle/draw alignment and replay a batch-interrupted evaluation on CPU."""

from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from omegaconf import OmegaConf
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from verl import DataProto

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chess_grpo"))
import eval_full_benchmark as benchmark


def check():
    with tempfile.TemporaryDirectory() as temp, ExitStack() as mocks:
        root = Path(temp)
        model_dir = root / "sft"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        for tier in benchmark.TIERS:
            # Reverse lexical order so sorting IDs independently of outcomes would be detected.
            table = pa.Table.from_pylist(
                [{"extra_info": {"PuzzleId": tier + suffix}} for suffix in ("Z", "T", "B")]
            )
            pq.write_table(table, root / f"test_{tier}.parquet")
        cfg = OmegaConf.create(
            {
                "custom_reward_function": {"path": ""},
                "data": {},
                "reward_model": {},
                "actor_rollout_ref": {
                    "model": {"forward_precision": "nvfp4"},
                    "rollout": {
                        "max_model_len": 24,
                        "response_length": 8,
                        "seed": 42,
                        "calculate_log_probs": False,
                    },
                },
            }
        )
        reorder = False

        def dataset(path, *_):
            extra = pq.read_table(path, columns=["extra_info"]).column(0).to_pylist()
            if reorder:
                extra = list(reversed(extra))
            return [
                {
                    "extra_info": info,
                    "input_ids": torch.tensor([3]),
                    "attention_mask": torch.tensor([1]),
                    "position_ids": torch.tensor([0]),
                }
                for info in extra
            ]

        batch_counter = 0
        stop_on_batch = None

        class SimulatedInterruption(Exception):
            pass

        class Policy:
            def __init__(self, config, *_):
                self.rollout = SimpleNamespace(generator=torch.Generator().manual_seed(config.rollout.seed))

            def generate(self, data):
                nonlocal batch_counter
                batch_counter += 1
                if batch_counter == stop_on_batch:
                    raise SimulatedInterruption()
                return DataProto.from_dict(
                    tensors={"draw": torch.randint(0, 2, (len(data), 1), generator=self.rollout.generator)}
                )

        def reward(data, return_dict):
            # Two canary puzzles stamp unique draw patterns, the last uses the sampler RNG.
            expected = {
                str(tier) + s: [int(k == j) for k in range(8)]
                for tier in benchmark.TIERS
                for j, s in enumerate(("Z", "T"))
            }
            draws = data.batch["draw"].clone()
            for i, info in enumerate(data.non_tensor_batch["extra_info"]):
                if info["PuzzleId"] in expected:
                    draws[i, 0] = expected[info["PuzzleId"]][i % 8]
            return {"reward_tensor": draws}

        for name, value in dict(
            hf_tokenizer=lambda *a, **kw: None,
            prepare_training_model=lambda *a, **kw: None,
            install_attention=lambda *a: None,
            BenchmarkPolicy=Policy,
            create_rl_dataset=dataset,
            load_reward_manager=lambda *a, **kw: reward,
        ).items():
            mocks.enter_context(patch.object(benchmark, name, value))
        mocks.enter_context(
            patch.object(benchmark.AutoModelForCausalLM, "from_pretrained", return_value=torch.nn.Module())
        )

        def run(progress=None, *, per_puzzle=True):
            return benchmark.evaluate(
                cfg, None, root, 2, 42, sft_export=model_dir, progress_path=progress, per_puzzle=per_puzzle
            )

        uninterrupted = run()
        assert "per_puzzle" not in run(per_puzzle=False)
        rows = uninterrupted["per_puzzle"]
        for tier in benchmark.TIERS:
            assert rows[tier][0] == {"puzzle_id": tier + "Z", "outcomes": [1, 0, 0, 0, 0, 0, 0, 0]}
            assert rows[tier][1] == {"puzzle_id": tier + "T", "outcomes": [0, 1, 0, 0, 0, 0, 0, 0]}
        batch_counter = 0
        stop_on_batch = 2
        progress = root / "full_eval.progress.pt"
        try:
            run(progress)
        except SimulatedInterruption:
            pass
        else:
            raise AssertionError("Did not interrupt evaluation")
        stop_on_batch = None
        resumed = run(progress)
        assert json.dumps(resumed, sort_keys=True) == json.dumps(uninterrupted, sort_keys=True)
        reorder = True
        try:
            run(progress)
        except ValueError as exc:
            assert "order differs" in str(exc)
        else:
            raise AssertionError("Reordered rows were accepted while resuming")
    print("PASS: physical puzzle IDs, 8 ordered binary draws, RNG-correct resume, reordered-row rejection")


if __name__ == "__main__":
    check()
