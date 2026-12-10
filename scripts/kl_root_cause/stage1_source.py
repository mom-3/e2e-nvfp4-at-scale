"""Load the SHA-verified Stage 1 CPU projection implementation from Git."""

from functools import cache
import hashlib
from pathlib import Path
import subprocess
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEPLOYED = "e4a0be98ebef856886ec26bcb1800e78f4b242b7:llm_tokens/chess/projection_precision.py"
SOURCE_SHA = "3cf2c2aa9d4a1ab131fc3963c6dd63339efb1d006f65b3209cacee06bcd67be1"


@cache
def stage1_projection():
    code = subprocess.check_output(["git", "show", DEPLOYED], cwd=ROOT)
    if hashlib.sha256(code).hexdigest() != SOURCE_SHA:
        raise ValueError("Stage 1 source disagrees with the archived projection SHA-256")
    mod = ModuleType("stage1_projection_replay")
    exec(compile(code, DEPLOYED, "exec"), mod.__dict__)
    return mod
