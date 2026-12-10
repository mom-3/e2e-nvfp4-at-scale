"""Exercise promotion, immutable rejection, and inconsistent evidence on CPU."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import math_gate
from math_gate import MATH_ARMS, SFT_SHA, decide, validate_decision

commit = "f" * 40
votes = {a: dict(arm=a, commit=commit, sft_sha256=SFT_SHA, instance_id="175",
                 probe={"fast_ok": True}) for a in MATH_ARMS}
assert decide({}, commit) is None
assert decide(dict(list(votes.items())[:-1]), commit) is None
positive = decide(votes, commit)
assert validate_decision(positive, votes.get, commit) == "bounded"
failed = copy.deepcopy(votes)
failed["A13"]["probe"]["fast_ok"] = False
early = decide({"A13": failed["A13"]}, commit)
assert validate_decision(early, failed.get, commit) == "pilot"
assert decide(failed, commit)["tiling"] == "pilot"
for decision, evidence in ((early, votes), (positive, failed), (dict(early, tiling="bounded"), failed),
                           (positive, {}), (dict(early, commit="c" * 40), failed)):
    try:
        validate_decision(decision, evidence.get, commit)
    except ValueError:
        continue
    raise AssertionError("Invalid promotion was accepted")
# Exercise create-if-absent and a replacement VM reading the winning generation.
with TemporaryDirectory() as temp:
    directory = Path(temp)
    objects = {}

    def storage(command, *args, optional=False):
        assert command == "cp"
        if args[0] == "--if-generation-match=0":
            source, key = args[1:]
            if key in objects:
                raise RuntimeError("412 precondition")
            objects[key] = Path(source).read_bytes()
            return True
        key, destination = args
        if key not in objects:
            assert optional
            return False
        destination.write_bytes(objects[key])
        return True

    with patch.object(math_gate, "storage", storage):
        math_gate.put_once("gs://test", "decision", early, directory)
        math_gate.put_once("gs://test", "decision", positive, directory)
        winner = math_gate.read("gs://test", "decision", directory)
        assert validate_decision(winner, failed.get, commit) == "pilot"
        assert math_gate.read("gs://test", "missing", directory) is None
print("MATH_GATE_CPU_OK 5-pass promotion, early rejection, immutable vote and decision validation")
