"""Run numerical and model integration checks before spending a training slot."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .lag import Lag
from .precision import MODES, Projection, e4mx, quantize
from .rollout import rollout
from .train import ADAM, CONTEXT, GROUP, Device, Model, check_behavior, rl_loss, update


def precision_checks():
    grid = torch.linspace(-448, 448, 10001)
    torch.testing.assert_close(e4mx(grid, 3), grid.to(torch.float8_e4m3fn).float(), rtol=0, atol=0)
    operands = torch.zeros((2, 32))
    operands[:, :8] = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
    operands[:, 16:24] = 2 * operands[:, :8]
    torch.testing.assert_close(quantize(operands, "nvfp4", weight=False).float(), operands, rtol=.02, atol=0)
    activation = torch.randn((3, 16), requires_grad=True)
    weight = torch.randn((8, 16), requires_grad=True)
    upstream = torch.randn((3, 8))
    gradients = []
    outputs = []
    for mode in MODES:
        output = Projection.apply(activation, weight, mode)
        dx, dw = torch.autograd.grad(output, (activation, weight), upstream.to(torch.bfloat16))
        gradients.append((dx, dw))
        outputs.append(output)
        assert dx.dtype == torch.float32 and dw.dtype == torch.float32
        expected_dx = upstream.bfloat16().float() @ weight.bfloat16().float()
        expected_dw = upstream.bfloat16().float().T @ activation.bfloat16().float()
        torch.testing.assert_close(dx, expected_dx.bfloat16().float(), rtol=0, atol=0)
        torch.testing.assert_close(dw, expected_dw, rtol=0, atol=0)
        assert torch.isfinite(quantize(torch.zeros_like(weight), mode, weight=True)).all()
    for output in outputs[1:]:
        assert not torch.equal(outputs[0], output)
    for grad in gradients[1:]:
        torch.testing.assert_close(grad, gradients[0], rtol=0, atol=0)


def lag_checks():
    for offset in (0, 4, 16):
        lag = Lag(offset)
        states = {0: "initial"}
        for version in range(1, 40):
            states[version] = version
            states = {key: states[key] for key in lag.live(version)}
            assert lag.actor(version) in states
            assert version - lag.actor(version) == min(offset, version)
            assert len(states) <= offset + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "xla", "xla-cpu"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    # Register the XLA device before the process first enters autograd.
    device = Device(args.backend)
    torch.manual_seed(123)
    precision_checks()
    lag_checks()
    data = json.loads((args.data / "rl.json").read_text())
    fixture = torch.linspace(-7.9375, 8.125, 128).reshape(4, 32)
    for mode in MODES:
        for weight in (False, True):
            expected = quantize(fixture, mode, weight=weight)
            actual = quantize(device.tensor(fixture), mode, weight=weight).cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        model = Model(mode, 85, tiny=True).to(device.device)
        optimizer = torch.optim.AdamW(model.parameters(), capturable=device.mesh is not None, **ADAM)
        x = device.tensor(np.ones((4, 96), dtype=np.int64))
        loss = model(x).square().mean()
        update(model, optimizer, loss, device)
        ref = Model(mode, 85, tiny=True).to(device.device).requires_grad_(False)
        batch, scores, _ = rollout(model, [data[0]] * GROUP, range(GROUP), device, CONTEXT, thought_limit=1)
        check_behavior(batch, model)
        scores.fill(0)
        scores[0] = 1
        loss, _ = rl_loss(batch, scores, model, ref, device)
        update(model, optimizer, loss, device)
        print(args.backend, mode, "PASS", flush=True)


if __name__ == "__main__":
    main()
