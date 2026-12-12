"""Smoke tests: every bundled checkpoint loads, forwards, and stays small."""

import numpy as np
import torch

from pocuskit import WEIGHTS_DIR, load_checkpoint, num_params, predict_probs
from pocuskit.model import POCUSKit

WEIGHTS = sorted(WEIGHTS_DIR.glob("*.pt"))


def test_architecture_is_tiny():
    assert num_params(POCUSKit(base=16, out=1)) == 117_393
    assert num_params(POCUSKit(base=16, out=3)) == 117_427


def test_every_weight_loads_and_forwards():
    assert WEIGHTS, "no weights found"
    for path in WEIGHTS:
        model, meta = load_checkpoint(str(path))
        x = torch.zeros(1, 1, 256, 256)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, meta["out"], 256, 256), path.name
        assert num_params(model) < 130_000, path.name


def test_predict_probs_shape_and_range():
    model, _ = load_checkpoint(str(WEIGHTS_DIR / "hip_box.pt"))
    img = (np.random.default_rng(0).random((300, 400)) * 255).astype(np.uint8)
    prob = predict_probs(model, img)
    assert prob.shape == (256, 256)
    assert 0.0 <= float(prob.min()) and float(prob.max()) <= 1.0
