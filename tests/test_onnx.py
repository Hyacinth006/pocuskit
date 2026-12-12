"""ONNX export equals PyTorch (skipped when the optional extras are absent)."""

import numpy as np

from pocuskit import WEIGHTS_DIR, load_checkpoint, predict_probs


def test_head_onnx_matches_torch(tmp_path):
    # Use pytest's temp dir: never write _exp_runs into the repo (check_repo flags it)
    tmp = tmp_path / "onnx_test"
    tmp.mkdir(parents=True, exist_ok=True)
    # Needs both extras, onnx (export) and onnxruntime (comparison); skip without either.
    import pytest

    pytest.importorskip("onnx", reason="only runs with pip install '.[onnx]'")
    pytest.importorskip("onnxruntime", reason="only runs with pip install '.[onnx]'")

    from pocuskit.export_onnx import export, verify

    ckpt = WEIGHTS_DIR / "head_ellipse.pt"
    out = export(ckpt, tmp / "head.onnx")
    info = verify(ckpt, out)
    assert info["shape_ok"] and info["max_abs_diff"] < 1e-3

    import onnxruntime as ort

    model, _ = load_checkpoint(ckpt)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    frame = (np.random.default_rng(0).random((256, 256)) * 255).astype(np.uint8)
    logits = sess.run(None, {"image": (frame / 255.0)[None, None].astype(np.float32)})[0][0, 0]
    prob = 1.0 / (1.0 + np.exp(-logits))
    assert np.abs(predict_probs(model, frame) - prob).max() < 1e-4
