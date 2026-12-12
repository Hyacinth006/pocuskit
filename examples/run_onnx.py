"""Export the head head to ONNX once, then check ONNX Runtime against PyTorch.

    python examples/run_onnx.py

Needs the optional extras: pip install ".[onnx]" (onnx + onnxruntime).
Useful on macOS/Apple Silicon, where the whole torch wheel is a 60 MB+ download
and a 461 KB ONNX graph + onnxruntime is enough to serve the five heads.
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pocuskit import WEIGHTS_DIR, load_checkpoint, predict_probs  # noqa: E402
from pocuskit.export_onnx import export  # noqa: E402


def main() -> None:
    ckpt = WEIGHTS_DIR / "head_ellipse.pt"
    out = Path(tempfile.gettempdir()) / "pocuskit_head.onnx"
    export(ckpt, out)

    model, _ = load_checkpoint(ckpt)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    frame = (rng.random((256, 256)) * 255).astype(np.uint8)
    x = (frame.astype(np.float32) / 255.0)[None, None]

    prob_torch = predict_probs(model, frame)
    logits = sess.run(None, {"image": x})[0][0, 0]
    prob_onnx = 1.0 / (1.0 + np.exp(-logits))

    tensor = torch.from_numpy(x)
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(50):
            model(tensor)
        ms_torch = (time.perf_counter() - t0) / 50 * 1e3
    t0 = time.perf_counter()
    for _ in range(50):
        sess.run(None, {"image": x})
    ms_onnx = (time.perf_counter() - t0) / 50 * 1e3

    print(f"onnx {out.stat().st_size / 1024:.0f} KB | "
          f"max |torch - ort| = {np.abs(prob_torch - prob_onnx).max():.2e} | "
          f"torch {ms_torch:.1f} ms / onnxruntime {ms_onnx:.1f} ms per frame")


if __name__ == "__main__":
    main()
