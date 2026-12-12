"""Export a task head to ONNX and numerically check it against PyTorch.

    python -m pocuskit.export_onnx --weights pocuskit/weights/head_ellipse.pt \
        --out runs/head_ellipse.onnx

The exported graph has a fixed 256x256 input and a dynamic batch dimension.
The U-Net downsamples twice, so arbitrary HxW only works when both sides are
multiples of 4; exporting them as dynamic would produce a graph that crashes in
the skip-connection ``torch.cat`` for most sizes. Requires ``onnx`` +
``onnxruntime`` (``pip install "pocuskit[onnx]"``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import load_checkpoint

__all__ = ["export", "verify"]


def export(weights: str | Path, out: str | Path, size: int = 256, opset: int = 17) -> Path:
    model, _ = load_checkpoint(str(weights))
    model.eval()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 1, size, size)
    try:
        import onnx  # noqa: F401
    except ImportError:
        raise SystemExit('ONNX export needs onnx + onnxruntime: pip install "pocuskit[onnx]"')
    torch.onnx.export(
        model, dummy, str(out),
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset, do_constant_folding=True, dynamo=False,
    )
    return out


def verify(weights: str | Path, onnx_path: str | Path, size: int = 256, seed: int = 0) -> dict:
    import onnxruntime as ort

    model, _ = load_checkpoint(str(weights))
    rng = np.random.default_rng(seed)
    x = rng.random((1, 1, size, size), dtype=np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": x})[0]
    return {"max_abs_diff": float(np.abs(ref - got).max()),
            "mean_abs_diff": float(np.abs(ref - got).mean()),
            "shape_ok": bool(ref.shape == got.shape)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    path = export(args.weights, args.out, args.size, args.opset)
    info = {"weights": str(args.weights), "onnx": str(path), "size": args.size,
            "opset": args.opset, "bytes": path.stat().st_size}
    if not args.no_check:
        info.update(verify(args.weights, path, args.size))
    print(json.dumps(info, indent=1))
    (path.with_suffix(".json")).write_text(json.dumps(info, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
