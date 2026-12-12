"""Femoral-head Dice on Open Hip Dysplasia, reproducing the README 0.9742 / 0.9895 numbers.

157 frames, GT = ``*_label.png`` upsampled nearest to the image geometry.  The
labels are three-colour RGB and the femoral head is pure green (0,255,0); this
script uses the same extraction as ``train/dataset.py`` (``mask_mode="green"``).
Frames whose inference does not return ``status == "ok"`` are scored as Dice 0
and counted in ``frames_failed`` rather than silently dropped.

    python benchmarks/benchmark_hip.py --data /path/to/data/open-hip-dysplasia
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import cv2
except ImportError:
    raise SystemExit('the benchmark needs OpenCV: pip install "pocuskit[bench]"') from None
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks._common import data_label, data_root, dice, emit  # noqa: E402
from pocuskit import run_task  # noqa: E402

HOLDOUT = {"167855", "171554", "172534", "172535"}
GREEN = np.array([0, 255, 0])


def gt_mask(path: Path, shape) -> np.ndarray:
    """(H, W) bool; femoral head = pure green, same rule as train/dataset.py."""
    rgb = np.asarray(Image.open(path).convert("RGB").resize(
        (shape[1], shape[0]), Image.NEAREST), dtype=int)
    return (np.abs(rgb - GREEN).sum(-1) < 30)


def summarize(ds: list[float]) -> dict:
    if not ds:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p10": 0.0, "min": 0.0}
    a = np.array(ds)
    return {"n": int(a.size), "mean": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4),
            "p10": round(float(np.percentile(a, 10)), 4), "min": round(float(a.min()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="directory containing open-hip-dysplasia image/*.png and *_label.png")
    args = ap.parse_args()
    root = data_root(args.data, "open-hip-dysplasia")

    imgs = [p for p in sorted(root.rglob("*.png")) if "_label" not in p.name]
    full, held, ms, fails = [], [], [], 0
    for p in imgs:
        msk = p.with_name(p.stem + "_label.png")
        if not msk.exists():
            continue
        gray = cv2.imread(str(p), 0)
        if gray is None:
            continue
        gt = gt_mask(msk, gray.shape)
        res, mask = run_task(p, task="hip", return_mask=True)
        if res["status"] != "ok":
            fails += 1        # never skipped: failed frames count as Dice=0, or metrics get inflated
            d = 0.0
        else:
            d = dice(mask > 0, gt)
        full.append(d)
        ms.append(res["runtime_ms"])
        if p.name.split("_")[0] in HOLDOUT:
            held.append(d)

    if not full:
        raise SystemExit(f"no paired image/_label.png under {root}; no frame to report")
    f, h = summarize(full), summarize(held)
    payload = {"data": data_label(root), "frames_failed": fails, "dice_full": f, "dice_holdout": h,
               "runtime_ms": {"median": round(float(np.median(ms)), 1)}}
    emit("benchmark_hip", payload, [
        ("frames", f["n"]),
        ("frames failed (scored as Dice 0)", fails),
        ("Dice mean (full)", f["mean"]),
        ("Dice median (full)", f["median"]),
        ("Dice p10 (full)", f["p10"]),
        ("Dice mean (55 holdout)", f"{h['mean']}  n={h['n']}"),
        ("Dice median (55 holdout)", h["median"]),
        ("median runtime (ms)", payload["runtime_ms"]["median"]),
    ])


if __name__ == "__main__":
    main()
