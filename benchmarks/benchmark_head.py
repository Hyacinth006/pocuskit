"""Head circumference on the 999 HC18 training frames (the shipped head_ellipse).

Recomputes the README numbers: MAE / median / p90 / <=5% versus the CSV ground
truth, plus the Dice of the predicted ellipse against a GT ellipse fitted to the
annotation contour (the same post-processing the package uses).

    python benchmarks/benchmark_head.py --data /path/to/data/HC18
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

try:
    import cv2
except ImportError:
    raise SystemExit('the benchmark needs OpenCV: pip install "pocuskit[bench]"') from None
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks._common import data_label, data_root, dice, emit, stats  # noqa: E402
from pocuskit import run_task  # noqa: E402


def ramanujan(d1: float, d2: float) -> float:
    a, b = d1 / 2.0, d2 / 2.0
    return float(np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b))))


def gt_ellipse(ann: np.ndarray):
    """Return (filled ellipse mask, (d1, d2)) fitted to the annotation contour."""
    cnts = cv2.findContours((ann > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cnts:
        return None
    pts = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    if len(pts) < 5:
        return None
    ell = cv2.fitEllipse(pts)
    out = np.zeros_like(ann, dtype=np.uint8)
    cv2.ellipse(out, ell, 255, -1)
    return out > 0, (float(ell[1][0]), float(ell[1][1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="directory with training_set/ and training_set_pixel_size_and_HC.csv")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    root = data_root(args.data, "HC18")

    table = root / "training_set_pixel_size_and_HC.csv"
    if not table.exists():
        raise SystemExit(f"{table} not found; the HC18 csv must sit next to training_set/ (unzip training_set.zip first)")
    rows = list(csv.DictReader(table.open(encoding="utf-8")))
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]

    err, gt, dices, ratios, ms = [], [], [], [], []
    fails = 0
    for r in rows:
        name = r["filename"].strip()
        img = root / "training_set" / name
        ann_path = root / "training_set" / name.replace(".png", "_Annotation.png")
        if not img.exists():
            continue
        ps, truth = float(r["pixel size"]), float(r["head circumference (mm)"])
        res, mask = run_task(img, task="head", pixel_size_mm=ps, return_mask=True)
        if res["status"] != "ok":
            fails += 1        # empty or geometry-less frames are counted, never silently dropped
            continue
        err.append(res["measurement"]["hc_mm"] - truth)
        gt.append(truth)
        ms.append(res["runtime_ms"])
        if ann_path.exists():
            ann = cv2.imread(str(ann_path), 0)
            gef = gt_ellipse(ann)
            if gef is not None:
                gef_mask, (d1, d2) = gef
                dices.append(dice(mask, gef_mask))
                ratios.append(ramanujan(d1, d2) * ps / truth)

    if not err:
        raise SystemExit(f"no frame under {root} produced a result (missing images or every status!=ok); nothing to summarise")
    if not ms:
        raise SystemExit("no runtime samples; check that run_task was actually called")
    s = stats(np.array(err), np.array(gt))
    payload = {
        "data": data_label(root),
        "task": "head",
        "frames_failed": fails,
        "hc_error_mm": s,
        "dice_vs_gt_ellipse": ({"n": len(dices), "mean": round(float(np.mean(dices)), 4),
                                "median": round(float(np.median(dices)), 4)} if dices else {"n": 0, "note": "no *_Annotation.png"}),
        "gt_ellipse_over_csv": ({"n": len(ratios), "median": round(float(np.median(ratios)), 4)}
                                if ratios else {"n": 0, "note": "no annotation or no contour with 5+ points"}),
        "runtime_ms": {"median": round(float(np.median(ms)), 1), "mean": round(float(np.sum(ms)) / len(ms), 1)},
    }
    emit("benchmark_head", payload, [
        ("frames", s["n"]),
        ("frames failed (not scored)", fails),
        ("HC MAE (mm)", s["mae"]),
        ("HC median |err| (mm)", s["median"]),
        ("HC p90 |err| (mm)", s["p90"]),
        ("within 5%", f"{s['within_5pct'] * 100:.1f}%"),
        ("bias", f"{s['bias_pct']:+.1f}%"),
        ("Dice vs GT ellipse", payload["dice_vs_gt_ellipse"]["median"]),
        ("GT ellipse / CSV", payload["gt_ellipse_over_csv"]["median"]),
        ("median runtime (ms)", payload["runtime_ms"]["median"]),
    ])


if __name__ == "__main__":
    main()
