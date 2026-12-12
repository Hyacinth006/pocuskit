"""Shared helpers: data-root resolution, metrics, JSON emission."""
from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
REPO = Path(__file__).resolve().parents[1]


def data_root(cli_value: str | None, hint: str) -> Path:
    """Priority: --data > $POCUSKIT_DATA > clear error."""
    cand = cli_value or os.environ.get("POCUSKIT_DATA")
    if not cand:
        sys.exit(
            f"no data root: pass --data or set POCUSKIT_DATA\n"
            f"  example: python benchmarks/{Path(sys.argv[0]).name} --data /path/to/data/HC18  ({hint})"
        )
    root = Path(cand).expanduser().resolve()
    if not root.exists():
        sys.exit(f"data root does not exist: {root}")
    return root


def data_label(root: Path) -> str:
    """Write the data root as a committable label, never an absolute path.

    Prefers ``<POCUSKIT_DATA>/<subdir>``; outside that, only the last directory
    name survives.  That way a user rerunning the benchmark does not write their
    own machine path into results/*.json (check_repo would flag it).
    """
    root = Path(root).resolve()
    env = os.environ.get("POCUSKIT_DATA")
    if env:
        try:
            return "<POCUSKIT_DATA>/" + root.relative_to(Path(env).expanduser().resolve()).as_posix()
        except ValueError:
            pass
    return root.name


def stats(err: np.ndarray, gt: np.ndarray | None = None) -> dict:
    err = np.asarray(err, dtype=float)
    out = {
        "n": int(err.size),
        "mae": round(float(np.abs(err).mean()), 3),
        "median": round(float(np.median(np.abs(err))), 3),
        "p90": round(float(np.percentile(np.abs(err), 90)), 3),
        "max": round(float(np.abs(err).max()), 3),
    }
    if gt is not None:
        out["within_5pct"] = round(float((np.abs(err) / np.asarray(gt) <= 0.05).mean()), 4)
        out["bias_pct"] = round(float(100 * np.mean(err / np.asarray(gt))), 2)
    return out


def dice(a, b) -> float:
    """Dice coefficient; **empty vs empty counts as 1.0** (same as train/train.py:dice_np).

    eps goes into the numerator too: otherwise "GT empty and prediction empty"
    comes out as 0 and a perfect frame is counted as a failure.  This project's
    evaluation sets contain no empty GT, so the historical numbers are unaffected.
    """
    a = np.asarray(a) > 0
    b = np.asarray(b) > 0
    eps = 1e-6
    return float((2 * np.logical_and(a, b).sum() + eps) / (a.sum() + b.sum() + eps))


def emit(name: str, payload: dict, rows: list[tuple[str, object]]) -> None:
    payload = {
        "benchmark": name,
        "date": date.today().isoformat(),
        # Write only in-repo relative labels, never an absolute local path:
        # check_repo treats absolute paths as leaks, and results someone else
        # produces should not carry my home directory.
        "weights": "pocuskit/weights (from the installed package)",
        **payload,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{name}.json"
    # allow_nan=False: an empty result or denominator makes numpy produce nan,
    # and nan is not legal JSON.  Better to fail here than hand the next person
    # a results file containing NaN.
    try:
        text = json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False)
    except ValueError as exc:
        raise SystemExit(f"{name}: NaN/Inf in the results ({exc}); usually no sample matched "
                         "or the denominator is empty. Check that --data points at the right "
                         "directory and that masks are paired") from None
    out.write_text(text, encoding="utf-8")
    width = max(len(k) for k, _ in rows)
    print(f"\n{name}")
    print("-" * (width + 16))
    for k, v in rows:
        print(f"{k:<{width}}  {v}")
    print(f"\n-> {out}")
