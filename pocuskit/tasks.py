"""Task layer: one call -> one structured result.

``run_task`` is the entry point the CLI and any downstream tool should use.
It handles loading, optional black-border cropping, inference, mask cleanup,
measurement and JSON serialisation in one place.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from .infer import largest_component, predict_probs, restore
from .measure import bbox, centroid, circumference, ellipse_from_mask, equivalent_diameter
from .model import load_checkpoint
from .preprocess import auto_crop, load_gray

__all__ = ["TASKS", "StrictCheckError", "run_task", "list_tasks"]


class StrictCheckError(ValueError):
    """Raised with ``strict=True`` when a result ran but is meaningless.

    It subclasses ``ValueError`` so older ``except ValueError`` handlers still
    catch it; catch it directly when you want to skip a frame in batch work
    rather than retry it.
    """


# key -> (checkpoint, output channel or None for heatmaps, postprocess)
TASKS = {
    "hip": ("hip_box.pt", 0, "largest"),
    "hip_landmarks": ("hip_kp.pt", None, None),
    "head": ("head_ellipse.pt", 0, "largest"),
    "thorax": ("fetal_thorax_box.pt", 0, "largest"),
    "heart": ("fetal_cardiac.pt", 0, "largest"),
}

_MODEL_CACHE: dict = {}
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE_MAX = 8   # there are only five checkpoints; headroom for custom weights_dir


def _load(weights_dir: Path, ckpt_name: str):
    """Cache behind a lock, so a concurrent first call loads once and never sees a half-built model."""
    key = (str(Path(weights_dir)), ckpt_name)
    hit = _MODEL_CACHE.get(key)
    if hit is not None:
        return hit
    with _MODEL_CACHE_LOCK:                 # a concurrent first call loads only once
        hit = _MODEL_CACHE.get(key)
        if hit is None:
            hit = load_checkpoint(str(Path(weights_dir) / ckpt_name))
            if len(_MODEL_CACHE) >= _MODEL_CACHE_MAX:
                _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))   # plain FIFO, so custom dirs cannot grow forever
            _MODEL_CACHE[key] = hit
    return hit


_MEASURE = {
    "hip": ("equivalent_diameter", "circle"),
    "head": ("circumference_px", "ellipse"),
}


def list_tasks() -> dict:
    return {name: {"checkpoint": ckpt, "channels": "heatmap" if ch is None else 1}
            for name, (ckpt, ch, _) in TASKS.items()}


def run_task(
    image,
    task: str = "hip",
    weights_dir: Path | None = None,
    thr: float = 0.5,
    crop: bool = False,
    pixel_size_mm: float | None = None,
    return_mask: bool = False,
    strict: bool = False,
    min_coverage: float = 0.002,
    min_peak: float = 0.5,
):
    """Segment one image and return a JSON-serialisable dict.

    With ``return_mask=True`` returns ``(result, mask)`` where ``mask`` is a
    uint8 array in the original image geometry, so callers do not have to run
    the network twice to save a mask.  Landmark tasks (``hip_landmarks``) have
    no mask: they return ``(result, None)`` — callers must handle that.

    ``strict=True`` turns a run that produced something meaningless into a
    ``StrictCheckError``: an empty mask, coverage below ``min_coverage``, a
    landmark peak below ``min_peak``, or a non-positive measured size. The
    default ``False`` keeps the original behaviour and returns
    ``status="empty_mask"`` instead.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {sorted(TASKS)}")
    if not (0.0 < float(thr) < 1.0):
        raise ValueError(f"thr must be in (0, 1), got {thr}; 0.5 is the default")
    if pixel_size_mm is not None:
        ps = float(pixel_size_mm)
        if not np.isfinite(ps) or ps <= 0:
            raise ValueError(
                f"pixel_size_mm must be a positive finite number (mm per pixel), got {pixel_size_mm}"
            )
    if strict:
        if not (0.0 <= float(min_coverage) < 1.0):
            raise ValueError(f"min_coverage must be in [0, 1), got {min_coverage}")
        if not (0.0 <= float(min_peak) <= 1.0):
            raise ValueError(f"min_peak must be in [0, 1], got {min_peak}")
    ckpt_name, channel, post = TASKS[task]
    weights_dir = Path(weights_dir) if weights_dir else Path(__file__).parent / "weights"

    gray = load_gray(image)
    h, w = gray.shape[:2]
    crop_gray, (x0, y0, x1, y1) = auto_crop(gray, enabled=crop)

    t0 = time.perf_counter()
    ckpt_path = Path(weights_dir) / ckpt_name
    if not ckpt_path.exists():
        raise ValueError(
            f"checkpoint {ckpt_path} not found; if this is a pip install the package is "
            f"incomplete, reinstall with pip install --force-reinstall pocuskit"
        )
    model, meta = _load(weights_dir, ckpt_name)
    prob = predict_probs(model, crop_gray)
    elapsed = (time.perf_counter() - t0) * 1000.0

    result = {
        "status": "ok",
        "task": task,
        "checkpoint": ckpt_name,
        "channel": channel,
        "input": {
            # str() is required: Path is not a JSON type, and passing one through
            # makes json.dumps fail in the caller
            "path": str(image) if isinstance(image, (str, Path)) else f"<array {h}x{w}>",
            "width": int(w), "height": int(h), "crop": [x0, y0, x1, y1],
        },
        "runtime_ms": round(elapsed, 1),
        "threshold": thr,
    }

    if channel is None:  # landmark heatmaps
        heat = prob if prob.ndim == 3 else prob[None]
        peaks = []
        for i in range(heat.shape[0]):
            yy, xx = np.unravel_index(int(np.argmax(heat[i])), heat[i].shape)
            peaks.append({
                "channel": i,
                # heatmap cells are pixel centres; without the 0.5 the position on
                # a large image is systematically half a cell to the upper left
                "x": float((xx + 0.5) * (x1 - x0) / heat[i].shape[1] + x0),
                "y": float((yy + 0.5) * (y1 - y0) / heat[i].shape[0] + y0),
                "score": float(heat[i].max()),
            })
        result["landmarks"] = peaks
        if strict:
            # The Graf alpha angle needs all three points right, so the gate uses
            # the weakest peak; taking max would let a frame through when two
            # points flew off and one stayed put.
            worst = min((p["score"] for p in peaks), default=0.0)
            if worst < float(min_peak):
                raise StrictCheckError(
                    f"strict: landmark confidence too low (worst {worst:.2f} < min_peak={min_peak}); "
                    "this image is likely not the target view, or one point flew off; "
                    "try another image or lower min_peak deliberately"
                )
        return (result, None) if return_mask else result

    if prob.ndim == 3 and channel >= prob.shape[0]:
        raise ValueError(
            f"task {task} needs channel {channel}, but {ckpt_name} outputs only "
            f"{prob.shape[0]} channel(s); check that the channel number in the TASKS "
            "table matches the checkpoint"
        )
    plane = prob if prob.ndim == 2 else prob[channel]
    mask = restore(plane, crop_gray.shape, thr=thr)
    if post == "largest":
        mask = largest_component(mask)
    full = np.zeros((h, w), dtype=np.uint8)
    full[y0:y1, x0:x1] = mask

    area = int((full > 0).sum())
    result["segmentation"] = {
        "coverage": round(area / float(h * w), 5),
        "area_px": area,
        "bbox": bbox(full),
        "centroid": [round(v, 1) for v in centroid(full)],
    }

    if task == "head":
        ell = ellipse_from_mask(full)
        hc_px = circumference(full)
        result["measurement"] = {
            "kind": "ellipse",
            "ellipse": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ell.items() if k != "ok"},
            "hc_px": round(hc_px, 1),
        }
        if pixel_size_mm:
            result["measurement"]["hc_mm"] = round(hc_px * pixel_size_mm, 1)
    else:
        d_px = equivalent_diameter(full)
        meas = {"kind": "circle", "diameter_px": round(d_px, 1)}
        if pixel_size_mm:
            meas["diameter_mm"] = round(d_px * pixel_size_mm, 2)
        result["measurement"] = meas

    if area == 0:
        result["status"] = "empty_mask"
    elif float(result["measurement"].get("hc_px" if task == "head" else "diameter_px", 0.0)) <= 0:
        # A 1-9 pixel speckle passes the threshold but fits neither an ellipse nor
        # an equivalent diameter, so it cannot count as "ok"; otherwise the caller
        # gets hc_px=0.0 and believes the measurement succeeded.
        result["status"] = "unmeasurable"

    if strict:
        cov = result["segmentation"]["coverage"]
        if area == 0:
            raise StrictCheckError(
                f"strict: no pixels segmented (empty_mask); task {task} may not apply to "
                f"this image, or thr={thr} is too high"
            )
        if cov < float(min_coverage):
            raise StrictCheckError(
                f"strict: coverage {cov:.4f} is below min_coverage={min_coverage}; "
                "usually this means one bright speckle was picked up, so review this image"
            )
        meas = result.get("measurement") or {}
        key = "hc_px" if task == "head" else "diameter_px"
        if float(meas.get(key, 0.0)) <= 0:
            raise StrictCheckError(
                f"strict: {key} came out non-positive ({meas.get(key)}), so the result is unusable"
            )
    return (result, full) if return_mask else result
