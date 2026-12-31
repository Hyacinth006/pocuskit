"""Inference helpers: image -> probability map -> binary mask."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

__all__ = ["predict_probs", "predict_probs_letterbox", "letterbox", "restore_letterbox",
           "binarize", "upsample_to", "restore", "largest_component"]


def _as_gray_uint8(image) -> np.ndarray:
    """Accept a path, a PIL image, or an array and return a 2-D uint8 array.

    Shares one path with :func:`pocuskit.preprocess.load_gray`, so the same frame
    cannot arrive at a different grayscale through two entry points.
    """
    from .preprocess import load_gray

    return load_gray(image)


def predict_probs(model, image, size: int = 256) -> np.ndarray:
    """Run the network and return probabilities.

    Single-output heads return ``(size, size)``; multi-output heads (e.g. the
    thorax/heart checkpoints with ``out=2``) return ``(out, size, size)``.

    ``image`` may be a path, a PIL image, or a ndarray. The input is resized to
    ``size`` x ``size``, scaled to [0, 1] and fed as a single-channel batch.
    """
    gray = _as_gray_uint8(image)
    pil = Image.fromarray(gray).resize((size, size), Image.BILINEAR)
    x = np.asarray(pil, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(x)[None, None]
    tensor = tensor.to(_model_device(model))
    with torch.no_grad():
        logits = model(tensor)
    prob = torch.sigmoid(logits)[0].cpu().numpy()
    return prob[0] if prob.shape[0] == 1 else prob


def _model_device(model) -> torch.device:
    """Send the input to the device the weights are on; never assume CPU."""
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


def binarize(prob: np.ndarray, thr: float = 0.5) -> np.ndarray:
    return (prob >= thr).astype(np.uint8) * 255


def upsample_to(mask: np.ndarray, shape) -> np.ndarray:
    """Nearest-neighbour resize back to the original image size."""
    h, w = shape[:2]
    return np.asarray(Image.fromarray(mask).resize((w, h), Image.NEAREST))


def restore(prob: np.ndarray, shape, thr: float = 0.5) -> np.ndarray:
    """Resize the probability map bilinearly, then threshold (0/255 output).

    This is the path the original project used, and it gives slightly cleaner
    boundaries than thresholding at 256 and upsampling with nearest neighbour.
    """
    prob = np.asarray(prob)
    if prob.ndim != 2:
        raise ValueError(
            f"restore accepts a 2-D probability map, got shape {prob.shape}; "
            "for multi-channel checkpoints (out>1) select a channel first, e.g. prob[0] (heart in fetal_cardiac.pt)"
        )
    if prob.size == 0:
        raise ValueError("restore received an empty probability map; check that the network actually ran upstream")
    # Callers may hand over raw logits (ONNX output) or unnormalised scores; clip
    # to [0,1] first, because a negative number wraps to 255 in uint8 and inverts
    # the whole mask.
    prob = np.clip(prob.astype(np.float64), 0.0, 1.0)
    h, w = shape[:2]
    scaled = np.asarray(
        Image.fromarray((prob * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    )
    return (scaled > int(thr * 255)).astype(np.uint8) * 255


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected region (useful for hip/heart heads)."""
    m = mask > 0
    if not m.any():
        return mask
    try:
        from scipy import ndimage  # optional dependency
    except ImportError:  # pragma: no cover
        import warnings

        warnings.warn(
            "scipy is not installed, so largest_component skips post-processing "
            '(the result may keep speckles); pip install "pocuskit[measure]"',
            RuntimeWarning,
            stacklevel=2,
        )
        return mask
    labels, n = ndimage.label(m)
    if n <= 1:
        return mask
    sizes = ndimage.sum(m, labels, range(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    return (labels == keep).astype(np.uint8) * 255

def letterbox(gray: np.ndarray, size: int = 256):
    """Scale by the long side and pad to a square, keeping the aspect ratio.

    Returns ``(canvas, meta)`` where *meta* carries ``scale``, ``nw``/``nh`` (the
    occupied top-left region) and ``size``.  Padded pixels are zero, which is
    black in ultrasound and therefore neutral for these heads.
    """
    h, w = gray.shape[:2]
    scale = float(size) / float(max(h, w))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = np.asarray(Image.fromarray(gray).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.zeros((size, size), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, {"scale": scale, "nw": nw, "nh": nh, "size": size}


def predict_probs_letterbox(model, image, size: int = 256):
    """Like :func:`predict_probs` but aspect-preserving; returns ``(prob, meta)``."""
    gray = _as_gray_uint8(image)
    canvas, meta = letterbox(gray, size)
    x = canvas.astype(np.float32) / 255.0
    tensor = torch.from_numpy(x)[None, None].to(_model_device(model))
    with torch.no_grad():
        logits = model(tensor)
    prob = torch.sigmoid(logits)[0].cpu().numpy()
    prob = prob[0] if prob.shape[0] == 1 else prob
    return prob, meta


def restore_letterbox(prob: np.ndarray, meta: dict, shape, thr: float = 0.5) -> np.ndarray:
    """Inverse of :func:`letterbox`: crop the occupied region and resize back."""
    plane = prob if prob.ndim == 2 else prob[0]
    plane = plane[: meta["nh"], : meta["nw"]]
    h, w = int(shape[0]), int(shape[1])
    scaled = np.asarray(
        Image.fromarray((np.clip(plane, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
        dtype=np.uint8,
    )
    return (scaled > int(thr * 255)).astype(np.uint8) * 255
