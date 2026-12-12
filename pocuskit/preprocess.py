"""Image loading and the small amount of preprocessing these heads expect."""
from __future__ import annotations

from os import PathLike as PathLikeCls

import numpy as np
from PIL import Image, UnidentifiedImageError

__all__ = ["load_gray", "dark_bbox", "auto_crop"]


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Squeeze to 2-D uint8, min-max scaling anything that is not uint8."""
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(
            f"expected a 2-D grayscale image, got shape={arr.shape}; "
            "pass batch inputs one image at a time"
        )
    if arr.dtype == np.uint8:
        return arr
    if not np.isfinite(arr).all():
        n = int((~np.isfinite(arr)).sum())
        raise ValueError(f"input contains {n} NaN/Inf pixels; clean it before passing it in")
    arr = arr.astype(np.float32)
    lo = float(arr.min())
    level = float(arr.max())
    arr = arr - lo
    peak = float(arr.max())
    if peak < 1e-8:
        # A constant image: min-max would map everything to 0 (all black), and
        # downstream reads that as "no echo". Guess the scale from the input
        # range instead: <=1 means [0,1], >1 means [0,255], and wider depths are
        # clipped at full scale.
        v = 0.0 if level <= 0 else (level * 255.0 if level <= 1.0 else min(level, 255.0))
        return np.full(arr.shape, int(round(v)), dtype=np.uint8)
    return (arr / peak * 255.0).astype(np.uint8)


def _from_array(arr: np.ndarray) -> np.ndarray:
    """Shared path for ndarrays and tensors: drop alpha, weight RGB, pass single channel through."""
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[..., :3]
        if arr.shape[2] == 1:
            arr = arr[..., 0]
        elif arr.shape[2] == 3:
            # Arrays are read as RGB (cv2.imread returns BGR, so the caller has to
            # reverse the channels first). uint8 input must be clipped, rounded and
            # returned to uint8 here: handing the weighted float sum to _to_uint8
            # would treat it as an arbitrary scale and min-max it again, which makes
            # the same dark frame visibly brighter through the array path than
            # through the file path.
            weighted = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            arr = (np.clip(weighted, 0, 255).round().astype(np.uint8)
                   if arr.dtype == np.uint8 else weighted)
    return _to_uint8(np.asarray(arr))


def load_gray(source) -> np.ndarray:
    """Read an image as 2-D uint8 grayscale.

    ``source`` may be a path, a :class:`PIL.Image.Image`, an ndarray, or a
    torch-like tensor.  Arrays are converted in place instead of being re-read
    from disk, so callers can hand over an already decoded frame.
    """
    if isinstance(source, np.ndarray):
        return _from_array(source)
    if isinstance(source, Image.Image):
        image = source
    elif hasattr(source, "__array__"):      # torch/mxnet tensors: to numpy, no device guessing
        return _from_array(np.asarray(source.detach().cpu() if hasattr(source, "detach") else source))
    elif not isinstance(source, (str, bytes, PathLikeCls)):
        raise ValueError(
            f"unsupported input type {type(source).__name__}; pass a path (str/Path), "
            "a PIL.Image, or a numpy array"
        )
    else:
        try:
            image = Image.open(source)
            image.load()  # make a truncated file fail here, not later inside numpy
        except FileNotFoundError:
            raise ValueError(f"image not found: {source}") from None
        except IsADirectoryError:
            raise ValueError(f"this is a directory, not an image: {source}") from None
        except UnidentifiedImageError:
            raise ValueError(
                f"unrecognized image format: {source}; check that the extension matches the content"
            ) from None
        except OSError as exc:
            raise ValueError(
                f"failed to read image: {source} ({exc}); a truncated file or missing "
                "permissions is the usual cause"
            ) from None
    if image.mode not in ("L", "I;16", "I"):
        image = image.convert("L")
    return _to_uint8(np.asarray(image))


def dark_bbox(gray: np.ndarray, thr: int = 10) -> tuple:
    """Bounding box of everything above ``thr`` — strips the black fan border.

    Returns ``(x0, y0, x1, y1)``; falls back to the full frame when the image
    is either entirely black or entirely bright.
    """
    h, w = gray.shape[:2]
    mask = gray > thr
    if mask.mean() < 0.02 or mask.mean() > 0.995:
        return 0, 0, w, h
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def auto_crop(gray: np.ndarray, enabled: bool = True) -> tuple:
    """Return ``(cropped_gray, bbox)``; ``bbox`` is relative to the original."""
    if not enabled:
        h, w = gray.shape[:2]
        return gray, (0, 0, w, h)
    x0, y0, x1, y1 = dark_bbox(gray)
    if x1 - x0 < 32 or y1 - y0 < 32:
        h, w = gray.shape[:2]
        return gray, (0, 0, w, h)
    return gray[y0:y1, x0:x1], (x0, y0, x1, y1)
