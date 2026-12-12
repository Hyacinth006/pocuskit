"""Dependency-free measurements on a binary mask.

Only numpy is used: the ellipse is estimated from image moments (PCA of the
foreground pixels), and the perimeter via Ramanujan's approximation. That is
enough for a head-circumference style estimate and keeps ``scipy``/``cv2``
optional.
"""
from __future__ import annotations

import numpy as np

__all__ = ["bbox", "centroid", "ellipse_from_mask", "equivalent_diameter", "circumference"]


def bbox(mask: np.ndarray) -> list:
    """``[x0, y0, x1, y1]`` in pixels, ``x1/y1`` exclusive."""
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def centroid(mask: np.ndarray) -> list:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return [0.0, 0.0]
    return [float(xs.mean()), float(ys.mean())]


def ellipse_from_mask(mask: np.ndarray) -> dict:
    """Moment-based ellipse: centre, semi-axes, orientation (degrees).

    For a filled ellipse this recovers the axes exactly up to discretisation;
    for irregular shapes it is the best-fitting second-moment ellipse, which
    is what a head-circumference workflow wants.
    """
    ys, xs = np.where(mask > 0)
    if xs.size < 10:
        return {"ok": False}
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.vstack([xs - cx, ys - cy]))
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigenvalues of the pixel covariance = (semi-axis^2) / 4 for a filled ellipse
    semi = 2.0 * np.sqrt(np.clip(eigvals, 0, None))
    order = np.argsort(semi)[::-1]
    semi = semi[order]
    vec = eigvecs[:, order[0]]
    angle = float(np.degrees(np.arctan2(vec[1], vec[0])))
    return {
        "ok": True,
        "center": [float(cx), float(cy)],
        "semi_axes": [float(semi[0]), float(semi[1])],
        "angle_deg": angle,
        "axis_ratio": float(semi[0] / semi[1]) if semi[1] > 0 else None,
    }


def equivalent_diameter(mask: np.ndarray) -> float:
    """Diameter of the circle with the same area, in pixels."""
    area = float((mask > 0).sum())
    return float(2.0 * np.sqrt(area / np.pi))


def circumference(mask: np.ndarray) -> float:
    """Ramanujan perimeter of the moment ellipse, in pixels."""
    ell = ellipse_from_mask(mask)
    if not ell["ok"]:
        return 0.0
    a, b = ell["semi_axes"]
    if a <= 0 or b <= 0:
        return 0.0
    h = ((a - b) / (a + b)) ** 2
    return float(np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h))))
