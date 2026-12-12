"""Dataset conventions for the five task heads.

Two layouts are supported out of the box:

* ``hip``  — image ``<id>.png`` + RGB label ``<id>_label.png``; the femoral head
  is the pure-green class (``0,255,0``) in the Radiopaedia-derived Open Hip Dysplasia set.
* ``head`` — image ``<id>.png`` + binary annotation ``<id>_Annotation.png``
  (HC18).  Any pixel > 127 counts as skull.

Both loaders resize to a square, mirroring the inference path: the shipped
heads were trained on squashed 256x256 frames and that is what
``pocuskit.run_task`` feeds them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

GREEN = np.array([0, 255, 0])
LAYOUTS = {
    "hip": {"mask_suffix": "_label.png", "mask_mode": "green"},
    "head": {"mask_suffix": "_Annotation.png", "mask_mode": "ring_fill"},
}


def find_pairs(root: str | Path, mask_suffix: str) -> list[tuple[Path, Path]]:
    root = Path(root)
    pairs = []
    for img in sorted(root.rglob("*.png")):
        if img.name.endswith(mask_suffix):
            continue
        mask = img.with_name(img.stem + mask_suffix)
        if mask.exists():
            pairs.append((img, mask))
    return pairs


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill a thin ring annotation into a solid ellipse via its convex hull.

    Done at native resolution: a 1-2 px ring downsamples to broken arcs, and
    contour filling then returns almost nothing, which silently trains an
    "always empty" model.
    """
    try:
        import cv2
    except ImportError:
        raise SystemExit('training the head head needs OpenCV: pip install "pocuskit[train]"') from None

    b = (mask > 0).astype(np.uint8)
    pts = cv2.findNonZero(b)
    out = np.zeros_like(b)
    if pts is not None and len(pts) >= 5:
        cv2.fillPoly(out, [cv2.convexHull(pts)], 1)
    return out.astype(np.float32)


def read_mask(path: Path, mode: str, size: int) -> np.ndarray:
    if mode == "green":
        lab = np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.NEAREST))
        return (np.abs(lab.astype(int) - GREEN).sum(-1) < 30).astype(np.float32)
    native = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if mode == "ring_fill":
        filled = fill_holes(native > 127)
        filled = np.asarray(Image.fromarray((filled * 255).astype(np.uint8)).resize(
            (size, size), Image.NEAREST))
        return (filled > 127).astype(np.float32)
    arr = np.asarray(Image.open(path).convert("L").resize((size, size), Image.NEAREST))
    return (arr > 127).astype(np.float32)


class SegPairs(Dataset):
    """(image, mask) pairs with the same square resize used at inference."""

    def __init__(self, pairs, mask_mode: str, size: int = 256, augment: bool = False):
        self.pairs = list(pairs)
        self.mask_mode = mask_mode
        self.size = size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        img_path, mask_path = self.pairs[i]
        img = Image.open(img_path).convert("L").resize((self.size, self.size), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32) / 255.0
        y = read_mask(mask_path, self.mask_mode, self.size)
        if self.augment:
            if np.random.rand() < 0.5:                      # horizontal flip
                x, y = x[:, ::-1], y[:, ::-1]
            x = np.clip(x * np.random.uniform(0.9, 1.1), 0.0, 1.0)
        return torch.from_numpy(x[None].copy()), torch.from_numpy(y[None].copy())


def split_pairs(pairs, val_frac: float, split_by: str, seed: int = 0):
    """Split so that no group (patient) lands on both sides when split_by=patient."""
    import random

    groups: dict[str, list] = {}
    for p in pairs:
        key = p[0].stem.split("_")[0] if split_by == "patient" else p[0].stem
        groups.setdefault(key, []).append(p)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_frac))) if val_frac > 0 else 0
    val = [p for k in keys[:n_val] for p in groups[k]]
    tr = [p for k in keys[n_val:] for p in groups[k]]
    return tr, val
