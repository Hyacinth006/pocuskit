"""Regression locks for bugs found in external review (2026-12)."""
from pathlib import Path

import numpy as np
from PIL import Image

from pocuskit.infer import restore
from pocuskit.preprocess import load_gray


def test_three_channel_uint8_array_matches_pil_grayscale():
    """The array and file entries must yield the same grayscale, with no extra min-max stretch."""
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 40, size=(32, 32, 3), dtype=np.uint8)   # dark frame
    arr = load_gray(rgb)
    via_pil = load_gray(Image.fromarray(rgb))
    assert arr.dtype == np.uint8
    # PIL's integer weights and the float sum differ by at most one grey level
    assert np.abs(arr.astype(int) - via_pil.astype(int)).max() <= 1
    assert arr.max() <= rgb.max(), "the dark frame got brightened"


def test_restore_clips_negative_scores():
    """When raw logits come in, negative values must not wrap to 255."""
    logits = np.array([[-5.0, -1.0, 0.2, 3.0]], dtype=np.float32)
    mask = restore(logits, (1, 4), thr=0.5)
    assert mask.tolist() == [[0, 0, 0, 255]]


def test_emit_writes_no_absolute_path(tmp_path, monkeypatch):
    """results/*.json may only hold relative labels; an absolute local path fails check_repo."""
    import benchmarks._common as common

    monkeypatch.setattr(common, "RESULTS", tmp_path)
    common.emit("_t", {"data": "x"}, [("k", 1)])
    text = (tmp_path / "_t.json").read_text(encoding="utf-8")
    assert "weights" in text
    assert str(Path.home()) not in text and str(Path.cwd()) not in text
