"""Aspect-preserving preprocessing: shape contract and inverse consistency."""
import numpy as np

from pocuskit.infer import letterbox, restore_letterbox

IMG = (np.random.default_rng(7).random((540, 800)) * 255).astype(np.uint8)


def test_letterbox_keeps_aspect_and_pads_to_square():
    canvas, meta = letterbox(IMG, size=256)
    assert canvas.shape == (256, 256)
    assert meta["nw"] == 256 and meta["nh"] == 173
    assert np.all(canvas[173:, :] == 0)          # bottom padding is black
    assert canvas[:173].max() > 0


def test_restore_letterbox_returns_original_shape():
    canvas, meta = letterbox(IMG, size=256)
    prob = canvas.astype(np.float32) / 255.0
    mask = restore_letterbox(prob, meta, IMG.shape, thr=0.5)
    assert mask.shape == IMG.shape
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}


def test_letterbox_is_lossless_for_square_input():
    sq = (np.random.default_rng(3).random((256, 256)) * 255).astype(np.uint8)
    canvas, meta = letterbox(sq, size=256)
    assert np.array_equal(canvas, sq)
    assert meta["nw"] == meta["nh"] == 256
