"""End-to-end tests for the task layer (``run_task``)."""
import numpy as np
import pytest

from pocuskit import TASKS, run_task
from pocuskit.measure import circumference, ellipse_from_mask

IMG = (np.random.default_rng(1).random((300, 400)) * 255).astype(np.uint8)


def test_run_task_returns_json_ready_result():
    result = run_task(IMG, task="hip")
    assert result["status"] in ("ok", "empty_mask", "unmeasurable")
    assert result["task"] == "hip"
    assert result["input"]["width"] == 400 and result["input"]["height"] == 300
    assert "segmentation" in result
    assert "bbox" in result["segmentation"]
    assert len(result["segmentation"]["bbox"]) == 4
    assert result["runtime_ms"] >= 0


def test_pixel_size_turns_px_into_mm():
    r = run_task(IMG, task="hip", pixel_size_mm=0.1)
    assert r["measurement"]["diameter_mm"] == pytest.approx(
        r["measurement"]["diameter_px"] * 0.1, abs=0.05
    )


def test_head_task_reports_ellipse_and_circumference():
    r = run_task(IMG, task="head", pixel_size_mm=0.0687)
    m = r["measurement"]
    assert m["kind"] == "ellipse"
    assert "hc_px" in m and "ellipse" in m
    if m["hc_px"] > 0:  # a blank mask legitimately has no ellipse
        assert m["hc_mm"] == pytest.approx(m["hc_px"] * 0.0687, abs=0.2)
        assert len(m["ellipse"]["semi_axes"]) == 2


def test_circumference_matches_synthetic_ellipse():
    mask = np.zeros((300, 400), np.uint8)
    yy, xx = np.ogrid[:300, :400]
    mask[((xx - 200) / 120.0) ** 2 + ((yy - 150) / 80.0) ** 2 <= 1] = 1
    ell = ellipse_from_mask(mask)
    assert ell["ok"] and len(ell["semi_axes"]) == 2
    # Ramanujan perimeter for a=120, b=80 is ~635 px
    assert 600 < circumference(mask) < 670


def test_landmark_task_returns_one_peak_per_channel():
    r = run_task(IMG, task="hip_landmarks")
    assert r["channel"] is None
    assert len(r["landmarks"]) == 3
    for peak in r["landmarks"]:
        assert 0 <= peak["x"] <= 400 and 0 <= peak["y"] <= 300


def test_unknown_task_is_rejected():
    with pytest.raises(ValueError):
        run_task(IMG, task="not_a_task")


def test_return_mask_gives_original_geometry():
    result, mask = run_task(IMG, task="hip", return_mask=True)
    assert mask.shape == IMG.shape
    assert mask.dtype == np.uint8


def test_every_task_is_runnable():
    for task in TASKS:
        result = run_task(IMG, task=task)
        assert result["task"] == task
        assert result["status"] in ("ok", "empty_mask", "unmeasurable")


def test_tiny_blob_is_unmeasurable(monkeypatch):
    """A blob of 1-9 pixels must not report ok: with no geometry it is unmeasurable."""
    import pocuskit.tasks as T

    img = (np.random.default_rng(3).random((64, 64)) * 255).astype(np.uint8)

    def fake_probs(model, gray, size=None, **kw):
        return np.zeros(gray.shape, np.float32)

    def fake_restore(prob, shape, thr=0.5, **kw):
        m = np.zeros(shape, np.uint8)
        m.flat[0:3] = 1
        return m

    monkeypatch.setattr(T, "predict_probs", fake_probs)
    monkeypatch.setattr(T, "restore", fake_restore)
    r = T.run_task(img, task="head")
    assert r["status"] == "unmeasurable"
    assert r["measurement"]["hc_px"] == 0.0


def test_strict_landmarks_uses_lowest_peak(monkeypatch):
    """The strict landmark gate uses the weakest point, not the strongest."""
    import pocuskit.tasks as T

    img = (np.random.default_rng(4).random((64, 64)) * 255).astype(np.uint8)

    def fake_probs(model, gray, size=None, **kw):
        heat = np.zeros((3, 32, 32), np.float32)
        heat[0, 5, 5] = 0.90
        heat[1, 6, 6] = 0.02
        heat[2, 7, 7] = 0.01
        return heat

    monkeypatch.setattr(T, "predict_probs", fake_probs)
    r = T.run_task(img, task="hip_landmarks")
    assert r["status"] == "ok"
    with pytest.raises(T.StrictCheckError):
        T.run_task(img, task="hip_landmarks", strict=True, min_peak=0.5)
