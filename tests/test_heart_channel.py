import json
from pathlib import Path

import numpy as np

from pocuskit import tasks


def test_cardiac_channel_order(monkeypatch):
    weights = Path(tasks.__file__).parent / "weights"
    registry = json.loads((weights / "registry.json").read_text())
    assert "heart / thorax" in registry["fetal_cardiac"]["output"]
    probs = np.zeros((2, 256, 256), dtype=np.float32)
    probs[0, 95:155, 94:154] = 1
    probs[1, 32:224, 32:224] = 1
    monkeypatch.setattr(tasks, "_load", lambda *_: (object(), {}))
    monkeypatch.setattr(tasks, "predict_probs", lambda *_: probs)
    result, mask = tasks.run_task(np.zeros((256, 256), dtype=np.uint8), "heart", return_mask=True)
    assert result["channel"] == 0
    np.testing.assert_array_equal(mask > 0, probs[0] > 0)


def test_overlay_uses_task_mapping():
    from examples.run_all import WINDOWS

    assert WINDOWS["fetal_cardiac"][0] == tasks.TASKS["heart"][1] == 0


def test_restore_points_to_heart_channel():
    import pytest

    from pocuskit.infer import restore

    with pytest.raises(ValueError, match=r"prob\[0\] \(heart in fetal_cardiac.pt\)"):
        restore(np.zeros((2, 8, 8)), (8, 8))


def test_runtime_component_uses_four_neighbors():
    import pytest

    from pocuskit.infer import largest_component

    pytest.importorskip("scipy")
    mask = np.eye(5, dtype=np.uint8)
    mask[0, 3:] = 1
    expected = np.zeros_like(mask)
    expected[0, 3:] = 1
    np.testing.assert_array_equal(largest_component(mask) > 0, expected > 0)
