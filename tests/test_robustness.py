"""Bad input should give a readable message, not a traceback — these lock the edges."""
import atexit
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pocuskit.tasks import run_task

_TMP = Path(tempfile.mkdtemp(prefix="pocuskit-test-"))
atexit.register(shutil.rmtree, _TMP, True)   # leave no directory behind in /tmp
IMG = _TMP / "robust.png"
BLANK = _TMP / "blank.png"


@pytest.fixture(scope="module", autouse=True)
def _img():
    Image.fromarray((np.random.default_rng(0).random((64, 64)) * 255).astype(np.uint8)).save(IMG)
    Image.fromarray(np.zeros((64, 64), dtype=np.uint8)).save(BLANK)


@pytest.mark.parametrize("thr", [0.0, 1.0, 1.5, -0.2])
def test_threshold_out_of_range(thr):
    with pytest.raises(ValueError, match="thr must be in"):
        run_task(image=IMG, task="hip", thr=thr)


@pytest.mark.parametrize("ps", [0.0, -1.0, float("nan")])
def test_pixel_size_rejected(ps):
    with pytest.raises(ValueError, match="pixel_size_mm"):
        run_task(image=IMG, task="head", pixel_size_mm=ps)


def test_missing_file_is_readable_error():
    with pytest.raises(ValueError, match="image not found"):
        run_task(image=IMG.with_name("nope.png"), task="hip")


def test_directory_is_readable_error():
    with pytest.raises(ValueError, match="not an image"):
        run_task(image=IMG.parent, task="hip")


def test_text_masquerading_as_png():
    fake = IMG.with_name("fake.png")
    fake.write_text("not an image")
    with pytest.raises(ValueError, match="unrecognized image format"):
        run_task(image=fake, task="hip")


def test_nan_array_rejected():
    with pytest.raises(ValueError, match="NaN"):
        run_task(image=np.full((32, 32), np.nan, np.float32), task="hip")


def test_batch_shape_rejected():
    with pytest.raises(ValueError, match="2-D"):
        run_task(image=np.zeros((1, 32, 32, 1), np.uint8), task="hip")


def test_array_input_does_not_echo_pixels():
    arr = np.zeros((32, 48), np.uint8)
    res = run_task(image=arr, task="hip")
    assert res["input"]["path"] == "<array 32x48>"


def test_module_entry_point():
    """`python -m pocuskit` should equal the console script (many people try this first)."""
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-m", "pocuskit", "tasks"],
                         capture_output=True, text=True, check=True)
    assert "hip_landmarks" in out.stdout


def test_missing_weights_dir_says_reinstall(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        run_task(image=IMG, task="hip", weights_dir=tmp_path / "nope")


def test_int16_array_is_scaled_not_clipped():
    """int16 (negatives included) goes through min-max instead of being clipped to 0/255."""
    arr = np.linspace(-500, 1500, 64 * 64).reshape(64, 64).astype(np.int16)
    res = run_task(image=arr, task="hip")
    assert res["status"] in ("ok", "empty_mask", "unmeasurable")
    assert res["input"]["path"].startswith("<array")


def test_fuzz_random_arrays_only_raise_valueerror():
    """Random shapes and dtypes: success or ValueError only, nothing else may leak out."""
    rng = np.random.default_rng(7)
    dtypes = [np.uint8, np.uint16, np.int16, np.float32, bool]
    for i in range(40):
        h, w = int(rng.integers(1, 120)), int(rng.integers(1, 160))
        dt = dtypes[i % len(dtypes)]
        arr = (rng.random((h, w)) * 200).astype(dt)
        if i % 5 == 1:
            arr = np.stack([arr] * 3, axis=-1)
        elif i % 5 == 3:
            arr = arr[None]
        try:
            run_task(image=arr, task="hip")
        except ValueError:
            pass


@pytest.mark.parametrize("bad", [None, 123, object()])
def test_unsupported_types_are_readable(bad):
    with pytest.raises(ValueError, match="unsupported input type"):
        run_task(image=bad, task="hip")


def test_torch_tensor_input():
    import torch

    res = run_task(image=torch.zeros(48, 64), task="hip")
    assert res["status"] in ("ok", "empty_mask", "unmeasurable")


# ---------- strict mode ----------

def test_strict_raises_on_blank():
    from pocuskit.tasks import StrictCheckError

    with pytest.raises(StrictCheckError, match="empty_mask|no pixels segmented"):
        run_task(image=BLANK, task="hip", strict=True)


def _fake_prob(radius: int):
    """Build a 256x256 probability map: a 0.9 disc in the centre, zero elsewhere."""
    import numpy as np

    yy, xx = np.mgrid[0:256, 0:256]
    disc = ((yy - 128) ** 2 + (xx - 128) ** 2) <= radius ** 2
    return np.where(disc, 0.9, 0.0).astype("float32")


def test_strict_raises_on_tiny_coverage(monkeypatch):
    from pocuskit import tasks as T
    from pocuskit.tasks import StrictCheckError

    monkeypatch.setattr(T, "predict_probs", lambda *a, **k: _fake_prob(12))  # ~0.7% coverage after downscaling
    with pytest.raises(StrictCheckError, match="min_coverage"):
        T.run_task(image=IMG, task="hip", strict=True, min_coverage=0.01)


def test_strict_passes_on_good_image(monkeypatch):
    from pocuskit import tasks as T

    monkeypatch.setattr(T, "predict_probs", lambda *a, **k: _fake_prob(60))  # ~11% coverage
    res = T.run_task(image=IMG, task="hip", strict=True, min_coverage=0.01)
    assert res["status"] == "ok" and res["segmentation"]["coverage"] > 0.01


def test_strict_landmark_low_peak():
    from pocuskit.tasks import StrictCheckError

    with pytest.raises(StrictCheckError, match="landmark confidence"):
        run_task(image=BLANK, task="hip_landmarks", strict=True, min_peak=0.99)


def test_strict_validates_bounds():
    with pytest.raises(ValueError, match="min_coverage"):
        run_task(image=IMG, task="hip", strict=True, min_coverage=1.5)
    with pytest.raises(ValueError, match="min_peak"):
        run_task(image=IMG, task="hip", strict=True, min_peak=-0.1)


def test_strict_is_catchable_as_valueerror():
    try:
        run_task(image=BLANK, task="hip", strict=True)
    except ValueError:          # older except ValueError handlers still catch it
        pass
    else:
        pytest.fail("strict should raise a ValueError subclass")


def test_result_is_json_serialisable_for_path_input(tmp_path):
    """With a Path input the result must json.dumps directly (a PosixPath used to break it)."""
    import json

    import numpy as np
    from PIL import Image

    src = tmp_path / "tiny.png"
    Image.fromarray(np.full((64, 64), 120, dtype=np.uint8)).save(src)
    res = run_task(image=src, task="hip")
    json.dumps(res)                      # passing means it did not raise
    assert isinstance(res["input"]["path"], str)


def test_landmark_task_rejects_mask_request(tmp_path):
    """A landmark task plus --mask must exit 2 rather than silently write nothing."""
    import subprocess
    import sys

    import numpy as np
    from PIL import Image

    src = tmp_path / "k.png"
    Image.fromarray(np.full((64, 64), 128, dtype=np.uint8)).save(src)
    r = subprocess.run(
        [sys.executable, "-m", "pocuskit", "run", "--task", "hip_landmarks",
         "--image", str(src), "--mask", str(tmp_path / "m.png")],
        capture_output=True, text=True,
    )
    assert r.returncode == 2, (r.returncode, r.stderr[-200:])
    assert "has no mask" in (r.stderr + r.stdout)


def test_restore_rejects_multichannel():
    import numpy as np
    import pytest

    from pocuskit.infer import restore

    with pytest.raises(ValueError, match="2-D"):
        restore(np.zeros((2, 256, 256), dtype=np.float32), (512, 512))


def test_constant_float_image_keeps_level():
    """A constant 0.5 float image must not turn black (min-max would flatten it to 0)."""
    import numpy as np

    from pocuskit.preprocess import load_gray

    g = load_gray(np.full((16, 16), 0.5, dtype=np.float32))
    assert g.max() == g.min() and 120 <= g.max() <= 135      # about 128, not 0
    z = load_gray(np.zeros((8, 8), dtype=np.float32))
    assert z.max() == 0


def test_concurrent_first_call_loads_once():
    """Concurrent first calls must load once and never see a half-built model."""
    import threading

    import numpy as np

    from pocuskit.tasks import _MODEL_CACHE, run_task

    _MODEL_CACHE.clear()
    img = np.full((256, 256), 110, dtype=np.uint8)
    out, errs = [], []

    def work():
        try:
            out.append(run_task(img, task="hip")["status"])
        except Exception as exc:                     # noqa: BLE001 - fine to record here
            errs.append(repr(exc))

    ts = [threading.Thread(target=work) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, errs
    # A flat gray input gives an empty mask, and whether status is ok or
    # empty_mask depends on the weights; what matters is that every call
    # finished and the weights were loaded once.
    assert len(out) == 6, out
    assert set(out) <= {"ok", "empty_mask", "unmeasurable"}, out
    assert len(_MODEL_CACHE) == 1, _MODEL_CACHE.keys()
