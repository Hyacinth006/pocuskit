"""The split is grouped by patient: one patient must not appear in both train and val."""
from pathlib import Path

from train.dataset import split_pairs


def _pairs(patients=12, views=3):
    return [(Path(f"/d/{p}_{v}.png"), Path(f"/d/{p}_{v}_label.png"))
            for p in range(patients) for v in range(views)]


def test_no_patient_overlap():
    tr, va = split_pairs(_pairs(), 0.25, "patient", seed=0)
    def pat(ps):
        return {q[0].stem.split("_")[0] for q in ps}

    assert pat(tr) & pat(va) == set()
    assert len(tr) + len(va) == 36


def test_all_views_of_a_patient_stay_together():
    tr, va = split_pairs(_pairs(), 0.25, "patient", seed=0)
    for group in (tr, va):
        counts: dict[str, int] = {}
        for q in group:
            counts[q[0].stem.split("_")[0]] = counts.get(q[0].stem.split("_")[0], 0) + 1
        assert all(v == 3 for v in counts.values())


def test_val_never_empty_when_fraction_positive():
    for n in (1, 2, 3, 10):
        tr, va = split_pairs(_pairs(patients=n), 0.1, "patient", seed=0)
        assert len(va) >= 1


def test_infer_rejects_bad_threshold(tmp_path):
    import subprocess
    import sys

    import numpy as np
    from PIL import Image

    src = tmp_path / "a.png"
    Image.fromarray(np.full((32, 32), 100, dtype=np.uint8)).save(src)
    r = subprocess.run([sys.executable, "-m", "pocuskit", "infer", "--image", str(src), "--thr", "2"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "thr" in (r.stderr + r.stdout)
