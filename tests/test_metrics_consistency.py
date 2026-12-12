"""Both dice implementations must agree: empty vs empty is 1.0."""
import numpy as np

from train.train import dice_np


def test_empty_vs_empty_is_one():
    from benchmarks._common import dice as dice_bench

    empty = np.zeros((8, 8), dtype=np.uint8)
    assert dice_bench(empty, empty) == 1.0
    assert dice_np(empty.astype(np.float32), empty.astype(np.float32)) == 1.0


def test_one_sided_is_zero():
    from benchmarks._common import dice as dice_bench

    empty = np.zeros((8, 8), dtype=np.uint8)
    full = np.ones((8, 8), dtype=np.uint8)
    assert abs(dice_bench(empty, full)) < 1e-5
    assert abs(dice_np(np.zeros((8, 8), np.float32), np.ones((8, 8), np.float32))) < 1e-5


def test_checkpoint_roundtrip_respects_cfg_base(tmp_path):
    """cfg.base saved by training must be read back, or a different base cannot load."""
    import torch

    from pocuskit.model import POCUSKit, load_checkpoint

    m = POCUSKit(base=8)
    dst = tmp_path / "b8.pt"
    torch.save({"state_dict": m.state_dict(), "cfg": {"base": 8}}, dst)
    loaded, meta = load_checkpoint(str(dst))
    assert meta["base"] == 8
    assert sum(p.numel() for p in loaded.parameters()) == sum(p.numel() for p in m.parameters())


def test_broken_checkpoint_raises_readable_error(tmp_path):
    import torch

    from pocuskit.model import POCUSKit, load_checkpoint

    m = POCUSKit(base=8)
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    sd["e1.0.weight"] = torch.zeros(16, 1, 3, 3)
    dst = tmp_path / "bad.pt"
    torch.save({"state_dict": sd, "cfg": {"base": 8}}, dst)
    try:
        load_checkpoint(str(dst))
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("expected a ValueError")


def test_data_label_never_leaks_absolute_path(tmp_path, monkeypatch):
    from pathlib import Path

    from benchmarks._common import data_label

    root = tmp_path / "data" / "HC18"
    root.mkdir(parents=True)
    monkeypatch.delenv("POCUSKIT_DATA", raising=False)
    label = data_label(root)
    assert label == "HC18" and not label.startswith("/")

    monkeypatch.setenv("POCUSKIT_DATA", str(tmp_path / "data"))
    assert data_label(root) == "<POCUSKIT_DATA>/HC18"
    # Outside POCUSKIT_DATA only the leaf directory name survives, never an absolute prefix
    monkeypatch.delenv("POCUSKIT_DATA", raising=False)
    leaf = data_label(Path("/tmp/whatever"))
    assert leaf == "whatever" and "/" not in leaf
