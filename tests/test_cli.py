

def test_infer_accepts_task_name_and_rejects_unknown(tmp_path):
    """--model takes a task name (head) or a checkpoint name; a typo must list what exists."""
    import subprocess
    import sys
    from pathlib import Path

    img = Path(__file__).resolve().parents[1] / "examples" / "sample_head.png"
    ok = subprocess.run(
        [sys.executable, "-m", "pocuskit", "infer", "--model", "head",
         "--image", str(img), "--out", str(tmp_path / "_t_head.png")],
        capture_output=True, text=True, timeout=120,
    )
    assert ok.returncode == 0, ok.stderr[-300:]
    assert "head_ellipse.pt" in ok.stdout

    bad = subprocess.run(
        [sys.executable, "-m", "pocuskit", "infer", "--model", "nope", "--image", str(img)],
        capture_output=True, text=True, timeout=120,
    )
    assert bad.returncode != 0
    assert "unknown model" in (bad.stderr + bad.stdout)
    assert "head_ellipse" in (bad.stderr + bad.stdout)
