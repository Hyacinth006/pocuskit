"""Run every bundled head on one image and save an overlay.

    python examples/run_all.py path/to/ultrasound.png out/
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pocuskit import TASKS, WEIGHTS_DIR, load_checkpoint, predict_probs  # noqa: E402
from pocuskit.infer import largest_component, restore  # noqa: E402
from pocuskit.preprocess import load_gray  # noqa: E402

WINDOWS = {
    "hip_box": (0, 1),        # channel 0 = femoral head
    "fetal_cardiac": (TASKS["heart"][1], 2),  # share the task mapping
    "fetal_thorax_box": (0, 1),        # channel 0 = thorax
    "head_ellipse": (0, 1),
    "hip_kp": None,           # heatmaps, not a mask
}


def main(src: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    image = load_gray(src)
    rgb = np.stack([image] * 3, axis=-1)

    for name, window in WINDOWS.items():
        path = WEIGHTS_DIR / f"{name}.pt"
        if not path.exists():
            continue
        model, _ = load_checkpoint(str(path))
        prob = predict_probs(model, image)
        if window is None:
            print(f"{name}: {prob.shape} heatmap, max={prob.max():.3f}")
            continue
        lo = window[0]
        plane = prob if prob.ndim == 2 else prob[lo]
        mask = restore(plane, image.shape, thr=0.5)
        mask = largest_component(mask) > 0
        overlay = rgb.copy()
        overlay[mask] = (overlay[mask] * 0.45 + np.array([31, 122, 110]) * 0.55).astype(np.uint8)
        dst = out / f"{name}.png"
        Image.fromarray(overlay).save(dst)
        print(f"{name}: coverage={mask.mean():.3f} -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
