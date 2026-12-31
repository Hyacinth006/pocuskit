"""Compare both cardiac output channels with paired FOCUS annotations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label

from pocuskit import TASKS, WEIGHTS_DIR, load_checkpoint, predict_probs


def largest(prob):
    regions, n = label(prob > 0.5, structure=np.ones((3, 3)))
    if not n:
        return regions > 0
    return regions == np.bincount(regions.ravel())[1:].argmax() + 1


def audit(root, model):
    frames = sorted((root / "images").glob("*.png"))
    if not frames:
        raise ValueError("No PNG images in split")
    scores = []
    for frame in frames:
        probs = predict_probs(model, str(frame))
        masks = [largest(p) for p in probs]
        refs = []
        for name in ("cardiac", "thorax"):
            path = root / "annfiles_mask" / f"{frame.stem}-{name}.png"
            with Image.open(path) as im:
                ref = np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 0
            if not ref.any():
                raise ValueError(f"Empty reference: {path.name}")
            refs.append(ref)
        scores.append([[2 * (m & r).sum() / (m.sum() + r.sum()) for r in refs] for m in masks])
    matrix = np.mean(scores, axis=0)
    heart = TASKS["heart"][1]
    return {"frames": len(frames), "dice_by_channel_vs_heart_thorax": matrix.tolist(),
            "mapping_matches": bool(matrix[heart, 0] > matrix[1-heart, 0]
                                    and matrix[1-heart, 1] > matrix[heart, 1])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("focus", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_checkpoint(str(WEIGHTS_DIR / "fetal_cardiac.pt"))[0].eval()
    results = {s: audit(args.focus / s, model) for s in ("validation", "testing")}
    print(json.dumps(results, indent=2, allow_nan=False))
    if not all(r["mapping_matches"] for r in results.values()):
        raise SystemExit("Check channel mapping")
