# Retraining

`train/train.py` trains one task head from scratch with the same network, loss
and 256×256 compressed input as the shipped weights. CPU works, GPU is faster;
the five checkpoints in the repository came from this kind of script.

```bash
python -m train.train --task hip  --data /path/to/data/open-hip-dysplasia --out runs/hip_box.pt
python -m train.train --task head --data /path/to/data/HC18 --out runs/head_ellipse.pt
```

`--data` points at the data root and the script searches recursively for paired
image/mask files; `--out` writes `{"state_dict", "cfg"}`, which
`pocuskit.load_checkpoint` reads directly. Checkpoint file names must match
`TASKS` in `pocuskit/tasks.py` (`hip_box.pt`, `head_ellipse.pt`); at evaluation
time pass `runs/` as `weights_dir`:

```python
from pocuskit import run_task
run_task("frame.png", task="hip", weights_dir="runs")
```

## Two data conventions

| `--task` | Image | Mask | Notes |
|---|---|---|---|
| `hip` | `<id>.png` | `<id>_label.png` | Open Hip Dysplasia (Radiopaedia subset) three-colour labels; pure green (0,255,0) is the femur head |
| `head` | `<id>.png` | `<id>_Annotation.png` | HC18 thin-ring annotation; filled into a solid ellipse before downsampling |

The head circumference step has a trap: the thin ring (1–2 px in the original)
breaks into arcs when downscaled straight to 256, `findContours` fills almost
nothing, and training then produces a model that always outputs an empty mask
(we hit this: train Dice 0.13). `ring_fill` therefore fills the convex hull at
**original resolution** and only then resizes to 256 with nearest neighbour. If
your data already has solid masks, use the `mask_mode="binary"` layout (add a
row to `LAYOUTS`).

## Splits

Grouped by patient by default (the part before the first `_` in the file name is
the patient id), `--val-frac 0.2 --seed 0`. One patient never appears in both
train and validation; `--split-by file` switches to a random per-frame split.

## Reproducing a run

The commands above rebuild the training loop on local data. A fresh run will
land near the shipped weights but not on them: epochs, hardware and the seed
move the validation Dice by a point or two, so treat a run as a smoke test of
the pipeline rather than a reproduction of the released checkpoint.

## Not covered

- `fetal_thorax_box` / `fetal_cardiac`: FOCUS annotations are rectangles
  (`annfiles_rectangle/*.txt`) and need a rectangle → two-channel mask adapter
  first; `train/dataset.py` has none, so no command is offered that would fail.
- `hip_kp`: needs Graf landmark coordinates as GT, which public data lacks; the
  49 held-out frames come from four unseen patients and are not in the repository.
