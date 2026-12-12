# Reproduction scripts

Each script depends only on the `pocuskit` package and a local copy of the
matching data. It prints a table and writes the same numbers to
`results/<name>.json`. The data path goes through `--data` or the
`POCUSKIT_DATA` environment variable; the repository ships no data.

| Script | Data | What it reproduces | CPU time |
|---|---|---|---|
| `benchmark_head.py` | HC18 `training_set/` + `training_set_pixel_size_and_HC.csv` | head circumference error (MAE / median / p90 / within 5%), Dice against the GT ellipse, and agreement between the GT ellipse and the CSV | ~2 min |
| `benchmark_hip.py` | Open Hip Dysplasia `**/*.png` + `*_label.png` | femur head Dice (all 157 frames and the 55-frame per-patient holdout) | ~20 s |

The holdout is defined at the top of `benchmark_hip.py` (patient ids
`167855 / 171554 / 172534 / 172535`), matching the rest of the project; change
that set if you want your own split.

Neither script **skips failed frames**: when inference returns
`status != "ok"`, `benchmark_hip.py` counts the frame as Dice 0 and records
`frames_failed` separately, while `benchmark_head.py` only counts it and keeps
it out of the error statistics. An empty mask counts as a failure too, so
rerunning on new data cannot silently inflate the metrics.

Femur-head ground truth follows the same rule as `train/dataset.py`: the
`*_label.png` files are three-colour RGB annotations and the femur head is pure
green `(0,255,0)`, not a grey-level threshold.

## Why there is no fetal head pairs or landmarks

- `fetal_*`: annotations are rectangles (`annfiles_rectangle`), not pixel masks.
  The numbers in MODEL_CARD and the README (0.682 / 0.664 / 0.580) come from
  rectangle filling, and the convention would have to be restated in the script
  to avoid misleading, so they are not offered yet.
- `hip_landmarks`: needs Graf landmark GT, which public data lacks; the
  49 held-out frames come from four unseen patients and are not in the repository.

Both are better left empty than filled with a number nobody else can reproduce.
