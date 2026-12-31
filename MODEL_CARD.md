# Model Card

All five checkpoints share one architecture (POCUSKit, `base=16`, about 117 K
parameters; measured 117,393–117,427 depending on the output-channel count). They
differ only in output channels and training data.
**A research prototype, not a medical device.** Do not use it for diagnosis, grading
or any clinical decision.

## Common setup

| Item | Detail |
|---|---|
| Input | Single-channel grayscale ultrasound, resized to **256×256** (plain resize, the convention the weights were trained with) |
| Output | A 1–3 channel probability map per head (256×256); the caller restores it to the original size |
| Preprocessing | Grayscale and resize only. Sector cropping, gain normalization and view classification happen upstream, not in this package |
| Training | PyTorch, CPU or GPU; entry points live in `train/` |
| Evaluation | Frame-wise; patient-level holdouts are stated per checkpoint |
| License | Code MIT; checkpoints inherit the dataset license (below) |
| Known bias | One center, one machine. A new cohort (four-fold LOPO) gives hip alpha mean error 24.4°, median 6.7° |

## 1. `hip_box.pt` — femoral head segmentation

- **Task**: the femoral head region on a Graf coronal hip view, used to localize the
  measurement that follows
- **Training data**: Open Hip Dysplasia (Radiopaedia subset), 157 frames from 14
  patients; **CC BY-NC-SA 3.0**
- **Metrics**: on all 157 frames, Dice mean 0.9742 / median 0.9895 / p10 0.9431; on
  the 55-frame patient-level holdout 0.9437 / 0.9596
- **Per frame**: 20.9 ms median on CPU
- **Reproduce**: `python benchmarks/benchmark_hip.py --data <open-hip-dysplasia>`
- **Limitations**: validated on 14 patients only; there are no positive cases (IIb or
  worse), so it cannot support a screening-sensitivity claim

## 2. `hip_kp.pt` — Graf landmark heatmaps

- **Task**: three heatmap channels (the lateral corner of the bony acetabulum, the
  upper ilium, and the lateral edge of the bony roof) from which a downstream step
  regresses the three Graf landmarks and computes the alpha angle. The alpha-angle
  computation itself is not in this repository.
- **Training data**: Open Hip Dysplasia hips plus landmarks re-annotated
  for this project (139 frames); **CC BY-NC-SA 3.0**
- **Metrics**: the project's decoding (multi-scale heatmaps plus a geometric constraint
  on the predicted point ①, not part of this package) gives alpha MAE **5.86°**,
  median 3.30°, p90 13.48° on a 49-frame holdout from four unseen patients. Under the
  harsher four-fold patient-grouped LOPO (139 frames) the same head gives mean 24.4°,
  median 6.69°, p90 88.5°: a handful of frames where a landmark lands far off dominate
  the mean, so the median is the honest summary.
- **Per frame**: about 30 ms on CPU, excluding the alpha-angle computation
- **Limitations**: 49 frames from four patients on one machine, decoded with a pipeline
  that is not shipped. The LOPO mean (24.4°) is the number to quote for a new cohort.

## 3. `head_ellipse.pt` — fetal skull ring

- **Task**: segment the skull ring on a fetal head-circumference plane, fit an
  ellipse, return the circumference
- **Training data**: 999 images from the HC18 training set; **CC BY 4.0** (Zenodo
  `10.5281/zenodo.1322001`)
- **Metrics**: HC error MAE 10.45 mm / median 4.8 / p90 25.48 / 66.9% within 5% (999
  frames); median Dice 0.930 against the ground-truth ellipse; 22 ms per frame
- **Reproduce**: `python benchmarks/benchmark_head.py --data <HC18>`
- **Limitations**: the median radial error to the fitted boundary is 3.74 px, so most
  of the 10.45 mm MAE comes from fitting an ellipse to noisy boundaries, not from
  calibration. `pixel size` and the ellipse fitted to the mask differ by about 1%
  (on 999 frames the median ratio between the ground-truth ellipse and the CSV
  circumference is 1.004), so **head circumference in millimetres is comparable only
  within the same convention**

## 4. `fetal_thorax_box.pt` — fetal thorax box

- **Task**: the thorax bounding box on a four-chamber view (2 channels)
- **Training data**: FOCUS, 200 frames; **CC BY 4.0**
- **Metrics**: thorax Dice **0.682** on the original validation split (the checkpoint
  records `val_mean_dice`); box regression on its own is weak and relies on a
  downstream refinement step
- **Per frame**: 40 ms
- **Reproduce**: no script here; the reason is in `benchmarks/README.md` (the
  annotations are rectangles, not pixel masks)
- **Limitations**: the box is an intermediate artefact, never a standalone metric

## 5. `fetal_cardiac.pt` — thorax and heart

- **Task**: two-channel segmentation of the thorax and the heart, then CTR
- **Training data**: FOCUS, 200 frames; **CC BY 4.0**
- **Metrics**: thorax **0.664** / heart **0.580** mean Dice on 50 testing frames for this
  two-channel head; the original two-stage pipeline (box UNet + UltraSam + Otsu) reports
  0.768 / 0.532 on the same frames. Manual-box ceiling 0.959 / 0.905
- **Per frame**: 40 ms
- **Reproduce**: same as above; `benchmarks/` covers only the hip and the head
- **Limitations**: the heart is the weakest link, and the FOCUS rectangles are not
  pixel masks, so the convention in `docs/INPUT_CONTRACT.md` applies

## Out of scope

- Any clinical diagnosis, grading or treatment decision
- Devices far from the training center or machine, since no domain adaptation was done
- Non-standard views; the package classifies nothing and treats any input as the
  target view
- Commercial use, since both hip checkpoints are NC

## Citation

See `CITATION.cff`. If you use a single head, name the checkpoint and its version in
your methods, and cite the metric conventions in `pocuskit/weights/registry.json`.

### Cardiac channel check

For the shipped `fetal_cardiac.pt`, channel 0 predicts the heart and channel 1
predicts the thorax. Earlier `heart` task mappings selected channel 1. Recompute
affected outputs before reusing them. The separate thorax box checkpoint is unchanged.

Run the following from the repository root with the measurement extra installed.
Supply the FOCUS root containing validation and testing splits, each with
`images` and `annfiles_mask` directories.

```sh
python -m scripts.audit_cardiac /path/to/FOCUS
```

The audit uses the largest 8-connected component above 0.5 on the native
256 × 256 grid and nearest-neighbor resized reference masks. It compares
both channels on the same frames, with no threshold tuning.

| Split | Frames | Ch 0 vs heart | Ch 1 vs heart | Ch 0 vs thorax | Ch 1 vs thorax |
|---|---:|---:|---:|---:|---:|
| Validation | 50 | 0.6603 | 0.4576 | 0.2553 | 0.6621 |
| Testing | 50 | 0.5647 | 0.4011 | 0.2028 | 0.6336 |

These [mean Dice values](benchmarks/results/cardiac_channels.json) check channel
identity. The earlier benchmark above used a different evaluation protocol.
This audit does not establish measurement accuracy.

The channel audit keeps its fixed native-grid protocol to isolate channel
identity. Runtime `restore` first quantizes probabilities to uint8 and
resizes them before thresholding. Runtime largest-component filtering uses
4-connectivity when SciPy is available. The audit uses floating-point
thresholds and 8-connectivity, so the masks can differ at edges and corners.
