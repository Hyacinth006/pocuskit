# POCUSKit: 117K-Parameter Ultrasound Task Heads

[![ci](https://github.com/Hyacinth006/pocuskit/actions/workflows/ci.yml/badge.svg)](https://github.com/Hyacinth006/pocuskit/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)
[![weights: per-dataset](https://img.shields.io/badge/weights-CC%20BY%204.0%20%2F%20CC%20BY--NC--SA-orange.svg)](DATA_LICENSE.md)
[![python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

> **Heart mask correction in 0.1.1.** The 0.1.0 `heart` task and example overlay selected
> the thorax. Rerun affected masks and downstream measurements. The weights are unchanged.
> [Channel audit and reproduction steps](MODEL_CARD.md#cardiac-channel-check)

Five compact U-Net heads (117,393–117,427 parameters, ~0.49 MB each, 2.5 MB total) for narrow point-of-care ultrasound tasks: pediatric hip femoral head segmentation, Graf alpha-angle landmarks, fetal head circumference, fetal thorax localization, and four-chamber cardiac segmentation. Weights ship inside the package, inference runs on CPU at ~20–45 ms per frame, and the head model exports to a 461 KB ONNX graph.

> **Research prototype, not a medical device.** Outputs are geometric masks, landmarks, and pixel/mm measurements, never clinical diagnoses.

<p align="center"><img src="docs/hero.png" alt="POCUSKit on three HC18 frames"></p>

<p align="center"><sub>Three HC18 frames (CC BY 4.0, see <a href="DATA_LICENSE.md">DATA_LICENSE.md</a>). Red curves are fitted ellipses from <code>head_ellipse.pt</code>; ground-truth head circumferences are 167.3, 177.7, and 174.6 mm.</sub></p>

<p align="center"><img src="docs/demo.gif" width="360" alt="Head-ellipse demo on the same three frames"></p>

<p align="center"><sub>The same three frames, one per replay: the red ellipse is fitted from <code>head_ellipse.pt</code> output and drawn progressively.</sub></p>

## Weights

| Weight | Task Key | Output | Training Data | Verified Metrics | CPU Latency | Role |
|---|---|---|---|---|---|---|
| `hip_box.pt` | `hip` | 1-ch mask | Open Hip Dysplasia (157 frames) | Dice 0.9742 mean / 0.9895 median; 55-frame holdout 0.9437 / 0.9596 | ~21 ms | In-domain segmenter / locator |
| `hip_kp.pt` | `hip_landmarks` | 3-ch heatmaps | Open Hip Dysplasia | Alpha MAE 5.86° on a 49-frame holdout with the project's decoding; 24.4° mean / 6.7° median under four-fold LOPO | ~30 ms | Experimental; no alpha decoding shipped |
| `head_ellipse.pt` | `head` | 1-ch mask | HC18 (999 frames) | Dice 0.930 vs GT ellipse; HC MAE 10.45 mm; within 5% 66.9% | ~22 ms | Offline fallback / baseline |
| `fetal_thorax_box.pt` | `thorax` | 2-ch mask | FOCUS (200 frames) | Thorax Dice 0.682 on the original validation split | ~40 ms | Upstream box prompt generator |
| `fetal_cardiac.pt` | `heart` | 2-ch mask | FOCUS (200 frames) | Thorax 0.664 / heart 0.580 mean Dice (50 test frames) | ~40 ms | Baseline reference only |

<sub>Definitions and per-weight licenses: [pocuskit/weights/registry.json](pocuskit/weights/registry.json), [MODEL_CARD.md](MODEL_CARD.md).</sub>

## Fit and Limits

**Good fit**

- **Fast in-domain locator or prompt generator.** `hip_box.pt` reaches 0.9742 mean Dice at ~21 ms on the Open Hip Dysplasia set, and `fetal_thorax_box.pt` turns a frame into a thorax box that can prompt a heavier downstream segmenter without manual clicks.
- **Offline CPU and edge deployment.** The five weights total 2.5 MB inside the wheel; ONNX export needs neither PyTorch nor a GPU.
- **Structured output for agents.** `run_task()` and `pocuskit run` emit JSON with coverage, bounding boxes, centroids, and measurements; `--strict` fails on low-confidence results instead of returning silent masks ([contract](docs/INPUT_CONTRACT.md)).

**Out of scope**

- **No view-plane gate.** The input must already be the target standard plane; view classification lives upstream.
- **Single-center, single-device weights.** Hip alpha under patient-grouped LOPO averages 24.4° (median 6.7°), driven by a few frames where the landmarks fly off; that is not shippable accuracy.
- **Low-contrast or high-precision jobs.** Fetal heart Dice is 0.580, and HC MAE of 10.45 mm is large in absolute terms: the ellipse fit inherits every pixel of segmentation error.
- **Commercial use of the hip weights.** They are CC BY-NC-SA 3.0.

## Quick Start

Python 3.9+. Not on PyPI yet; install from a checkout.

```bash
python -m pip install .
pocuskit info
pocuskit run --task head --image examples/sample_head.png --pixel-size 0.1374
```

`examples/sample_head.png` is synthetic and only exercises the pipeline. `--pixel-size` is mm per pixel; without it the output is pixel-only. Subcommands: `info`, `tasks`, `infer` (mask only), `run` (mask, measurements, JSON).

```python
from pocuskit import run_task

result = run_task("examples/sample_head.png", task="head", pixel_size_mm=0.1374)
result, mask = run_task("hip.png", task="hip", return_mask=True)  # mask matches input size
```

Lower-level access (`predict_probs`, `restore`, `largest_component`) is in `examples/quickstart.py` and `examples/run_all.py`. Before sending a change:

```bash
python -m pip install -e ".[test]" && pytest -q && ruff check . && python scripts/check_repo.py
```

## ONNX Export

```bash
pip install ".[onnx]"
python -m pocuskit.export_onnx --weights pocuskit/weights/head_ellipse.pt --out runs/head_ellipse.onnx
python examples/run_onnx.py
```

The head exports to a 461 KB ONNX graph. On a fixed random frame its probabilities agree with PyTorch to 5e-06, and ONNX Runtime runs a 256×256 frame in about 16 ms against 20 ms for PyTorch on this machine. Inputs are fixed at 256×256 with a dynamic batch dimension; outputs are raw `logits`, so apply `sigmoid` downstream.

## Benchmarks and Retraining

Datasets are not bundled, except the three HC18 frames shown in `docs/hero.png` and `docs/demo.gif`. Point `POCUSKIT_DATA` or `--data` at local copies:

```bash
python benchmarks/benchmark_head.py --data /path/to/HC18
python benchmarks/benchmark_hip.py  --data /path/to/open-hip-dysplasia
python -m train.train --task hip  --data /path/to/open-hip-dysplasia --out runs/hip_box.pt
python -m train.train --task head --data /path/to/HC18 --out runs/head_ellipse.pt
```

Reference outputs are in `benchmarks/results/`. The hip and head numbers above reproduce with these commands. The training scripts that produced these weights are in `train/`; see [train/README.md](train/README.md) for the two mask conventions.

## Feedback

Bug reports, reproducibility failures and questions are welcome via [Issues](https://github.com/Hyacinth006/pocuskit/issues). Include the command you ran and the output you got. This is a research prototype maintained by one person, so replies can be slow.

## Citation and Licenses

- **Code**: MIT ([LICENSE](LICENSE)).
- **Weights** inherit their training-data licenses: hip CC BY-NC-SA 3.0 (non-commercial); fetal head, thorax, and cardiac CC BY 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)).
- **Citation**: see [CITATION.cff](CITATION.cff); cite the exact checkpoint filename and version `0.1.1`.
- **Not for clinical use.** No regulatory clearance, no view gate, single-center weights.
