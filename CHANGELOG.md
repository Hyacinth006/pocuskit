# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [PEP 440](https://peps.python.org/pep-0440/).

## [0.1.1] — 2026-12-31

- Correct the channel-selection error hint and document runtime connectivity.
- Include test fixtures and helper modules in the source distribution.

- Correct the heart channel in the task dispatcher, checkpoint registry and example overlay.
- Record the selected channel in task results (null for multi-landmark heatmaps).
- Add a paired FOCUS channel audit and a synthetic regression test.
- Recompute previous `heart` task outputs. Explicit low-level channel selection
  and the separate thorax checkpoint are unchanged.

## [0.1.0] — 2026-12-12

First public release (a research prototype, not a clinical product).

### Added
- The `pocuskit` package with `load_checkpoint` / `predict_probs` / `restore` /
  `run_task`, plus four CLI subcommands, `info`, `tasks`, `run` and `infer`;
  `python -m pocuskit` is equivalent to the console script.
- Five checkpoints shipped inside the package (`pocuskit/weights/`, 2.4 MB in total)
  and a `registry.json` that records each task, the input size, the training data,
  the data license, the reported metric and the per-frame runtime.
- `run_task(..., strict=True)` raises `StrictCheckError` (a `ValueError` subclass) on
  an empty mask, coverage below `min_coverage`, a landmark peak below `min_peak`, or a
  non-positive measured size. The CLI exposes `--strict`, `--min-coverage` and
  `--min-peak` and exits with code 2 when one fires.
- ONNX export and comparison (`python -m pocuskit.export_onnx`,
  `examples/run_onnx.py`).
- `benchmarks/`: reproducible evaluation for HC18 head circumference and Open Hip
  Dysplasia hip segmentation, with the raw output under `results/*.json`.
- `train/`: training entry points for the five heads, sharing the structure and the
  256-pixel input of the shipped checkpoints.
- `docs/INPUT_CONTRACT.md` (accepted inputs and five common pitfalls) and
  `docs/FAQ.md`.
- `[test]`, `[measure]`, `[onnx]`, `[cv]`, `[train]`, `[bench]` and `[all]` extras.
- 64 tests, and a GitHub Actions CI matrix across Python 3.9 and 3.12 with a CLI smoke
  test, a wheel content check and repository hygiene.

### Known limitations
- Single center and a single machine. Hip alpha under four-fold LOPO averages 24.4°
  (median 6.7°), driven by a few frames where a landmark flies off.
- No upstream glue: view classification, gain normalization and probe adaptation are
  out of scope.
- Not on PyPI; the checkpoints are not versioned releases.
- The repository ships no raw data, so the benchmarks need local data pointed to by
  `POCUSKIT_DATA`.
