# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test,measure,onnx]" -r requirements-dev.txt
```

A CPU-only torch keeps the install small:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## How this repository was built

The weights and training scripts come from a pediatric ultrasound research project. The
library, tests, packaging, benchmarks and documentation were written and reviewed with
AI assistants. The hip and head benchmarks were re-run with the code in this repository,
and their reference outputs are in `benchmarks/results/`.

## Before committing

```bash
make check
```

`make check` runs ruff, pytest and `scripts/check_repo.py`. The repo check rejects
`__pycache__` directories, accidentally committed data or large files, absolute paths
from your machine, and checkpoints that are missing or no longer match
`pocuskit/weights/registry.json`.

## Code conventions

- Python 3.9 or newer. Core runtime dependencies stay at numpy, pillow and torch; add
  a dependency only when it is genuinely needed.
- A new checkpoint must update both `pocuskit/weights/registry.json` and
  `DATA_LICENSE.md`, and state the training data, the license, and whether a reported
  number is a mean or a median.
- A new task must be registered in `pocuskit/tasks.py`, covered by a case in
  `tests/test_tasks.py`, and added as a row in the weight table of the README.

## Data and licensing

Do not commit dataset images. The five checkpoints carry different licenses, listed in
`DATA_LICENSE.md`; a checkpoint trained on non-commercial data must not be used in a
commercial product.

## Pull requests

- One pull request per change. State what changed, why, and how you verified it.
- If a reported metric changes, include the before/after `benchmarks/results/*.json`.
