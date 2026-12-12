"""Let a bare `pytest` run import the repository's `train` and `benchmarks` packages.

`python -m pytest` puts the current directory on sys.path; the standalone
`pytest` executable does not, which is why collection failed in CI.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
