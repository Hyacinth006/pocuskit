#!/usr/bin/env python3
"""Pre-release check: block things that must not reach git, and catch registry drift.

Usage: python scripts/check_repo.py
Exit code: 0 passes; 1 has problems (used as a gate in CI).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "pocuskit" / "weights"

# Absolute paths that must never appear (they leak a machine and cannot be reproduced)
ABS_PAT = re.compile(r"(/Users/|/home/[^/]+/|[A-Za-z]:\\\\|D:\\\\|C:\\\\|/private/tmp/)")
TEXT_EXT = {".py", ".md", ".json", ".yml", ".yaml", ".toml", ".cff", ".txt"}
# Allowed binaries/data (anything else over 1 MB is suspicious)
BIG_OK = {".pt", ".onnx", ".whl"}
BIG_LIMIT = 1_000_000

# Directories local development always creates and the check must not scan
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "dist", "build",
             "_exp_runs", ".mypy_cache", ".ruff_cache", ".idea", ".vscode"}


def skip(path: Path) -> bool:
    parts = path.relative_to(ROOT).parts
    return any(part in SKIP_DIRS or part.endswith(".egg-info") for part in parts)


def walk(suffixes=None):
    """Every file under ROOT that should be checked; skips SKIP_DIRS and *.egg-info."""
    for p in ROOT.rglob("*"):
        if p.is_file() and not skip(p) and (suffixes is None or p.suffix in suffixes):
            yield p


problems: list[str] = []
notes: list[str] = []

# 1) Junk files: look only at what git tracks.  A local pytest run always leaves
#    __pycache__ behind, but git does not track it; conversely, walk() skips
#    __pycache__, so a committed .pyc would never show up through walk().
try:
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.splitlines()
except (OSError, subprocess.CalledProcessError):
    tracked = None
if tracked is None:
    candidates = [str(p.relative_to(ROOT)) for p in walk()]
else:
    candidates = tracked
for rel in candidates:
    if rel.endswith((".pyc", ".pyo")) or "__pycache__" in rel.split("/"):
        problems.append(f"file that must not be committed: {rel}")

# 2) Absolute paths (skip .venv/dist/build, or every third-party path is flagged)
for p in walk(TEXT_EXT):
    if "scripts/check_repo.py" in p.as_posix():
        continue
    try:
        txt = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    for m in ABS_PAT.finditer(txt):
        line = txt[: m.start()].count("\n") + 1
        problems.append(f"absolute path {m.group(0)!r} @ {p.relative_to(ROOT)}:{line}")

# 3) Big files (other than weights/onnx)
for p in walk():
    if p.stat().st_size > BIG_LIMIT and p.suffix not in BIG_OK:
        problems.append(f"suspiciously large file ({p.stat().st_size/1e6:.1f} MB): {p.relative_to(ROOT)}")

# 4) Weights and the registry
reg_path = WEIGHTS / "registry.json"
if not reg_path.exists():
    problems.append("missing pocuskit/weights/registry.json")
else:
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    for name, meta in reg.items():
        w = WEIGHTS / f"{name}.pt"
        if not w.exists():
            problems.append(f"registry lists {name} but the checkpoint file is missing")
            continue
        if w.stat().st_size < 100_000:
            problems.append(f"{name}.pt is only {w.stat().st_size} B; looks truncated")
        want = meta.get("sha256")
        if not want:
            problems.append(f"{name}: registry entry has no sha256 field")
        elif hashlib.sha256(w.read_bytes()).hexdigest() != want:
            problems.append(f"{name}.pt sha256 does not match the registry")
        for key in ("task", "data_license", "reported_metrics"):
            if not meta.get(key):
                problems.append(f"{name}: registry entry has no {key} field")
    extra = {p.stem for p in WEIGHTS.glob("*.pt")} - set(reg)
    if extra:
        problems.append(f"checkpoints not registered: {sorted(extra)}")

# 5) Required files
for need in ("README.md", "LICENSE", "DATA_LICENSE.md", "pyproject.toml", "CHANGELOG.md", "CITATION.cff"):
    if not (ROOT / need).exists():
        problems.append(f"missing required file: {need}")

# 6) Placeholders in metadata (a note, not an error)
for p in walk({".toml"}):
    if "OWNER" in p.read_text(encoding="utf-8", errors="ignore"):
        notes.append("pyproject.toml still has the OWNER placeholder; replace it before publishing")
for p in walk({".cff"}):
    if "OWNER" in p.read_text(encoding="utf-8", errors="ignore"):
        notes.append("CITATION.cff still has the OWNER placeholder")

n_w = len(list(WEIGHTS.glob("*.pt")))
print(f"[check] {n_w} weights · {sum(1 for _ in walk(TEXT_EXT))} text files")
for n in notes:
    print(f"  [note] {n}")
if problems:
    print(f"\n[failed] {len(problems)} problems:")
    for p in problems[:40]:
        print("  -", p)
    if len(problems) > 40:
        print(f"  ... and {len(problems)-40} more")
    sys.exit(1)
print("[ok] nothing that must not be committed")
