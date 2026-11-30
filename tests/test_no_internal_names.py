"""The repository names no internal package, model or infrastructure: it is Vernier, and it runs anywhere."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Written in pieces so that this file passes its own check.
NAMES = ["w" + "wm", "earth" + "dit", "bea" + "ker", "gan" + "try", "we" + "ka", "df" + "ive"]
PATTERN = re.compile("|".join(NAMES), re.IGNORECASE)


def _tracked() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return out.splitlines()


def test_no_tracked_file_names_internal_things():
    hits = []
    for rel in _tracked():
        if PATTERN.search(rel):
            hits.append(rel)
        try:
            text = (ROOT / rel).read_text()
        except (UnicodeDecodeError, OSError):
            continue  # binary, or removed in the working tree
        hits += [
            f"{rel}:{n}: {line.strip()[:80]}" for n, line in enumerate(text.splitlines(), 1) if PATTERN.search(line)
        ]
    assert not hits, "\n".join(hits[:20])
