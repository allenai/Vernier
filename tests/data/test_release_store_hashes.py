"""A release store without per-sample hashes (release v1.1) opens and says so: vernier.data.release.store."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import zarr

from vernier.data.release.store import ReleaseSplit


def _split(root: Path, *, hashes: bool) -> None:
    g = zarr.open_group(str(root / "train"), mode="w")
    n = 5
    g.array("templates", np.frombuffer(pickle.dumps({}), np.uint8))
    g.array("index", np.arange(n))
    g.array("ok", np.ones(n, bool))
    g.array("attempt", np.zeros(n, np.int64))
    g.array("query", np.zeros((n, 4)))
    g.array("row", np.arange(n))
    if hashes:
        g.array("hash", np.arange(100, 100 + n, dtype=np.int64))


def test_a_store_with_hashes_returns_them(tmp_path: Path):
    _split(tmp_path, hashes=True)
    split = ReleaseSplit(tmp_path, "train")
    assert split.has_hashes and split.hash(3) == 103


def test_a_store_without_hashes_opens_and_explains(tmp_path: Path):
    _split(tmp_path, hashes=False)
    split = ReleaseSplit(tmp_path, "train")
    assert split.n == 5 and split.ok(2) and split.attempt(2) == 0 and not split.has_hashes
    with pytest.raises(KeyError, match="no per-sample hashes"):
        split.hash(0)
