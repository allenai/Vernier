"""Test fixtures shared across `tests/data/`.

Builds a tiny synthetic kdtree bundle (8 stations laid out on a 1-D
projected grid, 24-hour availability bitmaps, balanced binary tree)
and a matching `time_index` parquet so the catalog + sampler + dataset
tests don't depend on real MADIS data.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyroaring import BitMap

# Balanced binary tree with 8 leaves → 15 nodes total.
# Leaf-order: 8 stations laid out at (i*1000, 0) for i in 0..7.
N_STATIONS = 8
N_HOURS = 24

# Node layout: 7 internal + 8 leaves = 15 nodes.
# Internal nodes 0-6, leaves 7-14. Children are pre-arranged for balanced descent.
_INTERNAL_CHILDREN = [
    (1, 2),  # node 0 (root)
    (3, 4),  # node 1
    (5, 6),  # node 2
    (7, 8),  # node 3
    (9, 10),  # node 4
    (11, 12),  # node 5
    (13, 14),  # node 6
]
_INTERNAL_RANGES = [
    (0, 8),  # 0
    (0, 4),  # 1
    (4, 8),  # 2
    (0, 2),  # 3
    (2, 4),  # 4
    (4, 6),  # 5
    (6, 8),  # 6
]


def _make_node_arrays(coords_proj: np.ndarray) -> dict[str, np.ndarray]:
    n_total = 15
    node_bbox = np.zeros((n_total, 4), dtype=np.float64)
    node_range = np.zeros((n_total, 2), dtype=np.int64)
    node_children = np.full((n_total, 2), -1, dtype=np.int64)
    node_is_leaf = np.zeros(n_total, dtype=bool)

    # Internal nodes.
    for i in range(7):
        s, e = _INTERNAL_RANGES[i]
        node_range[i] = (s, e)
        node_children[i] = _INTERNAL_CHILDREN[i]
        sub = coords_proj[s:e]
        node_bbox[i] = (sub[:, 0].min(), sub[:, 1].min(), sub[:, 0].max(), sub[:, 1].max())

    # Leaves.
    for j in range(8):
        idx = 7 + j
        node_range[idx] = (j, j + 1)
        node_is_leaf[idx] = True
        c = coords_proj[j]
        node_bbox[idx] = (c[0], c[1], c[0], c[1])

    return dict(
        node_bbox=node_bbox,
        node_range=node_range,
        node_children=node_children,
        node_is_leaf=node_is_leaf,
    )


def _bitmap_bytes_all_hours() -> list[bytes]:
    """Every station has every hour available (24/24)."""
    bm = BitMap(range(N_HOURS))
    buf = bm.serialize()
    return [buf for _ in range(N_STATIONS)]


@pytest.fixture(scope="session")
def synthetic_bundle_dir(tmp_path_factory) -> Path:
    """Write a tiny kdtree.pkl + time_index.parquet under a fresh tmpdir
    and return that dir. Session-scoped so multiple tests share the same
    artefacts."""
    out = tmp_path_factory.mktemp("synthetic_kdtree")

    coords_proj = np.stack(
        [np.arange(N_STATIONS, dtype=np.float64) * 1000.0, np.zeros(N_STATIONS, dtype=np.float64)],
        axis=1,
    )
    station_ids = np.array([f"STN{i:03d}" for i in range(N_STATIONS)], dtype=object)
    subsets = np.array(
        # Half are "metar", half "mesonet", one is "maritime" so exclude_subsets test has a target.
        ["metar", "mesonet", "metar", "mesonet", "metar", "mesonet", "metar", "maritime"],
        dtype=object,
    )

    bundle = {
        **_make_node_arrays(coords_proj),
        "coords_proj": coords_proj,
        "latitudes": np.linspace(35.0, 42.0, N_STATIONS),
        "longitudes": np.linspace(-100.0, -95.0, N_STATIONS),
        "station_ids": station_ids,
        "raw_weights": np.full(N_STATIONS, N_HOURS, dtype=np.float64),
        "bitmap_bytes": _bitmap_bytes_all_hours(),
        "subset": subsets,
        # Projected CRS — pick a simple metric CRS (Web Mercator equivalent).
        # Real bundles use HRRR LCC; tests don't care as long as it's a valid
        # projected CRS.
        "crs": "EPSG:3857",
    }

    kdtree_path = out / "kdtree_t2m.pkl"
    with open(kdtree_path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Hourly time_index: 24 consecutive UTC hours starting 2025-01-01.
    ts = pd.date_range(start="2025-01-01T00:00:00", periods=N_HOURS, freq="1h")
    time_index = pd.DataFrame({"time_idx": np.arange(N_HOURS), "timestamp": ts})
    time_index_path = out / "time_index.parquet"
    time_index.to_parquet(time_index_path)

    return out


@pytest.fixture()
def kdtree_path(synthetic_bundle_dir) -> Path:
    return synthetic_bundle_dir / "kdtree_t2m.pkl"


@pytest.fixture()
def time_index_path(synthetic_bundle_dir) -> Path:
    return synthetic_bundle_dir / "time_index.parquet"


@pytest.fixture()
def index_dir(synthetic_bundle_dir) -> Path:
    """The fixture dir doubles as the `index_dir` — that's where the
    real pipeline writes `time_index.parquet` plus `feasibility/` and
    `quality/` artifacts. Session-scoped via `synthetic_bundle_dir`."""
    return synthetic_bundle_dir


@pytest.fixture()
def prebuilt_feasibility(kdtree_path, time_index_path, request) -> Path:
    """Materialise `<index_dir>/feasibility/k{k}.pkl` for a parametrised k
    (default 4). Tests requiring `from_spec` use this fixture; tests that
    only use `StationSubset.build` don't need it."""
    from vernier.data.station_subset import (
        compute_feasibility_full_axis,
        feasibility_artifact_path,
        write_feasibility_artifact,
    )

    k = getattr(request, "param", 4)
    bundle_dir = Path(kdtree_path).parent
    out_path = feasibility_artifact_path(bundle_dir, kdtree_path, k=k)
    if out_path.exists():
        return out_path
    with open(kdtree_path, "rb") as f:
        bundle = pickle.load(f)
    ti = pd.read_parquet(time_index_path)
    n_times = int(ti["time_idx"].max()) + 1
    starts = compute_feasibility_full_axis(bundle["bitmap_bytes"], k=k, n_times=n_times)
    write_feasibility_artifact(out_path, starts)
    return out_path


@pytest.fixture()
def prebuilt_quality(kdtree_path, time_index_path, request) -> Path:
    """Materialise a synthetic `<index_dir>/quality/{var}_K{k_sigma}.pkl`.
    Params: dict with `variable`, `k_sigma`, optional `bitmap_factory`
    (callable `(n_stations, n_times) → list[BitMap]`, default = same as
    availability so the intersection is a no-op)."""
    import pickle as _pkl

    from pyroaring import BitMap as _BitMap

    from vernier.data.station_subset import quality_artifact_path

    params = getattr(request, "param", {"variable": "t2m", "k_sigma": 3})
    variable = params["variable"]
    k_sigma = int(params["k_sigma"])

    with open(kdtree_path, "rb") as f:
        bundle = _pkl.load(f)
    ti = pd.read_parquet(time_index_path)
    n_times = int(ti["time_idx"].max()) + 1
    n_stations = len(bundle["bitmap_bytes"])

    factory = params.get("bitmap_factory")
    if factory is None:
        bitmaps = [_BitMap(range(n_times)) for _ in range(n_stations)]
    else:
        bitmaps = factory(n_stations, n_times)
    bitmap_bytes = [bm.serialize() for bm in bitmaps]

    out_path = quality_artifact_path(
        Path(kdtree_path).parent,
        kdtree_path,
        variable=variable,
        k_sigma=k_sigma,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "variable": variable,
        "k_sigma": k_sigma,
        "n_stations": n_stations,
        "station_ids": np.asarray(bundle["station_ids"]),
        "bitmap_bytes": bitmap_bytes,
        "mu": np.zeros(n_stations),
        "sigma": np.ones(n_stations),
        "n_obs": np.full(n_stations, n_times),
        "kdtree_path": str(kdtree_path),
    }
    with open(out_path, "wb") as f:
        _pkl.dump(payload, f, protocol=_pkl.HIGHEST_PROTOCOL)
    return out_path
