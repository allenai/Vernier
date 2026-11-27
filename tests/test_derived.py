"""On-the-fly derived wind variables (`wind_speed`, `wind_direction`).

Covers the registry (`vernier.data.derived`), `ZarrDataset._read_var_array`, and
`StationDataset._load_values`'s raw-dep load → derive → mask-AND assembly — all
CPU-only, no /weka.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from vernier.data.derived import compute_derived, deps_of, expand_raw, is_derived


def test_registry_basics():
    assert is_derived("wind_speed") and is_derived("wind_direction")
    assert not is_derived("u10") and not is_derived("t2m")
    assert deps_of("wind_speed") == ("u10", "v10")
    assert deps_of("t2m") == ("t2m",)  # raw → itself
    # expand_raw: derived names replaced by deps, raw kept, first-seen order, deduped.
    assert expand_raw(["t2m", "wind_speed", "wind_direction"]) == ["t2m", "u10", "v10"]
    assert expand_raw(["t2m", "u10", "v10"]) == ["t2m", "u10", "v10"]  # no derived → unchanged
    assert expand_raw(["u10", "wind_speed"]) == ["u10", "v10"]  # u10 not duplicated


def test_wind_speed_matches_hypot_and_propagates_nan():
    u = np.array([3.0, 0.0, np.nan, -3.0])
    v = np.array([4.0, 0.0, 1.0, -4.0])
    ws = compute_derived("wind_speed", {"u10": u, "v10": v})
    assert np.allclose(ws[[0, 1, 3]], np.hypot(u, v)[[0, 1, 3]])
    assert ws[0] == 5.0 and ws[1] == 0.0
    assert np.isnan(ws[2])  # NaN in a dep propagates


def test_wind_direction_known_vectors_and_range():
    # Meteorological "direction from": from-N→0, from-E→90, from-S→180, from-W→270.
    # wind FROM north blows southward: (u,v)=(0,-1); from east: (-1,0); etc.
    u = np.array([0.0, -1.0, 0.0, 1.0, np.nan])
    v = np.array([-1.0, 0.0, 1.0, 0.0, 1.0])
    wd = compute_derived("wind_direction", {"u10": u, "v10": v})
    assert np.allclose(wd[:4], [0.0, 90.0, 180.0, 270.0])
    assert np.isnan(wd[4])  # NaN propagates
    # range [0, 360) for arbitrary vectors
    rng = np.random.default_rng(0)
    big = compute_derived("wind_direction", {"u10": rng.normal(size=1000), "v10": rng.normal(size=1000)})
    assert (big >= 0).all() and (big < 360).all()


def test_zarr_read_var_array_derives_and_matches_shape():
    from vernier.data.dataset import ZarrDataset

    class _DA:  # stand-in for an xarray DataArray slice
        def __init__(self, a):
            self.values = a

    u = np.arange(6, dtype=np.float32).reshape(2, 3)
    v = (np.arange(6, dtype=np.float32) + 1).reshape(2, 3)
    subset = {"u10": _DA(u), "v10": _DA(v), "t2m": _DA(u * 0 + 280.0)}

    raw = ZarrDataset._read_var_array(subset, "u10")
    assert np.array_equal(raw, u)  # raw var read directly
    ws = ZarrDataset._read_var_array(subset, "wind_speed")
    assert ws.shape == u.shape and np.allclose(ws, np.hypot(u, v))  # derived, shape-preserving
    wd = ZarrDataset._read_var_array(subset, "wind_direction")
    assert wd.shape == u.shape and (wd >= 0).all() and (wd < 360).all()


def _fake_station_ds(monkeypatch, variables, df_rows):
    """A StationDataset with just the attributes `_load_values` needs, and a
    monkeypatched `load_hourly_window` returning a fixed long-format frame."""
    from pathlib import Path

    from vernier.data import dataset as D

    ds = D.StationDataset.__new__(D.StationDataset)
    ds.variables = list(variables)
    ds._raw_variables = expand_raw(ds.variables)
    ds.quality_filters = {}
    ds.hourly_dir = Path(".")
    ds.subset = type("S", (), {"station_ids": np.array(["A", "B"])})()
    df = pd.DataFrame(df_rows)
    monkeypatch.setattr(D, "load_hourly_window", lambda ts, sids, vars_, hd: df)
    return ds

