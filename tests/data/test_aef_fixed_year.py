"""AEFZarrDataset year selection: the month_threshold rule, and fixed_year overriding it."""

from __future__ import annotations

import pandas as pd
import pytest

from vernier.data.dataset import AEFZarrDataset


def _ds(years: list[int], fixed_year: int | None = None, month_threshold: int = 8) -> AEFZarrDataset:
    ds = AEFZarrDataset.__new__(AEFZarrDataset)  # year logic only; no store needed
    ds.month_threshold = month_threshold
    ds._available_years = years
    ds.fixed_year = fixed_year
    return ds


def _year(ds: AEFZarrDataset, when: str, monkeypatch) -> int:
    t = pd.Timestamp(when)
    monkeypatch.setattr(ds, "_disambiguate_slice", lambda q: (None, None, slice(t, t)), raising=False)
    return ds._target_year(None)  # type: ignore[arg-type]


def test_month_threshold_rule_and_clamping(monkeypatch):
    ds = _ds(list(range(2017, 2026)))
    assert _year(ds, "2024-07-15", monkeypatch) == 2023  # month <= 8 -> previous year
    assert _year(ds, "2024-09-15", monkeypatch) == 2024
    assert _year(ds, "2017-01-05", monkeypatch) == 2017  # clamped to the first year


def test_fixed_year_overrides_the_rule(monkeypatch):
    ds = _ds([2024, 2025], fixed_year=2024)
    for when in ("2018-03-01", "2024-07-15", "2025-11-30"):
        assert _year(ds, when, monkeypatch) == 2024
    assert _year(_ds([2024, 2025], fixed_year=2025), "2019-06-01", monkeypatch) == 2025


def test_fixed_year_must_be_in_the_store(tmp_path):
    xr = pytest.importorskip("xarray")
    import numpy as np

    path = tmp_path / "emb.zarr"
    xr.Dataset(
        {"embedding": (("year", "band", "y", "x"), np.zeros((2, 2, 3, 3), np.int8))},
        coords={"year": [2024, 2025], "band": [1, 2], "y": [2.0, 1.0, 0.0], "x": [0.0, 1.0, 2.0]},
    ).to_zarr(path)
    with pytest.raises(ValueError, match="fixed_year=2023"):
        AEFZarrDataset(
            str(path), fixed_year=2023, crs="EPSG:3857", x_dim="x", y_dim="y", data_vars={"surf": ["embedding"]}
        )
