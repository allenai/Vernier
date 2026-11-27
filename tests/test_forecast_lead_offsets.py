"""ForecastZarrDataset ``lead_offsets``: extra forecast frames of the SAME init around the
sampled window, stacked along the channel axis (offset-major) with T unchanged; missing leads
(below 0, past the store's last lead, or an all-NaN frame) fall back to the valid-time frame so
the sample set never changes. Plus the loader's duplicate-variable check and the
`phys_mean_fc_4vars_xtskip_hrrrT3` config that wires the `hrrr_lag` stream."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("xarray")
pytest.importorskip("zarr")
pytest.importorskip("pyproj")
pytest.importorskip("shapely")

import xarray as xr  # noqa: E402

LCC = "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"
VARS = ["t2m", "td", "u10", "v10"]
INITS = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 06:00"])
LEADS = np.arange(5)  # 0..4 h
NAN_FRAME = (1, 3)  # (init index, lead): an all-NaN frame (a failed GRIB download)


def _value(i_init: int, lead: int, i_var: int) -> float:
    """Every frame is constant and unique: 1000·init + 100·lead + var."""
    return 1000.0 * i_init + 100.0 * lead + i_var


def _make_store(tmp_path, n: int = 8):
    y = np.arange(n, dtype=np.float64) * 3000.0 - 1_000_000.0
    x = np.arange(n, dtype=np.float64) * 3000.0 - 2_000_000.0
    data = {}
    for iv, v in enumerate(VARS):
        arr = np.empty((len(INITS), len(LEADS), n, n), dtype=np.float32)
        for ii in range(len(INITS)):
            for il, lead in enumerate(LEADS):
                arr[ii, il] = _value(ii, int(lead), iv)
        arr[NAN_FRAME[0], NAN_FRAME[1]] = np.nan
        data[v] = (("init_time", "lead_hour", "y", "x"), arr)
    ds = xr.Dataset(
        data,
        coords={"init_time": ("init_time", INITS), "lead_hour": ("lead_hour", LEADS), "y": ("y", y), "x": ("x", x)},
        attrs={"crs": LCC},
    )
    path = str(tmp_path / "hrrr_fc.zarr")
    ds.to_zarr(path, mode="w")
    return path, x, y


def _dataset(path, **kw):
    from vernier.data.dataset import ForecastZarrDataset

    return ForecastZarrDataset(
        path,
        crs=LCC,
        chunks=None,
        x_dim="x",
        y_dim="y",
        grid_res_m=3000.0,
        normalize=False,
        data_vars={"hrrr_lag": list(VARS)},
        **kw,
    )


def _query(x, y, i_init: int, lead0: int):
    init = INITS[i_init]
    valid = init + pd.Timedelta(hours=lead0)
    return (slice(x[1], x[6]), slice(y[1], y[6]), slice(valid, valid, (lead0, init)))


def _frame_values(t: torch.Tensor) -> list[float]:
    """Per-channel constant value of a (C, T, H, W) tensor (asserting it IS constant)."""
    out = []
    for c in range(t.shape[0]):
        ch = t[c]
        assert torch.all(ch == ch.flatten()[0]), f"channel {c} is not a single frame"
        out.append(float(ch.flatten()[0]))
    return out


def test_without_offsets_behaviour_is_unchanged(tmp_path):
    path, x, y = _make_store(tmp_path)
    ds = _dataset(path)
    s = ds[_query(x, y, 0, 2)]
    assert s["hrrr_lag"].shape[:2] == (4, 1)
    assert _frame_values(s["hrrr_lag"]) == [_value(0, 2, iv) for iv in range(4)]
    assert float(s["meta"]["lead_hour"]) == 2.0


def test_offsets_stack_frames_offset_major_with_T_unchanged(tmp_path):
    path, x, y = _make_store(tmp_path)
    ds = _dataset(path, lead_offsets=[-1, 1], output_meta=False)
    s = ds[_query(x, y, 0, 2)]
    assert s["hrrr_lag"].shape[:2] == (8, 1)  # 4 vars × 2 offsets, T stays 1
    assert _frame_values(s["hrrr_lag"]) == [_value(0, 1, iv) for iv in range(4)] + [_value(0, 3, iv) for iv in range(4)]
    assert "meta" not in s  # a secondary child emits no meta


def test_offsets_keep_order_and_reach_further(tmp_path):
    path, x, y = _make_store(tmp_path)
    ds = _dataset(path, lead_offsets=[2, -2, 1, -1], output_meta=False)
    vals = _frame_values(ds[_query(x, y, 0, 2)]["hrrr_lag"])
    assert [vals[4 * k] for k in range(4)] == [_value(0, lead, 0) for lead in (4, 0, 3, 1)]


@pytest.mark.parametrize(
    "i_init,lead0,expect_leads",
    [
        (0, 0, (0, 1)),  # lead −1 does not exist -> valid-time frame
        (0, 4, (3, 4)),  # lead 5 is past the store -> valid-time frame
        (1, 2, (1, 2)),  # lead 3 of init 1 is an all-NaN frame -> valid-time frame
    ],
)
def test_missing_lead_falls_back_to_the_valid_time_frame(tmp_path, i_init, lead0, expect_leads):
    path, x, y = _make_store(tmp_path)
    ds = _dataset(path, lead_offsets=[-1, 1], output_meta=False)
    vals = _frame_values(ds[_query(x, y, i_init, lead0)]["hrrr_lag"])
    lo, hi = expect_leads
    assert vals == [_value(i_init, lo, iv) for iv in range(4)] + [_value(i_init, hi, iv) for iv in range(4)]
    assert all(np.isfinite(vals))


def test_offsets_keep_meta_of_the_valid_window_when_emitted(tmp_path):
    path, x, y = _make_store(tmp_path)
    ds = _dataset(path, lead_offsets=[-1, 1])
    s = ds[_query(x, y, 0, 3)]
    assert float(s["meta"]["lead_hour"]) == 3.0  # the sampled lead, not a shifted one


@pytest.mark.parametrize("bad,msg", [([0, 1], "exclude 0"), ([1, 1], "repeat")])
def test_bad_offsets_are_rejected(tmp_path, bad, msg):
    path, _, _ = _make_store(tmp_path)
    with pytest.raises(ValueError, match=msg):
        _dataset(path, lead_offsets=bad)


def test_duplicate_variable_check_exempts_lead_offset_children():
    from omegaconf import OmegaConf

    from vernier.data.fm_loader import _check_disjoint_source_vars

    base = {"hrrr": {"path": "s.zarr", "data_vars": {"lr": VARS}}}
    lag = {"path": "s.zarr", "data_vars": {"hrrr_lag": VARS}}
    _check_disjoint_source_vars(OmegaConf.create({**base, "hrrr_lag": {**lag, "lead_offsets": [-1, 1]}}))
    with pytest.raises(ValueError, match="repeats variable"):
        _check_disjoint_source_vars(OmegaConf.create({**base, "hrrr_lag": lag}))


def test_duplicate_variable_check_catches_two_lead_offset_children_at_one_offset():
    from omegaconf import OmegaConf

    from vernier.data.fm_loader import _check_disjoint_source_vars

    lag = {"path": "s.zarr", "data_vars": {"hrrr_lag": VARS}}
    ok = {"a": {**lag, "lead_offsets": [-1]}, "b": {**lag, "lead_offsets": [1, 2]}}
    _check_disjoint_source_vars(OmegaConf.create(ok))
    clash = {"a": {**lag, "lead_offsets": [-1, 1]}, "b": {**lag, "lead_offsets": [1]}}
    with pytest.raises(ValueError, match="at lead offset 1"):
        _check_disjoint_source_vars(OmegaConf.create(clash))


def test_shifted_frame_key_error_falls_back_and_warns_once(tmp_path, monkeypatch):
    """A KeyError from xarray on a shifted frame must not crash the worker: the frame falls
    back to the valid-time frame, with one warning per process."""
    import vernier.data.dataset as dsmod

    path, x, y = _make_store(tmp_path)
    ds = _dataset(path, lead_offsets=[-1, 1], output_meta=False)
    real = ds._fetch_window

    def flaky(query, lead0, init):
        if int(lead0) == 3:
            raise KeyError("lead_hour")
        return real(query, lead0, init)

    monkeypatch.setattr(ds, "_fetch_window", flaky)
    monkeypatch.setattr(dsmod, "_lead_fallback_warned", False)
    with pytest.warns(UserWarning, match="replaced by the valid-time frame") as rec:
        vals = _frame_values(ds[_query(x, y, 0, 2)]["hrrr_lag"])
        ds[_query(x, y, 0, 2)]
    assert vals == [_value(0, 1, iv) for iv in range(4)] + [_value(0, 2, iv) for iv in range(4)]
    assert sum("lead_offsets frame" in str(w.message) for w in rec) == 1


def test_meta_normalize_covers_every_stacked_frame(tmp_path):
    """MetaNormalize builds one Normalize per output key; for a lead-offset child the
    per-channel stats must repeat once per offset (8 channels = 4 vars x 2 offsets)."""
    from vernier.data.transforms import MetaNormalize, _mean_std, channel_vars

    path, x, y = _make_store(tmp_path)
    ds = _dataset(path, lead_offsets=[-1, 1], output_meta=False)
    ds.normalize, ds.name = True, "hrrr_an"
    assert channel_vars(ds) == {"hrrr_lag": VARS + VARS}
    raw = ds[_query(x, y, 0, 2)]
    out = MetaNormalize({"hrrr_lag": ds})(dict(raw))
    mean, std = _mean_std("hrrr_an", VARS)
    for c in range(8):
        want = (raw["hrrr_lag"][c] - mean[c % 4]) / std[c % 4]
        assert torch.allclose(out["hrrr_lag"][c], want, atol=1e-4)


def test_flip_negates_the_wind_of_every_stacked_frame():
    """A horizontal flip negates u10 and a vertical flip v10 — in EVERY stacked frame, not
    just the first occurrence of the name."""
    from vernier.data.transforms import StreamRandomFlip

    t = torch.ones(8, 1, 4, 4)
    flip = StreamRandomFlip(key_vars={"hrrr_lag": VARS + VARS}, p_h=1.0, p_v=1.0)
    out = flip({"hrrr_lag": t.clone()})["hrrr_lag"]
    signs = [float(out[c, 0, 0, 0]) for c in range(8)]
    assert signs == [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
