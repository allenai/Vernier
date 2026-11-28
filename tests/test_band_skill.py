"""val.band_skill: per-scale-band attribution of a correction's skill (vernier.train.band_skill_sums)."""

import math

import pytest
import torch

from vernier.train import BAND_NAMES, band_skill_sums


def _field(h=160, w=160, wavelength_px=None, amp=1.0):
    """A 1-D sinusoid along x (a clean single wavelength; a sin(x)cos(y) pattern would sit at
    wavelength / sqrt(2))."""
    xx = torch.arange(w, dtype=torch.float32).view(1, w).expand(h, w)
    return amp * torch.sin(2 * math.pi * xx / wavelength_px)


def _skills(wavelength_px):
    h = w = 160
    base = torch.full((1, 1, 1, h, w), 5.0)
    obs = base + _field(h, w, wavelength_px=wavelength_px)
    mask = torch.zeros_like(obs, dtype=torch.bool)
    mask[..., 20:140:3, 20:140:3] = True  # stations away from the reflect-padded edges
    s = band_skill_sums(obs.clone(), obs, base, mask, ["t2m"])  # a perfect correction
    return s, (lambda k: 1 - s[f"{k}/t2m"][0] / s["base/t2m"][0])


def test_bands_telescope_and_credit_the_right_scale():
    """à-trous octaves are broad (each leaks into the next finer one), but the nominal band of a
    single-wavelength correction gets the most credit and costs the most when dropped."""
    for wl, band in ((6.0, "b4"), (24.0, "b2"), (48.0, "b1")):  # 0.6 / 2.4 / 4.8 km
        s, skill = _skills(wl)
        assert abs(s["upto/b5/t2m"][0] - s["full/t2m"][0]) < 1e-6  # the bands sum back exactly
        assert skill("full") > 0.999
        assert max(BAND_NAMES, key=lambda b: skill(f"only/{b}")) == band
        assert min(BAND_NAMES, key=lambda b: skill(f"drop/{b}")) == band
        assert skill("only/coarse") < 0.05 and skill("only/b0") < 0.1
        assert set(k.split("/")[0] for k in s) == {"base", "full", "upto", "only", "drop"}


def test_wind_speed_variant_is_scored_from_the_components():
    h = w = 160
    base = torch.zeros(1, 2, 1, h, w)
    base[:, 0] = 3.0
    obs = base.clone()
    obs[:, 0] += _field(h, w, wavelength_px=48.0)
    mask = torch.ones(1, 2, 1, h, w, dtype=torch.bool)
    s = band_skill_sums(obs.clone(), obs, base, mask, ["u10", "v10"])
    assert "full/wind_speed" in s and s["full/wind_speed"][0] < 1e-6 < s["base/wind_speed"][0]


def test_band_variant_fields_partition_the_correction():
    """only/<b> + drop/<b> == base + full for every band, and the cumulative upto/b5 is the full field."""
    from vernier.train import band_variant_fields

    g = torch.Generator().manual_seed(0)
    base = torch.randn(1, 2, 1, 160, 160, generator=g)
    pred = base + torch.randn(1, 2, 1, 160, 160, generator=g)
    f = dict(band_variant_fields(pred, base))
    assert torch.allclose(f["upto/b5"], f["full"], atol=1e-4)
    for b in BAND_NAMES:
        assert torch.allclose(f[f"only/{b}"] + f[f"drop/{b}"], base + pred, atol=1e-4)


def test_band_struct_corr_namespaces_finalize_per_variant():
    """The per-variant struct keys (val_band/<kind>/struct/...) finalize to their own corr, and a
    perfect correction is recovered by the cumulative upto/b5 but not by the coarse-only part."""
    from vernier.metrics import finalize_structure_metrics, station_structure_sums
    from vernier.train import band_variant_fields

    h = w = 160
    base = torch.full((1, 1, 1, h, w), 5.0)
    obs = base + _field(h, w, wavelength_px=12.0)
    mask = torch.zeros_like(obs, dtype=torch.bool)
    mask[..., 20:140:5, 20:140:5] = True
    out_sums: dict[str, tuple[float, float]] = {}
    for kind, fld in band_variant_fields(obs.clone(), base):
        if kind.startswith("drop/"):
            continue
        ss = station_structure_sums(obs, mask, [[0]], ["t2m"], res_m=100.0, bands=[(0.0, 2000.0)], gen=fld)
        for k, v in ss.items():
            out_sums[k.replace("val/struct/", f"val_band/{kind}/struct/", 1)] = v
    out = {k: n / max(c, 1e-12) for k, (n, c) in out_sums.items()}
    out.update({k.replace("/s_obs@", "/n_pairs@"): c for k, (_, c) in out_sums.items() if "/s_obs@" in k})
    finalize_structure_metrics(out)
    assert out["val_band/upto/b5/struct/t2m/corr"] > 0.99
    assert out["val_band/full/struct/t2m/corr"] > 0.99
    assert out["val_band/only/b3/struct/t2m/corr"] > out["val_band/only/coarse/struct/t2m/corr"]


def test_band_strata_full_skill_matches_the_ladder_and_combine_drops_fuels():
    """val_band_strata/<fam>/full/<var>/skill_fc/<label> == the strata ladder's own skill_fc (same
    cells, same baseline); upto/b5 == full; counts come from the base pool; bias / mse fuels go."""
    from vernier.train import (
        _DH_LABELS,
        _band_strata_vars,
        _combine_val_metrics,
        accum_scalar_strata,
        band_variant_fields,
    )

    g = torch.Generator().manual_seed(3)
    h = w = 160
    base = 280.0 + torch.randn(1, 1, 1, h, w, generator=g)
    obs = base + _field(h, w, wavelength_px=24.0) + 0.3 * torch.randn(1, 1, 1, h, w, generator=g)
    pred = base + 0.8 * _field(h, w, wavelength_px=24.0)
    mask = torch.zeros_like(obs, dtype=torch.bool)
    mask[..., 10:150:4, 10:150:4] = True
    ids = (torch.arange(w).view(1, 1, 1, 1, w).expand(1, 1, 1, h, w) // 80).long()  # 2 strata
    labels = _DH_LABELS  # ids 0 / 1 only: the ladder publishes populated strata only
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}

    def add(k, num, cnt):
        sums[k] = sums.get(k, 0.0) + num
        counts[k] = counts.get(k, 0.0) + cnt

    accum_scalar_strata(add, "val_terrain/dh/t2m", labels, ids, pred, obs, mask)
    accum_scalar_strata(add, "val_terrain/dh/t2m", labels, ids, base, obs, mask, tag="hrrr/")
    for kind, fld in band_variant_fields(pred, base):
        if not kind.startswith("drop/"):
            accum_scalar_strata(add, f"val_band_strata/terrain_dh/{kind}/t2m", labels, ids, fld, obs, mask)
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0, "meta": {}}, 0, False)
    for lab in labels[:2]:
        full = out[f"val_band_strata/terrain_dh/full/t2m/skill_fc/{lab}"]
        assert full == pytest.approx(out[f"val_terrain/dh/t2m/skill_fc/{lab}"], abs=1e-6)
        assert out[f"val_band_strata/terrain_dh/upto/b5/t2m/skill_fc/{lab}"] == pytest.approx(full, abs=1e-4)
        assert out[f"val_band_strata/terrain_dh/base/t2m/count/{lab}"] > 0
        assert f"val_band_strata/terrain_dh/only/b2/t2m/phys/mae/{lab}" in out
    assert not [k for k in out if k.startswith("val_band_strata/") and ("/mse/" in k or "/phys/bias/" in k)]
    assert _band_strata_vars(["u10", "v10", "t2m", "td"]) == ("t2m", "td", "wind_speed")
