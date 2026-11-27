"""Terrain (elevation-anomaly) stratified station metrics (val_terrain/dh/*; vernier/train.py,
2026-09-24) — the "does the physics prior pay off where the terrain is complex?" ladder.
Station cells are bucketed by dh = h_fine − smooth(h_fine) [m] from the static terrain
field; every predicted variable (+ derived wind speed) is pooled per stratum and, because
the axis is neither side's error, per-stratum skill_fc is published. See
wiki/stratification.md."""

from __future__ import annotations

import math

import torch
from omegaconf import OmegaConf

from vernier.train import (
    _DH_EDGES_M,
    _DH_LABELS,
    _DH_TICKS,
    _TERRAIN_NS,
    _WS_VAR,
    _combine_val_metrics,
    _scalar_bucket_ids,
    accum_scalar_strata,
    build_terrain_strat,
    terrain_strat_ids,
)
from vernier.validate import _as_test_key

# ---------------------------------------------------------------------------
# Ladder


def test_edges_symmetric_about_flat_with_sentinel():
    assert _DH_EDGES_M[0] == -5000.0 and math.isinf(_DH_EDGES_M[-1])
    inner = _DH_EDGES_M[1:-1]
    assert inner == (-150.0, -50.0, -15.0, 15.0, 50.0, 150.0)
    assert inner == tuple(-x for x in reversed(inner))  # symmetric


def test_labels_and_ticks():
    assert len(_DH_LABELS) == len(_DH_EDGES_M) - 1 == len(_DH_TICKS) == 7
    assert _DH_LABELS == ("Hm5000-m150", "Hm150-m050", "Hm050-m015", "Hm015-015", "H015-050", "H050-150", "H150+")
    for lab in _DH_LABELS:
        assert "." not in lab and "/" not in lab and not lab.startswith("-")
    assert _DH_TICKS[3] == "flat"


def test_bucket_ids_half_open():
    x = torch.tensor([-6000.0, -150.0, -15.01, -15.0, 14.99, 15.0, 149.9, 150.0, 900.0, float("nan")])
    assert _scalar_bucket_ids(x, _DH_EDGES_M).tolist() == [-1, 1, 2, 3, 3, 4, 5, 6, 6, -1]


# ---------------------------------------------------------------------------
# dh ids from the terrain stream


def _spec(dx=100.0, l_coarse=3000.0, mean=0.0, std=1.0):
    return {
        "enabled": True,
        "min_count": 0.0,
        "edges": _DH_EDGES_M,
        "elev_idx": 0,
        "elev_mean": mean,
        "elev_std": std,
        "dx": dx,
        "l_coarse": l_coarse,
    }


def test_terrain_strat_ids_bump_is_a_peak_and_flat_is_flat():
    """A 400 m Gaussian hill on a flat plain, 100 m pixels, 3 km smoothing: the summit
    pixel sits far above the smoothed terrain (peak stratum), the plain far from the
    hill is flat (|dh| < 15 m), and the ids broadcast to every output frame."""
    h = w = 96
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    r2 = ((yy - 48) ** 2 + (xx - 48) ** 2).float()
    ele = 400.0 * torch.exp(-r2 / (2 * 6.0**2))  # sigma 600 m
    terr = torch.stack([ele, torch.zeros_like(ele)])[None, :, None]  # (B=1, C=2, T_t=1, h, w)
    ids = terrain_strat_ids(terr, _spec(), (h, w), 3)
    assert ids.shape == (1, 1, 3, h, w) and ids.dtype == torch.long
    assert int(ids[0, 0, 0, 48, 48]) == 6  # summit -> H150+
    assert int(ids[0, 0, 0, 2, 2]) == 3  # far plain -> flat
    assert torch.equal(ids[0, 0, 0], ids[0, 0, 2])  # static field broadcast to frames


def test_terrain_strat_ids_denormalizes_and_resizes():
    """z-scored elevation is de-normalized with the spec's stats before dh; a coarser
    terrain grid is resized to the output grid."""
    h = w = 48
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    ele = 300.0 * torch.exp(-(((yy - 24) ** 2 + (xx - 24) ** 2).float()) / (2 * 4.0**2))
    z = (ele - 100.0) / 50.0
    terr = z[None, None, None]  # (1, 1, 1, 48, 48)
    ids = terrain_strat_ids(terr, _spec(mean=100.0, std=50.0), (96, 96), 1)
    assert ids.shape == (1, 1, 1, 96, 96)
    assert int(ids[0, 0, 0, 48, 48]) == 6 and int(ids[0, 0, 0, 1, 1]) == 3


def test_build_terrain_strat_reads_child_and_l_coarse():
    cfg = OmegaConf.create(
        {
            "dataset": {
                "datasets": {
                    "terrain": {
                        "name": "terrain",
                        "normalize": False,
                        "grid_res_m": 100.0,
                        "data_vars": {"terrain": ["normal_e", "elevation"]},
                    }
                }
            },
            "prior": {"thermo": {"l_coarse": 2500.0}},
        }
    )
    spec = build_terrain_strat(cfg, 500.0)
    assert spec is not None
    assert spec["elev_idx"] == 1 and spec["dx"] == 100.0 and spec["l_coarse"] == 2500.0
    assert spec["elev_mean"] == 0.0 and spec["elev_std"] == 1.0 and spec["min_count"] == 500.0
    assert build_terrain_strat(OmegaConf.create({"dataset": {"datasets": {}}}), 0.0) is None
    no_ele = OmegaConf.create(
        {
            "dataset": {
                "datasets": {"terrain": {"name": "t", "grid_res_m": 100.0, "data_vars": {"terrain": ["normal_e"]}}}
            }
        }
    )
    assert build_terrain_strat(no_ele, 0.0) is None


# ---------------------------------------------------------------------------
# Accumulation + combine


def _collect():
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}

    def add(k, num, cnt):
        sums[k] = sums.get(k, 0.0) + num
        counts[k] = counts.get(k, 0.0) + cnt

    return sums, counts, add


def _combine(sums, counts, tr_min=0.0):
    return _combine_val_metrics(
        {},
        0.0,
        {"sums": sums, "counts": counts, "img": {}, "img_n": 0, "meta": {"tr_min_count": tr_min}},
        1,
        False,
    )


def test_dh_axis_publishes_skill_fc_and_suppresses_thin_strata():
    """Two cells in the flat stratum (model error 1, background error 2 -> skill 0.75)
    and ONE cell on a ridge, which the floor of 2 suppresses entirely."""
    dh = torch.tensor([[[[[0.0, 5.0, 80.0]]]]])
    obs = torch.tensor([[[[[280.0, 281.0, 275.0]]]]])
    pred = torch.tensor([[[[[281.0, 280.0, 276.0]]]]])  # errors +1, -1, +1
    bg = torch.tensor([[[[[282.0, 279.0, 278.0]]]]])  # errors +2, -2, +3
    ids = _scalar_bucket_ids(dh, _DH_EDGES_M)
    assert ids[0, 0, 0, 0].tolist() == [3, 3, 5]
    sums, counts, add = _collect()
    base = f"{_TERRAIN_NS}/dh/t2m"
    accum_scalar_strata(add, base, _DH_LABELS, ids, pred, obs, None)
    accum_scalar_strata(add, base, _DH_LABELS, ids, bg, obs, None, tag="hrrr/")
    out = _combine(sums, counts, tr_min=2.0)
    assert out[f"{base}/count/Hm015-015"] == 2.0
    assert abs(out[f"{base}/skill_fc/Hm015-015"] - 0.75) < 1e-9
    assert out[f"{base}/phys/bias/Hm015-015"] == 0.0 and out[f"{base}/phys/mae/Hm015-015"] == 1.0
    assert not any(k.endswith("/H050-150") for k in out)  # the lone ridge cell is suppressed
    assert not any("/mse/" in k for k in out)  # fuels consumed
    assert f"{base}/skill_fc_min" in out and out[f"{base}/skill_fc_min_at"] == 3.0


def test_wind_speed_rides_the_dh_axis():
    ids = torch.zeros(1, 1, 1, 1, 2, dtype=torch.long) + 4  # H015-050
    obs = torch.tensor([[[[[3.0, 4.0]]]]])
    pred = torch.tensor([[[[[3.5, 4.5]]]]])
    sums, counts, add = _collect()
    accum_scalar_strata(add, f"{_TERRAIN_NS}/dh/{_WS_VAR}", _DH_LABELS, ids, pred, obs, None)
    out = _combine(sums, counts)
    assert abs(out[f"{_TERRAIN_NS}/dh/{_WS_VAR}/phys/bias/H015-050"] - 0.5) < 1e-9


def test_test_key_rename():
    assert _as_test_key("val_terrain/dh/t2m/skill_fc/H150+") == "test_terrain/dh/t2m/skill_fc/H150+"
