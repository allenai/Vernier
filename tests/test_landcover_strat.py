"""Land-cover (NLCD) stratified station metrics (val_landcover/{cell,nbhd}/*; vernier/eval_metrics.py). Station cells are grouped by the NLCD class of their own 100 m cell (`cell`) and by
the dominant class of the surrounding ~1 km (`nbhd`), from the eval-only `nlcd` dataset child;
cells outside NLCD are excluded. Per-group skill_fc is published like the terrain ladder."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from vernier.eval_metrics import (
    _LANDCOVER_NS,
    _LC_GROUPS,
    _LC_LABELS,
    _WS_VAR,
    _combine_val_metrics,
    accum_scalar_strata,
    build_landcover_strat,
    ensure_landcover_child,
    landcover_strat_ids,
)
from vernier.validate import _as_test_key

G = {name: i for i, (name, _c) in enumerate(_LC_GROUPS)}


def _field() -> torch.Tensor:
    """(1, 1, 1, 30, 30) NLCD codes: forest (41) everywhere, a 3x3 developed patch (22) at the
    centre, crops (82) in the right third, and an outside-NLCD corner (0)."""
    f = torch.full((30, 30), 41)
    f[14:17, 14:17] = 22
    f[:, 20:] = 82
    f[:3, :3] = 0
    return f.view(1, 1, 1, 30, 30).float()


def test_groups_cover_every_nlcd_conus_class_once():
    codes = [c for _n, cs in _LC_GROUPS for c in cs]
    assert len(codes) == len(set(codes))
    assert set(codes) >= {11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82, 90, 95}
    assert _LC_LABELS == tuple(n for n, _c in _LC_GROUPS)


def test_cell_axis_is_the_own_class_and_nbhd_the_dominant_one():
    spec = {"idx": 0, "radius_px": 5, "axes": ("cell", "nbhd")}
    ids = landcover_strat_ids(_field(), spec, (30, 30), 1)
    cell, nbhd = ids["cell"][0, 0, 0], ids["nbhd"][0, 0, 0]
    assert ids["cell"].shape == (1, 1, 1, 30, 30)
    assert cell[15, 15] == G["dev_lowmed"] and nbhd[15, 15] == G["forest"]  # small town in a forest
    assert cell[5, 25] == G["crops"] and nbhd[5, 25] == G["crops"]
    assert cell[5, 21] == G["crops"] and nbhd[5, 21] == G["crops"]  # 6 crop columns vs 5 forest in the window
    assert cell[1, 1] == -1 and nbhd[1, 1] == -1  # outside NLCD -> excluded on both axes
    assert nbhd[4, 4] == G["forest"]  # the outside corner does not vote


def test_ids_resize_by_nearest_and_broadcast_frames():
    spec = {"idx": 0, "radius_px": 1, "axes": ("cell",)}
    lc = torch.tensor([[21.0, 41.0], [82.0, 0.0]]).view(1, 1, 1, 2, 2)
    ids = landcover_strat_ids(lc, spec, (4, 4), 3)["cell"]
    assert ids.shape == (1, 1, 3, 4, 4)
    assert ids[0, 0, 2].tolist() == [
        [G["dev_open"], G["dev_open"], G["forest"], G["forest"]],
        [G["dev_open"], G["dev_open"], G["forest"], G["forest"]],
        [G["crops"], G["crops"], -1, -1],
        [G["crops"], G["crops"], -1, -1],
    ]


def test_ensure_child_and_build_spec():
    lc = {"enabled": True, "path": "nlcd_class_100m.zarr"}
    cfg = OmegaConf.create({"dataset": {"datasets": {"terrain": {}}}, "val": {"landcover_strat": lc}})
    assert ensure_landcover_child(cfg) == ("nlcd",)
    assert cfg.dataset.datasets.nlcd.path == "nlcd_class_100m.zarr"
    assert list(cfg.dataset.datasets.nlcd.data_vars.nlcd) == ["lc_class"]
    spec = build_landcover_strat(cfg, 50.0, radius_px=4)
    assert spec == {"enabled": True, "min_count": 50.0, "idx": 0, "radius_px": 4, "axes": ("cell", "nbhd")}
    off = OmegaConf.create({"dataset": {"datasets": {}}, "val": {"landcover_strat": {"enabled": False}}})
    assert ensure_landcover_child(off) == () and build_landcover_strat(off, 0.0) is None


def test_enabled_without_a_path_is_an_error():
    """The data release has no land-cover raster, so there is no default store."""
    for lc in ({"enabled": True}, {"enabled": True, "path": None}):
        cfg = OmegaConf.create({"dataset": {"datasets": {"terrain": {}}}, "val": {"landcover_strat": lc}})
        with pytest.raises(ValueError, match="val.landcover_strat.path"):
            ensure_landcover_child(cfg)


def _collect():
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}

    def add(k, num, cnt):
        sums[k] = sums.get(k, 0.0) + num
        counts[k] = counts.get(k, 0.0) + cnt

    return sums, counts, add


def _combine(sums, counts, lc_min=0.0):
    return _combine_val_metrics(
        {}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0, "meta": {"lc_min_count": lc_min}}, 1, False
    )


def test_landcover_axis_publishes_skill_and_suppresses_thin_groups():
    """Two forest cells (model error 1, background error 2 -> skill 0.75) and one crops cell,
    which the floor of 2 suppresses."""
    ids = torch.tensor([[[[[G["forest"], G["forest"], G["crops"]]]]]])
    obs = torch.tensor([[[[[280.0, 281.0, 275.0]]]]])
    pred = torch.tensor([[[[[281.0, 280.0, 276.0]]]]])
    bg = torch.tensor([[[[[282.0, 279.0, 278.0]]]]])
    sums, counts, add = _collect()
    for ax in ("cell", "nbhd"):
        base = f"{_LANDCOVER_NS}/{ax}/t2m"
        accum_scalar_strata(add, base, _LC_LABELS, ids, pred, obs, None)
        accum_scalar_strata(add, base, _LC_LABELS, ids, bg, obs, None, tag="hrrr/")
    out = _combine(sums, counts, lc_min=2.0)
    for ax in ("cell", "nbhd"):
        base = f"{_LANDCOVER_NS}/{ax}/t2m"
        assert out[f"{base}/count/forest"] == 2.0
        assert abs(out[f"{base}/skill_fc/forest"] - 0.75) < 1e-9
        assert not any(k.startswith(base) and k.endswith("/crops") for k in out)
        # the baseline's own per-stratum bias rides alongside (bg - obs: +2, -2 -> 0 on forest; model +1, -1 -> 0)
        assert (
            abs(out[f"{base}/hrrr/phys/bias/forest"] - 0.0) < 1e-9 and abs(out[f"{base}/phys/bias/forest"] - 0.0) < 1e-9
        )
    assert not any("/mse/" in k for k in out)


def test_hrrr_bias_per_stratum_is_published():
    """tag='hrrr/' publishes the baseline's signed per-stratum bias next to the model's (paper Figure 3e)."""
    ids = torch.full((1, 1, 1, 1, 2), G["grass"], dtype=torch.long)
    obs = torch.tensor([[[[[3.0, 4.0]]]]])
    sums, counts, add = _collect()
    base = f"{_LANDCOVER_NS}/cell/{_WS_VAR}"
    accum_scalar_strata(add, base, _LC_LABELS, ids, torch.tensor([[[[[3.5, 4.5]]]]]), obs, None)
    accum_scalar_strata(add, base, _LC_LABELS, ids, torch.tensor([[[[[5.0, 5.0]]]]]), obs, None, tag="hrrr/")
    out = _combine(sums, counts)
    assert abs(out[f"{base}/phys/bias/grass"] - 0.5) < 1e-9
    assert abs(out[f"{base}/hrrr/phys/bias/grass"] - 1.5) < 1e-9
    assert not any("/mse/" in k for k in out)


def test_wind_speed_and_test_key():
    ids = torch.full((1, 1, 1, 1, 2), G["grass"], dtype=torch.long)
    sums, counts, add = _collect()
    accum_scalar_strata(
        add,
        f"{_LANDCOVER_NS}/cell/{_WS_VAR}",
        _LC_LABELS,
        ids,
        torch.tensor([[[[[3.5, 4.5]]]]]),
        torch.tensor([[[[[3.0, 4.0]]]]]),
        None,
    )
    out = _combine(sums, counts)
    assert abs(out[f"{_LANDCOVER_NS}/cell/{_WS_VAR}/phys/bias/grass"] - 0.5) < 1e-9
    assert _as_test_key("val_landcover/nbhd/td/skill_fc/forest") == "test_landcover/nbhd/td/skill_fc/forest"
