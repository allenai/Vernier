"""prior.terrain_halo (2026-10-14): the thermo prior's elevation anomaly dh = h - smooth(h) and the
val_terrain strata read the terrain grown by the smoothing box's half-width, so no tile pixel's
box reaches the replicate padding (which put dh = -39 m at the edge of a uniform 10% plane).

Covers the geometry helpers (vernier.physics.thermo), the shared dh helper and its two consumers
(vernier.train: thermo prior + terrain strata), the loader pieces that cut / normalize / flip the halo
(vernier.data.transforms), and the config flag (absent = the old bare-tile dh)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import torch
from omegaconf import OmegaConf

from vernier.data.fm_loader import _resolve_terrain_halo
from vernier.data.transforms import MetaNormalize, StreamRandomCrop, StreamRandomFlip, slice_with_margin
from vernier.physics.thermo import box_halo_px, elevation_anomaly
from vernier.train import (
    _DH_EDGES_M,
    _scalar_bucket_ids,
    build_terrain_strat,
    load_cfg,
    prior_physics_inputs,
    terrain_elevation_anomaly,
    terrain_halo_key,
    terrain_strat_ids,
    thermo_prior_fields,
)

DX, L = 100.0, 3000.0
P = box_halo_px(DX, L)  # 15
FETCH, CROP = 288, 144  # recipe D: half_width_m 14400 at 100 m, target_res_px 144


def _plane(n=FETCH, grade=0.1, gy=0.04):
    """Uniform plane [m] rising ``grade`` m/m eastward and ``gy`` northward (dh must be 0)."""
    y, x = torch.meshgrid(torch.arange(float(n)), torch.arange(float(n)), indexing="ij")
    return 1000.0 + grade * DX * x + gy * DX * y


def _hills(n=FETCH, seed=0):
    """Real-looking terrain: a regional slope plus Gaussian ridges / valleys of 0.5-3 km scale."""
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.arange(float(n)), torch.arange(float(n)), indexing="ij")
    z = 800.0 + 0.05 * DX * x
    for _ in range(40):
        cy, cx = torch.rand(2, generator=g) * n
        s = 5.0 + 25.0 * torch.rand((), generator=g)
        a = 400.0 * (torch.rand((), generator=g) - 0.4)
        z = z + a * torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * s**2))
    return z


def _tile(field, oi, oj, n=CROP, margin=P):
    return field[oi : oi + n, oj : oj + n], slice_with_margin(field, oi, oj, n, n, margin)


def test_box_halo_px_derives_from_the_box():
    assert box_halo_px(100.0, 3000.0) == 15  # n = 30 -> odd box 31 -> half-width 15
    assert box_halo_px(100.0, 2900.0) == 14  # n = 29 (odd) -> 14
    assert box_halo_px(100.0, 50.0) == 0  # no smoothing, no halo


def test_bare_tile_plane_has_the_edge_bias_the_halo_removes():
    core, _ = _tile(_plane(), 72, 72)
    dh = elevation_anomaly(core, DX, L)
    assert dh[72, 0].item() == pytest.approx(-38.7, abs=0.1)  # west edge of the 10% plane
    assert dh[72, P:-P].abs().max() < 1e-2 and dh[72, P - 1].abs() > 0.1  # exactly the 15-px band


@pytest.mark.parametrize("oi,oj", [(15, 15), (72, 72), (129, 129), (15, 129), (42, 101), (87, 30)])
def test_plane_dh_is_zero_everywhere_for_any_crop_offset(oi, oj):
    core, halo = _tile(_plane(), oi, oj)
    dh = terrain_elevation_anomaly(core, DX, L, halo)
    assert dh.shape == core.shape
    assert dh.abs().max() < 1e-2  # fp32 at ~2-4 km elevations


def test_fetch_shortfall_is_replicate_padded_and_small():
    """Recipe D's random crop can sit 12 px from the fetch edge (offsets 72 +- 2*30): the 3 px the
    fetch lacks are replicate-padded — dh <= ~2 m there instead of 39 m, and still a fixed shape."""
    core, halo = _tile(_plane(), 12, 132)
    assert halo.shape == (CROP + 2 * P, CROP + 2 * P)
    dh = terrain_elevation_anomaly(core, DX, L, halo)
    assert dh.abs().max() < 2.0
    assert elevation_anomaly(core, DX, L).abs().max() > 35.0


def test_interior_matches_the_old_dh_and_edges_change():
    z = _hills()
    core, halo = _tile(z, 72, 72)
    old = elevation_anomaly(core, DX, L)
    new = terrain_elevation_anomaly(core, DX, L, halo)
    c = CROP // 2
    assert new[c, c].item() == pytest.approx(old[c, c].item(), abs=1e-4)  # crop centre
    assert torch.allclose(new[P:-P, P:-P], old[P:-P, P:-P], atol=1e-3)  # every fully-interior box
    assert (new - old)[:P].abs().max() > 1.0  # the edge band is what changed
    # and the new edge equals dh computed on the whole fetch (real terrain in every box)
    ref = elevation_anomaly(z, DX, L)[72 : 72 + CROP, 72 : 72 + CROP]
    assert torch.allclose(new, ref, atol=1e-3)


def test_core_is_taken_from_the_tile_and_short_halo_is_refused():
    z = _hills()
    core, halo = _tile(z, 72, 72)
    bumped = core + 5.0  # the tile the consumers read wins over the halo's core
    assert torch.allclose(
        terrain_elevation_anomaly(bumped, DX, L, halo)[P:-P, P:-P],
        elevation_anomaly(bumped, DX, L)[P:-P, P:-P],
        atol=1e-3,
    )
    _, short = _tile(z, 72, 72, margin=P - 5)
    with pytest.raises(ValueError, match="margin"):
        terrain_elevation_anomaly(core, DX, L, short)


# ---------------------------------------------------------------------------
# consumers: the val_terrain strata and the thermo prior share the dh


def _strat_spec(halo_key):
    return {
        "enabled": True,
        "min_count": 0.0,
        "edges": _DH_EDGES_M,
        "elev_idx": 0,
        "elev_mean": 500.0,
        "elev_std": 250.0,
        "dx": DX,
        "l_coarse": L,
        "halo_key": halo_key,
    }


def test_terrain_strata_use_the_haloed_dh():
    spec = _strat_spec("terrain_halo")
    core, halo = _tile(_hills(), 72, 72)
    norm = lambda z: ((z - 500.0) / 250.0)[None, None, None].expand(2, 2, 1, *z.shape)  # noqa: E731
    terr, batch = norm(core), {"terrain_halo": norm(halo)}
    ids = terrain_strat_ids(terr, spec, (CROP, CROP), 1, batch)
    ele = terr[:, 0] * 250.0 + 500.0
    want = _scalar_bucket_ids(
        terrain_elevation_anomaly(ele, DX, L, batch["terrain_halo"][:, 0] * 250.0 + 500.0), _DH_EDGES_M
    )
    assert torch.equal(ids[:, 0], want)
    # a plane is "flat" everywhere with the halo; the bare tile puts its edge in another stratum
    pc, ph = _tile(_plane(), 72, 72)
    flat = _scalar_bucket_ids(torch.zeros(1), _DH_EDGES_M).item()
    assert (terrain_strat_ids(norm(pc), spec, (CROP, CROP), 1, {"terrain_halo": norm(ph)}) == flat).all()
    assert (terrain_strat_ids(norm(pc), _strat_spec(None), (CROP, CROP), 1) != flat).any()
    with pytest.raises(KeyError, match="terrain_halo"):
        terrain_strat_ids(terr, spec, (CROP, CROP), 1, {})


def _thermo_spec(terrain_halo: bool):
    from tests.physics.test_prior_train_glue import _cfg4, _spec4

    cfg = _cfg4()
    cfg.prior.terrain_halo = terrain_halo
    spec = _spec4(cfg)
    assert spec is not None
    return spec


def _thermo_batch(spec, elev_core, elev_halo=None, b=2):
    from tests.physics.test_prior_train_glue import TestThermoPriorGlue

    batch, cond = TestThermoPriorGlue()._batch_cond(spec, b=b, hw=int(elev_core.shape[-1]), elev=elev_core)
    cond["hrrr"][:, :2] = 0.0  # climatological t2m / td: the td <= t2m cap stays inert
    if elev_halo is not None:
        th = torch.zeros(b, 4, 1, *elev_halo.shape)
        th[:, 0] = (elev_halo - spec["elev_mean"]) / spec["elev_std"]
        batch["terrain_halo"] = th
    return batch, cond


def test_thermo_prior_reads_the_haloed_dh():
    n = 64
    plane = _plane(n + 2 * P)
    core, halo = plane[P:-P, P:-P], plane
    spec_on, spec_off = _thermo_spec(True), _thermo_spec(False)
    assert spec_on["terrain_halo_key"] == "terrain_halo" and spec_off["terrain_halo_key"] is None

    batch, cond = _thermo_batch(spec_on, core, halo)
    pin = prior_physics_inputs(spec_on, batch, cond, spec_on["cfg"])
    assert pin["ele_halo"] is not None and pin["ele_halo"].shape[-2:] == (n + 2 * P, n + 2 * P)
    for var, (p, bg) in thermo_prior_fields(spec_on, batch, pin).items():
        assert (p - bg).abs().max() < 1e-3, var  # plane: dh = 0 -> prior = background everywhere

    pin_off = prior_physics_inputs(spec_off, batch, cond, spec_off["cfg"])
    assert pin_off["ele_halo"] is None
    shift = {v: p - bg for v, (p, bg) in thermo_prior_fields(spec_off, batch, pin_off).items()}
    g = float(spec_off["tcfg"].gamma_t)
    assert shift["t2m"][..., 0, 0].abs().min() > 0.5 * g * 30.0  # the old edge bias, ~0.1-0.3 K
    assert shift["t2m"][..., P:-P, P:-P].abs().max() < 1e-3

    # on real-looking terrain: the prior's lapse is -gamma_t * (the shared dh)
    z = _hills(n + 2 * P)
    batch, cond = _thermo_batch(spec_on, z[P:-P, P:-P], z)
    pin = prior_physics_inputs(spec_on, batch, cond, spec_on["cfg"])
    dh = terrain_elevation_anomaly(pin["ele"], DX, L, pin["ele_halo"])
    t_p, t_bg = thermo_prior_fields(spec_on, batch, pin)["t2m"]
    assert torch.allclose(t_p - t_bg, -float(spec_on["tcfg"].gamma_t) * dh, atol=1e-3)

    del batch["terrain_halo"]
    with pytest.raises(KeyError, match="terrain_halo"):
        prior_physics_inputs(spec_on, batch, cond, spec_on["cfg"])


# ---------------------------------------------------------------------------
# loader pieces


def _crop(**kw):
    return StreamRandomCrop(
        target_key="stations_x",
        key_grid_res={"stations_x": 100.0, "terrain": 100.0, "lr": 3000.0},
        key_patch={"terrain": (16, 16), "lr": (1, 1)},
        target_res_px=CROP,
        halo_keys={"terrain": P},
        **kw,
    )


def _sample():
    z = _hills()
    terrain = torch.stack([z, torch.ones_like(z)])[:, None]  # (C=2, T=1, 288, 288): elevation + a raw channel
    return {
        "stations_x": torch.zeros(4, 1, FETCH, FETCH),
        "terrain": terrain,
        "lr": torch.zeros(4, 1, 10, 10),
    }


@pytest.mark.parametrize("mode,offset", [("center", (0, 0)), ("center", (-60, 30)), ("random", (0, 0))])
def test_crop_ships_a_terrain_halo_around_the_core(mode, offset):
    out = _crop(crop_mode=mode, center_offset_px=offset)(_sample())
    core, halo = out["terrain"], out["terrain_halo"]
    assert core.shape[-2:] == (CROP, CROP) and halo.shape[-2:] == (CROP + 2 * P, CROP + 2 * P)
    assert torch.equal(halo[..., P:-P, P:-P], core)
    oi, oj, _, _ = out["meta"]["crop"]["terrain"]
    if all(P <= o <= FETCH - CROP - P for o in (oi, oj)):  # inside the fetch: the halo IS the fetch around it
        assert torch.equal(halo, _sample()["terrain"][..., oi - P : oi + CROP + P, oj - P : oj + CROP + P])


def test_halo_keys_cannot_be_registered_keys():
    with pytest.raises(ValueError, match="registered"):
        _crop(register_keys={"terrain": 2})


def test_normalize_and_flip_treat_the_halo_like_its_core():
    child = SimpleNamespace(
        name="terrain", normalize=True, normalize_vars=["elevation"], data_vars={"terrain": ["elevation", "raw"]}
    )
    out = _crop(crop_mode="center")(_sample())
    out = MetaNormalize({"terrain": child}, halo_keys=("terrain",))(out)
    assert torch.allclose(out["terrain_halo"][..., P:-P, P:-P], out["terrain"])
    assert out["terrain"][1].eq(1.0).all() and out["terrain"][0].abs().max() < 20  # z-scored elevation only
    flip = StreamRandomFlip(key_vars={"terrain": ["elevation", "raw"]}, p_h=1.0, p_v=1.0)
    out = flip(out)
    assert torch.allclose(out["terrain_halo"][..., P:-P, P:-P], out["terrain"])
    # without halo_keys the HRRR-style `<key>_halo` convention (raw) is untouched
    raw = _crop(crop_mode="center")(_sample())
    kept = raw["terrain_halo"].clone()
    assert torch.equal(MetaNormalize({"terrain": child})(raw)["terrain_halo"], kept)


# ---------------------------------------------------------------------------
# config: recipe D sets the flag; an old cfg without it keeps the bare-tile dh

D = "phys_mean_fc_4vars_covhead_d"

