"""prior.proj3d_remove=terrain (2026-11-06, Searchlight tile seams).

The legacy mass solve removes the WHOLE divergence of the constructed wind, including the 3 km background's own
(fronts, sea breezes, a cyclone's inflow). Removed relative to the solve domain, that correction grows with distance from
the domain centre, so neighbouring crops disagree and a whole-domain solve distorts the large-scale flow. The terrain-only
mode keeps the background's divergence and removes only what the terrain adds."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import torch

from tests.physics.test_prior_forcing import DX, H, P, W, _bumps, _cfg
from vernier.physics import WindPriorConfig, compute_wind_prior


def _prior(big: torch.Tensor, ub: torch.Tensor, vb: torch.Tensor, cfg: WindPriorConfig, oy: int = 0, ox: int = 0):
    """The prior on the H x W crop at (oy, ox) of a big domain: terrain with its P px halo, background u/v on the crop."""
    halo = big[oy : oy + H + 2 * P, ox : ox + W + 2 * P]
    core = halo[P:-P, P:-P].reshape(1, 1, H, W)
    u = ub[oy + P : oy + P + H, ox + P : ox + P + W].reshape(1, 1, H, W)
    v = vb[oy + P : oy + P + H, ox + P : ox + P + W].reshape(1, 1, H, W)
    z = torch.full_like(u, 0.03)
    uo, vo = compute_wind_prior(
        u, v, core, z, torch.zeros_like(z), z, (H, W), DX, cfg,
        upsample_mode="bicubic", elevation_halo=halo.reshape(1, 1, H + 2 * P, W + 2 * P),
    )  # fmt: skip
    return uo[0, 0], vo[0, 0]


def _convergent(n: int, k: float = 0.03):
    """A background converging on the domain centre (horizontal divergence -2k per px, k in m/s per 100 m px) on top
    of a 6 m/s westerly, the kind of flow a front or a cyclone's inflow gives the 3 km forecast."""
    yy, xx = torch.meshgrid(torch.arange(float(n)), torch.arange(float(n)), indexing="ij")
    c = (n - 1) / 2
    return 6.0 - k * (xx - c), -k * (yy - c)


RECIPE: dict[str, Any] = dict(proj3d_forcing="anomaly", proj3d_pad_px=P)  # the shipped massT solve domain


def test_default_is_the_legacy_removal_and_bad_values_raise():
    assert WindPriorConfig().proj3d_remove == "full"
    with pytest.raises(ValueError, match="proj3d_remove"):
        WindPriorConfig(projection="mesh", proj3d_remove="bogus")
    with pytest.raises(ValueError, match="momentum_iters"):
        _cfg("fsmom6", proj3d_remove="terrain")


def test_flat_terrain_keeps_the_background_divergence():
    n = H + 2 * P
    big = torch.full((n, n), 1200.0)
    ub, vb = _convergent(n)
    full = _prior(big, ub, vb, _cfg(**RECIPE))
    terr = _prior(big, ub, vb, _cfg(proj3d_remove="terrain", **RECIPE))
    unprojected = _prior(big, ub, vb, dataclasses.replace(_cfg(**RECIPE), projection="none"))
    # no terrain -> nothing to remove: the terrain-only prior is the construction itself
    for a, b in zip(terr, unprojected):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-4)
    # while the legacy solve rewrites the convergent flow
    assert float((full[0] - unprojected[0]).abs().max()) > 0.2


def test_non_divergent_background_matches_the_legacy_solve():
    n = H + 2 * P
    big = _bumps(n, seed=2)
    ub, vb = torch.full((n, n), 6.0), torch.zeros(n, n)
    full = _prior(big, ub, vb, _cfg(**RECIPE))
    terr = _prior(big, ub, vb, _cfg(proj3d_remove="terrain", **RECIPE))
    # a uniform background has no divergence of its own: the flat-terrain solve leaves it alone and the two modes agree
    for a, b in zip(terr, full):
        torch.testing.assert_close(a, b, rtol=0, atol=2e-3)
    assert float(torch.hypot(*full).std()) > 0.1  # the hills still shape the field


def _crop_disagreement(big, ub, vb, cfg, shift):
    """RMS difference of two crops' priors over their common footprint, 8 px clear of either crop's edge [m/s]."""
    a, b = _prior(big, ub, vb, cfg, 0, 0), _prior(big, ub, vb, cfg, 0, shift)
    d = [(x[8:-8, shift + 8 : -8] - y[8:-8, 8 : -shift - 8]) for x, y in zip(a, b)]
    return float(torch.stack(d).square().mean().sqrt())


def test_terrain_only_removal_makes_a_convergent_prior_crop_independent():
    shift = 24
    n = H + 2 * P + shift
    ub, vb = _convergent(n)
    flat = torch.full((n, n), 1200.0)
    full, terr = (_cfg(proj3d_remove=m, **RECIPE) for m in ("full", "terrain"))
    # flat ground: the legacy disagreement is the background artifact alone, and terrain-only removes all of it
    assert _crop_disagreement(flat, ub, vb, full, shift) > 0.3
    assert _crop_disagreement(flat, ub, vb, terr, shift) < 1e-3
    # hills: what remains is the hills near the crop edges (the uniform-flow floor, same in both modes) plus the
    # convergence interacting with the hills -- about 3x below the legacy disagreement (2026-11-06 probe: 0.55 -> 0.18)
    big = _bumps(n, seed=1)
    d_full, d_terr = _crop_disagreement(big, ub, vb, full, shift), _crop_disagreement(big, ub, vb, terr, shift)
    floor = _crop_disagreement(big, torch.full((n, n), 6.0), torch.zeros(n, n), full, shift)
    assert d_terr < 0.4 * d_full, (d_full, d_terr, floor)
    assert d_terr - floor < 0.3 * (d_full - floor), (d_full, d_terr, floor)
