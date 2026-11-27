"""The solve domain: anomaly forcing on a domain padded by ``proj3d_pad_px``.

Forced with the full elevation and lambda = 0 on the bare tile sides, a uniform regional slope (fully
resolved by the 3 km background) would become a speed gradient anchored to the tile edges, and the same pixel
would get a different prior in different tiles. The anomaly-forced, halo-padded solve has neither."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from vernier.physics import SOLVER_MODES, WindPriorConfig, compute_wind_prior, solver_knobs

H = W = 64
P = 15  # the loader's terrain halo at 100 m / 3 km
DX = 100.0


def _cfg(mode: str = "mass", **kw) -> WindPriorConfig:
    base = WindPriorConfig(
        proj3d_layers=8,
        proj3d_vgrowth=1.3,
        proj3d_iters=1000,
        proj3d_tol=1e-5,
        H0=1000.0,
        proj3d_alpha=0.5,
        proj3d_pad_px=P,
        **solver_knobs(mode),
    )
    return dataclasses.replace(base, **kw)


def _speed(big: torch.Tensor, cfg: WindPriorConfig, halo: bool = True) -> torch.Tensor:
    """big: (H+2P, W+2P) terrain with a P px halo; uniform 6 m/s westerly."""
    core = big[P:-P, P:-P].reshape(1, 1, H, W)
    u = torch.full((1, 1, H, W), 6.0)
    uo, vo = compute_wind_prior(
        u, torch.zeros_like(u), core, (H, W), DX, cfg,
        upsample_mode="bicubic", elevation_halo=big.reshape(1, 1, H + 2 * P, W + 2 * P) if halo else None,
    )  # fmt: skip
    return torch.hypot(uo, vo)[0, 0]


def _plane(slope: float) -> torch.Tensor:
    xx = torch.arange(float(W + 2 * P))[None, :].expand(H + 2 * P, -1)
    return 1000.0 + slope * DX * xx


def _bumps(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(float(n)), torch.arange(float(n)), indexing="ij")
    out = 900.0 + 0.04 * DX * xx  # regional slope + sub-3 km hills
    for _ in range(25):
        cy, cx = (torch.rand(2, generator=g) * n).tolist()
        a = 150.0 + 250.0 * float(torch.rand(1, generator=g))
        out = out + a * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 5.0**2))
    return out


@pytest.mark.parametrize("mode", SOLVER_MODES)
def test_uniform_slope_stays_uniform(mode):
    speed = _speed(_plane(0.10), _cfg(mode))
    assert float(speed.max() - speed.min()) < 0.04 * float(speed.mean())


def test_the_prior_is_nearly_tile_independent():
    n = H + 2 * P + 24
    big = _bumps(n, seed=1)
    cfg = _cfg()

    def shifted(ox):
        return _speed(big[: H + 2 * P, ox : ox + W + 2 * P], cfg)

    # common footprint, 8 px clear of either tile's edge (an isolated hill within ~1.5 km of the padded solve
    # edge still feels lambda = 0; tiles here are 64 px, not 144)
    s0, s1 = shifted(0), shifted(24)
    d = float((s0[8:-8, 24 + 8 : -8] - s1[8:-8, 8 : -24 - 8]).square().mean().sqrt())
    # the sub-3 km hills shape the field, and far more than the two tiles disagree
    assert float(s0.std()) > 0.1
    assert d < 0.25 * float(s0.std()), (d, float(s0.std()))


def test_halo_must_cover_the_pad():
    big = _plane(0.02)
    with pytest.raises(ValueError, match="proj3d_pad_px"):
        _speed(big, _cfg(proj3d_pad_px=P + 1))


def test_without_a_halo_the_domain_is_replicate_padded():
    big = _bumps(H + 2 * P, seed=3)
    core = big[P:-P, P:-P]
    rep = torch.nn.functional.pad(core[None, None], (P, P, P, P), mode="replicate")[0, 0]
    torch.testing.assert_close(_speed(big, _cfg(), halo=False), _speed(rep, _cfg()), rtol=0, atol=0)


def test_terrain_smoothing_is_opt_in_and_spreads_the_crest():
    """proj3d_terrain_sigma_px: 0 = off; > 0 lowers a knife-edge crest's peak speed-up."""
    n = H + 2 * P
    xx = torch.arange(float(n))[None, :].expand(n, -1)
    big = 1000.0 + 300.0 * (1.0 - (xx - n / 2).abs() / 4.0).clamp_min(0.0)  # 1-2 px wide N-S ridge
    a = _speed(big, _cfg())
    torch.testing.assert_close(a, _speed(big, _cfg(proj3d_terrain_sigma_px=0.0)), rtol=0, atol=0)
    b = _speed(big, _cfg(proj3d_terrain_sigma_px=1.5))
    assert float(b.max()) < float(a.max())
