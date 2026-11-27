"""A sample's physics prior must not depend on which other samples share its batch (so it cannot
change with the per-GPU batch size / world size): the CG freezes each element at its own
convergence, and the momentum rounds act per element."""

from __future__ import annotations

import pytest
import torch

from vernier.physics import SOLVER_MODES, WindPriorConfig, compute_wind_prior, solver_knobs
from vernier.physics.projection3d import _build_flux, _cg

H = W = 40


def _batch():
    """Sample 0: a CALM, near-flat, smooth tile. Samples 1-3: hilly, windy tiles."""
    g = torch.Generator().manual_seed(3)
    b = 4
    u_lr = 3.0 * torch.randn(b, 1, 4, 4, generator=g)
    v_lr = 3.0 * torch.randn(b, 1, 4, 4, generator=g)
    u_lr[0], v_lr[0] = 0.3, 0.1
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    hills = 600.0 * torch.exp(-((xx - 20) ** 2 + (yy - 18) ** 2) / 60.0) + 200.0 * torch.sin(xx / 4.0) * torch.cos(
        yy / 5.0
    )
    ele = (300.0 + hills + 50.0 * torch.rand(b, 1, H, W, generator=g)).clone()
    ele[0] = 10.0 + 0.5 * torch.rand(1, H, W, generator=g)
    return u_lr, v_lr, ele


def _cfg(mode: str, **over) -> WindPriorConfig:
    base = dict(proj3d_layers=6, proj3d_iters=1000, proj3d_tol=1e-4, H0=2000.0, proj3d_alpha=0.35)
    return WindPriorConfig(**{**base, **solver_knobs(mode), **over})


def _prior(cfg, u, v, ele):
    return compute_wind_prior(u, v, ele, (H, W), 100.0, cfg, "bicubic")


@pytest.mark.parametrize("mode", SOLVER_MODES)
def test_prior_of_a_sample_does_not_depend_on_its_batch_mates(mode):
    cfg = _cfg(mode)
    args = _batch()
    ub, vb = _prior(cfg, *args)[:2]
    for i in range(args[0].shape[0]):
        ui, vi = _prior(cfg, *(a[i : i + 1] for a in args))[:2]
        assert torch.allclose(ub[i : i + 1], ui, rtol=0, atol=2e-5), (mode, i, float((ub[i] - ui).abs().max()))
        assert torch.allclose(vb[i : i + 1], vi, rtol=0, atol=2e-5), (mode, i, float((vb[i] - vi).abs().max()))


def test_more_momentum_rounds_stay_per_sample():
    cfg = _cfg("lfsmom2", momentum_iters=6)
    args = _batch()
    ub = _prior(cfg, *args)[0]
    for i in range(args[0].shape[0]):
        ui = _prior(cfg, *(a[i : i + 1] for a in args))[0]
        assert torch.allclose(ub[i : i + 1], ui, rtol=0, atol=2e-5), (i, float((ub[i] - ui).abs().max()))


def test_cg_freezes_each_element_at_its_own_convergence():
    g = torch.Generator().manual_seed(0)
    n, L = 3, 6
    ele = torch.zeros(n, 1, 32, 32)
    ele[1] = 5.0 * torch.rand(1, 32, 32, generator=g)
    ele[2] = 12.0 * torch.rand(1, 32, 32, generator=g)
    flux, _D, _s = _build_flux(ele, torch.full((n, 1, 1, 1), 0.4), torch.as_tensor(20.0), L, 1.3)
    b = flux.rhs(torch.randn(n, L, 32, 32, generator=g), torch.randn(n, L, 32, 32, generator=g))
    xb = _cg(flux, b, 2000, 1e-4)
    for i in range(n):
        fi, _D, _s = _build_flux(ele[i : i + 1], torch.full((1, 1, 1, 1), 0.4), torch.as_tensor(20.0), L, 1.3)
        xi = _cg(fi, b[i : i + 1], 2000, 1e-4)
        assert torch.allclose(xb[i : i + 1], xi, rtol=0, atol=1e-5 * float(xi.abs().max())), i
