"""Bulk speed factor exp(speed_k0 + speed_k1 * tanh(dtemp / stab_dT0)) on the delivered wind (2026-10-20)."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch

from vernier.physics import WindPriorConfig, compute_wind_prior
from vernier.physics.prior_pins import solver_knobs

H = W = 32


def _cfg(**kw) -> WindPriorConfig:
    base = WindPriorConfig(
        projection="mesh", jh_enabled=False, proj3d_layers=6, proj3d_vgrowth=1.3, proj3d_iters=500, proj3d_tol=1e-6,
        proj3d_precond="fastpoisson", h_b=150.0, H0=800.0, rough_gamma=0.75, proj3d_alpha=0.5, z0c_smooth_px=2.0,
        **solver_knobs("mass"),
    )  # fmt: skip
    return dataclasses.replace(base, **kw)


def _run(cfg, dtemp=None):
    yy, xx = torch.meshgrid(torch.arange(float(H)), torch.arange(float(W)), indexing="ij")
    ele = (900.0 + 300.0 * torch.exp(-((xx - 16) ** 2 + (yy - 16) ** 2) / 30.0))[None, None]
    u = torch.full((1, 1, H, W), 5.0)
    v = torch.full_like(u, 1.0)
    z = torch.full_like(u, 0.05)
    kw: dict[str, Any] = {}
    if dtemp is not None:
        kw = dict(t2m=torch.full_like(u, 280.0), skin_t=torch.full_like(u, 280.0 + dtemp))
    return compute_wind_prior(u, v, ele, z, torch.zeros_like(z), z, (H, W), 100.0, cfg, upsample_mode="bicubic", **kw)


def test_zero_factor_is_byte_identical():
    a = _run(_cfg())
    b = _run(_cfg(speed_k0=0.0, speed_k1=0.0))
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_factor_scales_speed_and_keeps_direction():
    u0, v0 = _run(_cfg())
    u1, v1 = _run(_cfg(speed_k0=-0.2))
    torch.testing.assert_close(u1, u0 * math.exp(-0.2))
    torch.testing.assert_close(v1, v0 * math.exp(-0.2))


def test_stability_term_follows_dtemp():
    # night (skin colder than air): tanh(-1) < 0, so speed_k1 > 0 slows the wind; day speeds it up
    u0, v0 = _run(_cfg(), dtemp=-3.0)
    un, vn = _run(_cfg(speed_k1=0.3), dtemp=-3.0)
    ud, vd = _run(_cfg(speed_k1=0.3), dtemp=+3.0)
    s0, sn, sd = torch.hypot(u0, v0), torch.hypot(un, vn), torch.hypot(ud, vd)
    torch.testing.assert_close(sn, s0 * math.exp(0.3 * math.tanh(-1.0)), rtol=1e-4, atol=1e-5)
    assert float(sd.mean()) > float(s0.mean()) > float(sn.mean())
