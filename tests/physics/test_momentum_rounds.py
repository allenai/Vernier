"""The momentum rounds of the ``lfsmom<N>`` solver: every sigma layer is advected with its own wind and
the full column is re-projected, with the vertical velocity carried between rounds and the surface
drag acting on the surface layer only."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

import vernier.physics.prior as prior_mod
from vernier.physics import WindPriorConfig, compute_wind_prior, solver_knobs
from vernier.physics.projection3d import _sigma_geometry, advect_step, mass_project_mesh


def _terrain(h=24, w=24):
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return 120.0 * torch.exp(-(((xx - w / 2) / 5.0) ** 2 + ((yy - h / 2) / 5.0) ** 2))


KW: dict[str, Any] = dict(n_layers=6, H0=800.0, alpha=0.7, vgrowth=1.3, iters=400, tol=1e-9)


# ---------------------------------------------------------------------------
# the carried vertical velocity (mass_project_mesh: u_col / v_col / w_col)
# ---------------------------------------------------------------------------


def test_zero_w_changes_nothing():
    ele = _terrain()
    u = torch.full((1, 24, 24), 4.0)
    v = torch.ones(1, 24, 24)
    u_a, v_a = mass_project_mesh(u, v, ele, 100.0, **KW)
    u_b, v_b = mass_project_mesh(u, v, ele, 100.0, w_col=torch.zeros(1, 5, 24, 24), **KW)
    assert torch.allclose(u_a, u_b, atol=1e-6) and torch.allclose(v_a, v_b, atol=1e-6)


def test_w_roundtrip_identity():
    """Feeding the solve's own corrected w' back as w0 reproduces the same total vertical transport: the
    fixed point of pure re-projection. Re-projecting (u3', v3', w') changes the fields only at the
    center<->face transcription error of the output sampling (~0.5% here — the corrections are evaluated at
    centers, the solve fluxes live on faces)."""
    ele = _terrain()
    u = torch.full((1, 24, 24), 5.0)
    v = torch.zeros(1, 24, 24)
    _, _, u3, v3, _zl, lam, w1 = mass_project_mesh(u, v, ele, 100.0, return_column=True, **KW)
    out2 = mass_project_mesh(u, v, ele, 100.0, u_col=u3, v_col=v3, w_col=w1, lam_init=lam, return_column=True, **KW)
    u3b, v3b, w2 = out2[2], out2[3], out2[6]
    assert float((u3b - u3).abs().max()) < 5e-2
    assert float((v3b - v3).abs().max()) < 5e-2
    assert float((w2 - w1).abs().max()) < 5e-2


def test_rounds_stay_bounded():
    """Three advect + re-project rounds per layer with the w carry: the surface energy stays near the input."""
    torch.manual_seed(0)
    ele = _terrain()
    u = torch.full((1, 24, 24), 5.0) + 0.3 * torch.randn(1, 24, 24)
    v = torch.ones(1, 24, 24) + 0.3 * torch.randn(1, 24, 24)
    s_in = float((u.square() + v.square()).mean().sqrt())
    _, _, u3, v3, _zl, lam, w3 = mass_project_mesh(u, v, ele, 100.0, return_column=True, **KW)
    for _ in range(3):
        u3, v3 = advect_step(u3, v3, 100.0)
        _, _, u3, v3, _zl, lam, w3 = mass_project_mesh(
            u, v, ele, 100.0, u_col=u3, v_col=v3, w_col=w3, lam_init=lam, return_column=True, **KW
        )
    s_out = float((u3[:, 0].square() + v3[:, 0].square()).mean().sqrt())
    assert abs(s_out - s_in) / s_in < 0.35


def test_w_carry_gradients_flow():
    ele = _terrain(16, 16)
    u = torch.full((1, 16, 16), 4.0, requires_grad=True)
    v = torch.zeros(1, 16, 16, requires_grad=True)
    kw: dict[str, Any] = dict(n_layers=4, H0=600.0, alpha=0.7, iters=150)
    out = mass_project_mesh(u, v, ele, 100.0, return_column=True, **kw)
    u3, v3, lam, w3 = out[2], out[3], out[5], out[6]
    u3a, v3a = advect_step(u3, v3, 100.0)
    out2 = mass_project_mesh(u, v, ele, 100.0, u_col=u3a, v_col=v3a, w_col=w3, lam_init=lam, **kw)
    (out2[0].square().sum() + out2[1].square().sum()).backward()
    assert u.grad is not None
    assert v.grad is not None
    assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()
    assert float(u.grad.abs().sum()) > 0


# ---------------------------------------------------------------------------
# the rounds inside the prior
# ---------------------------------------------------------------------------

H, DX = 40, 100.0


def _cfg(**kw) -> WindPriorConfig:
    base = WindPriorConfig(
        proj3d_layers=16, proj3d_vgrowth=1.3, H0=530.0, proj3d_iters=300, proj3d_tol=1e-6, **solver_knobs("lfsmom2")
    )
    return dataclasses.replace(base, **kw)


def test_rounds_without_a_step_leave_the_mass_solution():
    """momentum_c = 0 switches off the advection and the drag (both scale with the pseudo-step): the rounds
    are then pure re-projections of the carried column and must leave the mass solution (CG-tolerance and
    center<->face noise only: under 1 % of the crest speed after four rounds)."""
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    ele = (800.0 + 600.0 * torch.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 8.0**2)))[None, None]
    u = torch.full((1, 1, 64, 64), 6.0)
    kw = dict(proj3d_layers=8, H0=600.0, proj3d_alpha=0.45, proj3d_iters=1000, proj3d_tol=1e-5)

    def speed(cfg):
        return torch.hypot(*compute_wind_prior(u, torch.zeros_like(u), ele, (64, 64), DX, cfg))[0, 0]

    mass = speed(_cfg(**kw, **solver_knobs("mass")))
    again = speed(_cfg(**kw, momentum_iters=4, momentum_c=0.0))
    assert float((again - mass).abs().max()) < 1e-2 * float(mass.max())


def _spy_run(monkeypatch, cfg):
    seen: dict = {}

    def spy(u3, v3, *a, **k):
        out = advect_step(u3, v3, *a, **k)
        seen["speed"] = torch.hypot(*out).detach()
        seen["drag"] = k.get("drag")
        return out

    monkeypatch.setattr(prior_mod, "advect_step", spy)
    ele = torch.full((1, 1, H, H), 500.0)
    u = torch.full((1, 1, H, H), 6.0)
    compute_wind_prior(u, torch.zeros_like(u), ele, (H, H), DX, cfg)
    return seen


def test_drag_acts_on_the_surface_layer_only(monkeypatch):
    cfg = _cfg()
    seen = _spy_run(monkeypatch, cfg)
    _ds, _se, sc = _sigma_geometry(int(cfg.proj3d_layers), cfg.proj3d_vgrowth, torch.device("cpu"), torch.float32)
    agl = sc * float(cfg.H0)  # flat terrain: the column depth is H0
    on = seen["drag"][0, :, H // 2, H // 2] > 0
    expect = (agl <= float(cfg.momentum_drag_h)) | (torch.arange(len(agl)) == 0)
    assert torch.equal(on, expect) and 1 <= int(on.sum()) < len(agl)
    # the free column keeps its speed; the surface layers slow (flat terrain)
    ref = _spy_run(monkeypatch, _cfg(momentum_drag=0.0))
    assert ref["drag"] is None
    ratio = seen["speed"][0, :, 8:-8, 8:-8].mean((-1, -2)) / ref["speed"][0, :, 8:-8, 8:-8].mean((-1, -2))
    assert float(ratio[~expect].min()) > 0.999 and float(ratio[expect].max()) < 0.95


def test_a_deeper_drag_layer_reaches_more_layers(monkeypatch):
    shallow = _spy_run(monkeypatch, _cfg())["drag"][0, :, H // 2, H // 2] > 0
    deep = _spy_run(monkeypatch, _cfg(momentum_drag_h=60.0))["drag"][0, :, H // 2, H // 2] > 0
    assert int(deep.sum()) > int(shallow.sum())
