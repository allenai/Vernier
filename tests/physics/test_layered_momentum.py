"""Layered momentum rounds (momentum_layers=True) and the drag-only scheme (2026-10-19).

The surface-only momentum loop re-projects an already-projected surface wind each round, which is not
idempotent on terrain; the layered loop carries the 3D column between rounds. These tests pin the two
properties the layered solver modes (lfsmom<N>, mdrag<N>) rely on."""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch

from vernier.physics import WindPriorConfig, compute_wind_prior
from vernier.physics.prior_pins import solver_knobs
from vernier.physics.projection3d import advect_step

H = W = 64
DX = 100.0


def _cfg(**kw) -> WindPriorConfig:
    base = WindPriorConfig(
        projection="mesh",
        jh_enabled=False,
        proj3d_layers=8,
        proj3d_vgrowth=1.3,
        proj3d_iters=1000,
        proj3d_tol=1e-5,
        proj3d_precond="fastpoisson",
        h_b=150.0,
        H0=600.0,
        rough_gamma=0.75,
        proj3d_alpha=0.45,
        z0c_smooth_px=4.0,
        **solver_knobs("mass"),
    )
    return dataclasses.replace(base, **kw)


def _hill() -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(float(H)), torch.arange(float(W)), indexing="ij")
    return (800.0 + 600.0 * torch.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 8.0**2)))[None, None]


def _run(ele: torch.Tensor, cfg: WindPriorConfig, z0: float = 0.03) -> torch.Tensor:
    u = torch.full((1, 1, H, W), 6.0)
    v = torch.zeros_like(u)
    z = torch.full_like(u, z0)
    uo, vo = compute_wind_prior(u, v, ele, z, torch.zeros_like(z), z, (H, W), DX, cfg, upsample_mode="bicubic")
    return torch.hypot(uo, vo)[0, 0]


def test_dragonly_step_is_a_pure_friction_fraction():
    u = torch.randn(1, 1, 16, 16) * 3 + 5
    v = torch.randn(1, 1, 16, 16)
    drag = torch.full((1, 1, 16, 16), 1e-3)
    un, vn = advect_step(u, v, DX, c=0.5, scheme="dragonly", drag=drag)
    torch.testing.assert_close(un, u * (1 - 0.5 * DX * 1e-3))
    torch.testing.assert_close(vn, v * (1 - 0.5 * DX * 1e-3))
    un0, vn0 = advect_step(u, v, DX, c=0.5, scheme="dragonly", drag=None)
    torch.testing.assert_close(un0, u)
    torch.testing.assert_close(vn0, v)


def test_layered_reprojection_is_idempotent_on_terrain():
    """No drag, no advection: extra layered rounds must leave the mass-only solution unchanged."""
    ele = _hill()
    mass = _run(ele, _cfg())
    again = _run(
        ele,
        _cfg(momentum_iters=4, momentum_scheme="dragonly", momentum_drag=0.0, momentum_tol=0.0, momentum_layers=True),
    )
    # CG-tolerance noise only (~0.2% at tol 1e-5); the surface-only loop loses ~70% of the crest here
    assert float((again - mass).abs().max()) < 5e-3 * float(mass.max())


def test_mdrag_keeps_the_crest_speed_up_and_applies_the_drag_fraction():
    ele, flat = _hill(), torch.full((1, 1, H, W), 800.0)
    k = solver_knobs("mdrag6")
    assert k["momentum_layers"] and k["momentum_scheme"] == "dragonly"
    cfg = _cfg(**k)
    cd = (0.4 / math.log(10.0 / 0.03)) ** 2
    frac = (1 - 0.5 * DX * float(k["momentum_drag"]) * cd / float(k["momentum_drag_h"])) ** int(k["momentum_iters"])
    sp_flat = _run(flat, cfg)
    assert float(sp_flat.mean()) == pytest.approx(float(_run(flat, _cfg()).mean()) * frac, rel=5e-3)
    crest_mass = float(_run(ele, _cfg())[28:36, 28:36].mean())
    crest_mdrag = float(_run(ele, cfg)[28:36, 28:36].mean())
    assert crest_mdrag == pytest.approx(crest_mass * frac, rel=0.03)
    assert crest_mdrag > 6.0  # still a speed-up over the 6 m/s background


def _sharp_ridge() -> torch.Tensor:
    xx = torch.arange(float(W))[None, :].expand(H, W)
    return (800.0 + torch.clamp(400.0 - 0.7 * DX * (xx - 32).abs(), min=0.0))[None, None]  # 1-px crest, ~35 deg flanks


def test_face_reconstruction_removes_the_crest_checkerboard_and_keeps_the_large_scale():
    """proj3d_recon=face (2026-10-20): the centred output map zeroes the metric slope at a 1-px crest, so the crest pixel
    overshoots and its neighbours reverse; the face map rebuilds the centre from the operator's own face corrections."""
    ele = _sharp_ridge()
    u = torch.full((1, 1, H, W), 8.0)
    v = torch.zeros_like(u)
    z = torch.full_like(u, 0.03)

    def _u(recon: str) -> torch.Tensor:
        cfg = _cfg(proj3d_recon=recon)
        uo, _vo = compute_wind_prior(u, v, ele, z, torch.zeros_like(z), z, (H, W), DX, cfg, upsample_mode="bicubic")
        return uo[0, 0]

    central, face = _u("central"), _u("face")
    # crest pixel / mean of its two neighbours: the shipped map makes a 1-px spike (~9x here), the face map a broad crest
    ratio = {k: float(f[32, 32] / (0.5 * (f[32, 31] + f[32, 33]))) for k, f in (("central", central), ("face", face))}
    assert ratio["central"] > 4.0 and ratio["face"] < 2.5, ratio
    assert float(face.max()) < float(central.max())
    sm = torch.nn.functional.avg_pool2d
    a, b = sm(central[None, None], 5, 1, 2)[0, 0], sm(face[None, None], 5, 1, 2)[0, 0]
    assert abs(float(central.mean() - face.mean())) < 0.02 * float(central.mean().abs())
    assert torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1] > 0.98


@pytest.mark.parametrize("mode", ["mdrag6", "lfsmom6"])
def test_layered_modes_run_fixed_rounds(mode):
    """A drag sink never converges, so a per-element early stop would fire on the drag decrement itself
    (below 0.01 over water / ice): the layered modes run all N rounds (2026-10-20)."""
    k = solver_knobs(mode)
    assert k["momentum_tol"] == 0.0 and k["momentum_layers"] is True
    assert solver_knobs("fsmom6")["momentum_tol"] == 0.01  # the shipped surface mode is unchanged
