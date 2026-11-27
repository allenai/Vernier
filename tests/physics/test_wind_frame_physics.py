"""Wind physics under ``hrrr_wind_frame: earth`` (wiki/data/wind_frame.md): the construction and
the mass solve run on GRID-relative components, so feeding earth-relative winds with the rotation
must be exactly equivariant — earth-mode output on R(a)·U equals R(a) · the grid-mode output on U —
for the physics head (construct + solve) and for ``compute_wind_prior`` (incl. the veer level)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from vernier.data.wind_frame import WindRotation
from vernier.physics import PhysCtx, WindPhysicsHead, WindPriorConfig, compute_wind_prior, solver_knobs

H = W = 40
# per-sample centre longitudes: San Francisco (a ~ -15.5 deg) and the Maine coast (a ~ +17 deg)
LON = torch.tensor([-122.4, -70.0])


def _rot() -> WindRotation:
    return WindRotation.from_lon(LON)


def _ctx(b: int = 2, seed: int = 0) -> PhysCtx:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(float(H)), torch.arange(float(W)), indexing="ij")
    hill = 600.0 * torch.exp(-((xx - 22.0) ** 2 + (yy - 15.0) ** 2) / (2 * 7.0**2))
    return PhysCtx(
        elevation_m=(200.0 + hill + 50.0 * torch.rand(b, 1, H, W, generator=g)),
        z0=0.03 + 0.3 * torch.rand(b, 1, H, W, generator=g),
        d=torch.zeros(b, 1, H, W),
        z0_coarse=0.05 + 0.1 * torch.rand(b, 1, H, W, generator=g),
        hw=(H, W),
        dx=100.0,
    )


def _winds(b: int = 2, h: int = 5, w: int = 5, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    return 3.0 + 2.0 * torch.randn(b, 1, h, w, generator=g), -1.0 + 2.0 * torch.randn(b, 1, h, w, generator=g)


def _head(mode: str) -> WindPhysicsHead:
    cfg = WindPriorConfig(
        projection="mesh",
        jh_enabled=False,
        proj3d_layers=6,
        proj3d_iters=300,
        proj3d_tol=1e-6,
        h_b=238.0,
        H0=1350.0,
        rough_gamma=0.992,
        proj3d_alpha=0.37,
        **solver_knobs(mode),
    )
    return WindPhysicsHead(cfg, resid_std=(1.5, 1.5), solver_mode=mode)


@pytest.mark.parametrize("mode", ["mass", "fsmom2"])
def test_head_is_rotation_equivariant(mode):
    head, ctx, rot = _head(mode), _ctx(), _rot()
    u_g, v_g = _winds()
    # grid frame (legacy): the field is grid-relative throughout
    up_g, vp_g, aux_g = head.construct(u_g, v_g, ctx)
    us_g, vs_g = head.solve(up_g, vp_g, ctx, aux_g)
    # earth frame: the same wind handed over earth-relative, with the rotation
    ctx_e = dataclasses.replace(ctx, rotation=rot)
    u_e, v_e = rot.to_earth(u_g, v_g)
    up_e, vp_e, aux_e = head.construct(u_e, v_e, ctx_e)
    us_e, vs_e = head.solve(up_e, vp_e, ctx_e, aux_e)

    want_u, want_v = rot.to_earth(us_g, vs_g)
    torch.testing.assert_close(us_e, want_u, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(vs_e, want_v, atol=1e-4, rtol=1e-4)
    # the construction stage is earth-in / earth-out too ...
    want_pu, want_pv = rot.to_earth(up_g, vp_g)
    torch.testing.assert_close(up_e, want_pu, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(vp_e, want_pv, atol=1e-5, rtol=1e-5)
    # ... while its aux intermediates stay in the GRID frame
    torch.testing.assert_close(aux_e["u_i"], aux_g["u_i"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(aux_e["v_i"], aux_g["v_i"], atol=1e-5, rtol=1e-5)
    # and the rotation actually matters (the solve is not rotation-invariant on its own)
    us_naive, _ = head.solve(*head.construct(u_e, v_e, ctx)[:2], ctx, head.construct(u_e, v_e, ctx)[2])
    assert (us_naive - us_e).abs().max() > 1e-2


def test_compute_wind_prior_is_rotation_equivariant_with_veer():
    ctx, rot = _ctx(), _rot()
    cfg = WindPriorConfig(
        projection="mesh", proj3d_layers=6, proj3d_iters=300, proj3d_tol=1e-6, H0=1500.0, mo_init=True, veer=True
    )
    u_g, v_g = _winds()
    uu_g, vu_g = _winds(seed=7)
    args = (ctx.elevation_m, ctx.z0, ctx.d, ctx.z0_coarse, (H, W), 100.0, cfg)
    ug, vg = compute_wind_prior(u_g, v_g, *args, u_up=uu_g, v_up=vu_g)
    u_e, v_e = rot.to_earth(u_g, v_g)
    uu_e, vu_e = rot.to_earth(uu_g, vu_g)
    ue, ve = compute_wind_prior(u_e, v_e, *args, u_up=uu_e, v_up=vu_e, rotation=rot)
    want_u, want_v = rot.to_earth(ug, vg)
    torch.testing.assert_close(ue, want_u, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ve, want_v, atol=1e-4, rtol=1e-4)
    # rotation=None is the legacy call exactly
    u0, v0 = compute_wind_prior(u_g, v_g, *args, u_up=uu_g, v_up=vu_g, rotation=None)
    assert torch.equal(u0, ug) and torch.equal(v0, vg)


# ---------------------------------------------------------------------------
# train glue: prior_physics_inputs builds the rotation from batch["lon"]
# ---------------------------------------------------------------------------

pytest.importorskip("omegaconf")
pytest.importorskip("hydra")


def _glue_spec(frame: str | None):
    from omegaconf import OmegaConf

    from tests.physics.test_prior_train_glue import _cfg, _StubModel
    from vernier.train import build_prior_spec

    cfg = _cfg()
    cfg.prior = OmegaConf.create(
        {"projection": "mesh", "proj3d_layers": 6, "proj3d_iters": 200, "proj3d_tol": 1e-6, "H0": 1500.0}
    )
    if frame is not None:
        cfg.hrrr_wind_frame = frame
    return build_prior_spec(cfg, _StubModel(), {"xt": ["u10", "v10"]}, ["xt"], torch.device("cpu"))


def test_prior_residual_core_earth_frame_is_equivariant():
    from vernier.train import prior_residual_core

    spec_g, spec_e = _glue_spec(None), _glue_spec("earth")
    assert spec_g["wind_frame"] == "grid" and spec_e["wind_frame"] == "earth"  # absent key -> grid
    b, hw = 2, 64
    g = torch.Generator().manual_seed(3)
    batch = {"roughness": (torch.rand(b, 3, 1, hw, hw, generator=g) * 0.5 + 0.01).half(), "lon": LON.clone()}
    terr = torch.zeros(b, 4, 1, hw, hw)
    yy, xx = torch.meshgrid(torch.arange(float(hw)), torch.arange(float(hw)), indexing="ij")
    terr[:, 0] = (500.0 * torch.exp(-((xx - 30.0) ** 2 + (yy - 34.0) ** 2) / 128.0) - spec_g["elev_mean"]) / spec_g[
        "elev_std"
    ]
    m, s = spec_g["hrrr_mean"].view(1, 2, 1, 1, 1), spec_g["hrrr_std"].view(1, 2, 1, 1, 1)
    uv_g = 3.0 * torch.randn(b, 2, 1, 9, 9, generator=g)  # PHYSICAL grid-relative wind
    rot = WindRotation.from_lon(LON)
    uv_e = torch.stack(rot.to_earth(uv_g[:, 0], uv_g[:, 1]), dim=1)
    r_g = prior_residual_core(spec_g, batch, {"terrain": terr, "hrrr": (uv_g - m) / s}, spec_g["cfg"])
    r_e = prior_residual_core(spec_e, batch, {"terrain": terr, "hrrr": (uv_e - m) / s}, spec_e["cfg"])
    # isotropic zero-mean residual ruler -> the z-residual rotates like the wind
    assert spec_g["resid_std"][0, 0].item() == pytest.approx(spec_g["resid_std"][0, 1].item())
    want_u, want_v = rot.to_earth(r_g[:, 0], r_g[:, 1])
    torch.testing.assert_close(r_e[:, 0], want_u, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(r_e[:, 1], want_v, atol=1e-4, rtol=1e-4)
    del batch["lon"]
    with pytest.raises(KeyError, match="lon"):
        prior_residual_core(spec_e, batch, {"terrain": terr, "hrrr": (uv_e - m) / s}, spec_e["cfg"])
