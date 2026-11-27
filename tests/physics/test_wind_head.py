"""``WindPhysicsHead`` — the physics contract (wiki/physics/head/wind_head.md).

These tests need no backbone, no data and no GPU: they pin the properties the three
architectures rest on, so a regression here is a physics bug rather than a glue bug.

  * zero neural residual == the calibrated yawenz prior, bit-for-bit, in every variant
  * the residual decode is SCALE-ONLY and composition happens in physical m/s
  * exactly ONE mesh solve per delivered field
  * the mesh solve converges when allowed to (and reports its depth when capped)
  * no head path touches Jackson-Hunt or the layers-era projection

The train-side glue (backbones, two-pass isolation, Hydra) is covered by
tests/test_phys_head_configs.py; the solver-mode registry by tests/test_solver_modes.py.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from vernier.physics import (
    PhysCtx,
    WindPhysicsHead,
    WindPriorConfig,
    compute_wind_prior,
    registry_modes,
    solver_knobs,
)
from vernier.physics.prior import interp_background

MODES = sorted(registry_modes())
H = W = 48
SEED = 0


def _prior(head, u_lr, v_lr, ctx, diag=None):
    """construct + solve — the same public composition production uses (the one-call
    `head.prior` convenience was removed with the head variants)."""
    u_p, v_p, aux = head.construct(u_lr, v_lr, ctx)
    return head.solve(u_p, v_p, ctx, aux, diag=diag)


def _interp(head, u_lr, v_lr, hw):
    return interp_background(u_lr, v_lr, hw, head.cfg, head.upsample_mode)


def _cfg(mode: str, **over) -> WindPriorConfig:
    """The head-legal prior config for a solver mode: mesh projection, JH off, the
    fsmom2 registry row's calibrated scalars (values are irrelevant to these tests —
    only that ONE set is used consistently on both sides of every comparison)."""
    base = dict(
        projection="mesh",
        jh_enabled=False,
        proj3d_layers=6,
        proj3d_iters=200,
        proj3d_tol=1e-4,
        h_b=219.7,
        H0=3544.0,
        rough_gamma=0.9334,
        proj3d_alpha=0.2983,
    )
    return WindPriorConfig(**{**base, **solver_knobs(mode), **over})


def _inputs(b: int = 2, h: int = 4, w: int = 4):
    g = torch.Generator().manual_seed(SEED)
    u_lr = torch.randn(b, 1, h, w, generator=g)
    v_lr = torch.randn(b, 1, h, w, generator=g)
    ctx = PhysCtx(
        elevation_m=300.0 + 400.0 * torch.rand(b, 1, H, W, generator=g),
        z0=0.03 + 0.3 * torch.rand(b, 1, H, W, generator=g),
        d=torch.zeros(b, 1, H, W),
        z0_coarse=0.05 + 0.1 * torch.rand(b, 1, H, W, generator=g),
        hw=(H, W),
        dx=100.0,
    )
    return u_lr, v_lr, ctx


def _head(mode: str = "fsmom2", **over) -> WindPhysicsHead:
    return WindPhysicsHead(_cfg(mode, **over), resid_std=(1.5, 1.5), solver_mode=mode)


# ---------------------------------------------------------------------------
# 1. Zero neural residual == the calibrated yawenz physics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_zero_residual_is_the_prior(mode):
    """construct + solve is BIT-IDENTICAL to compute_wind_prior — the refactor that
    split the prior for the head must not have perturbed a single float."""
    head = _head(mode)
    u_lr, v_lr, ctx = _inputs()
    ref = compute_wind_prior(
        u_lr, v_lr, ctx.elevation_m, ctx.z0, ctx.d, ctx.z0_coarse, ctx.hw, ctx.dx, head.cfg, "bicubic"
    )
    got = _prior(head, u_lr, v_lr, ctx)
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])


def test_zero_delta_reproduces_the_prior_in_every_variant():
    """simple_1pass's composition, driven with delta = 0, collapses onto the prior — so a
    zero-init head starts training exactly AT the calibrated physics. (proposal_1pass
    since 2026-08-24 and 2pass since 2026-08-25 deliberately do NOT: their residuals
    correct the interpolated background and the construction is conditioning only, so
    their zero-delta field is the solved background — pinned in
    test_phys_head_configs.py against the real predictor.)"""
    head = _head()
    u_lr, v_lr, ctx = _inputs()
    u_bg, v_bg = _interp(head, u_lr, v_lr, ctx.hw)
    zero_fine = torch.zeros(u_bg.shape[0], 2, *u_bg.shape[1:])

    d = head.decode(zero_fine)
    u_pre, v_pre, aux = head.construct(u_bg + d[:, 0], v_bg + d[:, 1], ctx)

    got = head.solve(u_pre, v_pre, ctx, aux)
    ref = _prior(head, u_lr, v_lr, ctx)
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])


def test_encode_of_the_prior_is_the_prior_residual():
    """The delivered field lands in the station-residual target space measured against
    the RAW interpolated background — the space the loss and every metric assume."""
    head = _head()
    u_lr, v_lr, ctx = _inputs()
    u_bg, v_bg = _interp(head, u_lr, v_lr, ctx.hw)
    u_p, v_p = _prior(head, u_lr, v_lr, ctx)
    z = head.encode(u_p, v_p, u_bg, v_bg)
    su, sv = head.resid_std
    assert torch.allclose(z[:, 0], (u_p - u_bg) / su)
    assert torch.allclose(z[:, 1], (v_p - v_bg) / sv)


# ---------------------------------------------------------------------------
# 4. Scale-only decode; composition in physical units
# ---------------------------------------------------------------------------


def test_decode_is_linear_and_mean_free():
    head = _head()
    r = torch.randn(3, 2, 1, 8, 8)
    assert torch.equal(head.decode(torch.zeros_like(r)), torch.zeros_like(r))  # no mean, ever
    assert torch.allclose(head.decode(2.0 * r), 2.0 * head.decode(r))  # pure scale
    assert torch.allclose(head.decode(r)[:, 0], r[:, 0] * head.resid_std[0])
    assert torch.allclose(head.decode(r)[:, 1], r[:, 1] * head.resid_std[1])


def test_encode_decode_round_trip_is_physical():
    """encode is decode's inverse about the background: composing in m/s and encoding
    back must not move the field."""
    head = _head()
    u_bg, v_bg = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
    r = torch.randn(2, 2, 1, 8, 8)
    d = head.decode(r)
    assert torch.allclose(head.encode(u_bg + d[:, 0], v_bg + d[:, 1], u_bg, v_bg), r, atol=1e-6)


def test_head_has_no_parameters():
    """The physics is pinned and frozen: the head is not an nn.Module and owns nothing
    trainable."""
    head = _head()
    assert not isinstance(head, torch.nn.Module)
    assert not [v for v in vars(head).values() if isinstance(v, torch.Tensor) and v.requires_grad]


# ---------------------------------------------------------------------------
# 5. Exactly one final solve per delivered field
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_one_solve_call_per_delivered_field(monkeypatch, mode):
    """`solve` is invoked ONCE per delivered field. Its internal
    project -> advect -> re-project rounds are expected and are counted separately."""
    import vernier.physics.wind_head as wh

    calls = []
    real = wh.project_wind

    def _spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(wh, "project_wind", _spy)

    head = _head(mode)
    u_lr, v_lr, ctx = _inputs()
    _prior(head, u_lr, v_lr, ctx)
    assert len(calls) == 1


@pytest.mark.parametrize("mode", MODES)
def test_mass_residual_converges_given_depth(mode):
    """SOLVER CORRECTNESS, not a production contract: given enough iterations the mesh CG
    drives the relative residual under proj3d_tol in every solver mode, rather than
    stalling or diverging. The cap is raised deliberately.

    Production runs at `proj3d_iters=200`, which does NOT reach tolerance at the 240 px
    geometry — and should not. configs/prior_pins.yaml fitted every calibrated scalar at
    that depth ("the official solve depth"), so the 200-iteration partial projection IS
    the operator the physics was tuned for; solving to 1e-4 is a different, un-calibrated
    operator (measured to hurt skill). See wiki/physics/head/wind_head.md."""
    head = _head(mode, proj3d_iters=4000)
    u_lr, v_lr, ctx = _inputs()
    diag: dict = {}
    _prior(head, u_lr, v_lr, ctx, diag=diag)
    assert diag["cg_rel_res"] < head.cfg.proj3d_tol, diag
    assert 0 < diag["cg_iters"] < head.cfg.proj3d_iters, "the tol stop should fire before the cap"


def test_iteration_cap_is_reported_not_hidden():
    """The production regime: when the configured depth is reached before the tolerance,
    the telemetry reports it.

    This is what `phys_head/cg_rel_res` is FOR — a drift detector. A change in it means
    the system being solved has changed (new geometry, ruggeder terrain, a different layer
    stack), i.e. that the run has moved away from the conditions the calibrated scalars
    were fitted under. It is not a number to drive toward `proj3d_tol`."""
    head = _head("mass", proj3d_iters=3)
    u_lr, v_lr, ctx = _inputs()
    diag: dict = {}
    _prior(head, u_lr, v_lr, ctx, diag=diag)
    assert diag["cg_iters"] == 3, "CG must run to the configured depth"
    assert diag["cg_rel_res"] > head.cfg.proj3d_tol, "a partial projection must report as such"


def test_solve_depth_is_part_of_the_operator():
    """Changing proj3d_iters changes the DELIVERED FIELD, not just its accuracy — which is
    why the depth travels with the calibrated scalars and is not a free knob."""
    u_lr, v_lr, ctx = _inputs()
    shallow = _prior(_head("mass", proj3d_iters=5), u_lr, v_lr, ctx)
    deep = _prior(_head("mass", proj3d_iters=4000), u_lr, v_lr, ctx)
    assert float((shallow[0] - deep[0]).abs().max()) > 1e-3


@pytest.mark.parametrize("mode", MODES)
def test_momentum_diagnostics_match_the_mode(mode):
    head = _head(mode)
    u_lr, v_lr, ctx = _inputs()
    diag: dict = {}
    _prior(head, u_lr, v_lr, ctx, diag=diag)
    want = solver_knobs(mode)["momentum_iters"]
    assert diag["mom_rounds"] <= want  # < only when the full-stack tol stop fires
    if want == 0:
        assert diag["mom_rounds"] == 0


# ---------------------------------------------------------------------------
# 8. No legacy physics on any head path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_no_jackson_hunt_and_no_layers_projection(monkeypatch, mode):
    """Jackson-Hunt and the layers-era MassConsHead solve are unreachable from the head."""
    import vernier.physics.prior as pr

    def _boom(*_a, **_k):
        raise AssertionError("legacy physics called from a head path")

    monkeypatch.setattr(pr, "jackson_hunt_perturbation", _boom)
    monkeypatch.setattr(pr, "mass_project_layers", _boom)
    monkeypatch.setattr(pr, "mass_project", _boom)

    head = _head(mode)
    u_lr, v_lr, ctx = _inputs()
    _prior(head, u_lr, v_lr, ctx)  # must not raise


@pytest.mark.parametrize(
    "over, msg",
    [
        ({"projection": "layers"}, "projection='mesh'"),
        ({"projection": "depth"}, "projection='mesh'"),
        ({"jh_enabled": True}, "Jackson-Hunt"),
    ],
)
def test_constructor_rejects_legacy_configs(over, msg):
    with pytest.raises(ValueError, match=msg):
        WindPhysicsHead(_cfg("fsmom2", **over), resid_std=(1.5, 1.5), solver_mode="fsmom2")


def test_constructor_rejects_desynced_momentum_knobs():
    """Editing prior.momentum_* directly would desync the mode from its calibrated pin
    row — the head refuses rather than train on the wrong scalars."""
    cfg = _cfg("fsmom2", momentum_iters=4)
    with pytest.raises(ValueError, match="phys_head.solver"):
        WindPhysicsHead(cfg, resid_std=(1.5, 1.5), solver_mode="fsmom2")


@pytest.mark.parametrize("bad", [(0.0, 1.5), (1.5, 0.0), (-1.0, 1.5)])
def test_constructor_rejects_non_positive_stds(bad):
    with pytest.raises(ValueError, match="must be > 0"):
        WindPhysicsHead(_cfg("fsmom2"), resid_std=bad, solver_mode="fsmom2")


def test_compile_solver_kernels_is_idempotent_and_config_gated():
    """phys_head.compile_solver routes through ONE idempotent entry point — a second
    call (trainer + validator both build the spec) must not re-wrap the kernels."""
    import vernier.physics.projection3d as p3d

    calls = []
    orig, orig_flag = torch.compile, p3d._KERNELS_COMPILED

    def _fake_compile(f, **k):
        calls.append(1)
        return f

    torch.compile = _fake_compile  # type: ignore[assignment]
    try:
        p3d._KERNELS_COMPILED = False
        p3d.compile_solver_kernels(log=lambda _m: None)
        p3d.compile_solver_kernels(log=lambda _m: None)
        assert len(calls) == 2  # apply + advect_step, once each
    finally:
        torch.compile = orig
        p3d._KERNELS_COMPILED = orig_flag


@pytest.mark.parametrize(("mode", "drag_layers"), [("mass", "all"), ("lfsmom6", "all"), ("lfsmom6", "surface")])
def test_head_matches_the_prior_with_the_2026_10_20_knobs(mode, drag_layers):
    """The training mean (construct + solve) must equal compute_wind_prior with every 2026-10-20 knob on: face map,
    anomaly forcing on a padded domain read from the TERRAIN HALO, solve-terrain smoothing and the bulk speed factor
    (which first lived in compute_wind_prior only, so a training run trained without it)."""
    p = 6
    head = _head(
        mode, proj3d_recon="face", proj3d_forcing="anomaly", proj3d_pad_px=p, proj3d_terrain_sigma_px=1.0,
        proj3d_anom_l=500.0, speed_k0=-0.8, speed_k1=0.2, momentum_drag_layers=drag_layers,
    )  # fmt: skip
    u_lr, v_lr, ctx = _inputs()
    g = torch.Generator().manual_seed(SEED + 1)
    halo = 300.0 + 400.0 * torch.rand(2, 1, H + 2 * p, W + 2 * p, generator=g)
    halo[..., p:-p, p:-p] = ctx.elevation_m
    t2m = torch.full((2, 1, H, W), 285.0)
    skin = t2m + torch.linspace(-4.0, 4.0, 2).view(2, 1, 1, 1)
    ctx = dataclasses.replace(ctx, elevation_halo=halo, t2m=t2m, skin_t=skin)
    ref = compute_wind_prior(
        u_lr, v_lr, ctx.elevation_m, ctx.z0, ctx.d, ctx.z0_coarse, ctx.hw, ctx.dx, head.cfg, "bicubic",
        t2m=t2m, skin_t=skin, elevation_halo=halo,
    )  # fmt: skip
    got = _prior(head, u_lr, v_lr, ctx)
    torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(got[1], ref[1], rtol=0, atol=0)
    # and the speed factor is really applied on this path
    plain = _prior(_head(mode, proj3d_recon="face", proj3d_forcing="anomaly", proj3d_pad_px=p,
                         proj3d_terrain_sigma_px=1.0, proj3d_anom_l=500.0, momentum_drag_layers=drag_layers), u_lr, v_lr, ctx)  # fmt: skip
    assert float(torch.hypot(*got).mean()) < 0.7 * float(torch.hypot(*plain).mean())
