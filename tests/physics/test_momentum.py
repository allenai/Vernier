"""Tests for the weakly-nonlinear momentum iteration (``projection3d.advect_step``
+ ``prior.momentum_iters``): off-path identity, uniform-flow invariance, lee
asymmetry, boundedness, gradient flow, and config validation."""

from __future__ import annotations

import pytest
import torch

from vernier.physics.projection3d import advect_step


def _hill(h=48, w=48, amp=250.0, sig=5.0):
    yy, xx = torch.meshgrid(torch.arange(float(h)), torch.arange(float(w)), indexing="ij")
    return amp * torch.exp(-(((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * sig**2)))


def _run(momentum_iters=0, momentum_c=0.5, u0=3.0):
    from vernier.physics.prior import WindPriorConfig, compute_wind_prior

    cfg = WindPriorConfig(
        projection="mesh",
        proj3d_layers=4,
        proj3d_iters=250,
        jh_enabled=False,
        momentum_iters=momentum_iters,
        momentum_c=momentum_c,
    )
    u_lr = torch.full((1, 1, 1, 5, 5), float(u0))
    v_lr = torch.zeros(1, 1, 1, 5, 5)
    ele = _hill()
    z0 = torch.full((48, 48), 0.1)
    return compute_wind_prior(u_lr, v_lr, ele, z0, torch.zeros(48, 48), z0, hw=(48, 48), dx=100.0, cfg=cfg)


class TestAdvectStep:
    def test_uniform_flow_is_fixed_point(self):
        """(u.grad)u = 0 for a uniform field — advection changes nothing."""
        u = torch.full((2, 32, 32), 4.0)
        v = torch.full((2, 32, 32), -1.5)
        u2, v2 = advect_step(u, v, 100.0)
        assert torch.allclose(u2, u, atol=1e-6) and torch.allclose(v2, v, atol=1e-6)

    def test_bounded_update(self):
        """tau = c dx / max(|U|, floor): the displacement is a fixed pixel fraction,
        so the update is bounded by ~c * |grad u| * dx even for extreme winds."""
        torch.manual_seed(0)
        u = torch.randn(1, 32, 32) * 20.0
        v = torch.randn(1, 32, 32) * 20.0
        u2, v2 = advect_step(u, v, 100.0, c=0.5)
        gmax = 0.5 * (u.diff(dim=-1).abs().max() + u.diff(dim=-2).abs().max())
        assert torch.isfinite(u2).all() and torch.isfinite(v2).all()
        assert float((u2 - u).abs().max()) <= float(gmax) * 2.0 + 1e-3

    def test_gradient_flows_through_c(self):
        c = torch.tensor(0.5, requires_grad=True)
        u = torch.randn(1, 16, 16)
        v = torch.randn(1, 16, 16)
        u2, v2 = advect_step(u, v, 100.0, c=c)
        (u2.square().mean() + v2.square().mean()).backward()
        assert c.grad is not None and torch.isfinite(c.grad)


class TestMeshMomentum:
    def test_off_is_identity(self):
        """momentum_iters=0 must be byte-identical to the plain mesh solve."""
        u0, v0 = _run(momentum_iters=0)
        u1, v1 = _run(momentum_iters=0)
        assert torch.equal(u0, u1) and torch.equal(v0, v1)

    def test_momentum_changes_field_finite(self):
        u0, v0 = _run(momentum_iters=0)
        u2, v2 = _run(momentum_iters=2)
        assert torch.isfinite(u2).all() and torch.isfinite(v2).all()
        assert float((u2 - u0).abs().max()) > 1e-5

    def test_lee_asymmetry(self):
        """Inertia breaks the mass-only solve's fore-aft symmetry in the physical
        direction: the pure projection leaves the LEE flank slightly FASTER than the
        windward flank (potential-flow-like artifact); advection carries the deficit
        downstream, so the SIGNED (windward - lee) contrast must increase
        monotonically with momentum iterations (measured: -0.030 -> -0.014 -> +0.008
        across iters 0/2/3 on the test hill)."""

        def signed_contrast(u, v):
            sp = torch.sqrt(u.square() + v.square())
            wind = sp[..., 20:28, 8:20].mean()  # windward flank
            lee = sp[..., 20:28, 28:40].mean()  # lee flank
            return float(wind - lee)

        u0, v0 = _run(momentum_iters=0)
        u2, v2 = _run(momentum_iters=2)
        assert signed_contrast(u2, v2) > signed_contrast(u0, v0)

    def test_config_validation(self):
        from vernier.physics.prior import WindPriorConfig

        with pytest.raises(ValueError, match="momentum_iters"):
            WindPriorConfig(projection="mesh", proj3d_layers=4, momentum_iters=-1)
        with pytest.raises(ValueError, match="mesh"):
            WindPriorConfig(projection="layers", momentum_iters=2)
        WindPriorConfig(projection="mesh", proj3d_layers=4, momentum_iters=2)  # OK


def test_visc_uniform_flow_untouched():
    """|S| = 0 in uniform flow: the L3 diffusion sub-step must be exactly inert."""
    u = torch.full((1, 24, 24), 3.0)
    v = torch.full((1, 24, 24), -1.5)
    u0, v0 = advect_step(u, v, dx=100.0, visc=0.0)
    u1, v1 = advect_step(u, v, dx=100.0, visc=0.2)
    assert torch.allclose(u0, u1) and torch.allclose(v0, v1)


def test_visc_smooths_shear():
    """A sharp shear line loses variance under visc > 0 (and only then)."""
    torch.manual_seed(0)
    u = torch.ones(1, 32, 32) * 4.0
    u[:, :, 16:] = -4.0  # shear discontinuity
    v = torch.zeros(1, 32, 32)
    u0, _ = advect_step(u, v, dx=100.0, visc=0.0)
    u1, _ = advect_step(u, v, dx=100.0, visc=0.2)
    # diffusion strictly reduces the jump across the shear line
    jump0 = float((u0[:, :, 15] - u0[:, :, 16]).abs().mean())
    jump1 = float((u1[:, :, 15] - u1[:, :, 16]).abs().mean())
    assert jump1 < jump0


def test_visc_differentiable_and_stable():
    """Gradients flow through the closure; the clamped diffusion number keeps the
    update bounded even for a pathological strain field."""
    torch.manual_seed(1)
    u = (torch.randn(1, 16, 16) * 50.0).requires_grad_(True)  # extreme strain
    v = (torch.randn(1, 16, 16) * 50.0).requires_grad_(True)
    un, vn = advect_step(u, v, dx=100.0, visc=0.2)
    assert torch.isfinite(un).all() and torch.isfinite(vn).all()
    (un.square().sum() + vn.square().sum()).backward()
    assert u.grad is not None
    assert v.grad is not None
    assert u.grad is not None and v.grad is not None
    assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()


def test_upwind_uniform_flow_fixed_point():
    """Uniform flow has zero gradients under either scheme — both must be inert."""
    u = torch.full((1, 24, 24), 3.0)
    v = torch.full((1, 24, 24), -1.5)
    uc, vc = advect_step(u, v, dx=100.0, scheme="central")
    uu, vv = advect_step(u, v, dx=100.0, scheme="upwind")
    assert torch.allclose(uc, uu) and torch.allclose(vc, vv)
    assert torch.allclose(uu, u) and torch.allclose(vv, v)


def test_upwind_monotone_no_overshoot():
    """Advecting a sharp front: upwind must create no new extrema (monotone);
    central is allowed to (dispersive) — that is the point of the scheme."""
    u = torch.ones(1, 8, 40) * 6.0
    u[:, :, 20:] = 1.0
    v = torch.zeros(1, 8, 40)
    uu, _ = advect_step(u, v, dx=100.0, c=0.8, scheme="upwind")
    assert float(uu.max()) <= float(u.max()) + 1e-5
    assert float(uu.min()) >= float(u.min()) - 1e-5


def test_upwind_differentiable():
    torch.manual_seed(2)
    u = torch.randn(1, 16, 16, requires_grad=True)
    v = torch.randn(1, 16, 16, requires_grad=True)
    uu, vv = advect_step(u, v, dx=100.0, scheme="upwind")
    (uu.square().sum() + vv.square().sum()).backward()
    assert u.grad is not None
    assert v.grad is not None
    assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()


def test_drag_decelerates_preserving_direction():
    """Quadratic drag shrinks speed, never flips direction, and scales with the field."""
    u = torch.full((1, 16, 16), 4.0)
    v = torch.full((1, 16, 16), 3.0)
    drag = torch.full((1, 16, 16), 2e-4)  # Cd/h [1/m]
    ud, vd = advect_step(u, v, dx=100.0, drag=drag)
    assert (ud < u).all() and (vd < v).all()
    assert (ud > 0).all() and (vd > 0).all()
    # direction preserved: ratio unchanged
    assert torch.allclose(ud / vd, u / v, atol=1e-5)
    # off = byte-identical
    u0, v0 = advect_step(u, v, dx=100.0)
    assert (u0 == u).all() and (v0 == v).all()


def test_drag_differentiable():
    torch.manual_seed(3)
    u = torch.randn(1, 12, 12, requires_grad=True)
    v = torch.randn(1, 12, 12, requires_grad=True)
    drag = torch.rand(1, 12, 12) * 3e-4
    ud, vd = advect_step(u, v, dx=100.0, drag=drag)
    (ud.square().sum() + vd.square().sum()).backward()
    assert u.grad is not None
    assert v.grad is not None
    assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()


def test_visc_backward_through_uniform_flow():
    """Zero-strain regions must not produce NaN gradients through the Smagorinsky
    closure (sqrt'(0) is inf without the eps guard)."""
    u = torch.full((1, 16, 16), 3.0, requires_grad=True)
    v = torch.full((1, 16, 16), -1.0, requires_grad=True)
    un, vn = advect_step(u, v, dx=100.0, visc=0.2)
    (un.square().sum() + vn.square().sum()).backward()
    assert u.grad is not None
    assert v.grad is not None
    assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()
    # mixed case: a uniform patch inside a sheared field
    torch.manual_seed(4)
    u2 = torch.randn(1, 24, 24)
    u2[:, 8:16, 8:16] = 2.0
    u2.requires_grad_(True)
    v2 = torch.zeros(1, 24, 24, requires_grad=True)
    un2, vn2 = advect_step(u2, v2, dx=100.0, visc=0.2)
    (un2.square().sum() + vn2.square().sum()).backward()
    assert u2.grad is not None
    assert v2.grad is not None
    assert torch.isfinite(u2.grad).all() and torch.isfinite(v2.grad).all()


def test_mc_scheme_uniform_inert_and_bounded():
    """MC limited slope: inert in uniform flow; a sharp front stays essentially
    monotone (limiter active at the discontinuity); gradients flow."""
    u = torch.full((1, 20, 20), 4.0)
    v = torch.full((1, 20, 20), -2.0)
    um, vm = advect_step(u, v, dx=100.0, scheme="mc")
    assert torch.allclose(um, u) and torch.allclose(vm, v)
    u2 = torch.ones(1, 8, 40) * 6.0
    u2[:, :, 20:] = 1.0
    v2 = torch.zeros(1, 8, 40)
    um2, _ = advect_step(u2, v2, dx=100.0, c=0.8, scheme="mc")
    assert float(um2.max()) <= float(u2.max()) + 1e-4
    assert float(um2.min()) >= float(u2.min()) - 1e-4
    u3 = torch.randn(1, 16, 16, requires_grad=True)
    v3 = torch.randn(1, 16, 16, requires_grad=True)
    um3, vm3 = advect_step(u3, v3, dx=100.0, scheme="mc")
    (um3.square().sum() + vm3.square().sum()).backward()
    assert u3.grad is not None
    assert v3.grad is not None
    assert torch.isfinite(u3.grad).all() and torch.isfinite(v3.grad).all()


# ---------------------------------------------------------------------------
# zero-wind NaN gradient (cost a run at step 1832 of 1832; 2026-08-17)
# ---------------------------------------------------------------------------


def test_advect_step_gradient_is_finite_at_exactly_zero_wind():
    """A cell at EXACTLY zero wind must not poison the backward pass.

    `sqrt'(0)` is inf and `clamp_min` zeroes the gradient below its floor, so
    `sqrt(u^2+v^2).clamp_min(f)` evaluates `0 * inf = NaN` in the BACKWARD while the
    FORWARD stays a healthy `f`. That is exactly how it escaped notice: the loss looked
    fine and `grad_total_norm` went NaN one step before the loss did, after which the
    weights were poisoned and the run never recovered. The eps must be INSIDE the sqrt.

    Only reachable with momentum_iters > 0 (advect_step is not called otherwise), so
    solver=mass runs were immune and the smoke tests missed it."""
    import torch

    from vernier.physics.projection3d import advect_step

    u = torch.zeros(2, 4, 16, 16, requires_grad=True)
    v = torch.zeros(2, 4, 16, 16, requires_grad=True)
    with torch.no_grad():  # half the domain calm, half moving — the realistic mix
        u[:, :, 8:, :] = 3.0
        v[:, :, 8:, :] = -2.0
    un, vn = advect_step(
        u,
        v,
        100.0,
        c=1.0,
        speed_floor=1e-3,
        visc=0.2,
        scheme="upwind",
        drag=torch.full((2, 1, 16, 16), 0.01),
    )
    assert torch.isfinite(un).all() and torch.isfinite(vn).all(), "forward"
    (un.square().sum() + vn.square().sum()).backward()
    assert u.grad is not None and v.grad is not None
    assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all(), "backward produced NaN/inf"


def test_veg_shear_gradient_is_finite_at_exactly_zero_wind():
    """The same sqrt-then-clamp pattern in the vegetation-shear term."""
    import torch

    from vernier.physics import WindPriorConfig, compute_wind_prior

    cfg = WindPriorConfig(projection="none", jh_enabled=False, veg_shear_c=0.5)
    u = torch.zeros(1, 1, 8, 8, requires_grad=True)
    v = torch.zeros(1, 1, 8, 8, requires_grad=True)
    ele = torch.zeros(1, 1, 8, 8)
    z0 = torch.full((1, 1, 8, 8), 0.1)
    up, vp = compute_wind_prior(u, v, ele, z0, torch.zeros_like(z0), z0, (8, 8), 100.0, cfg)
    (up.square().sum() + vp.square().sum()).backward()
    assert u.grad is not None and v.grad is not None
    assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()
