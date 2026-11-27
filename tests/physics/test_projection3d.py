"""Tests for the 3-D terrain-following mass-consistent solve
(``vernier.physics.projection3d``): operator correctness (exact adjoints, SPD),
solver convergence, the physics it exists for (flow-around curl that grows as
alpha shrinks; flat-terrain reduction), the momentum-round interface (explicit
column, carried vertical velocity, advection step), and implicit-diff gradients."""

from __future__ import annotations

import pytest
import torch

from vernier.physics.projection3d import (
    _build_flux,
    _cg,
    _FastPoisson,
    _MassSolve3D,
    advect_step,
    mass_project_mesh,
)


def _gaussian_hill(h: int, w: int, height_m: float = 300.0, sig_px: float = 8.0) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    return height_m * torch.exp(-(((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * sig_px**2)))


def _flux_for(ele_m: torch.Tensor, dx: float = 100.0, L: int = 6, alpha: float = 1.0, H0: float = 1500.0):
    ele_px = (ele_m / dx).reshape(1, 1, *ele_m.shape)
    al = torch.full((1, 1, 1, 1), float(alpha))
    H0_px = torch.as_tensor(H0 / dx)
    return _build_flux(ele_px, al, H0_px, L, 1.3)


def _central_divergence(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Central-difference divergence in pixel units on the (H-2, W-2) interior."""
    return 0.5 * (u[..., 1:-1, 2:] - u[..., 1:-1, :-2]) + 0.5 * (v[..., 2:, 1:-1] - v[..., :-2, 1:-1])


def _curl_mag(u: torch.Tensor, v: torch.Tensor) -> float:
    dv_dx = 0.5 * (v[..., 1:-1, 2:] - v[..., 1:-1, :-2])
    du_dy = 0.5 * (u[..., 2:, 1:-1] - u[..., :-2, 1:-1])
    return float((dv_dx - du_dy).abs().mean())


class TestOperator:
    def test_adjointness(self):
        """<F x, y> == <x, Ft y> for all three flux functionals — the SPD bedrock."""
        torch.manual_seed(0)
        flux, _D, _sig = _flux_for(_gaussian_hill(16, 20), L=5)
        x = torch.randn(1, 5, 16, 20, dtype=torch.float64)
        # promote coefficients to fp64 for an exact check
        for name in ("a_fx", "b_fy", "w_fx", "w_fy", "w_sig", "sig_c"):
            setattr(flux, name, getattr(flux, name).double())
        for f, ft, yshape in (
            (flux.fx, flux.fx_T, (1, 5, 16, 21)),
            (flux.fy, flux.fy_T, (1, 5, 17, 20)),
            (flux.fs, flux.fs_T, (1, 4, 16, 20)),
        ):
            y = torch.randn(*yshape, dtype=torch.float64)
            lhs = (f(x) * y).sum()
            rhs = (x * ft(y)).sum()
            assert torch.allclose(lhs, rhs, rtol=1e-12, atol=1e-12), f"{f.__name__} adjoint broken"

    def test_spd(self):
        """x'Ay == y'Ax and x'Ax > 0 for random nonzero x (Dirichlet pins constants)."""
        torch.manual_seed(1)
        flux, _D, _sig = _flux_for(_gaussian_hill(16, 20), L=5)
        for name in ("a_fx", "b_fy", "w_fx", "w_fy", "w_sig", "sig_c"):
            setattr(flux, name, getattr(flux, name).double())
        x = torch.randn(1, 5, 16, 20, dtype=torch.float64)
        y = torch.randn(1, 5, 16, 20, dtype=torch.float64)
        xay = (x * flux.apply(y)).sum()
        yax = (y * flux.apply(x)).sum()
        assert torch.allclose(xay, yax, rtol=1e-11, atol=1e-11)
        assert float((x * flux.apply(x)).sum()) > 0.0

    def test_cg_converges(self):
        """CG residual drops below tol on the hill operator."""
        torch.manual_seed(2)
        flux, _D, _sig = _flux_for(_gaussian_hill(24, 24), L=6, alpha=0.7)
        u3 = torch.full((1, 6, 24, 24), 3.0)
        v3 = torch.full((1, 6, 24, 24), 1.0)
        b = flux.rhs(u3, v3)
        lam = _cg(flux, b, iters=600, tol=1e-6)
        res = (flux.apply(lam) - b).flatten(1).norm() / b.flatten(1).norm()
        assert float(res) < 1e-5


def _rough_terrain(n: int, relief_m: float, seed: int = 0) -> torch.Tensor:
    """k^-2 fractal terrain (n, n) [m], 0..relief_m — far from the flat column the
    fast-Poisson preconditioner assumes."""
    g = torch.Generator().manual_seed(seed)
    kx = torch.fft.fftfreq(n).view(1, -1)
    ky = torch.fft.fftfreq(n).view(-1, 1)
    k = (kx**2 + ky**2).sqrt().clamp_min(1.0 / n)
    spec = torch.complex(torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)) / k**2
    h = torch.fft.ifft2(spec).real
    h = h - h.min()
    return h / h.max() * relief_m


class TestFastPoisson:
    def test_exact_inverse_on_flat_terrain(self):
        """Flat terrain + scalar alpha: the operator IS the preconditioner's flat column
        (no metric terms, constant depth), so M(A x) == x."""
        torch.manual_seed(4)
        flux, _D, _sig = _flux_for(torch.zeros(12, 15), L=5, alpha=0.4)
        for name in ("a_fx", "b_fy", "w_fx", "w_fy", "w_sig", "sig_c"):
            setattr(flux, name, getattr(flux, name).double())
        flux.pc = {k: v.double() for k, v in flux.pc.items()}
        x = torch.randn(1, 5, 12, 15, dtype=torch.float64)
        assert torch.allclose(_FastPoisson(flux)(flux.apply(x)), x, rtol=1e-5, atol=1e-5)  # coefficients built in fp32

    def test_spd(self):
        """The preconditioner is symmetric positive definite (CG and the adjoint need it)."""
        torch.manual_seed(5)
        flux, _D, _sig = _flux_for(_gaussian_hill(14, 18), L=5, alpha=0.5)
        M = _FastPoisson(flux)
        x = torch.randn(1, 5, 14, 18)
        y = torch.randn(1, 5, 14, 18)
        assert torch.allclose((x * M(y)).sum(), (y * M(x)).sum(), rtol=1e-4)
        assert float((x * M(x)).sum()) > 0.0

    @pytest.mark.parametrize("alpha", [0.35, 1.0])
    def test_rough_terrain_converges_in_few_iterations(self, alpha):
        """Rough terrain (2.5 km relief over 6.4 km): the preconditioned CG meets a 1e-6 residual in a
        few hundred iterations at most, and the result solves the system."""
        ele_px = (_rough_terrain(64, 2500.0) / 100.0).reshape(1, 1, 64, 64)
        flux, _D, _sig = _build_flux(ele_px, torch.full((1, 1, 1, 1), alpha), torch.as_tensor(22.7), 16, 1.3)
        b = flux.rhs(torch.full((1, 16, 64, 64), 5.0), torch.full((1, 16, 64, 64), 2.0))
        diag: dict = {}
        lam = _cg(flux, b, 5000, 1e-6, diag=diag)
        assert diag["cg_rel_res"] < 1e-6 and diag["cg_iters"] < 400, diag
        assert float((flux.apply(lam) - b).norm() / b.norm()) < 1e-4

    def test_entry_point_and_spatial_alpha(self):
        """mass_project_mesh with a spatially varying alpha (the preconditioner uses its tile mean)
        converges: raising the iteration cap past convergence does not change the field."""
        ele = _gaussian_hill(32, 32, height_m=600.0, sig_px=5.0)
        u = torch.full((1, 32, 32), 5.0)
        v = torch.full((1, 32, 32), -1.0)
        al = 0.3 + 0.5 * torch.rand(1, 1, 32, 32, generator=torch.Generator().manual_seed(7))
        diag: dict = {}
        ua, va = mass_project_mesh(u, v, ele, 100.0, n_layers=8, H0=1500.0, alpha=al, iters=500, tol=1e-6, diag=diag)
        assert diag["cg_rel_res"] < 1e-6 and diag["cg_iters"] < 500
        ub, vb = mass_project_mesh(u, v, ele, 100.0, n_layers=8, H0=1500.0, alpha=al, iters=5000, tol=1e-6)
        assert torch.equal(ua, ub) and torch.equal(va, vb)


class TestPhysics:
    def test_flat_terrain_near_identity(self):
        """Flat terrain + uniform wind: no divergence source, no metric — the
        adjustment should be ~0 (constant flow through open boundaries)."""
        ele = torch.zeros(24, 24)
        u = torch.full((1, 24, 24), 4.0)
        v = torch.full((1, 24, 24), -2.0)
        u2, v2 = mass_project_mesh(u, v, ele, 100.0, n_layers=4, H0=1500.0, alpha=1.0, iters=300)
        assert float((u2 - u).abs().max()) < 1e-3
        assert float((v2 - v).abs().max()) < 1e-3

    def test_hill_produces_curl(self):
        """A hill in uniform flow must deflect: the adjusted surface wind carries
        curl the input (curl-free) field lacks."""
        ele = _gaussian_hill(32, 32, height_m=400.0, sig_px=5.0)
        u = torch.full((1, 32, 32), 5.0)
        v = torch.zeros(1, 32, 32)
        u2, v2 = mass_project_mesh(u, v, ele, 100.0, n_layers=8, H0=1200.0, alpha=0.5, iters=500)
        assert _curl_mag(u2, v2) > 1e-3
        assert float((u2 - u).abs().mean()) > 1e-3  # it actually adjusted

    def test_alpha_controls_flow_around(self):
        """Smaller alpha (blocked/stable) => more horizontal deflection => more
        curl; larger alpha (flow-over) => less. Monotone across a decade."""
        ele = _gaussian_hill(32, 32, height_m=400.0, sig_px=5.0)
        u = torch.full((1, 32, 32), 5.0)
        v = torch.zeros(1, 32, 32)
        curls = []
        for a in (0.2, 1.0, 5.0):
            u2, v2 = mass_project_mesh(u, v, ele, 100.0, n_layers=8, H0=1200.0, alpha=a, iters=500)
            curls.append(_curl_mag(u2, v2))
        assert curls[0] > curls[1] > curls[2]

    def test_spatially_varying_alpha(self):
        """A full (H, W) alpha field runs and differs from the uniform solve."""
        ele = _gaussian_hill(24, 24, height_m=300.0)
        u = torch.full((1, 24, 24), 4.0)
        v = torch.zeros(1, 24, 24)
        al = torch.full((1, 1, 24, 24), 1.0)
        al[..., :, :12] = 0.2  # stable west half
        u_var, v_var = mass_project_mesh(u, v, ele, 100.0, n_layers=6, alpha=al, iters=400)
        u_uni, v_uni = mass_project_mesh(u, v, ele, 100.0, n_layers=6, alpha=1.0, iters=400)
        assert float((u_var - u_uni).abs().max()) > 1e-4

    def test_flip_equivariance(self):
        """x-flip with u odd / v even (StreamRandomFlip's convention) must commute
        with the solve — required for the training pipeline."""
        torch.manual_seed(4)
        ele = _gaussian_hill(24, 24, height_m=350.0) + 40.0 * torch.randn(24, 24).cumsum(0).cumsum(1) / 24.0
        u = 3.0 + 0.5 * torch.randn(1, 24, 24).cumsum(-1) / 5.0
        v = 1.0 + 0.5 * torch.randn(1, 24, 24).cumsum(-2) / 5.0
        ua, va = mass_project_mesh(u, v, ele, 100.0, n_layers=6, H0=1500.0, alpha=0.7, iters=800, tol=1e-8)
        uf, vf = mass_project_mesh(
            -u.flip(-1), v.flip(-1), ele.flip(-1), 100.0, n_layers=6, H0=1500.0, alpha=0.7, iters=800, tol=1e-8
        )
        assert torch.allclose(uf, -ua.flip(-1), atol=1e-4)
        assert torch.allclose(vf, va.flip(-1), atol=1e-4)

    def test_flat_terrain_divergence_collapse(self):
        """On FLAT terrain the surface-following level IS a Cartesian level, so the
        2-D pixel divergence of a divergent input must collapse in the interior
        (over terrain the surface slice legitimately keeps metric divergence)."""
        torch.manual_seed(6)
        ele = torch.zeros(32, 32)
        # smooth divergent field with zero mean-flow structure at the boundary frame
        xx = torch.linspace(-1, 1, 32)
        u = 4.0 + 0.8 * torch.sin(3.14159 * xx).view(1, 1, 32).expand(1, 32, 32).clone()
        v = 1.0 + 0.8 * torch.sin(3.14159 * xx).view(1, 32, 1).expand(1, 32, 32).clone()
        d0 = _central_divergence(u, v)[..., 4:-4, 4:-4].square().mean()
        u2, v2 = mass_project_mesh(u, v, ele, 100.0, n_layers=6, H0=1500.0, alpha=1.0, iters=800, tol=1e-7)
        d1 = _central_divergence(u2, v2)[..., 4:-4, 4:-4].square().mean()
        assert float(d1) < 0.15 * float(d0)

    def test_fp16_safe(self):
        ele = _gaussian_hill(16, 16)
        u = torch.full((1, 16, 16), 3.0)
        v = torch.zeros(1, 16, 16)
        u32, _ = mass_project_mesh(u, v, ele, 100.0, n_layers=4, iters=300)
        uh, vh = mass_project_mesh(u.half(), v.half(), ele.half(), 100.0, n_layers=4, iters=300)
        assert uh.dtype == torch.float16 and torch.isfinite(uh).all() and torch.isfinite(vh).all()
        assert float((uh.float() - u32).abs().max()) < 0.05

    def test_batched_and_leading_dims(self):
        """(B, C, T, H, W) leading dims fold/unfold unchanged."""
        ele = _gaussian_hill(16, 16)
        u = torch.randn(2, 1, 3, 16, 16)
        v = torch.randn(2, 1, 3, 16, 16)
        u2, v2 = mass_project_mesh(u, v, ele, 100.0, n_layers=4, iters=200)
        assert u2.shape == u.shape and v2.shape == v.shape
        assert torch.isfinite(u2).all() and torch.isfinite(v2).all()


class TestGradients:
    def test_gradcheck_wind_and_alpha(self):
        """fp64 gradcheck through the implicit-diff solve w.r.t. the wind and alpha
        (tiny grid; the custom Function must reproduce autograd-quality grads)."""
        torch.manual_seed(3)
        h = w = 8
        L = 3
        ele = (_gaussian_hill(h, w, height_m=200.0, sig_px=2.5) / 100.0).double().reshape(1, 1, h, w)
        H0_px = torch.as_tensor(12.0, dtype=torch.float64)
        vg = torch.as_tensor(1.3, dtype=torch.float64)
        u0 = torch.randn(1, h, w, dtype=torch.float64, requires_grad=True)
        v0 = torch.randn(1, h, w, dtype=torch.float64, requires_grad=True)
        al = torch.tensor([[[[0.8]]]], dtype=torch.float64, requires_grad=True)

        def fn(uu, vv, aa):
            return _MassSolve3D.apply(uu, vv, None, ele, aa, H0_px, vg, L, 4000, 1e-12)

        assert torch.autograd.gradcheck(fn, (u0, v0, al), eps=1e-6, atol=1e-5, rtol=1e-4)

    def test_grad_flows_to_elevation_and_h0(self):
        """Smoke: grads reach elevation, H0 and vgrowth through the full entry point."""
        ele = _gaussian_hill(16, 16, height_m=250.0).requires_grad_(True)
        H0 = torch.tensor(1500.0, requires_grad=True)
        vg = torch.tensor(1.3, requires_grad=True)
        u = torch.full((1, 16, 16), 3.0, requires_grad=True)
        v = torch.zeros(1, 16, 16)
        u2, v2 = mass_project_mesh(u, v, ele, 100.0, n_layers=4, H0=H0, vgrowth=vg, iters=300)
        loss = (u2.square() + v2.square()).mean()
        loss.backward()
        assert ele.grad is not None and torch.isfinite(ele.grad).all()
        assert H0.grad is not None and torch.isfinite(H0.grad).all()
        assert vg.grad is not None and torch.isfinite(vg.grad).all()
        assert u.grad is not None and torch.isfinite(u.grad).all()


class TestMomentumInterface:
    """What the momentum rounds use: the returned column, the explicit column / vertical-velocity
    re-projection, and the advection step."""

    def _first(self):
        ele = _gaussian_hill(24, 24, height_m=350.0, sig_px=4.0)
        u = torch.full((2, 24, 24), 4.0)
        v = torch.full((2, 24, 24), 1.0)
        kw = dict(n_layers=6, H0=1200.0, alpha=0.5, iters=600, tol=1e-7)
        return ele, u, v, kw

    def test_column_outputs(self):
        ele, u, v, kw = self._first()
        u_s, v_s = mass_project_mesh(u, v, ele, 100.0, **kw)
        out = mass_project_mesh(u, v, ele, 100.0, return_column=True, **kw)
        u_c, v_c, u3, v3, z, lam, w = out
        assert torch.equal(u_c, u_s) and torch.equal(v_c, v_s)
        assert u3.shape == (2, 6, 24, 24) and z.shape == (2, 6, 24, 24) and w.shape == (2, 5, 24, 24)
        assert lam.shape == (2, 6, 24, 24) and not lam.requires_grad
        # the surface output is the column's bottom layer, and the layers sit above the terrain in order
        assert torch.equal(u3[:, 0], u_s) and torch.equal(v3[:, 0], v_s)
        assert bool((z[:, 0] > ele).all()) and bool((z[:, 1:] > z[:, :-1]).all())

    def test_u_col_needs_v_col(self):
        ele, u, v, kw = self._first()
        with pytest.raises(ValueError, match="u_col and v_col"):
            mass_project_mesh(u, v, ele, 100.0, u_col=torch.zeros(2, 6, 24, 24), **kw)

    def test_advect_step_uniform_flow_is_a_fixed_point(self):
        u = torch.full((1, 3, 16, 16), 4.0)
        v = torch.full((1, 3, 16, 16), -2.0)
        u2, v2 = advect_step(u, v, 100.0)
        assert torch.equal(u2, u) and torch.equal(v2, v)

    def test_advect_step_moves_a_bump_downstream(self):
        """Upwind advection of a speed bump in a westerly: the wind drops on the bump's upstream flank
        (where u increases downstream) and rises on its downstream flank."""
        xx = torch.arange(32.0)
        bump = torch.exp(-((xx - 16.0) ** 2) / (2 * 3.0**2)).view(1, 1, 32).expand(1, 32, 32)
        u = 5.0 + bump
        v = torch.zeros_like(u)
        u2, _ = advect_step(u, v, 100.0, c=0.5)
        du = (u2 - u)[0, 16]
        assert float(du[10:15].max()) < 0 and float(du[18:23].min()) > 0
        assert float(u2.max()) <= float(u.max()) + 1e-6  # monotone: no new maximum

    def test_advect_step_drag_removes_a_fixed_fraction(self):
        u = torch.full((1, 16, 16), 6.0)
        v = torch.zeros_like(u)
        u2, v2 = advect_step(u, v, 100.0, c=0.5, drag=torch.tensor(0.002))
        assert torch.allclose(u2, u * (1.0 - 0.5 * 100.0 * 0.002)) and float(v2.abs().max()) == 0.0
        # the decrement is capped below 1: an over-strength drag cannot reverse the wind
        u3, _ = advect_step(u, v, 100.0, c=0.5, drag=torch.tensor(1.0))
        assert torch.allclose(u3, u * 0.1)

    def test_advect_step_gradients_are_finite_at_zero_wind(self):
        u = torch.zeros(1, 12, 12, requires_grad=True)
        v = torch.zeros(1, 12, 12, requires_grad=True)
        u2, v2 = advect_step(u, v, 100.0, drag=torch.tensor(0.003))
        (u2.sum() + v2.sum()).backward()
        assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()


class TestPriorIntegration:
    def test_compute_wind_prior_runs_the_solve(self):
        from vernier.physics.prior import WindPriorConfig, compute_wind_prior

        torch.manual_seed(5)
        cfg = WindPriorConfig(proj3d_layers=4, proj3d_iters=150, H0=1500.0)
        u_lr = torch.randn(2, 1, 1, 5, 5) + 3.0
        v_lr = torch.randn(2, 1, 1, 5, 5)
        ele = _gaussian_hill(64, 64, height_m=300.0)
        u, v = compute_wind_prior(u_lr, v_lr, ele, hw=(64, 64), dx=100.0, cfg=cfg)
        assert u.shape[-2:] == (64, 64)
        assert torch.isfinite(u).all() and torch.isfinite(v).all()


class TestValidation:
    def test_rejects_bad_args(self):
        u = torch.zeros(1, 16, 16)
        ele = torch.zeros(16, 16)
        with pytest.raises(ValueError, match="n_layers"):
            mass_project_mesh(u, u, ele, 100.0, n_layers=1)
        with pytest.raises(ValueError, match="dx"):
            mass_project_mesh(u, u, ele, 0.0)
        with pytest.raises(ValueError, match="too small"):
            mass_project_mesh(torch.zeros(1, 4, 4), torch.zeros(1, 4, 4), torch.zeros(4, 4), 100.0)
