"""Tests for the TIER-3b 3-D terrain-following mass-consistent solve
(``vernier.physics.projection3d``): operator correctness (exact adjoints, SPD),
solver convergence, the physics it exists for (flow-around curl that grows as
alpha shrinks; flat-terrain reduction), and implicit-diff gradients."""

from __future__ import annotations

import pytest
import torch

from vernier.physics.projection3d import (
    _build_flux,
    _cg,
    _FastPoisson,
    _MassSolve3D,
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
    def test_same_solution_far_fewer_iterations(self, alpha):
        """Rough terrain (2.5 km relief over 6.4 km): fastpoisson reaches the SAME
        solution as Jacobi, in a small fraction of the iterations."""
        ele_px = (_rough_terrain(64, 2500.0) / 100.0).reshape(1, 1, 64, 64)
        flux, _D, _sig = _build_flux(ele_px, torch.full((1, 1, 1, 1), alpha), torch.as_tensor(22.7), 16, 1.3)
        b = flux.rhs(torch.full((1, 16, 64, 64), 5.0), torch.full((1, 16, 64, 64), 2.0))
        dj: dict = {}
        df: dict = {}
        lam_j = _cg(flux, b, 5000, 1e-6, diag=dj)
        lam_f = _cg(flux, b, 5000, 1e-6, diag=df, precond="fastpoisson")
        assert dj["cg_rel_res"] < 1e-6 and df["cg_rel_res"] < 1e-6
        assert float((lam_f - lam_j).norm() / lam_j.norm()) < 1e-4
        assert df["cg_iters"] * 4 < dj["cg_iters"], (df, dj)

    def test_gradcheck(self):
        """fp64 gradcheck through the implicit-diff solve with the fast-Poisson
        preconditioner on both the forward and the adjoint solve."""
        torch.manual_seed(6)
        h = w = 8
        L = 3
        ele = (_gaussian_hill(h, w, height_m=200.0, sig_px=2.5) / 100.0).double().reshape(1, 1, h, w)
        H0_px = torch.as_tensor(12.0, dtype=torch.float64)
        vg = torch.as_tensor(1.3, dtype=torch.float64)
        u0 = torch.randn(1, h, w, dtype=torch.float64, requires_grad=True)
        v0 = torch.randn(1, h, w, dtype=torch.float64, requires_grad=True)
        al = torch.tensor([[[[0.8]]]], dtype=torch.float64, requires_grad=True)

        def fn(uu, vv, aa):
            return _MassSolve3D.apply(uu, vv, None, ele, aa, H0_px, vg, L, 4000, 1e-12, None, None, "fastpoisson")

        assert torch.autograd.gradcheck(fn, (u0, v0, al), eps=1e-6, atol=1e-5, rtol=1e-4)

    def test_entry_point_and_spatial_alpha(self):
        """mass_project_mesh(precond='fastpoisson') matches the converged Jacobi field,
        including a spatially varying alpha (the preconditioner uses its tile mean)."""
        ele = _gaussian_hill(32, 32, height_m=600.0, sig_px=5.0)
        u = torch.full((1, 32, 32), 5.0)
        v = torch.full((1, 32, 32), -1.0)
        al = 0.3 + 0.5 * torch.rand(1, 1, 32, 32, generator=torch.Generator().manual_seed(7))
        uj, vj = mass_project_mesh(u, v, ele, 100.0, n_layers=8, H0=1500.0, alpha=al, iters=5000, tol=1e-6)
        uf, vf = mass_project_mesh(
            u, v, ele, 100.0, n_layers=8, H0=1500.0, alpha=al, iters=500, tol=1e-6, precond="fastpoisson"
        )
        assert float((uf - uj).abs().max()) < 1e-3 and float((vf - vj).abs().max()) < 1e-3

    def test_unknown_precond_rejected(self):
        flux, _D, _sig = _flux_for(_gaussian_hill(8, 8), L=3)
        with pytest.raises(ValueError, match="precond"):
            _cg(flux, torch.ones(1, 3, 8, 8), 5, 1e-4, precond="multigrid")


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
        """A full (H, W) alpha field runs and differs from the uniform solve —
        the capability the FFT modes structurally cannot support."""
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
        from vernier.physics.projection import central_divergence

        torch.manual_seed(6)
        ele = torch.zeros(32, 32)
        # smooth divergent field with zero mean-flow structure at the boundary frame
        xx = torch.linspace(-1, 1, 32)
        u = 4.0 + 0.8 * torch.sin(3.14159 * xx).view(1, 1, 32).expand(1, 32, 32).clone()
        v = 1.0 + 0.8 * torch.sin(3.14159 * xx).view(1, 32, 1).expand(1, 32, 32).clone()
        d0 = central_divergence(u, v, pad=False)[..., 4:-4, 4:-4].square().mean()
        u2, v2 = mass_project_mesh(u, v, ele, 100.0, n_layers=6, H0=1500.0, alpha=1.0, iters=800, tol=1e-7)
        d1 = central_divergence(u2, v2, pad=False)[..., 4:-4, 4:-4].square().mean()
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


class TestMoInit:
    def test_mo_init_changes_solution(self):
        """A sheared column (log-profile init) must change the surface adjustment
        over terrain with real roughness."""
        ele = _gaussian_hill(24, 24, height_m=350.0)
        u = torch.full((1, 24, 24), 5.0)
        v = torch.full((1, 24, 24), 1.0)
        z0 = torch.full((24, 24), 0.5)  # forest-ish roughness
        d = torch.full((24, 24), 5.0)
        u_uni, v_uni = mass_project_mesh(u, v, ele, 100.0, n_layers=6, iters=400)
        u_mo, v_mo = mass_project_mesh(u, v, ele, 100.0, n_layers=6, iters=400, mo_init=True, z0=z0, d=d)
        assert torch.isfinite(u_mo).all() and torch.isfinite(v_mo).all()
        assert float((u_mo - u_uni).abs().max()) > 1e-4

    def test_mo_init_effect_grows_with_roughness(self):
        """The log-profile shear (hence the mo_init deviation from the uniform
        column) grows with z0 — smooth surfaces shear little, forests a lot. (The
        z0 -> 0 flat-column limit is only approached LOGARITHMICALLY, so tiny-z0 is
        'small shear', never 'no shear' — same convention as the layers mode.)"""
        ele = _gaussian_hill(24, 24, height_m=300.0)
        u = torch.full((1, 24, 24), 4.0)
        v = torch.zeros(1, 24, 24)
        u_uni, _ = mass_project_mesh(u, v, ele, 100.0, n_layers=6, iters=500, tol=1e-7)
        diffs = []
        for z0v in (1e-6, 0.03, 0.5):
            u_mo, _ = mass_project_mesh(
                u, v, ele, 100.0, n_layers=6, iters=500, tol=1e-7, mo_init=True, z0=torch.full((24, 24), z0v)
            )
            diffs.append(float((u_mo - u_uni).abs().mean()))
        assert diffs[0] < diffs[1] < diffs[2]
        assert diffs[0] < 0.2  # near-smooth surface: bounded (log-slow limit, never zero)

    def test_mo_blend_endpoints(self):
        """blend=0 reproduces the uniform-column solve exactly; blend=1 matches the
        default mo_init path; intermediate dose is monotone between them."""
        ele = _gaussian_hill(24, 24, height_m=300.0)
        u = torch.full((1, 24, 24), 4.0)
        v = torch.zeros(1, 24, 24)
        z0 = torch.full((24, 24), 0.5)
        kw: dict = {"n_layers": 6, "iters": 500, "tol": 1e-7}
        u_uni, _ = mass_project_mesh(u, v, ele, 100.0, **kw)
        u_b0, _ = mass_project_mesh(u, v, ele, 100.0, mo_init=True, z0=z0, mo_blend=0.0, **kw)
        u_b1, _ = mass_project_mesh(u, v, ele, 100.0, mo_init=True, z0=z0, mo_blend=1.0, **kw)
        u_full, _ = mass_project_mesh(u, v, ele, 100.0, mo_init=True, z0=z0, **kw)
        u_half, _ = mass_project_mesh(u, v, ele, 100.0, mo_init=True, z0=z0, mo_blend=0.5, **kw)
        assert torch.allclose(u_b0, u_uni, atol=1e-4)
        assert torch.allclose(u_b1, u_full, atol=1e-6)
        d_half = float((u_half - u_uni).abs().mean())
        d_full = float((u_b1 - u_uni).abs().mean())
        assert 0.0 < d_half < d_full

    def test_veer_changes_solution_and_adds_curl(self):
        """A veering column (upper wind rotated vs surface wind) must change the
        surface adjustment and increase its curl vs the unidirectional column —
        the WindNinja wxModel-initialization physics."""
        import math as _m

        ele = _gaussian_hill(32, 32, height_m=350.0, sig_px=6.0)
        u = torch.full((1, 32, 32), 5.0)
        v = torch.zeros(1, 32, 32)
        z0 = torch.full((32, 32), 0.2)
        # upper wind: same log-law-consistent magnitude, rotated 40 degrees
        ang = _m.radians(40.0)
        spd80 = 5.0 * 1.6  # roughly log-law growth to 80 m
        u80 = torch.full((1, 32, 32), spd80 * _m.cos(ang))
        v80 = torch.full((1, 32, 32), spd80 * _m.sin(ang))
        kw: dict = {"n_layers": 8, "iters": 500, "tol": 1e-7, "mo_init": True, "z0": z0}
        u_st, v_st = mass_project_mesh(u, v, ele, 100.0, **kw)
        u_ve, v_ve = mass_project_mesh(u, v, ele, 100.0, u_up=u80, v_up=v80, z_up=80.0, **kw)
        assert torch.isfinite(u_ve).all() and torch.isfinite(v_ve).all()
        assert float((u_ve - u_st).abs().max()) > 1e-4
        assert _curl_mag(u_ve, v_ve) > _curl_mag(u_st, v_st)

    def test_veer_consistent_upper_wind_reduces_to_mo(self):
        """If the upper wind IS the neutral log-law extrapolation of the surface
        wind (same direction, p(z_up) magnitude), the veer path must reproduce the
        plain mo_init column (continuity of the piecewise construction)."""
        ele = _gaussian_hill(24, 24, height_m=300.0)
        u = torch.full((1, 24, 24), 4.0)
        v = torch.full((1, 24, 24), 1.5)
        z0v, z_ref, z_up = 0.2, 10.0, 80.0
        z0 = torch.full((24, 24), z0v)
        import math as _m

        p_zup = _m.log((z_up + z0v) / z0v) / _m.log((z_ref + z0v) / z0v)
        kw: dict = {"n_layers": 8, "iters": 500, "tol": 1e-7, "mo_init": True, "z0": z0}
        u_st, v_st = mass_project_mesh(u, v, ele, 100.0, **kw)
        u_ve, v_ve = mass_project_mesh(u, v, ele, 100.0, u_up=u * p_zup, v_up=v * p_zup, z_up=z_up, **kw)
        # mid-band uses linear-in-log interpolation vs the log law itself — close, not exact
        assert float((u_ve - u_st).abs().max()) < 0.15
        assert float((v_ve - v_st).abs().max()) < 0.15

    def test_mo_stab_k_bends_dose_by_stability(self):
        """Stable dtemp (<0) must shear more than unstable (>0), with the neutral
        dose in between; dtemp=None or k=0 is byte-identical to the plain path."""
        ele = _gaussian_hill(24, 24, height_m=300.0)
        u = torch.full((1, 24, 24), 4.0)
        v = torch.zeros(1, 24, 24)
        z0 = torch.full((24, 24), 0.3)
        kw: dict = {"n_layers": 6, "iters": 400, "mo_init": True, "z0": z0, "mo_blend": 0.5}
        u_neu, _ = mass_project_mesh(u, v, ele, 100.0, **kw)
        u_k0, _ = mass_project_mesh(u, v, ele, 100.0, mo_stab_k=0.0, dtemp=torch.full((1, 24, 24), -4.0), **kw)
        assert torch.allclose(u_k0, u_neu, atol=1e-6)  # k=0 byte-identical
        u_uni, _ = mass_project_mesh(u, v, ele, 100.0, mo_blend=0.0, n_layers=6, iters=400, mo_init=True, z0=z0)
        d_stab = mass_project_mesh(u, v, ele, 100.0, mo_stab_k=0.6, dtemp=torch.full((1, 24, 24), -4.0), **kw)[0]
        d_unst = mass_project_mesh(u, v, ele, 100.0, mo_stab_k=0.6, dtemp=torch.full((1, 24, 24), +4.0), **kw)[0]
        dev_stab = float((d_stab - u_uni).abs().mean())
        dev_neu = float((u_neu - u_uni).abs().mean())
        dev_unst = float((d_unst - u_uni).abs().mean())
        assert dev_stab > dev_neu > dev_unst

    def test_mo_init_requires_z0(self):
        u = torch.zeros(1, 16, 16)
        with pytest.raises(ValueError, match="z0"):
            mass_project_mesh(u, u, torch.zeros(16, 16), 100.0, n_layers=4, mo_init=True)

    def test_mo_init_grads_flow(self):
        ele = _gaussian_hill(16, 16, height_m=250.0)
        z0 = torch.full((16, 16), 0.3)
        u = torch.full((1, 16, 16), 3.0, requires_grad=True)
        v = torch.zeros(1, 16, 16)
        u2, v2 = mass_project_mesh(u, v, ele, 100.0, n_layers=4, iters=300, mo_init=True, z0=z0)
        (u2.square().mean() + v2.square().mean()).backward()
        assert u.grad is not None and torch.isfinite(u.grad).all()


class TestPriorIntegration:
    def test_compute_wind_prior_mesh_mode(self):
        """projection='mesh' dispatches end-to-end through compute_wind_prior."""
        from vernier.physics.prior import WindPriorConfig, compute_wind_prior

        torch.manual_seed(5)
        cfg = WindPriorConfig(projection="mesh", proj3d_layers=4, proj3d_iters=150, H0=1500.0)
        u_lr = torch.randn(2, 1, 1, 5, 5) + 3.0
        v_lr = torch.randn(2, 1, 1, 5, 5)
        ele = _gaussian_hill(64, 64, height_m=300.0)
        z0 = torch.full((64, 64), 0.1)
        d = torch.zeros(64, 64)
        z0c = torch.full((64, 64), 0.1)
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(64, 64), dx=100.0, cfg=cfg)
        assert u.shape[-2:] == (64, 64)
        assert torch.isfinite(u).all() and torch.isfinite(v).all()

    def test_config_validates_mesh(self):
        from vernier.physics.prior import WindPriorConfig

        WindPriorConfig(projection="mesh", proj3d_layers=4)  # OK
        with pytest.raises(ValueError, match="mesh"):
            WindPriorConfig(projection="mesh", proj3d_layers=1)
        with pytest.raises(ValueError, match="double-counts"):
            WindPriorConfig(projection="mesh", proj3d_layers=4, div_source_c=0.003)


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
