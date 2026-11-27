"""Unit tests for vernier.physics — pure torch, no data, no torchvision.

Layout follows the module split; the composed-prior test doubles as the
regression fixture (frozen golden statistics) guarding future refactors.
"""

from __future__ import annotations

import math

import pytest
import torch

from vernier.physics import (
    WindPriorConfig,
    central_divergence,
    coarse_z0_logmean,
    compute_wind_prior,
    cos_solar_zenith,
    diurnal_slope_wind,
    jackson_hunt_perturbation,
    log_profile_ratio,
    mass_project,
    mass_project_layers,
    nlcd_to_z0_d,
    stability_factor,
)

torch.manual_seed(0)


# --------------------------------------------------------------------------- roughness
class TestRoughness:
    def test_identity_when_z0_matches(self):
        z0 = torch.full((1, 1, 8, 8), 0.03)
        d = torch.zeros_like(z0)
        r = log_profile_ratio(z0, d, z0)
        assert torch.allclose(r, torch.ones_like(r), atol=1e-6)

    def test_rougher_fine_slows_smoother_speeds(self):
        z0c = torch.full((4, 4), 0.03)
        d = torch.zeros(4, 4)
        r_forest = log_profile_ratio(torch.full((4, 4), 1.0), torch.full((4, 4), 10.0), z0c)
        r_water = log_profile_ratio(torch.full((4, 4), 0.0002), d, z0c)
        assert (r_forest < 1.0).all()
        assert (r_water > 1.0).all()
        # monotone: grass -> brush -> trees strictly slower over the same aggregate
        r_grass = log_profile_ratio(torch.full((4, 4), 0.01), d, z0c)
        r_brush = log_profile_ratio(torch.full((4, 4), 0.43), d, z0c)
        assert (r_grass > r_brush).all() and (r_brush > r_forest).all()

    def test_coarse_d_opt_in_homogeneous_canopy(self):
        # A HOMOGENEOUS forest tile (z0 == z0_coarse == 1, d = 10): the coarse aggregate carries
        # z0 but not the displacement, so the default (OFF) path returns ~1.0234 (a spurious
        # speed-up), while the opt-in coarse_d path re-descends both profiles from h_b - d and
        # returns EXACTLY 1.0. OFF must stay byte-identical (guards the pinned prior baseline).
        z0 = torch.full((2, 2), 1.0)
        d = torch.full((2, 2), 10.0)
        z0c = torch.full((2, 2), 1.0)
        off = log_profile_ratio(z0, d, z0c)  # default coarse_d=False
        assert torch.allclose(off, torch.full_like(off, 1.0234145), atol=1e-6)
        assert torch.equal(off, log_profile_ratio(z0, d, z0c, coarse_d=False))  # explicit-False identical
        on = log_profile_ratio(z0, d, z0c, coarse_d=True)
        assert torch.allclose(on, torch.ones_like(on), atol=1e-6)

    def test_canopy_clamp_is_finite(self):
        # displacement above z_out: 10 m output height inside a 20 m-displacement canopy
        r = log_profile_ratio(torch.full((2, 2), 1.0), torch.full((2, 2), 20.0), torch.full((2, 2), 0.03))
        assert torch.isfinite(r).all() and (r > 0).all()

    def test_nlcd_lut_and_logmean(self):
        codes = torch.tensor([[11, 41], [71, 52]])
        z0, d = nlcd_to_z0_d(codes)
        assert z0[0, 0] == pytest.approx(2e-4) and z0[0, 1] == pytest.approx(1.0)
        assert d[0, 1] == pytest.approx(10.0) and d[1, 0] == pytest.approx(0.0)
        # log-mean over a homogeneous block is the block value; heterogeneous is the geometric mean
        z0map = torch.tensor([[0.01, 1.0], [0.01, 1.0]]).repeat(2, 2)  # 4x4, columns alternate by 2-blocks
        agg = coarse_z0_logmean(z0map, block=4)
        assert torch.allclose(agg, torch.full_like(agg, math.sqrt(0.01 * 1.0)), rtol=1e-4)

    def test_broadcast_shapes(self):
        r = log_profile_ratio(torch.rand(2, 1, 1, 8, 8) + 0.01, torch.zeros(2, 1, 1, 8, 8), torch.full((8, 8), 0.05))
        assert r.shape == (2, 1, 1, 8, 8)

    def test_stability_factor_sign_and_neutral(self):
        dtemp = torch.tensor([-6.0, 0.0, 6.0])  # stable / neutral / unstable
        stab = stability_factor(dtemp, stab_k=0.5)
        assert stab[0] > 1.0  # stable (surface cooler) -> amplify shear
        assert stab[1] == pytest.approx(1.0)  # neutral -> exactly 1
        assert stab[2] < 1.0  # unstable (surface warmer) -> damp shear
        # bounded to 1 +/- stab_k and monotone in -dtemp
        assert (stab >= 0.5).all() and (stab <= 1.5).all()
        assert stab[0] > stab[1] > stab[2]


# --------------------------------------------------------------------------- projection
class TestMassProjection:
    def _smooth_field(self, n=96, scale=6):
        f = torch.randn(1, n // scale, n // scale)
        return torch.nn.functional.interpolate(f.unsqueeze(1), size=(n, n), mode="bicubic", align_corners=False)[:, 0]

    def test_divergence_reduced_and_curl_preserved(self):
        u, v = self._smooth_field(), self._smooth_field()
        up, vp = mass_project(u, v)
        div0 = central_divergence(u, v, pad=False)
        div1 = central_divergence(up, vp, pad=False)
        # smooth (non-checkerboard) divergence must collapse by orders of magnitude
        assert div1.square().mean() < 1e-4 * div0.square().mean()

        # curl untouched (the correction is a gradient field) — compare interiors
        def curl(a, b):
            from vernier.physics.projection import _central_dx, _central_dy

            return (_central_dx(b) - _central_dy(a))[..., 4:-4, 4:-4]

        assert torch.allclose(curl(u, v), curl(up, vp), atol=5e-3, rtol=0)

    def test_idempotent_and_energy_nonincreasing(self):
        u, v = self._smooth_field(), self._smooth_field()
        u1, v1 = mass_project(u, v)
        u2, v2 = mass_project(u1, v1)
        assert (u2 - u1).abs().max() < 5e-3 and (v2 - v1).abs().max() < 5e-3
        assert u1.square().sum() + v1.square().sum() <= u.square().sum() + v.square().sum() + 1e-4

    def test_weighted_mode_reduces_weighted_divergence(self):
        u, v = self._smooth_field(), self._smooth_field()
        w = 1.0 + torch.linspace(0, 1, 96).view(-1, 1).expand(96, 96)
        up, vp = mass_project(u, v, weight=w)
        d0 = central_divergence(w * u, w * v, pad=False).square().mean()
        d1 = central_divergence(w * up, w * vp, pad=False).square().mean()
        assert d1 < 1e-3 * d0

    def test_gradients_flow(self):
        u = self._smooth_field().requires_grad_(True)
        v = self._smooth_field().requires_grad_(True)
        up, vp = mass_project(u, v)
        (up.square().mean() + vp.square().mean()).backward()
        assert u.grad is not None and torch.isfinite(u.grad).all()

    def test_div_source_none_matches_zero_target(self):
        # backward-compat: default (None) == projecting onto div = 0.
        u, v = self._smooth_field(), self._smooth_field()
        a0, b0 = mass_project(u, v)
        a1, b1 = mass_project(u, v, div_source=torch.zeros_like(u))
        assert (a0 - a1).abs().max() < 1e-5 and (b0 - b1).abs().max() < 1e-5

    def test_prescribed_divergence_reproduced_at_interior(self):
        # the projected field's central-difference divergence must equal the prescribed
        # source S at interior pixels (away from the mirror seams), up to the null modes
        # the operator cannot set (DC + Nyquist checkerboard) — so compare zero-mean
        # fluctuations of a SMOOTH target (negligible checkerboard content).
        u, v = self._smooth_field(), self._smooth_field()
        s = self._smooth_field()
        up, vp = mass_project(u, v, div_source=s)
        d = central_divergence(up, vp, pad=False)
        si = s[..., 1:-1, 1:-1]
        d = d - d.mean(dim=(-2, -1), keepdim=True)
        si = si - si.mean(dim=(-2, -1), keepdim=True)
        assert (d - si).square().mean() < 1e-4 * si.square().mean()

    def test_div_source_preserves_curl(self):
        # q' = q - grad(phi) is still a gradient correction, so curl is untouched even
        # with a non-zero target divergence.
        from vernier.physics.projection import _central_dx, _central_dy

        u, v = self._smooth_field(), self._smooth_field()
        up, vp = mass_project(u, v, div_source=self._smooth_field())

        def curl(a, b):
            return (_central_dx(b) - _central_dy(a))[..., 4:-4, 4:-4]

        assert torch.allclose(curl(u, v), curl(up, vp), atol=5e-3, rtol=0)

    def test_folds_leading_dims(self):
        u = torch.randn(2, 1, 3, 64, 64)
        up, vp = mass_project(u, torch.randn_like(u))
        assert up.shape == u.shape and vp.shape == u.shape


# --------------------------------------------------------------------------- layered projection
class TestMassProjectionLayers:
    """TIER-2 multi-layer solve (``mass_project_layers``): flow-around vs
    flow-over via alpha. The limits pin the physics — flat terrain degenerates
    to the 2-D unit projection (vertical escape needs vertical structure),
    alpha -> inf kills the deflection curl, alpha -> 0 maximizes it."""

    DX = 100.0

    def _smooth_field(self, n=96, scale=6):
        f = torch.randn(1, n // scale, n // scale)
        return torch.nn.functional.interpolate(f.unsqueeze(1), size=(n, n), mode="bicubic", align_corners=False)[:, 0]

    def _hill(self, n=96, h0=300.0, sigma_px=10.0):
        y, x = torch.meshgrid(
            torch.arange(n, dtype=torch.float32) - n / 2,
            torch.arange(n, dtype=torch.float32) - n / 2,
            indexing="ij",
        )
        return h0 * torch.exp(-(x.square() + y.square()) / (2 * sigma_px**2))

    @staticmethod
    def _curl_energy(u, v):
        from vernier.physics.projection import _central_dx, _central_dy

        return float((_central_dx(v) - _central_dy(u))[..., 4:-4, 4:-4].square().sum())

    def test_large_alpha_flat_terrain_passthrough(self):
        # neutral sanity: over flat terrain a div-free field with alpha huge (vertical
        # escape free) must pass through nearly unchanged — nothing to adjust.
        u, v = mass_project(self._smooth_field(), self._smooth_field())  # div-free input
        up, vp = mass_project_layers(u, v, torch.zeros(96, 96), self.DX, n_layers=3, H0=1500.0, alpha=1e4)
        assert (up - u).abs().max() < 1e-4 and (vp - v).abs().max() < 1e-4

    def test_flat_terrain_reduces_to_unit_projection(self):
        # Flat terrain: the forcing is layer-independent and the bottom BC vanishes, so
        # the exact solution is vertically constant and EQUALS the 2-D unit projection
        # for every alpha (vertical escape needs vertical structure to escape into).
        # NEAR-identity, not bit-exact: the layered path divides in the DCT eigenbasis
        # while mass_project divides by the symbol directly — same value in exact
        # arithmetic, different fp rounding.
        u, v = self._smooth_field(), self._smooth_field()
        u2, v2 = mass_project(u, v)
        for alpha in (0.1, 1.0, 10.0):
            up, vp = mass_project_layers(u, v, torch.zeros(96, 96), self.DX, n_layers=3, H0=1500.0, alpha=alpha)
            assert (up - u2).abs().max() < 1e-4 and (vp - v2).abs().max() < 1e-4

    def test_flow_around_curl_at_small_alpha(self):
        # THE tier-2 signature: uniform wind over an isolated hill has zero curl, and
        # every 2-D projection keeps it zero (gradient correction). Blocked flow
        # (alpha -> 0) must deflect around the flanks — nonzero terrain-channeled
        # curl, dying off again as alpha -> inf (flow-over).
        n = 96
        u = torch.full((1, n, n), 8.0)
        v = torch.zeros_like(u)
        hill = self._hill(n)
        ub, vb = mass_project(u, v)  # unit-projection baseline: curl-free
        e_base = self._curl_energy(ub, vb)
        ua, va = mass_project_layers(u, v, hill, self.DX, n_layers=3, H0=1500.0, alpha=0.05)
        e_around = self._curl_energy(ua, va)
        uo, vo = mass_project_layers(u, v, hill, self.DX, n_layers=3, H0=1500.0, alpha=100.0)
        e_over = self._curl_energy(uo, vo)
        assert e_around > 0.1  # absolute floor: real deflection, not fp dust
        assert e_around > 100.0 * max(e_base, 1e-8)
        assert e_around > 100.0 * max(e_over, 1e-8)  # curl is the flow-AROUND signature

    def test_surface_divergence_reduced(self):
        # mass consistency doing work: the surface layer's interior divergence must
        # collapse vs the input (the residual is the terrain-forced part the bottom
        # BC legitimately injects, far smaller than random smooth-field divergence).
        u, v = self._smooth_field(), self._smooth_field()
        up, vp = mass_project_layers(u, v, self._hill(), self.DX, n_layers=3, H0=1500.0, alpha=1.0)
        d0 = central_divergence(u, v, pad=False).square().mean()
        d1 = central_divergence(up, vp, pad=False).square().mean()
        assert d1 < 0.05 * d0

    def test_x_flip_equivariance(self):
        u, v = self._smooth_field(), self._smooth_field()
        hill = self._hill() + 30.0 * self._smooth_field()[0]  # break the symmetry
        up, vp = mass_project_layers(u, v, hill, self.DX, n_layers=3, H0=1500.0, alpha=0.3)
        uf, vf = mass_project_layers(-u.flip(-1), v.flip(-1), hill.flip(-1), self.DX, n_layers=3, H0=1500.0, alpha=0.3)
        assert torch.allclose(uf, -up.flip(-1), atol=1e-4)
        assert torch.allclose(vf, vp.flip(-1), atol=1e-4)

    def test_fp16_upcast(self):
        u, v = self._smooth_field(), self._smooth_field()
        hill = self._hill()
        up, vp = mass_project_layers(u, v, hill, self.DX, n_layers=3, H0=1500.0, alpha=1.0)
        uh, vh = mass_project_layers(u.half(), v.half(), hill.half(), self.DX, n_layers=3, H0=1500.0, alpha=1.0)
        assert uh.dtype == torch.float16 and vh.dtype == torch.float16
        assert torch.isfinite(uh).all() and torch.isfinite(vh).all()
        assert (uh.float() - up).abs().max() < 0.05 and (vh.float() - vp).abs().max() < 0.05

    def test_single_layer_and_leading_dims(self):
        # L=1 is the degenerate no-curl column (metric term off); leading dims fold.
        u = torch.randn(2, 1, 3, 64, 64)
        up, vp = mass_project_layers(u, torch.randn_like(u), self._hill(64), self.DX, n_layers=1, H0=1500.0, alpha=1.0)
        assert up.shape == u.shape and vp.shape == u.shape and torch.isfinite(up).all()

    def test_gradients_flow(self):
        u = self._smooth_field().requires_grad_(True)
        v = self._smooth_field().requires_grad_(True)
        alpha = torch.tensor(0.5, requires_grad=True)
        H0 = torch.tensor(1500.0, requires_grad=True)
        up, vp = mass_project_layers(u, v, self._hill(), self.DX, n_layers=3, H0=H0, alpha=alpha)
        (up.square().mean() + vp.square().mean()).backward()
        for g in (u.grad, v.grad, alpha.grad, H0.grad):
            assert g is not None and torch.isfinite(g).all()

    def test_per_sample_alpha_matches_loop(self):
        # TIER-3a: a (B,1,1,1) per-sample alpha must equal looping the solve per sample with
        # each scalar alpha — the DCT vertical diagonalization is per-sample-valid, so the
        # batch axis carries the ONLY variation (constant alpha within a sample).
        torch.manual_seed(1)
        b = 3
        u = torch.stack([self._smooth_field(64)[0] for _ in range(b)])  # (B, 64, 64)
        v = torch.stack([self._smooth_field(64)[0] for _ in range(b)])
        hill = self._hill(64)
        alphas = torch.tensor([0.1, 0.7, 3.0])
        ub, vb = mass_project_layers(u, v, hill, self.DX, n_layers=3, H0=1500.0, alpha=alphas.view(b, 1, 1, 1))
        for i in range(b):
            ui, vi = mass_project_layers(u[i], v[i], hill, self.DX, n_layers=3, H0=1500.0, alpha=float(alphas[i]))
            assert torch.allclose(ub[i], ui, atol=1e-5) and torch.allclose(vb[i], vi, atol=1e-5)

    def test_per_sample_alpha_fp16_and_grad(self):
        # per-sample alpha is fp16-safe and gradients flow through the alpha tensor
        # (calibration differentiates stab_alpha_k); different alpha -> different field.
        u = torch.cat([self._smooth_field(), self._smooth_field()], 0)  # (2, 96, 96)
        v = torch.cat([self._smooth_field(), self._smooth_field()], 0)
        hill = self._hill()
        alpha = torch.tensor([0.2, 2.0], requires_grad=True)
        up, vp = mass_project_layers(u, v, hill, self.DX, n_layers=3, H0=1500.0, alpha=alpha.view(2, 1, 1, 1))
        (up.square().mean() + vp.square().mean()).backward()
        assert alpha.grad is not None and torch.isfinite(alpha.grad).all()
        assert not torch.allclose(up[0], up[1])  # per-sample alpha actually bends the solve
        uh, vh = mass_project_layers(
            u.half(),
            v.half(),
            hill.half(),
            self.DX,
            n_layers=3,
            H0=1500.0,
            alpha=torch.tensor([0.2, 2.0]).view(2, 1, 1, 1),
        )
        assert uh.dtype == torch.float16 and torch.isfinite(uh).all() and torch.isfinite(vh).all()

    def test_per_sample_alpha_numel_mismatch_raises(self):
        # a per-sample alpha whose element count != folded batch is a wiring bug — reject it.
        u, v = self._smooth_field(), self._smooth_field()  # N = 1
        with pytest.raises(ValueError, match="per-sample alpha"):
            mass_project_layers(
                u, v, self._hill(), self.DX, n_layers=3, H0=1500.0, alpha=torch.tensor([0.1, 0.2]).view(2, 1, 1, 1)
            )

    # ---- TIER-2 extensions: stretched geometric layers + MO log-profile init ----

    def test_neutral_defaults_byte_identical(self):
        # THE neutral contract: proj3d_vgrowth=1.0 + mo_init off must be BYTE-IDENTICAL
        # (torch.equal) to the base uniform-column DCT solve for BOTH extensions off,
        # incl. per-sample alpha — the enrichments are pure opt-ins.
        u, v = self._smooth_field(), self._smooth_field()
        hill = self._hill()
        for alpha in (0.3, torch.tensor([1.0]).view(1, 1, 1, 1)):
            ub, vb = mass_project_layers(u, v, hill, self.DX, n_layers=3, H0=1500.0, alpha=alpha)
            ue, ve = mass_project_layers(
                u, v, hill, self.DX, n_layers=3, H0=1500.0, alpha=alpha, vgrowth=1.0, mo_init=False
            )
            assert torch.equal(ub, ue) and torch.equal(vb, ve)

    def test_stretched_layers_solve(self):
        # Extension 2, the core numerics: vgrowth=1.3 with L=16 runs finite, is
        # mass-consistent (surface-layer interior divergence collapses vs input),
        # flip-equivariant, fp16-safe, and grads flow through alpha AND vgrowth.
        u, v = self._smooth_field(), self._smooth_field()
        hill = self._hill()
        up, vp = mass_project_layers(u, v, hill, self.DX, n_layers=16, H0=1500.0, alpha=1.0, vgrowth=1.3)
        assert torch.isfinite(up).all() and torch.isfinite(vp).all()
        d0 = central_divergence(u, v, pad=False).square().mean()
        d1 = central_divergence(up, vp, pad=False).square().mean()
        assert d1 < 0.05 * d0  # mass consistency: divergence collapses
        # flip-equivariance (u odd across x seam, v even), asymmetric terrain
        hill_a = self._hill() + 30.0 * self._smooth_field()[0]
        ua, va = mass_project_layers(u, v, hill_a, self.DX, n_layers=16, H0=1500.0, alpha=1.0, vgrowth=1.3)
        uf, vf = mass_project_layers(
            -u.flip(-1), v.flip(-1), hill_a.flip(-1), self.DX, n_layers=16, H0=1500.0, alpha=1.0, vgrowth=1.3
        )
        assert torch.allclose(uf, -ua.flip(-1), atol=1e-4) and torch.allclose(vf, va.flip(-1), atol=1e-4)
        # fp16-safe (upcast internally, fp16 out, close to fp32)
        uh, vh = mass_project_layers(
            u.half(), v.half(), hill.half(), self.DX, n_layers=16, H0=1500.0, alpha=1.0, vgrowth=1.3
        )
        assert uh.dtype == torch.float16 and torch.isfinite(uh).all() and torch.isfinite(vh).all()
        assert (uh.float() - up).abs().max() < 0.05
        # gradients through alpha AND vgrowth (eigh backward)
        ug = self._smooth_field().requires_grad_(True)
        vg = self._smooth_field().requires_grad_(True)
        a = torch.tensor(0.7, requires_grad=True)
        g = torch.tensor(1.3, requires_grad=True)
        uo, vo = mass_project_layers(ug, vg, hill, self.DX, n_layers=16, H0=1500.0, alpha=a, vgrowth=g)
        (uo.square().mean() + vo.square().mean()).backward()
        for gr in (ug.grad, vg.grad, a.grad, g.grad):
            assert gr is not None and torch.isfinite(gr).all()
        assert a.grad is not None and g.grad is not None
        assert a.grad.abs() > 0 and g.grad.abs() > 0  # both dials actually bend the solve

    def test_uniform_eig_path_matches_dct(self):
        # Extension 2 correctness: forcing the generalized-eigenbasis (variable-dz)
        # path on UNIFORM layers (vgrowth=1) must reproduce the analytic DCT solve
        # to ~1e-5 — proves the generalization is correct.
        u, v = self._smooth_field(), self._smooth_field()
        hill = self._hill()
        for L in (3, 8, 16):
            for alpha in (0.1, 1.0, 10.0):
                ud, vd = mass_project_layers(u, v, hill, self.DX, n_layers=L, H0=1500.0, alpha=alpha)
                ue, ve = mass_project_layers(u, v, hill, self.DX, n_layers=L, H0=1500.0, alpha=alpha, _force_eig=True)
                assert (ud - ue).abs().max() < 1e-5 and (vd - ve).abs().max() < 1e-5

    def test_eig_null_mode_dropped_at_large_alpha(self):
        # The generalized-eigenbasis null mode (mu_base[0] == 0 in exact arithmetic) is forced
        # to exactly 0 so the shared absolute `den < -1e-12` guard cannot leak it. Without that,
        # at the alpha clamp max (50) the fp64 eigh roundoff on mu_base[0] (~1e-15), amplified by
        # alpha^2 (x2500), drifts past the guard at the k=0 wavenumber and leaks ~1e-3 m/s (and
        # can blow up ~1e11). The analytic DCT path has mu[0] == 0 exactly, so the eig path must
        # still match it TIGHTLY at large alpha — over a TILTED terrain (nonzero mean u.grad h,
        # so the null mode's rhs coefficient is nonzero and the leak is exercised).
        torch.manual_seed(2)
        n = 16
        u = torch.randn(1, n, n) * 4.0
        v = torch.randn(1, n, n) * 4.0
        yy, xx = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
        hill = (300.0 * torch.sin(xx / 2.5) + 80.0 * yy).view(1, n, n)  # tilt -> Wb DC != 0
        for L in (16, 24, 32):
            ud, vd = mass_project_layers(u, v, hill, self.DX, n_layers=L, H0=1500.0, alpha=50.0)
            ue, ve = mass_project_layers(u, v, hill, self.DX, n_layers=L, H0=1500.0, alpha=50.0, _force_eig=True)
            assert (ud - ue).abs().max() < 1e-4, f"eig null-mode leak at L={L}, alpha=50"
            assert (vd - ve).abs().max() < 1e-4, f"eig null-mode leak at L={L}, alpha=50"
        # pinned regime (alpha=1): the drop is sub-noise — eig still matches DCT to ~1e-5.
        ud, vd = mass_project_layers(u, v, hill, self.DX, n_layers=24, H0=1500.0, alpha=1.0)
        ue, ve = mass_project_layers(u, v, hill, self.DX, n_layers=24, H0=1500.0, alpha=1.0, _force_eig=True)
        assert (ud - ue).abs().max() < 1e-5 and (vd - ve).abs().max() < 1e-5

    def test_mo_log_profile_init(self):
        from vernier.physics.projection import _mo_profile_factors

        # (a) height-INCREASING wind column: log-profile factors grow with layer height,
        # equal 1 exactly at the reference height (input wind unchanged at z_ref).
        z_centers = torch.tensor([5.0, 50.0, 200.0, 800.0])
        z0 = torch.full((8, 8), 0.1)
        d = torch.zeros(8, 8)
        p = _mo_profile_factors(z_centers, z0, d, z_ref=10.0)  # (L, 8, 8)
        col = p.reshape(4, -1).mean(-1)
        assert torch.all(col[1:] > col[:-1])  # monotone increasing with height
        p_ref = _mo_profile_factors(torch.tensor([10.0]), z0, d, z_ref=10.0)
        assert torch.allclose(p_ref, torch.ones_like(p_ref), atol=1e-5)  # ==1 at z_ref

        # (b) FLATTENS toward the uniform column as z0 -> 0 (the neutral reduction): the
        # log-profile deviation from 1 shrinks monotonically with smaller z0.
        def dev(z0v):
            return (_mo_profile_factors(z_centers, torch.full((8, 8), z0v), d, z_ref=10.0) - 1.0).abs().max()

        assert dev(1e-6) < dev(1e-2) < dev(1.0)
        # end-to-end: a flatter profile (smaller z0) lands CLOSER to the uniform-column
        # solve, and a real log profile actually moves the field off it.
        u, v = self._smooth_field(), self._smooth_field()
        hill = self._hill()
        d0 = torch.zeros(96, 96)
        base_u, _ = mass_project_layers(u, v, hill, self.DX, n_layers=8, H0=1500.0, alpha=1.0)
        flat_u, _ = mass_project_layers(
            u, v, hill, self.DX, n_layers=8, H0=1500.0, alpha=1.0, mo_init=True, z0=torch.full((96, 96), 1e-6), d=d0
        )
        rough_u, _ = mass_project_layers(
            u, v, hill, self.DX, n_layers=8, H0=1500.0, alpha=1.0, mo_init=True, z0=torch.full((96, 96), 0.5), d=d0
        )
        assert torch.isfinite(flat_u).all() and torch.isfinite(rough_u).all()
        assert (flat_u - base_u).abs().max() < (rough_u - base_u).abs().max()  # flatter -> closer to uniform
        assert (rough_u - base_u).abs().max() > 1e-3  # a real log profile changes the source

    def test_mo_init_no_overamplification_with_displacement(self):
        # REGRESSION (MO-init over-amplification): with a FOREST displacement d >= z_ref
        # (d = 10 m = z_out, the real NLCD forest regime), the reference height must be
        # treated as ALREADY above the zero-plane. The buggy naive z_ref - d form collapsed
        # the reference denominator to ~ln(2), spiking above-canopy factors to ~10x, so the
        # divergence source over-amplified and the surface field blew up ~2.4x in amplitude
        # / ~30x in fine-scale gradient energy. Guard both: mo_init=True must leave the
        # SURFACE output close to mo_init=False in amplitude and NOT explode its gradients.
        from vernier.physics.projection import _central_dx, _central_dy, _mo_profile_factors

        # the profile factors themselves stay a bounded log ratio (~<=4, not ~10) for a
        # forest column with d = z_ref, and equal 1 at the reference (z_ref ABOVE the
        # zero-plane, i.e. AGL height d + z_ref) -- the surface-anchoring invariant.
        z_col = torch.tensor([3.4, 21.6, 104.0, 590.0, 1324.0])
        p_forest = _mo_profile_factors(z_col, torch.tensor(1.0), torch.tensor(10.0), z_ref=10.0)
        assert p_forest.max() < 4.0  # bounded log profile, NOT the ~10x spike
        p_at_ref = _mo_profile_factors(torch.tensor([20.0]), torch.tensor(1.0), torch.tensor(10.0), z_ref=10.0)
        assert torch.allclose(p_at_ref, torch.ones_like(p_at_ref), atol=1e-5)  # ==1 at d + z_ref

        # end-to-end, the diagnostic config (16 stretched layers, vgrowth=1.3) over terrain
        # with a forest PATCH (z0=1, d=10 = z_ref) in an open background -- the config whose
        # observed S-ratio exploded to 7-10 and station skill collapsed to -7 in the field.
        torch.manual_seed(0)  # deterministic: the ratios must not depend on test ordering
        u, v = self._smooth_field(), self._smooth_field()
        hill = self._hill()
        n = u.shape[-1]
        z0 = torch.full((n, n), 0.03)
        z0[n // 4 : 7 * n // 12, n // 4 : 7 * n // 12] = 1.0  # forest patch
        d = torch.where(z0 > 0.5, 10.0, 0.0)  # forest sits at d = z_ref
        u_off, v_off = mass_project_layers(u, v, hill, self.DX, n_layers=16, H0=1500.0, alpha=1.0, vgrowth=1.3)
        u_on, v_on = mass_project_layers(
            u, v, hill, self.DX, n_layers=16, H0=1500.0, alpha=1.0, vgrowth=1.3, mo_init=True, z0=z0, d=d
        )
        assert torch.isfinite(u_on).all() and torch.isfinite(v_on).all()

        def _speed(a, b):
            return (a.square() + b.square()).sqrt().mean()

        def _grad_energy(a, b):
            e = torch.zeros(())
            for f in (a, b):
                e = (
                    e
                    + _central_dx(f)[..., 4:-4, 4:-4].square().mean()
                    + _central_dy(f)[..., 4:-4, 4:-4].square().mean()
                )
            return e

        amp_ratio = (_speed(u_on, v_on) / _speed(u_off, v_off)).item()
        grad_ratio = (_grad_energy(u_on, v_on) / _grad_energy(u_off, v_off)).item()
        assert 0.7 < amp_ratio < 1.4, f"surface amplitude over-amplified: on/off = {amp_ratio:.2f}"
        assert grad_ratio < 3.0, f"fine-scale gradient energy exploded: on/off = {grad_ratio:.2f}"

    def test_stretched_flat_terrain_reduces_to_unit(self):
        # Extension 2 limit: over FLAT terrain the source is layer-independent, the exact
        # solution is vertically constant, and the stretched solve reduces to the plain 2-D
        # unit projection for every vgrowth (vertical escape needs vertical structure).
        u, v = self._smooth_field(), self._smooth_field()
        u2, v2 = mass_project(u, v)
        for g in (1.15, 1.3, 1.5):
            up, vp = mass_project_layers(
                u, v, torch.zeros(96, 96), self.DX, n_layers=16, H0=1500.0, alpha=1.0, vgrowth=g
            )
            assert (up - u2).abs().max() < 1e-4 and (vp - v2).abs().max() < 1e-4


# --------------------------------------------------------------------------- jackson-hunt
class TestJacksonHunt:
    def _gaussian_ridge(self, n=256, h0=100.0, sigma_px=12.0):
        x = torch.arange(n, dtype=torch.float32) - n / 2
        ridge = h0 * torch.exp(-(x**2) / (2 * sigma_px**2))  # invariant along y
        return ridge.view(1, -1).expand(n, n).clone()

    def test_crest_speedup_matches_quadrature(self):
        n, dx, h0, sig_px = 256, 100.0, 100.0, 12.0
        ele = self._gaussian_ridge(n, h0, sig_px)
        u = torch.full((1, n, n), 8.0)
        v = torch.zeros_like(u)
        du, dv = jackson_hunt_perturbation(u, v, ele, dx=dx, a_jh=1.0, k_cutoff_slope=1e9, window_alpha=0.05)
        # ridge along y, wind along x -> dv ~ 0 in the INTERIOR (the Tukey window
        # breaks y-invariance at the tile edges, so a small dv lives there by design)
        q = slice(n // 4, 3 * n // 4)
        assert dv[0, q, q].abs().max() < 0.01 * du.abs().max()
        crest = du[0, n // 2, n // 2]
        # independent 1-D quadrature of the same outer-layer integral:
        # du(0) = A * U * int |k| hhat(k) e^{-|k| z} dk / (2*pi), hhat Gaussian
        sigma = sig_px * dx
        k = torch.linspace(1e-6, 2e-2, 200_000)
        hhat = h0 * sigma * math.sqrt(2 * math.pi) * torch.exp(-(k**2) * sigma**2 / 2)
        amp = math.log(1000.0 / 0.03) / math.log(10.0 / 0.03)
        ref = amp * 8.0 * torch.trapz(k * hhat * torch.exp(-k * 10.0), k) / math.pi  # two-sided
        assert crest > 0
        assert abs(crest - ref) / ref < 0.2

    def test_wind_along_ridge_axis_no_perturbation(self):
        ele = self._gaussian_ridge()
        u = torch.zeros(1, 256, 256)
        v = torch.full_like(u, 8.0)  # wind ALONG the ridge (y): s(k) ~ ky*V = 0 on the ridge spectrum
        du, dv = jackson_hunt_perturbation(u, v, ele, dx=100.0)
        # interior only: the Tukey window's fictional "ridge ends" perturb the edges
        q = slice(64, 192)
        assert du[0, q, q].abs().max() < 0.02 and dv[0, q, q].abs().max() < 0.02

    def test_zero_mean_and_taper(self):
        ele = self._gaussian_ridge()
        u = torch.full((1, 256, 256), 8.0)
        du, _ = jackson_hunt_perturbation(u, torch.zeros_like(u), ele, dx=100.0)
        assert du.mean().abs() < 1e-3 * du.abs().max()
        # steep terrain (taper active) produces a SMALLER relative perturbation than untapered
        du_t, _ = jackson_hunt_perturbation(u, torch.zeros_like(u), 8.0 * ele, dx=100.0, k_cutoff_slope=0.3)
        du_nt, _ = jackson_hunt_perturbation(u, torch.zeros_like(u), 8.0 * ele, dx=100.0, k_cutoff_slope=1e9)
        assert du_t.abs().max() < du_nt.abs().max()

    def test_gradients_flow(self):
        ele = self._gaussian_ridge(64).requires_grad_(True)
        u = torch.full((1, 64, 64), 8.0, requires_grad=True)
        du, dv = jackson_hunt_perturbation(u, torch.zeros(1, 64, 64), ele, dx=100.0)
        (du.square().mean() + dv.square().mean()).backward()
        assert ele.grad is not None and torch.isfinite(ele.grad).all()
        assert u.grad is not None and torch.isfinite(u.grad).all()


# --------------------------------------------------------------------------- diurnal
class TestDiurnal:
    def _slope(self, n=64):
        x = torch.arange(n, dtype=torch.float32)
        return (x * 10.0).view(1, -1).expand(n, n).clone()  # uniform east-facing 10 m / 100 m slope

    def _args(self, hour):
        def s(v):
            return torch.tensor(v)

        return dict(lat_deg=s(40.0), lon_deg=s(-120.0), doy=s(180.0), hour_utc=s(hour))

    def test_noon_upslope_midnight_downslope(self):
        ele = self._slope()
        # local solar noon at lon=-120 is 20:00 UTC; local midnight is 08:00 UTC
        u_day, v_day = diurnal_slope_wind(ele, 100.0, c_d=1.0, **self._args(20.0))
        u_ngt, v_ngt = diurnal_slope_wind(ele, 100.0, c_d=1.0, **self._args(8.0))
        i = (32, 32)
        assert u_day[i] > 0.0  # daytime anabatic: upslope = +east on an east-facing slope
        assert u_ngt[i] < 0.0  # nocturnal katabatic: downslope
        assert v_day[i].abs() < 1e-5 and v_ngt[i].abs() < 1e-5  # no cross-slope component
        # sanity on the zenith itself
        assert cos_solar_zenith(*[torch.tensor(v) for v in (40.0, -120.0, 180.0, 20.0)]) > 0.8

    def test_flat_terrain_zero_and_cd_zero_disables(self):
        flat = torch.zeros(16, 16)
        u, v = diurnal_slope_wind(flat, 100.0, c_d=1.0, **self._args(20.0))
        assert u.abs().max() == 0.0 and v.abs().max() == 0.0
        u0, v0 = diurnal_slope_wind(self._slope(16), 100.0, c_d=0.0, **self._args(20.0))
        assert u0.abs().max() == 0.0 and v0.abs().max() == 0.0

    def test_temperature_driver_sign(self):
        # buoyancy driver: dtemp = skin_t - t2m. Surface WARMER (dtemp>0, daytime) -> anabatic
        # (upslope = +east on the east-facing slope); surface COOLER (dtemp<0, night) -> katabatic.
        ele = self._slope()
        a = self._args(12.0)  # meta present but c_d=0 so zenith path is inert
        warm = torch.tensor(5.0)
        cold = torch.tensor(-5.0)
        u_up, v_up = diurnal_slope_wind(ele, 100.0, c_d=0.0, dtemp=warm, c_temp=1.0, **a)
        u_dn, _ = diurnal_slope_wind(ele, 100.0, c_d=0.0, dtemp=cold, c_temp=1.0, **a)
        i = (32, 32)
        assert u_up[i] > 0.0 and u_dn[i] < 0.0
        assert v_up[i].abs() < 1e-5  # no cross-slope component on a pure east slope

    def test_temperature_driver_flat_and_off(self):
        a = self._args(12.0)
        # flat terrain -> exactly zero even with a strong contrast
        u, v = diurnal_slope_wind(torch.zeros(16, 16), 100.0, c_d=0.0, dtemp=torch.tensor(5.0), c_temp=1.0, **a)
        assert u.abs().max() == 0.0 and v.abs().max() == 0.0
        # both amplitudes off -> zeros regardless of dtemp
        u0, v0 = diurnal_slope_wind(self._slope(16), 100.0, c_d=0.0, dtemp=torch.tensor(5.0), c_temp=0.0, **a)
        assert u0.abs().max() == 0.0 and v0.abs().max() == 0.0

    def test_slope_gain_saturates(self):
        # f(tanb) = tanb/(1+tanb^2) peaks at tanb=1: a 45-degree slope outruns both gentler and steeper
        def mk(g):
            return (torch.arange(32, dtype=torch.float32) * 100.0 * g).view(1, -1).expand(32, 32).clone()

        a = self._args(20.0)

        def m(g):
            return diurnal_slope_wind(mk(g), 100.0, c_d=1.0, **a)[0][16, 16].abs()

        assert m(1.0) > m(0.1) and m(1.0) > m(10.0)


# --------------------------------------------------------------------------- composed prior
class TestComposedPrior:
    def _inputs(self, n=128):
        g = torch.Generator().manual_seed(7)
        x = torch.arange(n, dtype=torch.float32) - n / 2
        ridge = 400.0 * torch.exp(-(x**2) / (2 * 16.0**2))
        ele = ridge.view(1, -1).expand(n, n).clone() + 50.0 * torch.randn(n, n, generator=g).cumsum(0).cumsum(1) / n
        u_lr = torch.full((1, 1, 1, 8, 8), 6.0) + 0.5 * torch.randn(1, 1, 1, 8, 8, generator=g)
        v_lr = torch.full((1, 1, 1, 8, 8), 2.0) + 0.5 * torch.randn(1, 1, 1, 8, 8, generator=g)
        z0 = torch.where(torch.arange(n).view(-1, 1).expand(n, n) < n // 2, 0.01, 1.0)  # grass|forest halves
        d = torch.where(z0 > 0.5, 10.0, 0.0)
        z0c = coarse_z0_logmean(z0, block=32)
        return u_lr, v_lr, ele.view(1, 1, 1, n, n), z0, d, z0c

    def test_shapes_finiteness_magnitudes(self):
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        cfg = WindPriorConfig()
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg)
        assert u.shape == (1, 1, 1, 128, 128) and v.shape == u.shape
        assert torch.isfinite(u).all() and torch.isfinite(v).all()
        speed = torch.sqrt(u.square() + v.square())
        in_speed = math.sqrt(6.0**2 + 2.0**2)
        assert speed.max() < 3.0 * in_speed  # no runaway amplification on moderate terrain
        assert speed.min() >= 0.0 and speed.mean() > 0.2 * in_speed

    def test_roughness_signal_present(self):
        u_lr, v_lr, ele, z0, d, _ = self._inputs()
        z0c = coarse_z0_logmean(z0, block=128)  # cross-half aggregate, so both halves deviate from it
        cfg = WindPriorConfig(jh_enabled=False, projection="none")
        u, v = compute_wind_prior(u_lr, v_lr, torch.zeros_like(ele), z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg)
        speed = torch.sqrt(u.square() + v.square())[0, 0, 0]
        # forest half (bottom rows) slower than grass half (top rows)
        assert speed[96:, :].mean() < 0.8 * speed[:32, :].mean()

    def test_projection_modes_and_depth_weighting(self):
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        for mode in ("none", "unit", "depth", "layers"):
            cfg = WindPriorConfig(projection=mode)
            u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg)
            assert torch.isfinite(u).all()
        with pytest.raises(ValueError):
            WindPriorConfig(projection="bogus")

    def test_layers_knobs_inert_on_2d_paths(self):
        # projection='unit'/'depth' never read proj3d_layers/proj3d_alpha: turning the
        # tier-2 knobs must be BIT-exact on the existing paths (neutral contract; the
        # frozen regression fixture below separately pins the depth numerics).
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        for mode in ("unit", "depth"):
            u0, v0 = compute_wind_prior(
                u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=WindPriorConfig(projection=mode)
            )
            cfg = WindPriorConfig(projection=mode, proj3d_layers=4, proj3d_alpha=123.0)
            u1, v1 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg)
            assert (u0 == u1).all() and (v0 == v1).all()

    def test_tier2_ext_knobs_thread_through_layers(self):
        # proj3d_vgrowth / mo_init are INERT at their defaults (byte-identical to the
        # base layers solve) and, when engaged, run finite and actually move the field.
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        hw, dx = (128, 128), 100.0
        base = WindPriorConfig(projection="layers", proj3d_layers=8)
        u0, v0 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=hw, dx=dx, cfg=base)
        neutral = WindPriorConfig(projection="layers", proj3d_layers=8, proj3d_vgrowth=1.0, mo_init=False)
        un, vn = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=hw, dx=dx, cfg=neutral)
        assert (u0 == un).all() and (v0 == vn).all()  # defaults byte-identical
        stretched = WindPriorConfig(projection="layers", proj3d_layers=16, proj3d_vgrowth=1.3)
        us, vs = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=hw, dx=dx, cfg=stretched)
        mo = WindPriorConfig(projection="layers", proj3d_layers=8, mo_init=True)
        um, vm = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=hw, dx=dx, cfg=mo)
        for a, bb in ((us, vs), (um, vm)):
            assert torch.isfinite(a).all() and torch.isfinite(bb).all()
        assert (us - u0).abs().max() > 1e-4  # stretched layers move the field
        assert (um - u0).abs().max() > 1e-4  # MO log-profile init moves the field

    def test_layers_rejects_float_div_source(self):
        # the layered bottom BC IS the orographic source — a float div_source_c != 0
        # double-counts it (same argument as depth); a tensor is the calibration
        # exemption and must construct fine.
        with pytest.raises(ValueError, match="double-counts"):
            WindPriorConfig(projection="layers", div_source_c=0.003)
        cfg = WindPriorConfig(projection="layers", div_source_c=torch.tensor(0.0))
        assert cfg.projection == "layers"

    def test_diurnal_requires_meta(self):
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        cfg = WindPriorConfig(diurnal_c=0.5)
        with pytest.raises(ValueError, match="diurnal"):
            compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg)
        meta = {
            k: torch.tensor(v).view(1, 1, 1, 1, 1) for k, v in dict(lat=40.0, lon=-120.0, doy=180.0, hour=20.0).items()
        }
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg, meta=meta)
        assert torch.isfinite(u).all()

    def test_thermo_bit_exact_when_off(self):
        # passing t2m/skin_t with stab_k=0 AND c_temp=0 must be byte-identical to not passing
        # them at all — the src_gain25 baseline is unchanged until the knobs are turned on.
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        cfg = WindPriorConfig()  # stab_k=0, c_temp=0 by default
        u0, v0 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg)
        t2m = torch.full((1, 1, 1, 8, 8), 285.0)
        skin = torch.full((1, 1, 1, 8, 8), 290.0)
        u1, v1 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg, t2m=t2m, skin_t=skin)
        assert (u0 == u1).all() and (v0 == v1).all()

    def test_stability_changes_field_when_on(self):
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        t2m = torch.full((1, 1, 1, 8, 8), 285.0)
        skin = torch.full((1, 1, 1, 8, 8), 279.0)  # stable (surface cooler) -> amplifies roughness
        base = WindPriorConfig(jh_enabled=False, projection="none")
        on = WindPriorConfig(jh_enabled=False, projection="none", stab_k=0.5)
        u0, _ = compute_wind_prior(
            u_lr, v_lr, torch.zeros_like(ele), z0, d, z0c, hw=(128, 128), dx=100.0, cfg=base, t2m=t2m, skin_t=skin
        )
        u1, _ = compute_wind_prior(
            u_lr, v_lr, torch.zeros_like(ele), z0, d, z0c, hw=(128, 128), dx=100.0, cfg=on, t2m=t2m, skin_t=skin
        )
        assert not torch.allclose(u0, u1)  # stability perturbs the roughness slowdown

    def _hill_inputs(self, n=96, b=1):
        # uniform wind over an isolated Gaussian hill with NEUTRAL roughness (z0 == z0c,
        # d = 0 -> log-profile ratio == 1 exactly): the only structure the layered
        # projection sees is terrain flow-around, so curl energy isolates the tier-3a signal.
        y, x = torch.meshgrid(
            torch.arange(n, dtype=torch.float32) - n / 2, torch.arange(n, dtype=torch.float32) - n / 2, indexing="ij"
        )
        hill = 300.0 * torch.exp(-(x.square() + y.square()) / (2 * 10.0**2))
        ele = hill.view(1, 1, 1, n, n).expand(b, 1, 1, n, n).contiguous()
        u_lr = torch.full((b, 1, 1, n, n), 8.0)
        v_lr = torch.zeros((b, 1, 1, n, n))
        z0 = torch.full((n, n), 0.05)
        return u_lr, v_lr, ele, z0, torch.zeros((n, n)), z0.clone()

    @staticmethod
    def _curl(u, v):
        from vernier.physics.projection import _central_dx, _central_dy

        return (_central_dx(v) - _central_dy(u))[..., 4:-4, 4:-4]

    def test_stab_alpha_bit_exact_when_off(self):
        # THE neutral contract: stab_alpha_k=0 (default) with t2m/skin passed is byte-identical
        # to the fixed-alpha tier-2 layers path — exp(0) is NOT computed on the off path.
        u_lr, v_lr, ele, z0, d, z0c = self._hill_inputs()
        t2m = torch.full((1, 1, 1, 96, 96), 285.0)
        skin = torch.full((1, 1, 1, 96, 96), 279.0)
        cfg = WindPriorConfig(projection="layers", jh_enabled=False)  # stab_alpha_k=0 default
        u0, v0 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=100.0, cfg=cfg)
        u1, v1 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=100.0, cfg=cfg, t2m=t2m, skin_t=skin)
        assert (u0 == u1).all() and (v0 == v1).all()

    def test_stab_alpha_stable_more_curl_than_unstable(self):
        # the flow-around signature responds to stability in the RIGHT direction: stable
        # (dtemp<0) -> smaller alpha -> more terrain-channeled curl than unstable (dtemp>0).
        u_lr, v_lr, ele, z0, d, z0c = self._hill_inputs()
        t2m = torch.full((1, 1, 1, 96, 96), 285.0)
        cfg = WindPriorConfig(projection="layers", jh_enabled=False, proj3d_alpha=1.0, stab_alpha_k=1.0)

        def curl_e(dtemp):
            u, v = compute_wind_prior(
                u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=100.0, cfg=cfg, t2m=t2m, skin_t=t2m + dtemp
            )
            return float(self._curl(u, v).square().sum())

        assert curl_e(-5.0) > curl_e(+5.0)

    def test_stab_alpha_mixed_batch_per_sample(self):
        # a batch with one stable + one unstable sample gets DIFFERENT effective alpha per
        # sample -> different curl; the per-sample tensor plumbs stability through correctly.
        u_lr, v_lr, ele, z0, d, z0c = self._hill_inputs(b=2)
        t2m = torch.full((2, 1, 1, 96, 96), 285.0)
        skin = t2m.clone()
        skin[0] = 280.0  # stable  (dtemp = -5)
        skin[1] = 290.0  # unstable (dtemp = +5)
        cfg = WindPriorConfig(projection="layers", jh_enabled=False, proj3d_alpha=1.0, stab_alpha_k=1.0)
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=100.0, cfg=cfg, t2m=t2m, skin_t=skin)
        c = self._curl(u, v)
        assert float(c[0].square().sum()) > float(c[1].square().sum())

    def test_stab_alpha_flat_terrain_invariant(self):
        # over flat terrain the layered solve reduces to the 2-D unit projection for EVERY
        # alpha, so stab_alpha_k must not change the output whatever the stability regime.
        u_lr, v_lr, ele, z0, d, z0c = self._hill_inputs()
        flat = torch.zeros_like(ele)
        t2m = torch.full((1, 1, 1, 96, 96), 285.0)
        skin = torch.full((1, 1, 1, 96, 96), 279.0)
        off = WindPriorConfig(projection="layers", jh_enabled=False)
        on = WindPriorConfig(projection="layers", jh_enabled=False, stab_alpha_k=2.0)
        u0, v0 = compute_wind_prior(u_lr, v_lr, flat, z0, d, z0c, hw=(96, 96), dx=100.0, cfg=off, t2m=t2m, skin_t=skin)
        u1, v1 = compute_wind_prior(u_lr, v_lr, flat, z0, d, z0c, hw=(96, 96), dx=100.0, cfg=on, t2m=t2m, skin_t=skin)
        assert torch.allclose(u0, u1, atol=1e-4) and torch.allclose(v0, v1, atol=1e-4)

    def test_stab_alpha_grad_flows(self):
        # gradient flows through a tensor stab_alpha_k (calibration differentiates it).
        u_lr, v_lr, ele, z0, d, z0c = self._hill_inputs()
        t2m = torch.full((1, 1, 1, 96, 96), 285.0)
        skin = torch.full((1, 1, 1, 96, 96), 279.0)
        k = torch.tensor(0.5, requires_grad=True)
        cfg = WindPriorConfig(projection="layers", jh_enabled=False, stab_alpha_k=k)
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=100.0, cfg=cfg, t2m=t2m, skin_t=skin)
        (u.square().mean() + v.square().mean()).backward()
        assert k.grad is not None and torch.isfinite(k.grad) and float(k.grad) != 0.0

    def test_stab_alpha_clamp_bounds(self):
        # extreme dtemp with a huge sensitivity drives alpha_eff past the [0.02, 50] guard;
        # the clamp pins it AT the bound, matching a fixed proj3d_alpha run at that value.
        u_lr, v_lr, ele, z0, d, z0c = self._hill_inputs()
        t2m = torch.full((1, 1, 1, 96, 96), 285.0)
        for dtemp, a_clamp in ((+10.0, 50.0), (-10.0, 0.02)):
            clamped = WindPriorConfig(projection="layers", jh_enabled=False, proj3d_alpha=1.0, stab_alpha_k=100.0)
            fixed = WindPriorConfig(projection="layers", jh_enabled=False, proj3d_alpha=a_clamp)
            uc, vc = compute_wind_prior(
                u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=100.0, cfg=clamped, t2m=t2m, skin_t=t2m + dtemp
            )
            uf, vf = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=100.0, cfg=fixed)
            assert torch.allclose(uc, uf, atol=1e-4), f"clamp at dtemp={dtemp} -> alpha={a_clamp}"
            assert torch.allclose(vc, vf, atol=1e-4)

    def test_temp_diurnal_needs_no_meta(self):
        # unlike diurnal_c, the buoyancy diurnal term (c_temp) runs WITHOUT lat/lon/doy/hour.
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        cfg = WindPriorConfig(c_temp=1.0)
        t2m = torch.full((1, 1, 1, 8, 8), 285.0)
        skin = torch.full((1, 1, 1, 8, 8), 290.0)
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg, t2m=t2m, skin_t=skin)
        assert torch.isfinite(u).all() and torch.isfinite(v).all()

    def test_gradients_flow_end_to_end(self):
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        u_lr = u_lr.requires_grad_(True)
        cfg = WindPriorConfig()
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg)
        (u.square().mean() + v.square().mean()).backward()
        assert u_lr.grad is not None and torch.isfinite(u_lr.grad).all()

    def test_regression_fixture(self):
        """Frozen golden statistics — guards refactors. Regenerate ONLY with an
        intentional numerics change, and say so in the commit message."""
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        cfg = WindPriorConfig()
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg)
        stats = torch.stack([u.mean(), u.std(), v.mean(), v.std()])
        golden = torch.tensor([6.143966, 0.821517, 2.049625, 0.308381])
        assert torch.allclose(stats, golden, atol=2e-3), f"prior stats drifted: {stats.tolist()}"

    def test_pinned_prior_regression_fixture(self):
        """Frozen golden for the PINNED CONUS prior (configs/prior_terrain.yaml scalars:
        projection=layers, a_jh=2.625, rough_gamma=0.7392, h_b=158.5, proj3d_layers=16,
        proj3d_vgrowth=1.3, proj3d_alpha=1.0). Running experiments + the CONUS calibration
        depend on this exact numerical output — the review fixes (eig null-mode drop, opt-in
        coarse-d, stability/div-source guards) must leave it BIT-for-BIT unchanged. Regenerate
        ONLY with an intentional numerics change, and say so in the commit message."""
        u_lr, v_lr, ele, z0, d, z0c = self._inputs()
        cfg = WindPriorConfig(
            projection="layers",
            a_jh=2.625,
            rough_gamma=0.7392,
            h_b=158.5,
            proj3d_layers=16,
            proj3d_vgrowth=1.3,
            proj3d_alpha=1.0,
        )
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(128, 128), dx=100.0, cfg=cfg)
        stats = torch.stack([u.mean(), u.std(), v.mean(), v.std()])
        golden = torch.tensor([6.648218, 0.899059, 2.010704, 0.289910])
        assert torch.allclose(stats, golden, atol=2e-3), f"pinned prior drifted: {stats.tolist()}"

    def test_stability_blend_cannot_flip_wind_sign(self):
        # A rough pixel (r < 1) under EXTREME stability (stab_k=3 -> stab up to ~4) would drive
        # r = 1 + (r-1)*stab strongly NEGATIVE and flip the wind sign. On the rough_gamma==1 path
        # (which skips the g!=1 clamp_min(1e-6)) the unconditional clamp_min(0) is what prevents
        # it. Forest pixel, stable dtemp (skin cooler than air) -> stab > 1 amplifies the slowdown.
        n = 32
        u_lr = torch.full((1, 1, 1, 8, 8), 6.0)
        v_lr = torch.zeros(1, 1, 1, 8, 8)
        ele = torch.zeros(1, 1, 1, n, n)
        z0 = torch.full((n, n), 1.0)  # forest everywhere
        dd = torch.full((n, n), 10.0)
        z0c = torch.full((n, n), 0.01)  # coarse aggregate MUCH smoother -> r << 1 (strong slowdown)
        t2m = torch.full((1, 1, 1, 8, 8), 290.0)
        skin = torch.full((1, 1, 1, 8, 8), 270.0)  # skin 20 K colder -> very STABLE -> stab >> 1
        cfg = WindPriorConfig(jh_enabled=False, projection="none", rough_gamma=1.0, stab_k=3.0)
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, dd, z0c, hw=(n, n), dx=100.0, cfg=cfg, t2m=t2m, skin_t=skin)
        # r_eff >= 0 so the wind is only slowed (possibly to ~0), never reversed: u keeps its sign.
        assert (u >= 0.0).all(), "stability blend flipped the wind sign (r_eff < 0)"

    def test_negative_div_source_c_rejected(self):
        # A negative float div_source_c would slip past the depth/layers double-count guard under
        # projection='unit' AND past the `> 0.0` consumer -> silently dropped. It must be rejected
        # loudly and consistently for every projection; a tensor (calibration) stays exempt.
        with pytest.raises(ValueError, match="div_source_c"):
            WindPriorConfig(projection="unit", div_source_c=-0.003)
        with pytest.raises(ValueError, match="div_source_c"):
            WindPriorConfig(projection="depth", div_source_c=-0.003)
        assert WindPriorConfig(projection="unit", div_source_c=torch.tensor(-0.003)).projection == "unit"


# --------------------------------------------------------------------- vegetation / roughness-edge IBL shear
class TestVegShear:
    """VEG / ROUGHNESS-EDGE (IBL) shear term (WindPriorConfig.veg_shear_c):
    δU_veg = −c·|U_i|·(û·∇)(ln z0 − ln z0_coarse)·û, the along-flow directional gradient of
    the SUB-GRID log-roughness. Placeable (fine-scale, at edges), skill-safe (~0 in uniform
    roughness), flip-equivariant, differentiable, fp16-safe."""

    DX = 100.0

    def _step_inputs(self, n=96, u0=6.0, v0=0.0, lo=0.01, hi=1.0):
        # uniform wind over FLAT terrain with a rough BAND (z0=hi) in the middle columns flanked
        # by smooth z0=lo: +x flow ENTERS the band at its left edge and LEAVES at its right edge.
        # z0_coarse is the whole-tile log-mean so the sub-grid s = ln z0 − ln z0_coarse != 0.
        u_lr = torch.full((1, 1, 1, n, n), float(u0))
        v_lr = torch.full((1, 1, 1, n, n), float(v0))
        ele = torch.zeros(1, 1, 1, n, n)
        z0 = torch.full((n, n), float(lo))
        z0[:, n // 2 - 8 : n // 2 + 8] = float(hi)  # rough band, cols [40:56] for n=96
        d = torch.zeros(n, n)
        z0c = coarse_z0_logmean(z0, block=n)
        return u_lr, v_lr, ele, z0, d, z0c

    def _veg_delta(self, n=96, c=1.0, **kw):
        # veg-on minus veg-off with projection + JH OFF -> the pure veg perturbation gveg*U_i.
        u_lr, v_lr, ele, z0, d, z0c = self._step_inputs(n=n, **kw)
        off = WindPriorConfig(jh_enabled=False, projection="none")
        on = WindPriorConfig(jh_enabled=False, projection="none", veg_shear_c=c)
        u0, v0 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(n, n), dx=self.DX, cfg=off)
        u1, v1 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(n, n), dx=self.DX, cfg=on)
        return (u1 - u0)[0, 0, 0], (v1 - v0)[0, 0, 0]

    def test_neutral_byte_identical(self):
        # veg_shear_c=0.0 (float) is the OFF path -> byte-identical to the config without the term;
        # a 0-dim TENSOR 0.0 keeps grad flow and is numerically identical (multiply-by-0, not exp(0)).
        u_lr, v_lr, ele, z0, d, z0c = self._step_inputs()
        base = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=self.DX, cfg=WindPriorConfig())
        zero = compute_wind_prior(
            u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=self.DX, cfg=WindPriorConfig(veg_shear_c=0.0)
        )
        assert (base[0] == zero[0]).all() and (base[1] == zero[1]).all()
        tzero = compute_wind_prior(
            u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=self.DX, cfg=WindPriorConfig(veg_shear_c=torch.tensor(0.0))
        )
        assert torch.allclose(base[0], tzero[0], atol=1e-6) and torch.allclose(base[1], tzero[1], atol=1e-6)

    def test_step_decelerates_entering_accelerates_leaving(self):
        # +x flow entering the rough band (∂ₓs>0 at the left edge) DECELERATES; leaving it
        # (∂ₓs<0 at the right edge) ACCELERATES. v0=0 -> the perturbation is pure du.
        du, dv = self._veg_delta(n=96, c=1.0, u0=6.0, v0=0.0)
        row = 48
        left = float(du[row, 38:42].mean())  # entering rough -> decel (< 0)
        right = float(du[row, 54:58].mean())  # leaving rough -> accel (> 0)
        assert left < 0.0 < right, f"expected decel entering (<0) then accel leaving (>0), got {left}, {right}"
        assert float(dv.abs().max()) < 1e-6  # cross-wind wind is zero -> no v perturbation

    def test_uniform_roughness_is_zero(self):
        # SKILL-SAFE contract: uniform z0 -> z0_coarse == z0 -> s == 0 -> ∇s == 0 -> term is exactly 0,
        # so homogeneous-terrain (airport/open) stations are untouched however strong veg_shear_c is.
        n = 96
        u_lr = torch.full((1, 1, 1, n, n), 6.0)
        v_lr = torch.full((1, 1, 1, n, n), 2.0)
        ele = torch.zeros(1, 1, 1, n, n)
        z0 = torch.full((n, n), 0.05)
        d = torch.zeros(n, n)
        z0c = coarse_z0_logmean(z0, block=32)  # uniform -> coarse aggregate == z0
        off = WindPriorConfig(jh_enabled=False, projection="none")
        on = WindPriorConfig(jh_enabled=False, projection="none", veg_shear_c=3.0)
        u0, v0 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(n, n), dx=self.DX, cfg=off)
        u1, v1 = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(n, n), dx=self.DX, cfg=on)
        assert float((u1 - u0).abs().max()) < 1e-6 and float((v1 - v0).abs().max()) < 1e-6

    def test_energy_concentrated_at_edge(self):
        # FINE-SCALE contract: the perturbation lives at the roughness EDGES (where ∇s peaks),
        # not in the flat interior of either the smooth surround or the rough band.
        du, _ = self._veg_delta(n=96, c=1.0)
        edge_e = float(du[:, 38:42].square().sum() + du[:, 54:58].square().sum())
        interior_e = float(du[:, 10:20].square().sum() + du[:, 46:50].square().sum())
        assert edge_e > 1e-2, f"edge energy too small: {edge_e}"
        assert interior_e < 1e-8, f"interior (flat) energy should be ~0, got {interior_e}"

    def test_flip_equivariance(self):
        # derived from the scalar ln z0 field + the wind vector -> δU_veg transforms exactly like
        # the wind: x-flip sends (u, v) -> (-u.flip, v.flip) on all spatial fields and outputs.
        u_lr, v_lr, ele, z0, d, z0c = self._step_inputs(n=96, u0=6.0, v0=2.0)
        cfg = WindPriorConfig(jh_enabled=False, projection="none", veg_shear_c=1.5)
        up, vp = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=self.DX, cfg=cfg)
        uf, vf = compute_wind_prior(
            -u_lr.flip(-1),
            v_lr.flip(-1),
            ele.flip(-1),
            z0.flip(-1),
            d.flip(-1),
            z0c.flip(-1),
            hw=(96, 96),
            dx=self.DX,
            cfg=cfg,
        )
        assert torch.allclose(uf, -up.flip(-1), atol=1e-4)
        assert torch.allclose(vf, vp.flip(-1), atol=1e-4)

    def test_fp16_and_grad_through_veg_shear_c(self):
        u_lr, v_lr, ele, z0, d, z0c = self._step_inputs(n=96, u0=6.0, v0=2.0)
        # gradient flows through a tensor veg_shear_c (calibration differentiates it)
        c = torch.tensor(0.7, requires_grad=True)
        cfg = WindPriorConfig(jh_enabled=False, projection="none", veg_shear_c=c)
        u, v = compute_wind_prior(u_lr, v_lr, ele, z0, d, z0c, hw=(96, 96), dx=self.DX, cfg=cfg)
        (u.square().mean() + v.square().mean()).backward()
        assert c.grad is not None and torch.isfinite(c.grad) and float(c.grad) != 0.0
        # fp16 inputs run finite
        on = WindPriorConfig(jh_enabled=False, projection="none", veg_shear_c=1.0)
        u16, v16 = compute_wind_prior(
            u_lr.half(), v_lr.half(), ele.half(), z0.half(), d.half(), z0c.half(), hw=(96, 96), dx=self.DX, cfg=on
        )
        assert torch.isfinite(u16).all() and torch.isfinite(v16).all()
