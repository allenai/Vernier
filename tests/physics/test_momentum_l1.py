"""Tests for the L1 momentum upgrades: warm-started re-projections and the
momentum_tol convergence stop."""

from __future__ import annotations

import torch

from vernier.physics.projection3d import mass_project_mesh


def _hill(h=40, w=40, amp=220.0, sig=5.0):
    yy, xx = torch.meshgrid(torch.arange(float(h)), torch.arange(float(w)), indexing="ij")
    return amp * torch.exp(-(((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * sig**2)))


class TestWarmStart:
    def test_warm_start_matches_cold_solution(self):
        """Warm-starting CG from a (perturbed) previous multiplier must land on the
        same solution as a cold start — same fixed point, different path."""
        torch.manual_seed(0)
        ele = _hill()
        u = torch.full((2, 40, 40), 3.0) + 0.1 * torch.randn(2, 40, 40)
        v = 0.2 * torch.randn(2, 40, 40)
        kw: dict = dict(n_layers=4, H0=1500.0, alpha=0.6, iters=400, tol=1e-6)
        u_cold, v_cold, lam = mass_project_mesh(u, v, ele, 100.0, return_lam=True, **kw)
        u_warm, v_warm = mass_project_mesh(u, v, ele, 100.0, lam_init=lam + 0.01 * torch.randn_like(lam), **kw)
        assert torch.allclose(u_cold, u_warm, atol=1e-4)
        assert torch.allclose(v_cold, v_warm, atol=1e-4)

    def test_return_lam_shape_and_detached(self):
        ele = _hill()
        u = torch.full((1, 40, 40), 3.0, requires_grad=True)
        v = torch.zeros(1, 40, 40)
        out = mass_project_mesh(u, v, ele, 100.0, n_layers=4, H0=1500.0, iters=200, return_lam=True)
        assert len(out) == 3
        assert out[2].shape[-2:] == (40, 40) and not out[2].requires_grad


class TestMomentumTol:
    def test_tol_stop_matches_deep_fixed_iters(self):
        """With a loose tol the loop stops early but must stay close to the deep
        fixed-iteration answer (converging sequence)."""
        from vernier.physics.prior import WindPriorConfig, compute_wind_prior

        def run(**over):
            cfg = WindPriorConfig(projection="mesh", proj3d_layers=4, proj3d_iters=300, jh_enabled=False, **over)
            u_lr = torch.full((1, 1, 1, 5, 5), 3.0)
            v_lr = torch.zeros(1, 1, 1, 5, 5)
            ele = _hill(48, 48)
            z0 = torch.full((48, 48), 0.1)
            return compute_wind_prior(u_lr, v_lr, ele, z0, torch.zeros(48, 48), z0, hw=(48, 48), dx=100.0, cfg=cfg)

        u_deep, v_deep = run(momentum_iters=6)
        u_tol, v_tol = run(momentum_iters=6, momentum_tol=0.02)
        # the tol run stops earlier yet stays near the deeper answer
        rel = float(((u_tol - u_deep).square().sum() + (v_tol - v_deep).square().sum()).sqrt()) / float(
            (u_deep.square().sum() + v_deep.square().sum()).sqrt()
        )
        assert rel < 0.05
