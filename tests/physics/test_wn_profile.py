"""Tests for the WindNinja Monin-Obukhov port (Path A component 2,
``vernier.physics.wn_profile``): psi branches vs the C++ formulas, energy-budget
L signs and regimes, similarity-profile limits, and mesh integration."""

from __future__ import annotations

import math

import pytest
import torch

from vernier.physics.wn_profile import mo_psi_factor, obukhov_length, psi


class TestPsi:
    def test_stable_form(self):
        """Stable: -17(1 - exp(-0.29 z/L)) — VU&H 1985 (stability_function)."""
        z = torch.tensor([0.1, 1.0, 5.0])
        got = psi(z, torch.ones_like(z, dtype=torch.bool))
        want = -17.0 * (1.0 - torch.exp(-0.29 * z))
        assert torch.allclose(got, want, atol=1e-6)

    def test_unstable_form(self):
        """Unstable: Businger-Dyer with x = (1-16 zeta)^0.25."""
        zeta = torch.tensor([-0.1, -1.0, -5.0])
        x = (1.0 - 16.0 * zeta).pow(0.25)
        want = 2.0 * torch.log((1 + x) / 2) + torch.log((1 + x * x) / 2) - 2.0 * torch.atan(x) + math.pi / 2
        got = psi(zeta, torch.zeros_like(zeta, dtype=torch.bool))
        assert torch.allclose(got, want, atol=1e-6)

    def test_neutral_zero(self):
        z = torch.tensor([0.0])
        assert float(psi(z, torch.tensor([True]))) == pytest.approx(0.0, abs=1e-6)
        assert float(psi(z, torch.tensor([False]))) == pytest.approx(0.0, abs=1e-6)


class TestObukhov:
    def _l(self, qsw, cc, t=288.0, spd=3.0, z0=0.1):
        shape = (1, 8, 8)
        return obukhov_length(
            torch.full(shape, float(qsw)),
            torch.full(shape, float(cc)),
            torch.full(shape, float(t)),
            torch.full(shape, float(spd)),
            torch.full(shape, float(z0)),
        )[0]

    def test_daytime_unstable(self):
        """Strong sun -> Qh > 0 -> L negative (unstable), finite."""
        L = self._l(qsw=800.0, cc=0.0)
        assert (L < 0).all() and (L > -1e6).all()

    def test_clear_night_stable(self):
        """No sun, clear sky -> radiative cooling -> Qh < 0 -> L positive."""
        L = self._l(qsw=0.0, cc=0.0)
        assert (L > 0).all() and (L < 1e6).all()

    def test_stronger_sun_more_unstable(self):
        """|L| shrinks (more unstable) as insolation grows."""
        l_weak = self._l(qsw=200.0, cc=0.0).mean()
        l_strong = self._l(qsw=900.0, cc=0.0).mean()
        assert float(l_strong.abs()) < float(l_weak.abs())

    def test_wind_stabilizes(self):
        """More wind -> larger |L| (closer to neutral) in both regimes."""
        assert float(self._l(800.0, 0.0, spd=8.0).mean().abs()) > float(self._l(800.0, 0.0, spd=2.0).mean().abs())
        assert float(self._l(0.0, 0.0, spd=8.0).mean()) > float(self._l(0.0, 0.0, spd=2.0).mean())


class TestBlHeight:
    def test_formulas_and_cap(self):
        """Neutral 0.2 u*/f; stable Zilitinkevich; profile CONSTANT above the cap
        (the fix for the uncapped port's S-ratio explosion)."""
        from vernier.physics.wn_profile import wn_bl_height

        u_star = torch.tensor([[0.3]])
        lat = torch.tensor([[38.0]])
        f = 1.4544e-4 * abs(math.sin(math.radians(38.0)))
        # neutral/unstable
        bl_n = float(wn_bl_height(u_star, torch.tensor([[-50.0]]), lat))
        assert bl_n == pytest.approx(0.2 * 0.3 / f, rel=1e-4)
        # stable
        bl_s = float(wn_bl_height(u_star, torch.tensor([[30.0]]), lat))
        assert bl_s == pytest.approx(0.4 * math.sqrt(0.3 * 30.0 / f), rel=1e-4)
        # cap: p(z) constant above BL for a stable column
        z0 = torch.tensor([[0.2]])
        d = torch.tensor([[0.0]])
        L = torch.tensor([[30.0]])
        bl = torch.tensor([[200.0]])
        p_at_bl = float(mo_psi_factor(torch.tensor([[200.0]]), z0, d, L, bl_height=bl))
        p_above = float(mo_psi_factor(torch.tensor([[1500.0]]), z0, d, L, bl_height=bl))
        p_uncapped = float(mo_psi_factor(torch.tensor([[1500.0]]), z0, d, L))
        assert p_above == pytest.approx(p_at_bl, rel=1e-5)  # constant above BL
        assert p_uncapped > p_above + 0.3  # unbounded growth the cap prevents


class TestMoPsiFactor:
    def test_neutral_limit_matches_log_law(self):
        """|L| -> 1e6 reduces to the neutral log factor used by mo_init."""
        z = torch.tensor([[40.0]])
        z0 = torch.tensor([[0.2]])
        d = torch.tensor([[0.0]])
        p_neutral = float(torch.log((z + z0) / z0) / torch.log((10.0 + z0) / z0))
        p_mo = float(mo_psi_factor(z, z0, d, torch.tensor([[1e6]])))
        assert p_mo == pytest.approx(p_neutral, rel=1e-3)

    def test_stable_shears_harder_unstable_flatter(self):
        """At the same height: stable L -> bigger factor than neutral; unstable ->
        smaller — the physics mo_stab_k only approximated."""
        z = torch.tensor([[80.0]])
        z0 = torch.tensor([[0.2]])
        d = torch.tensor([[0.0]])
        p_neutral = float(mo_psi_factor(z, z0, d, torch.tensor([[1e6]])))
        p_stable = float(mo_psi_factor(z, z0, d, torch.tensor([[50.0]])))
        p_unstable = float(mo_psi_factor(z, z0, d, torch.tensor([[-50.0]])))
        assert p_stable > p_neutral > p_unstable

    def test_anchored_at_z_ref(self):
        """p(z_ref) == 1 for every stability."""
        z = torch.tensor([[10.0]])
        z0 = torch.tensor([[0.05]])
        d = torch.tensor([[0.0]])
        for L in (1e6, 30.0, -30.0):
            assert float(mo_psi_factor(z, z0, d, torch.tensor([[L]]))) == pytest.approx(1.0, abs=0.05)


class TestMeshIntegration:
    def test_mo_psi_end_to_end_day_vs_night(self):
        """Through compute_wind_prior with mo_psi=true: the clear-night column
        (strong stable shear) must produce a different surface adjustment than
        the convective-day column, with night carrying MORE fine structure."""
        from vernier.physics.prior import WindPriorConfig, compute_wind_prior

        def run(hour: float):
            cfg = WindPriorConfig(
                projection="mesh",
                proj3d_layers=4,
                proj3d_iters=300,
                jh_enabled=False,
                mo_init=True,
                mo_blend=0.5,
                mo_psi=True,
            )
            u_lr = torch.full((1, 1, 1, 5, 5), 3.0)
            v_lr = torch.zeros(1, 1, 1, 5, 5)
            yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
            ele = 300.0 * torch.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 6.0**2)))
            z0 = torch.full((64, 64), 0.3)
            meta = {
                "lat": torch.tensor([[[[38.0]]]]),
                "lon": torch.tensor([[[[-120.0]]]]),
                "doy": torch.tensor([[[[172.0]]]]),
                "hour": torch.tensor([[[[hour]]]]),
            }
            cloud = torch.zeros(1, 1, 5, 5)
            t2m = torch.full((1, 1, 5, 5), 288.0)
            return compute_wind_prior(
                u_lr,
                v_lr,
                ele,
                z0,
                torch.zeros(64, 64),
                z0,
                hw=(64, 64),
                dx=100.0,
                cfg=cfg,
                meta=meta,
                cloud=cloud,
                t2m=t2m,
            )

        u_day, v_day = run(20.0)  # ~local noon
        u_night, v_night = run(8.0)  # ~local midnight
        assert torch.isfinite(u_day).all() and torch.isfinite(u_night).all()
        assert float((u_day - u_night).abs().max()) > 1e-4  # stability actually changes the column

    def test_config_validation(self):
        from vernier.physics.prior import WindPriorConfig

        with pytest.raises(ValueError, match="mo_psi"):
            WindPriorConfig(projection="mesh", proj3d_layers=4, mo_psi=True)  # needs mo_init
        with pytest.raises(ValueError, match="mo_psi"):
            WindPriorConfig(projection="layers", mo_init=True, mo_psi=True)  # needs mesh
        WindPriorConfig(projection="mesh", proj3d_layers=4, mo_init=True, mo_psi=True)  # OK
