"""Tests for the WindNinja cloud-cover stability alpha port (Path A component 1,
``vernier.physics.wn_alpha``): exact parity with stability.cpp's class table and the
Holtslag & van Ulden Qsw formula, plus end-to-end mesh integration."""

from __future__ import annotations

import math

import pytest
import torch

from vernier.physics.wn_alpha import holtslag_qsw, pasquill_alpha, wn_cloud_alpha


def _scalar(qsw, speed, cc=0.0) -> float:
    v = float(pasquill_alpha(torch.tensor([float(qsw)]), torch.tensor([float(speed)]), torch.tensor([float(cc)])))
    return round(v, 4)  # fp32 storage of 0.2 vs python float literals


class TestPasquillTable:
    def test_exact_class_table(self):
        """Spot-check every branch of stability.cpp SetAlphaField."""
        # strong insolation (Qsw > 600)
        assert _scalar(700, 1.0) == 5.0  # A
        assert _scalar(700, 2.5) == 4.25  # AB
        assert _scalar(700, 4.0) == 3.5  # B
        assert _scalar(700, 6.0) == 2.0  # C
        # moderate (350 < Qsw <= 600)
        assert _scalar(400, 1.0) == 4.25  # AB
        assert _scalar(400, 2.5) == 3.5  # B
        assert _scalar(400, 4.0) == 2.75  # BC
        assert _scalar(400, 5.5) == 1.5  # CD
        assert _scalar(400, 7.0) == 1.0  # D
        # slight (0 < Qsw <= 350)
        assert _scalar(100, 1.0) == 3.5  # B
        assert _scalar(100, 4.0) == 2.0  # C
        assert _scalar(100, 6.0) == 1.0  # D
        # night, cloudy (cc > 0.5)
        assert _scalar(0, 1.0, cc=0.8) == 0.5  # E
        assert _scalar(0, 4.0, cc=0.8) == 1.0  # D
        # night, clear
        assert _scalar(0, 1.0, cc=0.1) == 0.2  # F
        assert _scalar(0, 4.0, cc=0.1) == 0.5  # E
        assert _scalar(0, 6.0, cc=0.1) == 1.0  # D

    def test_boundary_semantics_match_cpp(self):
        """The C++ uses strict > for Qsw bands and < for speed — Qsw == 600 falls to
        the moderate band, speed == 2.0 falls to the next class."""
        assert _scalar(600.0, 1.0) == 4.25  # moderate/AB, not strong/A
        assert _scalar(700.0, 2.0) == 4.25  # AB (speed < 2 is strict)
        assert _scalar(0.0, 1.0, cc=0.5) == 0.2  # cc > 0.5 is strict -> clear-night branch

    def test_holtslag_formula(self):
        """Qsw = (990 sinPsi - 30)(1 - 0.75 CC^3.4), clamped at 0 (cellDiurnal.cpp)."""
        # overhead sun, clear sky
        q = float(holtslag_qsw(torch.tensor(1.0), torch.tensor(0.0)))
        assert q == pytest.approx(960.0)
        # overhead sun, full overcast
        q = float(holtslag_qsw(torch.tensor(1.0), torch.tensor(1.0)))
        assert q == pytest.approx(960.0 * 0.25)
        # sun below horizon -> 0 (the a2=-30 term cannot go negative)
        assert float(holtslag_qsw(torch.tensor(-0.2), torch.tensor(0.0))) == 0.0
        # 30 deg elevation, half cloud
        sin_psi = math.sin(math.radians(30.0))
        expect = (990.0 * sin_psi - 30.0) * (1.0 - 0.75 * 0.5**3.4)
        assert float(holtslag_qsw(torch.tensor(sin_psi), torch.tensor(0.5))) == pytest.approx(expect, rel=1e-6)

    def test_percent_conversion(self):
        """wn_cloud_alpha treats cloud as HRRR percent by default: 80 (%) at night
        must land in the cloudy branch, exactly like 0.8 fraction."""
        speed = torch.full((1, 4, 4), 1.0)
        night = torch.tensor(-0.1)
        a_pct = wn_cloud_alpha(torch.full((1, 4, 4), 80.0), speed, night)
        a_frac = wn_cloud_alpha(torch.full((1, 4, 4), 0.8), speed, night, cloud_is_percent=False)
        assert torch.equal(a_pct, a_frac)
        assert round(float(a_pct.flatten()[0]), 4) == 0.5  # E


class TestMeshIntegration:
    def test_cloud_alpha_day_night_flow_regimes(self):
        """End-to-end through compute_wind_prior: clear-day-calm crops get alpha 5
        (flow-over), clear-night-calm get 0.2 (flow-around) — night must deflect
        MORE around a hill than day, all else equal."""
        from vernier.physics.prior import WindPriorConfig, compute_wind_prior

        def run(hour: float):
            cfg = WindPriorConfig(
                projection="mesh", proj3d_layers=4, proj3d_iters=300, jh_enabled=False, alpha_source="cloud"
            )
            torch.manual_seed(0)
            u_lr = torch.full((1, 1, 1, 5, 5), 1.5)  # calm-ish -> extreme classes
            v_lr = torch.zeros(1, 1, 1, 5, 5)
            yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
            ele = 350.0 * torch.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 6.0**2)))
            z0 = torch.full((64, 64), 0.1)
            meta = {
                "lat": torch.tensor([[[[38.0]]]]),
                "lon": torch.tensor([[[[-120.0]]]]),
                "doy": torch.tensor([[[[172.0]]]]),  # summer solstice
                "hour": torch.tensor([[[[hour]]]]),  # UTC
            }
            cloud = torch.zeros(1, 1, 5, 5)  # clear sky (percent)
            u, v = compute_wind_prior(
                u_lr, v_lr, ele, z0, torch.zeros(64, 64), z0, hw=(64, 64), dx=100.0, cfg=cfg, meta=meta, cloud=cloud
            )
            dv_dx = 0.5 * (v[..., 1:-1, 2:] - v[..., 1:-1, :-2])
            du_dy = 0.5 * (u[..., 2:, 1:-1] - u[..., :-2, 1:-1])
            return float((dv_dx - du_dy).abs().mean())

        curl_noon = run(20.0)  # ~noon local at lon -120 (UTC-8)
        curl_midnight = run(8.0)  # ~midnight local
        assert curl_midnight > curl_noon  # stable night -> alpha 0.2 -> more flow-around

    def test_requires_cloud_and_meta(self):
        from vernier.physics.prior import WindPriorConfig, compute_wind_prior

        cfg = WindPriorConfig(projection="mesh", proj3d_layers=4, alpha_source="cloud", jh_enabled=False)
        u_lr = torch.zeros(1, 1, 1, 5, 5)
        ele = torch.zeros(64, 64)
        z0 = torch.full((64, 64), 0.1)
        with pytest.raises(ValueError, match="hrrr_cloud"):
            compute_wind_prior(u_lr, u_lr, ele, z0, torch.zeros(64, 64), z0, hw=(64, 64), dx=100.0, cfg=cfg)

    def test_config_validation(self):
        from vernier.physics.prior import WindPriorConfig

        with pytest.raises(ValueError, match="alpha_source"):
            WindPriorConfig(alpha_source="nope")
        with pytest.raises(ValueError, match="mesh"):
            WindPriorConfig(projection="layers", alpha_source="cloud")
        WindPriorConfig(projection="mesh", proj3d_layers=4, alpha_source="cloud")  # OK
