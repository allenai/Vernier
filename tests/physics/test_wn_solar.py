"""Tests for the WindNinja terrain-aware solar port (``vernier.physics.wn_solar``):
azimuth conventions, slope-incidence physics, terrain shading, surface-property
tiers, and end-to-end integration through compute_wind_prior."""

from __future__ import annotations

import torch

from vernier.physics.wn_solar import slope_corrected_sinpsi, solar_azimuth, wn_surface_props


def _t(v):
    return torch.tensor([float(v)])


class TestAzimuth:
    def test_cardinal_directions_northern_hemisphere(self):
        """Summer solstice at lat 38, lon 0: morning sun in the east (+pi/2-ish),
        solar noon due south (pi), evening west (-pi/2-ish)."""
        lat, lon, doy = _t(38.0), _t(0.0), _t(172.0)
        az_morning = float(solar_azimuth(lat, lon, doy, _t(7.0)))
        az_noon = float(solar_azimuth(lat, lon, doy, _t(12.0)))
        az_evening = float(solar_azimuth(lat, lon, doy, _t(17.0)))
        assert 0.0 < az_morning < torch.pi  # east half
        assert abs(abs(az_noon) - torch.pi) < 0.05  # due south
        assert -torch.pi < az_evening < 0.0  # west half


class TestSlopeIncidence:
    def test_south_facing_beats_north_facing_at_noon(self):
        """NH noon sun from the south: a south-facing slope catches more beam
        than a north-facing one; both bounded by [0, 1]."""
        h, w = 32, 32
        yy = torch.arange(h, dtype=torch.float32).view(h, 1).expand(h, w)
        # y ascends north; elevation rising northward = south-facing slope
        ele_south = (yy * 30.0).view(1, 1, h, w)  # rises to the north
        ele_north = (-yy * 30.0).view(1, 1, h, w)
        cz = torch.tensor([[[[0.7]]]])  # sun fairly high
        az = torch.tensor([[[[3.14159]]]])  # from the south
        p_s = slope_corrected_sinpsi(ele_south, 100.0, cz, az, n_steps=0)
        p_n = slope_corrected_sinpsi(ele_north, 100.0, cz, az, n_steps=0)
        assert float(p_s.mean()) > float(p_n.mean())
        assert 0.0 <= float(p_s.min()) and float(p_s.max()) <= 1.0

    def test_flat_terrain_reduces_to_cos_zenith(self):
        ele = torch.zeros(1, 1, 24, 24)
        cz = torch.tensor([[[[0.6]]]])
        az = torch.tensor([[[[2.0]]]])
        p = slope_corrected_sinpsi(ele, 100.0, cz, az, n_steps=0)
        assert torch.allclose(p, torch.full_like(p, 0.6), atol=1e-5)


class TestShading:
    def test_wall_shadow_at_low_sun(self):
        """A tall N-S ridge with low sun from the east: cells west of the ridge
        (down-sun) are shaded; cells east of it are lit."""
        h, w = 32, 32
        ele = torch.zeros(1, 1, h, w)
        ele[..., :, 15:17] = 800.0  # tall wall
        cz = torch.tensor([[[[0.15]]]])  # low sun
        az = torch.tensor([[[[1.5708]]]])  # from the east
        p = slope_corrected_sinpsi(ele, 100.0, cz, az, n_steps=16)
        west_mean = float(p[..., :, 5:13].mean())  # down-sun of the wall
        east_mean = float(p[..., :, 20:30].mean())  # up-sun side, unshaded
        assert west_mean < 0.02
        assert east_mean > 0.1


class TestSurfaceProps:
    def test_tiers(self):
        z0 = torch.tensor([1.0, 0.2, 0.02])  # forest, shrub, grass
        alb, bow, cg = wn_surface_props(z0)
        assert torch.allclose(alb, torch.tensor([0.10, 0.18, 0.30]))
        assert torch.allclose(bow, torch.tensor([1.0, 1.5, 1.0]))
        assert torch.allclose(cg, torch.tensor([0.15, 0.25, 0.15]))


class TestIntegration:
    def test_mo_psi_with_fidelity_flags(self):
        """compute_wind_prior runs with wn_solar_slope + wn_surface_props on and
        produces a different (finite) field than the flat/scalar version."""
        from vernier.physics.prior import WindPriorConfig, compute_wind_prior

        def run(**flags):
            cfg = WindPriorConfig(
                projection="mesh",
                proj3d_layers=4,
                proj3d_iters=250,
                jh_enabled=False,
                mo_init=True,
                mo_blend=1.0,
                mo_psi=True,
                **flags,
            )
            u_lr = torch.full((1, 1, 1, 5, 5), 3.0)
            v_lr = torch.zeros(1, 1, 1, 5, 5)
            yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
            ele = 300.0 * torch.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 6.0**2)))
            z0 = torch.full((64, 64), 0.6)  # forest tier
            meta = {
                "lat": torch.tensor([[[[38.0]]]]),
                "lon": torch.tensor([[[[-120.0]]]]),
                "doy": torch.tensor([[[[172.0]]]]),
                "hour": torch.tensor([[[[20.0]]]]),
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

        u_flat, _ = run()
        u_fid, v_fid = run(wn_solar_slope=True, wn_surface_props=True)
        assert torch.isfinite(u_fid).all() and torch.isfinite(v_fid).all()
        assert float((u_fid - u_flat).abs().max()) > 1e-5
