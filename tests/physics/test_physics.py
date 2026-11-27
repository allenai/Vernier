"""The composed wind prior (``compute_wind_prior``) — pure torch, no data, no torchvision.

The regression fixtures (frozen golden statistics) guard refactors of the two solvers.
"""

from __future__ import annotations

import math

import pytest
import torch

from vernier.physics import WindPriorConfig, compute_wind_prior, cos_solar_zenith, solver_knobs

torch.manual_seed(0)

N = 128
# the solve settings of the released configs
_SOLVE = dict(
    proj3d_layers=16, proj3d_vgrowth=1.3, proj3d_iters=1000, proj3d_tol=1e-4, proj3d_anom_l=3000.0, proj3d_pad_px=15
)  # fmt: skip
_MASS = dict(
    H0=1284.0, proj3d_alpha=0.31, proj3d_remove="terrain", proj3d_terrain_sigma_px=1.0,
    speed_k0=-0.9138, speed_k1=0.04046, **solver_knobs("mass"), **_SOLVE,
)  # fmt: skip
_LFSMOM2 = dict(
    H0=547.1, proj3d_alpha=0.3248, speed_k0=-0.7675, speed_k1=0.062, **solver_knobs("lfsmom2"), **_SOLVE
)  # fmt: skip


def _inputs(n: int = N):
    """A north-south ridge with rolling relief under a 6 / 2 m/s background on an 8 x 8 coarse grid."""
    g = torch.Generator().manual_seed(7)
    x = torch.arange(n, dtype=torch.float32) - n / 2
    ridge = 400.0 * torch.exp(-(x**2) / (2 * 16.0**2))
    ele = ridge.view(1, -1).expand(n, n).clone() + 50.0 * torch.randn(n, n, generator=g).cumsum(0).cumsum(1) / n
    u_lr = torch.full((1, 1, 1, 8, 8), 6.0) + 0.5 * torch.randn(1, 1, 1, 8, 8, generator=g)
    v_lr = torch.full((1, 1, 1, 8, 8), 2.0) + 0.5 * torch.randn(1, 1, 1, 8, 8, generator=g)
    return u_lr, v_lr, ele.view(1, 1, 1, n, n)


def _temps(dtemp: float = -4.0):
    t2m = torch.full((1, 1, 1, 8, 8), 285.0)
    return t2m, t2m + dtemp


def _prior(cfg: WindPriorConfig, u_lr, v_lr, ele, **kw):
    return compute_wind_prior(u_lr, v_lr, ele, hw=(N, N), dx=100.0, cfg=cfg, upsample_mode="bicubic", **kw)


class TestComposedPrior:
    @pytest.mark.parametrize("kw", [{}, _MASS, _LFSMOM2], ids=["defaults", "mass", "lfsmom2"])
    def test_shapes_finiteness_magnitudes(self, kw):
        u_lr, v_lr, ele = _inputs()
        cfg = WindPriorConfig(**{**kw, "speed_k0": 0.0, "speed_k1": 0.0})
        u, v = _prior(cfg, u_lr, v_lr, ele)
        assert u.shape == (1, 1, 1, N, N) and v.shape == u.shape
        assert torch.isfinite(u).all() and torch.isfinite(v).all()
        speed = torch.sqrt(u.square() + v.square())
        in_speed = math.sqrt(6.0**2 + 2.0**2)
        assert speed.max() < 3.0 * in_speed  # no runaway amplification on moderate terrain
        assert speed.min() >= 0.0 and speed.mean() > 0.2 * in_speed

    def test_temperatures_are_inert_without_a_consumer(self):
        """With the speed factor off and a fixed alpha nothing reads dtemp: passing t2m / skin_t must be
        byte-identical to not passing them."""
        u_lr, v_lr, ele = _inputs()
        cfg = WindPriorConfig(**{**_MASS, "speed_k0": 0.0, "speed_k1": 0.0})
        t2m, skin = _temps()
        u0, v0 = _prior(cfg, u_lr, v_lr, ele)
        u1, v1 = _prior(cfg, u_lr, v_lr, ele, t2m=t2m, skin_t=skin)
        assert torch.equal(u0, u1) and torch.equal(v0, v1)

    def test_fine_input_skips_the_interpolation(self):
        """A background already on the fine grid passes through: the prior of the lifted field equals the prior
        of the coarse field lifted with the same mode."""
        from vernier.physics import upsample_hw

        u_lr, v_lr, ele = _inputs()
        cfg = WindPriorConfig(**_MASS)
        u0, v0 = _prior(cfg, u_lr, v_lr, ele)
        u1, v1 = _prior(cfg, upsample_hw(u_lr, (N, N), "bicubic"), upsample_hw(v_lr, (N, N), "bicubic"), ele)
        assert torch.equal(u0, u1) and torch.equal(v0, v1)

    @pytest.mark.parametrize("kw", [_MASS, _LFSMOM2], ids=["mass", "lfsmom2"])
    def test_gradients_flow_end_to_end(self, kw):
        u_lr, v_lr, ele = _inputs()
        u_lr = u_lr.requires_grad_(True)
        u, v = _prior(WindPriorConfig(**kw), u_lr, v_lr, ele)
        (u.square().mean() + v.square().mean()).backward()
        assert u_lr.grad is not None and torch.isfinite(u_lr.grad).all() and float(u_lr.grad.abs().sum()) > 0

    def test_momentum_rounds_change_the_field_and_report(self):
        u_lr, v_lr, ele = _inputs()
        mass = WindPriorConfig(**{**_LFSMOM2, **solver_knobs("mass")})
        d_mass: dict = {}
        d_mom: dict = {}
        u0, _ = _prior(mass, u_lr, v_lr, ele, diag=d_mass)
        u1, _ = _prior(WindPriorConfig(**_LFSMOM2), u_lr, v_lr, ele, diag=d_mom)
        assert d_mass["mom_rounds"] == 0 and d_mom["mom_rounds"] == 2 and d_mom["mom_rel_change"] > 0
        # the surface drag slows the wind
        assert float(u1.abs().mean()) < float(u0.abs().mean())

    def test_drag_acts_on_the_surface_layer(self):
        """The sink removes momentum_c * dx * momentum_drag * Cd / momentum_drag_h of the bottom layer's wind per
        round (Cd = (0.4 / ln 10)^2): over flat terrain, where the projection of a uniform wind is the identity,
        two rounds leave (1 - 0.5 * 100 * Cd / 10)^2 of it."""
        u = torch.full((1, 1, 48, 48), 5.0)
        v = torch.zeros_like(u)
        cfg = WindPriorConfig(proj3d_layers=8, proj3d_vgrowth=1.3, proj3d_iters=400, **solver_knobs("lfsmom2"))
        uo, vo = compute_wind_prior(u, v, torch.zeros(48, 48), hw=(48, 48), dx=100.0, cfg=cfg)
        keep = (1.0 - 0.5 * 100.0 * (0.4 / math.log(10.0)) ** 2 / 10.0) ** 2
        mid = uo[..., 12:-12, 12:-12]
        assert torch.allclose(mid, torch.full_like(mid, 5.0 * keep), rtol=0.02)
        assert float(vo.abs().max()) < 0.05

    def test_regression_fixture_mass(self):
        """Frozen golden statistics of the mass solver at the released constants — guards refactors.
        Regenerate ONLY with an intentional numerics change."""
        u_lr, v_lr, ele = _inputs()
        t2m, skin = _temps()
        u, v = _prior(WindPriorConfig(**_MASS), u_lr, v_lr, ele, t2m=t2m, skin_t=skin)
        stats = torch.stack([u.mean(), u.std(), v.mean(), v.std()])
        golden = torch.tensor([2.329780, 0.251148, 0.780752, 0.160042])
        assert torch.allclose(stats, golden, atol=2e-5), f"prior stats drifted: {stats.tolist()}"

    def test_regression_fixture_lfsmom2(self):
        """Frozen golden statistics of the lfsmom2 solver at its calibrated constants."""
        u_lr, v_lr, ele = _inputs()
        t2m, skin = _temps()
        u, v = _prior(WindPriorConfig(**_LFSMOM2), u_lr, v_lr, ele, t2m=t2m, skin_t=skin)
        stats = torch.stack([u.mean(), u.std(), v.mean(), v.std()])
        golden = torch.tensor([1.913357, 0.174854, 0.622182, 0.102327])
        assert torch.allclose(stats, golden, atol=2e-5), f"prior stats drifted: {stats.tolist()}"


class TestConfigValidation:
    @pytest.mark.parametrize(
        "kw, match",
        [
            ({"proj3d_layers": 1}, "proj3d_layers"),
            ({"proj3d_iters": 0}, "proj3d_iters"),
            ({"proj3d_remove": "bogus"}, "proj3d_remove"),
            ({"proj3d_remove": "terrain", "momentum_iters": 2}, "mass solver"),
            ({"proj3d_anom_l": 0.0}, "proj3d_anom_l"),
            ({"proj3d_pad_px": -1}, "proj3d_pad_px"),
            ({"proj3d_terrain_sigma_px": -1.0}, "proj3d_terrain_sigma_px"),
            ({"momentum_iters": -1}, "momentum_iters"),
            ({"momentum_drag": -1.0}, "momentum_drag"),
            ({"momentum_iters": 2, "momentum_drag": 1.0, "momentum_drag_h": 0.0}, "momentum_drag_h"),
            ({"alpha_source": "cloud"}, "alpha_source"),
            ({"alpha_source": "learned"}, "alpha_net"),
        ],
    )
    def test_bad_values_raise(self, kw, match):
        with pytest.raises(ValueError, match=match):
            WindPriorConfig(**kw)

    def test_learned_alpha_needs_the_solar_meta(self):
        from vernier.physics.alpha_net import AlphaNet

        u_lr, v_lr, ele = _inputs()
        cfg = WindPriorConfig(alpha_source="learned", alpha_net=AlphaNet())
        with pytest.raises(ValueError, match="meta"):
            _prior(cfg, u_lr, v_lr, ele)


def test_cos_solar_zenith_day_and_night():
    lat, lon, doy = torch.tensor(40.0), torch.tensor(-105.0), torch.tensor(172.0)
    noon = cos_solar_zenith(lat, lon, doy, torch.tensor(19.0))  # 12 h local solar time
    midnight = cos_solar_zenith(lat, lon, doy, torch.tensor(7.0))
    assert float(noon) > 0.9 and float(midnight) < 0.0
