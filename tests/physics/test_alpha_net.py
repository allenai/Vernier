"""Tests for the learned stability alpha (``vernier.physics.alpha_net``): constant
init, output bounds, feature contract, gradient flow through the mesh solve,
and config validation."""

from __future__ import annotations

import pytest
import torch

from vernier.physics.alpha_net import FEATURES, AlphaNet, build_alpha_features


def _feats(b=2, h=24, w=24):
    speed = torch.full((b, 1, h, w), 3.0)
    yy, xx = torch.meshgrid(torch.arange(float(h)), torch.arange(float(w)), indexing="ij")
    ele = 200.0 * torch.exp(-(((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * 5.0**2)))
    cz = torch.tensor([[[[0.6]]], [[[0.0]]]])  # day sample + night sample
    dtemp = torch.cat([torch.full((1, 1, h, w), 2.0), torch.full((1, 1, h, w), -3.0)])
    cloud = torch.full((b, 1, h, w), 0.3)
    return build_alpha_features(speed, ele, 100.0, cz, dtemp=dtemp, cloud_frac=cloud)


class TestModule:
    def test_constant_init_and_bounds(self):
        """Zero-headed init -> exactly init_alpha everywhere, regardless of inputs;
        arbitrary weights stay inside [alpha_min, alpha_max]."""
        net = AlphaNet(init_alpha=0.8436)
        a = net(_feats())
        assert torch.allclose(a, torch.full_like(a, 0.8436), atol=1e-6)
        for p in net.parameters():  # scramble and re-check bounds
            torch.nn.init.normal_(p, std=3.0)
        a = net(_feats())
        assert float(a.min()) >= 0.2 and float(a.max()) <= 5.0

    def test_feature_contract(self):
        assert FEATURES == ("dtemp", "slope", "cos_zen", "cloud", "speed")
        with pytest.raises(ValueError, match="feature channels"):
            AlphaNet()(torch.zeros(1, 4, 8, 8))

    def test_optional_channels_zero_fill(self):
        f = build_alpha_features(torch.ones(1, 1, 8, 8), torch.zeros(8, 8), 100.0, torch.tensor([[[[0.5]]]]))
        assert f.shape == (1, 5, 8, 8)
        assert float(f[:, 0].abs().max()) == 0.0  # dtemp zero-filled
        assert float(f[:, 3].abs().max()) == 0.0  # cloud zero-filled

    def test_batched_elevation_shapes(self):
        """The real pipeline ships elevation batched — (B,1,H,W) and (B,H,W) must
        both work (the 2026-08-13 first-launch crash was a (H,W)-only assumption)."""
        spd = torch.ones(3, 1, 8, 8)
        cz = torch.full((3, 1, 1, 1), 0.5)
        ramp = torch.arange(64.0).reshape(8, 8)
        f2 = build_alpha_features(spd, ramp, 100.0, cz)
        f4 = build_alpha_features(spd, ramp.expand(3, 1, 8, 8), 100.0, cz)
        f3 = build_alpha_features(spd, ramp.expand(3, 8, 8), 100.0, cz)
        assert f2.shape == f4.shape == f3.shape == (3, 5, 8, 8)
        assert torch.allclose(f2, f4) and torch.allclose(f2, f3)

    def test_day_night_differ_after_training_signal(self):
        """A perturbed (non-constant) net separates the day and night samples."""
        net = AlphaNet()
        head = net.net[-1]
        assert isinstance(head, torch.nn.Linear)
        torch.nn.init.normal_(head.weight, std=1.0)
        a = net(_feats())
        assert float((a[0] - a[1]).abs().max()) > 1e-4


class TestMeshIntegration:
    def _run(self, net):
        from vernier.physics.prior import WindPriorConfig, compute_wind_prior

        cfg = WindPriorConfig(
            projection="mesh",
            proj3d_layers=4,
            proj3d_iters=250,
            jh_enabled=False,
            alpha_source="learned",
            alpha_net=net,
        )
        u_lr = torch.full((1, 1, 1, 5, 5), 3.0)
        v_lr = torch.zeros(1, 1, 1, 5, 5)
        yy, xx = torch.meshgrid(torch.arange(48.0), torch.arange(48.0), indexing="ij")
        ele = 250.0 * torch.exp(-(((xx - 24) ** 2 + (yy - 24) ** 2) / (2 * 5.0**2)))
        z0 = torch.full((48, 48), 0.1)
        meta = {
            "lat": torch.tensor([[[[38.0]]]]),
            "lon": torch.tensor([[[[-120.0]]]]),
            "doy": torch.tensor([[[[172.0]]]]),
            "hour": torch.tensor([[[[20.0]]]]),
        }
        return compute_wind_prior(
            u_lr, v_lr, ele, z0, torch.zeros(48, 48), z0, hw=(48, 48), dx=100.0, cfg=cfg, meta=meta
        )

    def test_constant_init_matches_fixed_alpha(self):
        """alpha_source='learned' at constant init == alpha_source='fixed' with the
        same scalar (stab_alpha_k off) — enabling the net is behavior-preserving."""
        from vernier.physics.prior import WindPriorConfig, compute_wind_prior

        u_l, v_l = self._run(AlphaNet(init_alpha=0.6729))
        cfg = WindPriorConfig(
            projection="mesh", proj3d_layers=4, proj3d_iters=250, jh_enabled=False, proj3d_alpha=0.6729
        )
        u_lr = torch.full((1, 1, 1, 5, 5), 3.0)
        v_lr = torch.zeros(1, 1, 1, 5, 5)
        yy, xx = torch.meshgrid(torch.arange(48.0), torch.arange(48.0), indexing="ij")
        ele = 250.0 * torch.exp(-(((xx - 24) ** 2 + (yy - 24) ** 2) / (2 * 5.0**2)))
        z0 = torch.full((48, 48), 0.1)
        u_f, v_f = compute_wind_prior(u_lr, v_lr, ele, z0, torch.zeros(48, 48), z0, hw=(48, 48), dx=100.0, cfg=cfg)
        assert torch.allclose(u_l, u_f, atol=1e-5) and torch.allclose(v_l, v_f, atol=1e-5)

    def test_gradients_reach_net_parameters(self):
        """End-to-end: a loss on the projected wind back-propagates through the
        implicit-diff solve into every AlphaNet parameter."""
        net = AlphaNet()
        head = net.net[-1]
        assert isinstance(head, torch.nn.Linear)
        torch.nn.init.normal_(head.weight, std=0.5)  # non-constant so features matter
        u, v = self._run(net)
        (u.square().mean() + v.square().mean()).backward()
        grads = [p.grad for p in net.parameters()]
        assert all(g is not None for g in grads)
        assert any(float(g.abs().max()) > 0.0 for g in grads if g is not None)

    def test_config_validation(self):
        from vernier.physics.prior import WindPriorConfig

        with pytest.raises(ValueError, match="alpha_net"):
            WindPriorConfig(projection="mesh", proj3d_layers=4, alpha_source="learned")
        with pytest.raises(ValueError, match="mesh"):
            WindPriorConfig(projection="layers", alpha_source="learned", alpha_net=AlphaNet())
