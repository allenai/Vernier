"""Unit tests for the thermo prior (vernier/physics/thermo.py): neutral-reference
bit-exactness, lapse/stability/cap sign physics, flip-equivariance of the
elevation smoothing, coarse->fine lifting, and calibration-grade gradients."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from vernier.physics import ThermoPriorConfig, compute_thermo_prior, elevation_anomaly, smooth_elevation


def test_thermo_config_rejects_nonpositive_divisors():
    # stab_dT0 / td_valley_d / l_coarse are fixed shape-constant DIVISORS in the prior — a
    # zero or negative value would divide-by-zero / invert the physics silently. Defaults
    # (all > 0) construct fine; each bad value is rejected up front.
    assert ThermoPriorConfig().stab_dT0 > 0  # defaults are valid
    with pytest.raises(ValueError, match="stab_dT0"):
        ThermoPriorConfig(stab_dT0=0.0)
    with pytest.raises(ValueError, match="td_valley_d"):
        ThermoPriorConfig(td_valley_d=-1.0)
    with pytest.raises(ValueError, match="l_coarse"):
        ThermoPriorConfig(l_coarse=0.0)
    with pytest.raises(ValueError, match="gamma_eff_max"):
        ThermoPriorConfig(gamma_eff_max=0.0)


DX = 100.0
HW = (64, 64)


def _hill(n=64, h0=500.0, sigma_px=8.0):
    """Gaussian hill on a flat plain: dh > 0 at the crest, < 0 nowhere strongly."""
    y, x = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    r2 = (x - n / 2).square() + (y - n / 2).square()
    return h0 * torch.exp(-r2 / (2 * sigma_px**2))


def _fields(n=64, t0=290.0, td0=280.0):
    t = torch.full((1, 1, n, n), t0)
    td = torch.full((1, 1, n, n), td0)
    return t, td


class TestSmoothElevation:
    def test_constant_field_unchanged(self):
        ele = torch.full((1, 64, 64), 123.0)
        assert torch.allclose(smooth_elevation(ele, DX, 3000.0), ele)

    def test_noop_below_grid_scale(self):
        ele = torch.randn(1, 32, 32) * 100
        assert torch.equal(smooth_elevation(ele, DX, 50.0), ele.float())

    def test_flip_equivariant(self):
        # symmetric kernel + replicate padding => smooth(flip) == flip(smooth) EXACTLY
        # (the augmentation contract; a strided block pooling would break this).
        ele = _hill()[None] + torch.randn(1, 64, 64) * 5
        for dims in ((-1,), (-2,), (-1, -2)):
            a = smooth_elevation(ele.flip(dims), DX, 3000.0)
            b = smooth_elevation(ele, DX, 3000.0).flip(dims)
            assert torch.allclose(a, b, atol=1e-4)

    def test_anomaly_zero_mean_ish_and_crest_positive(self):
        ele = _hill()[None]
        dh = elevation_anomaly(ele, DX, 3000.0)
        assert dh[0, 32, 32] > 0  # crest sits above the smoothed terrain
        assert dh.abs().max() < ele.max()  # anomaly is the sub-grid part, not the full relief


class TestComputeThermoPrior:
    def test_neutral_reference_bit_exact(self):
        t, td = _fields()
        t = t + torch.randn_like(t)
        td = td + torch.randn_like(td)
        cfg = ThermoPriorConfig(gamma_t=0.0, gamma_t_stab=0.0, gamma_td=0.0)
        t_p, td_p = compute_thermo_prior(t, td, _hill()[None], HW, DX, cfg)
        assert t_p is not None and td_p is not None
        assert torch.equal(t_p, t.float()) and torch.equal(td_p, td.float())

    def test_lapse_signs_crest_cooler(self):
        t, td = _fields()
        cfg = ThermoPriorConfig()  # gamma_t=6.5e-3, gamma_td=1.8e-3
        t_p, td_p = compute_thermo_prior(t, td, _hill()[None], HW, DX, cfg)
        assert t_p is not None and td_p is not None
        # crest (dh>0): both cool relative to interp; T falls faster than Td
        d_t = (t_p - t)[0, 0, 32, 32]
        d_td = (td_p - td)[0, 0, 32, 32]
        assert d_t < 0 and d_td < 0 and d_t < d_td
        # far corner (flat plain, dh ~ 0 after smoothing edge effects): tiny change
        assert (t_p - t)[0, 0, 2, 2].abs() < 0.5

    def test_none_passthrough(self):
        t, _ = _fields()
        t_p, td_p = compute_thermo_prior(t, None, _hill()[None], HW, DX, ThermoPriorConfig())
        assert td_p is None and t_p is not None

    def test_coarse_input_lifted(self):
        t9 = torch.full((1, 1, 9, 9), 290.0)
        t_p, _ = compute_thermo_prior(t9, None, _hill()[None], HW, DX, ThermoPriorConfig(), "nearest")
        assert t_p is not None and t_p.shape[-2:] == HW

    def test_stability_bend_inverts_at_night(self):
        t, _ = _fields()
        ele = _hill()[None]
        # strongly stable night: skin much cooler than air -> gamma_eff < 0 -> crest WARMER
        night = dict(t2m=torch.full((1, 1, 64, 64), 290.0), skin_t=torch.full((1, 1, 64, 64), 280.0))
        cfg = ThermoPriorConfig(gamma_t=0.002, gamma_t_stab=0.008)
        t_n, _ = compute_thermo_prior(t, None, ele, HW, DX, cfg, t2m=night["t2m"], skin_t=night["skin_t"])
        assert t_n is not None
        assert (t_n - t)[0, 0, 32, 32] > 0  # inversion: ridge above the cold pool
        # unstable day: skin warmer -> steeper-than-neutral cooling at the crest
        day = dict(t2m=torch.full((1, 1, 64, 64), 290.0), skin_t=torch.full((1, 1, 64, 64), 300.0))
        t_d, _ = compute_thermo_prior(t, None, ele, HW, DX, cfg, t2m=day["t2m"], skin_t=day["skin_t"])
        t_0, _ = compute_thermo_prior(t, None, ele, HW, DX, ThermoPriorConfig(gamma_t=0.002))
        assert t_d is not None and t_0 is not None
        assert (t_d - t)[0, 0, 32, 32] < (t_0 - t)[0, 0, 32, 32] < 0

    def test_gamma_eff_max_caps_the_daytime_bend_only(self):
        t, _ = _fields()
        ele = _hill()[None]
        dh = elevation_anomaly(torch.broadcast_to(ele.float(), t.shape), DX, 3000.0)[0, 0, 32, 32]

        def crest(cfg, skin):
            air, sk = torch.full((1, 1, 64, 64), 290.0), torch.full((1, 1, 64, 64), skin)
            out, _ = compute_thermo_prior(t, None, ele, HW, DX, cfg, t2m=air, skin_t=sk)
            assert out is not None
            return (out - t)[0, 0, 32, 32]

        # uncapped day limit 0.00306 + 0.00812 = 0.0112 K/m, above dry adiabatic
        free = ThermoPriorConfig(gamma_t=0.00306, gamma_t_stab=0.00812)
        capped = ThermoPriorConfig(gamma_t=0.00306, gamma_t_stab=0.00812, gamma_eff_max=0.0098)
        # strongly unstable day (skin - air = 15 K): uncapped runs super-adiabatic, capped sits at 0.0098
        assert crest(free, 305.0) / -dh > 0.0105
        assert crest(capped, 305.0) / -dh == pytest.approx(0.0098, rel=1e-4)
        # night (stable) and mild day (below the cap): identical with or without it
        for skin in (280.0, 291.0):
            assert crest(capped, skin) == pytest.approx(float(crest(free, skin)), abs=1e-6)
        with pytest.raises(ValueError, match="gamma_eff_max"):
            ThermoPriorConfig(gamma_eff_max=0.0)

    def test_td_capped_at_t(self):
        # near-saturated air + a lapse gap would push td above t in valleys; the cap forbids it
        t, td = _fields(t0=285.0, td0=284.9)
        valley = -_hill()[None]
        t_p, td_p = compute_thermo_prior(t, td, valley, HW, DX, ThermoPriorConfig())
        assert t_p is not None and td_p is not None
        assert (td_p <= t_p + 1e-6).all()
        t_pn, td_pn = compute_thermo_prior(t, td, valley, HW, DX, ThermoPriorConfig(td_cap=False))
        assert t_pn is not None and td_pn is not None
        assert (td_pn > t_pn).any()  # the cap was doing real work

    def test_gradients_flow_through_calibrated_scalars(self):
        t, td = _fields()
        t = t + torch.randn_like(t)
        td = td + torch.randn_like(td) - 5.0
        gt = torch.tensor(0.0065, requires_grad=True)
        gts = torch.tensor(0.003, requires_grad=True)
        gtd = torch.tensor(0.0018, requires_grad=True)
        tvk = torch.tensor(1.2, requires_grad=True)
        cfg = ThermoPriorConfig(gamma_t=gt, gamma_t_stab=gts, gamma_td=gtd, td_valley_k=tvk)
        thermo = dict(t2m=torch.full((1, 1, 64, 64), 290.0), skin_t=torch.full((1, 1, 64, 64), 285.0))
        t_p, td_p = compute_thermo_prior(t, td, _hill()[None], HW, DX, cfg, t2m=thermo["t2m"], skin_t=thermo["skin_t"])
        assert t_p is not None and td_p is not None
        (t_p.square().mean() + td_p.square().mean()).backward()
        for p in (gt, gts, gtd, tvk):
            assert p.grad is not None and torch.isfinite(p.grad)

    def test_flip_safety_end_to_end(self):
        # scalar fields + flip-equivariant smoothing => the whole prior commutes with flips
        ele = _hill()[None] + torch.randn(1, 64, 64) * 3
        t = 290.0 + torch.randn(1, 1, 64, 64)
        cfg = ThermoPriorConfig()
        t_p, _ = compute_thermo_prior(t, None, ele, HW, DX, cfg)
        t_pf, _ = compute_thermo_prior(t.flip(-1), None, ele.flip(-1), HW, DX, cfg)
        assert t_p is not None and t_pf is not None
        assert torch.allclose(t_p.flip(-1), t_pf, atol=1e-4)


class TestSplitTdLapse:
    """Optional split dew-point lapse: gamma_td below coarse terrain (dh <= 0), gamma_td_up above."""

    @staticmethod
    def _inputs(td_off=-5.0):
        g = torch.Generator().manual_seed(0)
        t = 290.0 + torch.randn(1, 1, 64, 64, generator=g)
        td = t + td_off + torch.randn(1, 1, 64, 64, generator=g)
        ele = (_hill()[None] - 0.6 * _hill(sigma_px=4.0).roll(20, dims=-1)[None]) + torch.randn(1, 64, 64, generator=g)
        thermo = dict(t2m=torch.full((1, 1, 64, 64), 290.0), skin_t=290.0 + torch.randn(1, 1, 64, 64, generator=g) * 4)
        return t, td, ele, thermo

    def test_default_is_bit_exact_single_lapse(self):
        # gamma_td_up=None (the default) is the single-lapse formula exactly
        t, td, ele, thermo = self._inputs(td_off=-1.0)
        cfg = ThermoPriorConfig(gamma_t=0.00302, gamma_t_stab=0.008797, gamma_td=0.004921)
        assert cfg.gamma_td_up is None
        t_p, td_p = compute_thermo_prior(t, td, ele, HW, DX, cfg, **thermo)
        assert t_p is not None and td_p is not None
        dh = elevation_anomaly(torch.broadcast_to(ele.float(), t.shape), DX, cfg.l_coarse)
        td_ref = torch.minimum(td.float() - cfg.gamma_td * dh, t_p)  # one lapse + cap
        assert torch.equal(td_p, td_ref)
        # and the split with equal slopes is the same field
        _, td_eq = compute_thermo_prior(
            t, td, ele, HW, DX, dataclasses.replace(cfg, gamma_td_up=cfg.gamma_td), **thermo
        )
        assert td_eq is not None and torch.equal(td_eq, td_p)

    def test_each_side_gets_its_own_slope(self):
        t, td, _, _ = self._inputs()
        dh = torch.linspace(-300.0, 300.0, 64).view(1, 1, 1, 64).expand(1, 1, 64, 64)
        cfg = ThermoPriorConfig(gamma_t=0.0, gamma_td=0.005, gamma_td_up=0.0018, td_cap=False)
        _, td_p = compute_thermo_prior(t, td, torch.zeros(1, 64, 64), HW, DX, cfg, dh=dh)
        assert td_p is not None
        delta = td_p - td
        below, above = dh <= 0, dh > 0
        assert torch.allclose(delta[below], -0.005 * dh[below], atol=1e-4)
        assert torch.allclose(delta[above], -0.0018 * dh[above], atol=1e-4)
        # valleys moisten (td up), ridges dry (td down), and the ridge change is the smaller slope
        assert (delta[below & (dh < -1)] > 0).all() and (delta[above] < 0).all()

    def test_split_alone_activates_td(self):
        # gamma_td=0 + gamma_td_up>0: only the ridge side moves, valleys stay at the interp field
        t, td, _, _ = self._inputs()
        dh = torch.linspace(-300.0, 300.0, 64).view(1, 1, 1, 64).expand(1, 1, 64, 64)
        cfg = ThermoPriorConfig(gamma_t=0.0, gamma_td=0.0, gamma_td_up=0.002, td_cap=False)
        _, td_p = compute_thermo_prior(t, td, torch.zeros(1, 64, 64), HW, DX, cfg, dh=dh)
        assert td_p is not None
        assert torch.equal(td_p[dh <= 0], td[dh <= 0]) and (td_p[dh > 0] < td[dh > 0]).all()

    def test_td_cap_still_holds(self):
        # near-saturated air, valley side moistens past t: the cap must still bind with the split on
        t, td, ele, thermo = self._inputs(td_off=-0.05)
        cfg = ThermoPriorConfig(gamma_t=0.00302, gamma_td=0.006, gamma_td_up=0.0001)
        t_p, td_p = compute_thermo_prior(t, td, ele, HW, DX, cfg, **thermo)
        assert t_p is not None and td_p is not None
        assert (td_p <= t_p).all()
        _, td_nc = compute_thermo_prior(t, td, ele, HW, DX, dataclasses.replace(cfg, td_cap=False), **thermo)
        assert td_nc is not None and (td_nc > t_p).any()  # the cap was doing real work

    def test_gradients_reach_both_slopes(self):
        t, td, ele, _ = self._inputs()
        gtd = torch.tensor(0.0049, requires_grad=True)
        gup = torch.tensor(0.0018, requires_grad=True)
        cfg = ThermoPriorConfig(gamma_t=0.0, gamma_td=gtd, gamma_td_up=gup)
        _, td_p = compute_thermo_prior(t, td, ele, HW, DX, cfg)
        assert td_p is not None
        td_p.square().mean().backward()
        for p in (gtd, gup):
            assert p.grad is not None and torch.isfinite(p.grad) and p.grad != 0
