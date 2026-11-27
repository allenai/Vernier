"""The one-sided wind spectral ceiling vs the prior (phys_head.spec_weight): zero at or under tau x the prior's band
power, positive and power-lowering above it, blind to smooth large-scale structure, refused without a wind prior,
and wired into phys_head_losses + the two recipe configs."""

from __future__ import annotations

import math

import pytest
import torch

from vernier.phys_head import phys_head_losses, wind_band_power, wind_spectral_excess
from vernier.train import load_cfg

RES, N = 100.0, 144
BANDS = [(500.0, 1000.0), (250.0, 500.0), (200.0, 250.0)]


def _powerlaw(b: int, seed: int, slope: float = -3.6) -> torch.Tensor:
    """(B, 4, 1, N, N) residual-z field, smooth power-law spectrum, wind in channels (0, 1)."""
    g = torch.Generator().manual_seed(seed)
    f = torch.fft.fftfreq(N)
    k = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    k[0, 0] = 1.0
    amp = k ** (slope / 2)
    ph = torch.exp(2j * math.pi * torch.rand(b, 4, 1, N, N, generator=g))
    x = torch.fft.ifft2(amp * ph).real
    return x / x.std()


def _loss(final, base, tau=2.0):
    return wind_spectral_excess(final, base, (0, 1), res_m=RES, bands_m=BANDS, tau=tau, floor_frac=0.01)


def test_zero_when_delivered_equals_prior():
    base = _powerlaw(3, 0)
    loss, diag = _loss(base.clone(), base)
    assert float(loss) == 0.0
    assert abs(diag["spec/wind_excess_raw"]) < 1e-6


def test_under_the_ceiling_costs_nothing_and_has_no_gradient():
    base = _powerlaw(3, 1)
    final = (1.3 * base).requires_grad_(True)  # power x1.69 < tau = 2
    loss, diag = _loss(final, base)
    loss.backward()
    assert final.grad is not None
    assert float(loss.detach()) == 0.0 and float(final.grad.abs().max()) == 0.0
    assert diag["spec/wind_excess_raw"] == pytest.approx(math.log(1.69), abs=1e-4)


def test_fine_noise_is_penalised_and_the_gradient_lowers_only_fine_power():
    base = _powerlaw(2, 2)
    noise = torch.randn(base.shape, generator=torch.Generator().manual_seed(3)) * 0.05
    final = (base + noise).requires_grad_(True)
    loss, diag = _loss(final, base)
    assert float(loss) > 0 and diag["spec/wind_excess_raw_200_250m"] > math.log(
        2.0
    )  # white noise overshoots the finest band
    loss.backward()
    grad = final.grad
    assert grad is not None
    with torch.no_grad():
        stepped = final - 2.0 * grad
        p0 = wind_band_power(final, (0, 1), RES, BANDS)
        p1 = wind_band_power(stepped, (0, 1), RES, BANDS)
        p_prior = wind_band_power(base, (0, 1), RES, BANDS)
        over = p0 > 2.0 * p_prior  # the bands above the ceiling
        assert bool(over.any())
        assert bool((p1[over] < p0[over]).all())  # every overshooting band loses power
        assert torch.allclose(p1[~over], p0[~over], rtol=2e-2)  # bands under the ceiling are left alone
        coarse = [(2000.0, 15000.0)]  # the step leaves the large scales alone
        c0, c1 = wind_band_power(final, (0, 1), RES, coarse), wind_band_power(stepped, (0, 1), RES, coarse)
        assert torch.allclose(c0, c1, rtol=2e-2)
        # thermo channels (2, 3) never get a gradient
        assert float(grad[:, 2:].abs().max()) == 0.0


def test_hann_window_keeps_a_smooth_field_out_of_the_fine_bands():
    yy, xx = torch.meshgrid(torch.arange(N, dtype=torch.float32), torch.arange(N, dtype=torch.float32), indexing="ij")
    smooth = torch.zeros(1, 4, 1, N, N)
    smooth[0, 0, 0] = torch.sin(2 * math.pi * xx / 72) + 0.5 * yy / N  # 7.2 km wave + a ramp (non-periodic)
    fine = wind_band_power(smooth, (0, 1), RES, BANDS)
    total = wind_band_power(smooth, (0, 1), RES, [(200.0, 1e6)])
    assert float(fine.sum() / total) < 1e-4


def test_flat_prior_tile_is_floored_not_unbounded():
    base = _powerlaw(4, 4)
    base[0] = 0.0  # one tile with a perfectly flat prior (open water)
    final = base + 0.01 * torch.randn(base.shape, generator=torch.Generator().manual_seed(5))
    loss, _ = _loss(final, base)
    assert math.isfinite(float(loss)) and float(loss) < 1e3


def test_phys_head_losses_adds_the_weighted_term():
    base = _powerlaw(2, 6)
    final = (base + 0.05 * torch.randn(base.shape, generator=torch.Generator().manual_seed(7))).requires_grad_(True)
    station = torch.tensor(0.4)
    spec = {
        "base_w": 0.0,
        "struct_fc_w": 0.0,
        "pair_corr_w": 0.0,
        "log_s_w": 0.0,
        "spec_w": 0.2,
        "spec_tau": 2.0,
        "spec_bands_m": BANDS,
        "spec_floor_frac": 0.01,
        "res_m": RES,
        "uv_idx": (0, 1),
    }
    loss, parts = phys_head_losses({"final_z": final, "base_z": base}, station, None, None, spec, None, var_diag=False)
    assert float(loss) == pytest.approx(0.4 + 0.2 * float(parts["spec"]), rel=1e-6)
    assert "spec/wind_excess_raw" in parts["band_diag"]
    spec["spec_w"] = 0.0
    loss0, parts0 = phys_head_losses(
        {"final_z": final, "base_z": base}, station, None, None, spec, None, var_diag=False
    )
    assert loss0 is station and "spec" not in parts0


def test_fgn_members_score_the_ensemble_mean():
    """Under FGN (members K x B) the ceiling scores the ensemble mean, never a member (the spread stays free)."""
    from vernier.phys_head import wind_spectral_excess

    g = torch.Generator().manual_seed(4)
    base = torch.randn(2, 4, 1, 32, 32, generator=g) * 0.3
    members = base.unsqueeze(0) + torch.randn(3, 2, 4, 1, 32, 32, generator=g)
    bands = [(500.0, 1600.0), (200.0, 500.0)]
    l_k, _ = wind_spectral_excess(members, base, (2, 3), res_m=100.0, bands_m=bands, tau=2.0, floor_frac=0.01)
    l_m, _ = wind_spectral_excess(members.mean(0), base, (2, 3), res_m=100.0, bands_m=bands, tau=2.0, floor_frac=0.01)
    assert torch.allclose(l_k, l_m)


def test_weighted_spec_term_is_logged():
    from vernier.phys_head import phys_head_log

    spec = {"spec_w": 0.01}
    out = {"delta": torch.zeros(1), "u_final": (torch.zeros(1), torch.zeros(1)), "diag": {}}
    log = phys_head_log(out, {"spec": torch.tensor(2.0)}, spec)
    assert log["phys_head/wloss_spec"] == pytest.approx(0.02)


# --- the extrapolated finest-band reference (phys_head.spec_ref_extrap) --------------------------------------------

B3200 = [(1600.0, 3200.0), (800.0, 1600.0), (600.0, 800.0), (400.0, 600.0), (200.0, 400.0)]
EXTRAP = (800.0, 3200.0, 400.0)


def test_extrapolated_ref_reproduces_a_power_law_and_leaves_other_bands():
    from vernier.phys_head import extrapolated_band_ref

    lnk = torch.tensor([-0.5 * (math.log(lo) + math.log(hi)) for lo, hi in B3200])
    pp = torch.stack([torch.exp(2.0 - 3.0 * lnk), torch.exp(1.0 - 2.0 * lnk)])  # two samples, two slopes
    pp_cut = pp.clone()
    pp_cut[:, 4] = 1e-12  # a prior with ~no power in 200-400 m (no roughness)
    out = extrapolated_band_ref(pp_cut, B3200, EXTRAP)
    assert torch.allclose(out[:, 4], pp[:, 4], rtol=1e-5)  # the power law, recovered per sample
    assert torch.equal(out[:, :4], pp_cut[:, :4])  # the fit and middle bands keep the prior


def test_smooth_prior_no_longer_caps_the_finest_band():
    base = _powerlaw(2, 5)
    fine = torch.fft.fftfreq(N)
    kk = torch.sqrt(fine[:, None] ** 2 + fine[None, :] ** 2)
    lowpass = (kk < 1.0 / 4.2).to(base.dtype)  # cut every wavelength below ~420 m (100 m grid) out of the prior
    smooth = torch.fft.ifft2(torch.fft.fft2(base) * lowpass).real
    plain, d0 = wind_spectral_excess(base.clone(), smooth, (0, 1), res_m=RES, bands_m=B3200, tau=2.5, floor_frac=0.01)
    anch, d1 = wind_spectral_excess(
        base.clone(), smooth, (0, 1), res_m=RES, bands_m=B3200, tau=2.5, floor_frac=0.01, ref_extrap=EXTRAP
    )
    assert float(plain) > 0 and d0["spec/wind_excess_raw_200_400m"] > math.log(2.5)  # the smooth prior caps it
    assert float(anch) == 0.0 and d1["spec/wind_excess_raw_200_400m"] < math.log(
        2.5
    )  # the extrapolated anchor does not
    assert d0["spec/wind_excess_raw_800_1600m"] == pytest.approx(d1["spec/wind_excess_raw_800_1600m"])


# --- objective=fm: the ceiling on the one-step delivered estimate (fm_wind_spectral_excess) ----------------------


def _legacy_spectral_excess(final_z, base_z, idx, *, res_m, bands_m, tau, floor_frac, ref_extrap=None):
    """Verbatim copy of spectral_excess's body before the FM branch (0e65ce55): the regression term must not move."""
    from vernier.phys_head import band_power, extrapolated_band_ref

    if final_z.ndim == base_z.ndim + 1:
        final_z = final_z.mean(0)
    pg = band_power(final_z, idx, res_m, bands_m)
    with torch.no_grad():
        pp = band_power(base_z.detach(), idx, res_m, bands_m)
        if ref_extrap is not None:
            pp = extrapolated_band_ref(pp, bands_m, ref_extrap)
        ref = torch.maximum(pp, floor_frac * pp.mean(0, keepdim=True)).clamp(min=1e-20)
    ratio = torch.log(pg.clamp(min=1e-20)) - torch.log(ref)
    return torch.relu(ratio - math.log(tau)).pow(2).mean(), ratio.detach().mean(0)


@pytest.mark.parametrize("ref_extrap", [None, EXTRAP])
@pytest.mark.parametrize("fgn", [False, True])
def test_regression_ceiling_is_bit_identical_to_the_pre_fm_code(ref_extrap, fgn):
    g = torch.Generator().manual_seed(21)
    base = _powerlaw(3, 22)
    final = base + 0.2 * torch.randn((3, *base.shape) if fgn else base.shape, generator=g)
    kw = dict(res_m=RES, bands_m=B3200, tau=2.5, floor_frac=0.01, ref_extrap=ref_extrap)
    f_new, f_old = final.clone().requires_grad_(True), final.clone().requires_grad_(True)
    loss_new, diag = wind_spectral_excess(f_new, base, (0, 1), **kw)
    loss_old, r_old = _legacy_spectral_excess(f_old, base, (0, 1), **kw)
    assert float(loss_old) > 0
    assert torch.equal(loss_new, loss_old)
    loss_new.backward()
    loss_old.backward()
    assert f_new.grad is not None and f_old.grad is not None
    assert torch.equal(f_new.grad, f_old.grad)
    assert diag["spec/wind_excess_raw"] == float(r_old.mean())
    assert [diag[f"spec/wind_excess_raw_{int(lo)}_{int(hi)}m"] for lo, hi in B3200] == [float(v) for v in r_old]


def _fm(final_hat, base, keep, tau=2.5, ref_extrap=EXTRAP):
    from vernier.phys_head import fm_wind_spectral_excess

    return fm_wind_spectral_excess(
        final_hat, base, keep, res_m=RES, bands_m=B3200, tau=tau, floor_frac=0.01, ref_extrap=ref_extrap
    )


def test_fm_ceiling_is_zero_under_tau_and_has_no_gradient():
    base = _powerlaw(3, 23)[:, 2:]  # the wind pair alone, (B, 2, 1, H, W)
    final = (1.5 * base).requires_grad_(True)  # power x2.25 < tau = 2.5 in every band
    raw, diag = _fm(final, base, torch.ones(3), ref_extrap=None)
    raw.backward()
    assert final.grad is not None
    assert float(raw.detach()) == 0.0 and float(final.grad.abs().max()) == 0.0
    assert diag["spec/wind_excess_raw"] == pytest.approx(math.log(2.25), abs=1e-4)
    assert diag["spec/wind_over_frac"] == 0.0


def test_fm_ceiling_penalises_overpowered_wind_and_its_gradient_lowers_it():
    base = _powerlaw(2, 24)[:, 2:]
    noise = 0.2 * torch.randn(base.shape, generator=torch.Generator().manual_seed(25))
    final = (base + noise).requires_grad_(True)
    raw, diag = _fm(final, base, torch.ones(2))
    assert float(raw) > 0 and diag["spec/wind_excess_raw_200_400m"] > math.log(2.5)
    assert 0 < diag["spec/wind_over_frac"] <= 1
    raw.backward()
    grad = final.grad
    assert grad is not None and bool(torch.isfinite(grad).all()) and float(grad.abs().max()) > 0
    with torch.no_grad():
        raw_stepped, _ = _fm(final - 5.0 * grad, base, torch.ones(2))
    assert float(raw_stepped) < float(raw)


def test_fm_ceiling_uniform_gate_equals_the_regression_term():
    """keep == 1 for every sample: the gate-weighted per-sample mean IS the regression reduction (T = 1)."""
    base = _powerlaw(4, 26)
    final = base + 0.2 * torch.randn(base.shape, generator=torch.Generator().manual_seed(27))
    raw, diag = _fm(final[:, 2:], base[:, 2:], torch.ones(4))
    reg, rdiag = wind_spectral_excess(
        final, base, (2, 3), res_m=RES, bands_m=B3200, tau=2.5, floor_frac=0.01, ref_extrap=EXTRAP
    )
    torch.testing.assert_close(raw, reg, rtol=1e-6, atol=0.0)
    assert diag["spec/wind_excess_raw"] == pytest.approx(rdiag["spec/wind_excess_raw"], rel=1e-5)


def test_fm_ceiling_gate_weights_samples():
    """Sample 0 overshoots, sample 1 does not: the term is sum(per x keep) / sum(keep)."""
    base = _powerlaw(2, 28)[:, 2:]
    final = base.clone()
    final[0] += 0.2 * torch.randn(final[0].shape, generator=torch.Generator().manual_seed(29))
    raw_only0, _ = _fm(final, base, torch.tensor([1.0, 0.0]))
    raw_only1, _ = _fm(final, base, torch.tensor([0.0, 1.0]))
    raw_mix, _ = _fm(final, base, torch.tensor([0.25, 0.75]))
    raw_none, _ = _fm(final, base, torch.zeros(2))
    assert float(raw_only0) > 0 and float(raw_only1) == 0.0 and float(raw_none) == 0.0
    torch.testing.assert_close(raw_mix, 0.25 * raw_only0, rtol=1e-6, atol=0.0)


FIT_BANDS = [(800.0, 1600.0), (1600.0, 3200.0)]  # the 200 m-3.2 km recipe's anchor fit, measured on its own


@pytest.mark.parametrize("narrow", [B3200[1:], B3200[2:]])  # 200 m-1.6 km, 200-800 m
def test_fit_bands_keep_the_wide_ceilings_reference(narrow):
    """phys_head.spec_ref_fit_bands_m: a narrower ceiling (200 m-1.6 km, 200-800 m) with the fit measured on 800 m-3.2 km
    caps every band it shares with the 200 m-3.2 km recipe at exactly that recipe's reference (same per-band excess)."""
    gen = _powerlaw(2, 7)
    f = torch.fft.fftfreq(N)
    lowpass = (torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2) < 1.0 / 4.2).to(gen.dtype)
    prior = torch.fft.ifft2(torch.fft.fft2(_powerlaw(2, 8, slope=-4.2)) * lowpass).real  # ~no power below ~420 m
    _, wide = wind_spectral_excess(gen, prior, (0, 1), res_m=RES, bands_m=B3200, tau=3.5, ref_extrap=EXTRAP)
    _, nar = wind_spectral_excess(
        gen, prior, (0, 1), res_m=RES, bands_m=narrow, tau=3.5, ref_extrap=EXTRAP, ref_fit_bands=FIT_BANDS
    )
    _, own = wind_spectral_excess(gen, prior, (0, 1), res_m=RES, bands_m=narrow, tau=3.5)  # no anchor
    for lo, hi in narrow:
        k = f"spec/wind_excess_raw_{int(lo)}_{int(hi)}m"
        assert nar[k] == pytest.approx(wide[k], rel=1e-6, abs=1e-6)
    assert own["spec/wind_excess_raw_200_400m"] > nar["spec/wind_excess_raw_200_400m"] + 2.0  # the anchor is what binds
    assert "spec/wind_excess_raw_1600_3200m" not in nar  # the fit bands are not capped

