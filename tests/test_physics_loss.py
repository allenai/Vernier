"""Analytic tests for `vernier.metrics.physics_loss` / `CurlDivLoss` (div²+curl² on wind)."""

from __future__ import annotations

import pytest
import torch

from vernier.metrics import CurlDivLoss, physics_loss

UV = (2, 3)  # u10/v10 positions in the default [t2m, td, u10, v10] order


def _field(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """(B=1, C=4, T=2, H, W) with junk in the non-wind channels."""
    x = torch.randn(1, 4, 2, *u.shape)
    x[0, UV[0]] = u
    x[0, UV[1]] = v
    return x


def test_uniform_flow_is_zero():
    u = torch.full((16, 16), 3.0)
    v = torch.full((16, 16), -2.0)
    assert float(physics_loss(_field(u, v), UV)) == 0.0


def test_solid_body_rotation_pure_vorticity():
    # u = -ω·y, v = ω·x  →  δ = 0, ζ = 2ω  →  loss = 4ω²
    omega = 0.5
    y, x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    out = physics_loss(_field(-omega * y, omega * x), UV)
    assert out.shape == (1,)
    assert torch.allclose(out, torch.tensor([4 * omega**2]))


def test_pure_divergence():
    # u = a·x, v = a·y  →  δ = 2a, ζ = 0  →  loss = 4a²
    a = 0.25
    y, x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    out = physics_loss(_field(a * x, a * y), UV)
    assert torch.allclose(out, torch.tensor([4 * a**2]))


def test_per_sample_and_differentiable():
    import pytest

    f = torch.randn(3, 4, 2, 60, 60, requires_grad=True)
    with pytest.raises(ValueError, match="grid"):
        physics_loss(torch.randn(1, 4, 1, 2, 2), UV)  # 2×2: too coarse to difference
    out = physics_loss(f, UV)
    assert out.shape == (3,) and torch.all(out > 0)
    out.sum().backward()
    assert f.grad is not None
    g = f.grad[:, list(UV)]
    assert torch.isfinite(f.grad).all() and float(g.abs().sum()) > 0
    assert float(f.grad[:, :2].abs().sum()) == 0.0  # non-wind channels untouched


def test_curl_div_lambda_split():
    # solid-body rotation: pure curl → lam_div has no effect, lam_curl scales linearly
    omega = 0.5
    y, x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    w = torch.stack([-omega * y, omega * x]).view(1, 2, 1, 16, 16)
    assert torch.allclose(CurlDivLoss(lam_div=7.0, lam_curl=1.0)(w), torch.tensor([4 * omega**2]))
    assert torch.allclose(CurlDivLoss(lam_curl=3.0)(w), torch.tensor([12 * omega**2]))
    assert torch.allclose(CurlDivLoss(lam_curl=0.0)(w), torch.tensor([0.0]))  # div of rotation = 0


def test_curl_div_l1_is_pointwise_absolute_and_l2_remains_default():
    # u = -ωy, v = ωx -> curl = 2ω. L1 returns |2ω| while the historical
    # default returns (2ω)^2; use a non-unit magnitude so the two are distinct.
    omega = 0.25
    y, x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    w = torch.stack([-omega * y, omega * x]).view(1, 2, 1, 16, 16)
    assert torch.allclose(CurlDivLoss(reduction="l1")(w), torch.tensor([2 * omega]))
    assert torch.allclose(CurlDivLoss()(w), torch.tensor([(2 * omega) ** 2]))


def test_curl_div_l1_is_applied_independently_inside_each_band():
    torch.manual_seed(7)
    w = torch.randn(2, 2, 1, 48, 48)
    op = CurlDivLoss(lam_div=2.0, lam_curl=3.0, band_weights=[0.5, 1.5, 2.0], reduction="l1")
    div, curl = op._grad_ops(w)
    expected = torch.zeros(2)
    # Public weights are coarse -> fine, matching the reversed internal SWT lists.
    assert op.band_weights is not None
    for weight, db, cb in zip(op.band_weights, op._swt(div)[::-1], op._swt(curl)[::-1]):
        expected += weight * (2.0 * db.abs() + 3.0 * cb.abs()).reshape(2, -1).mean(1)
    bands: dict[str, torch.Tensor] = {}
    assert torch.allclose(op(w, bands_out=bands), expected, atol=1e-6)
    assert list(bands) == ["band1", "band2", "band3"]


def test_curl_div_rejects_unknown_reduction():
    import pytest

    with pytest.raises(ValueError, match="reduction must be 'l1', 'l2', 'fair_crps' or 'fair_energy'"):
        CurlDivLoss(reduction="huber")


@pytest.mark.parametrize("members", [2, 4])
@pytest.mark.parametrize("band_weights", [None, [0.0, 0.5, 2.0]])
@pytest.mark.parametrize("masked", [False, True])
def test_curl_div_fair_crps_matches_pairwise_l1_values_and_gradients(members, band_weights, masked):
    # By linearity, coefficient CRPS must equal mean R1(residual) minus the
    # pairwise R1(residual_i - residual_j) correction. Reuse the established L1
    # path as an independent oracle, including mask erosion and band diagnostics.
    torch.manual_seed(21)
    w = torch.randn(members, 2, 2, 2, 40, 40, requires_grad=True)
    mask = None
    if masked:
        mask = torch.ones(2, 2, 40, 40, dtype=torch.bool)
        mask[0, :, :2] = False
        mask[1] = False  # a sample without valid cells contributes zero
    op = CurlDivLoss(lam_div=0.5, lam_curl=2.0, band_weights=band_weights, reduction="fair_crps")
    l1 = CurlDivLoss(lam_div=0.5, lam_curl=2.0, band_weights=band_weights, reduction="l1")
    expected = torch.zeros(2)
    expected_bands: dict[str, torch.Tensor] = {}
    for i in range(members):
        diag: dict[str, torch.Tensor] = {}
        expected = expected + l1(w[i], mask=mask, bands_out=diag) / members
        for name, term in diag.items():
            expected_bands[name] = expected_bands.get(name, torch.zeros_like(term)) + term / members
        for j in range(i + 1, members):
            diag = {}
            expected = expected - l1(w[i] - w[j], mask=mask, bands_out=diag) / (members * (members - 1))
            for name, term in diag.items():
                expected_bands[name] = expected_bands.get(name, torch.zeros_like(term)) - term / (
                    members * (members - 1)
                )
    actual_bands: dict[str, torch.Tensor] = {}
    actual = op(w, mask=mask, bands_out=actual_bands)
    assert actual.shape == (2,)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    assert actual_bands.keys() == expected_bands.keys()
    for name in expected_bands:
        torch.testing.assert_close(actual_bands[name], expected_bands[name], atol=2e-6, rtol=1e-5)
    expected_grad = torch.autograd.grad(expected.sum(), w, retain_graph=True)[0]
    actual_grad = torch.autograd.grad(actual.sum(), w)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=1e-5)
    assert torch.isfinite(actual_grad).all() and actual_grad.abs().sum() > 0
    if masked:
        assert actual[1] == 0 and torch.count_nonzero(actual_grad[:, 1]) == 0


@pytest.mark.parametrize(
    "coefficients, expected", [([1.0, -1.0], 0.0), ([1.0, 2.0], 1.0), ([1.0, 1.0, -1.0, -1.0], 1 / 3)]
)
def test_curl_div_fair_crps_scores_signed_coefficients(coefficients, expected):
    # Unit divergence at every pixel (curl zero). Squaring/abs BEFORE the
    # ensemble score would destroy the distinction between opposite signs.
    y, x = torch.meshgrid(torch.arange(20.0), torch.arange(20.0), indexing="ij")
    w = torch.stack([x, torch.zeros_like(y)]).view(1, 2, 1, 20, 20)
    ensemble = torch.stack([c * w for c in coefficients]).requires_grad_()
    op = CurlDivLoss(band_weights=[1.0, 1.0], reduction="fair_crps")
    score = op(ensemble)
    torch.testing.assert_close(score, torch.tensor([expected]))
    score.sum().backward()
    assert ensemble.grad is not None and torch.isfinite(ensemble.grad).all()
    if expected == 0:
        assert torch.count_nonzero(ensemble.grad) == 0


def test_curl_div_fair_crps_mask_does_not_leak_and_requires_ensemble():
    torch.manual_seed(22)
    w = torch.randn(2, 1, 2, 1, 40, 40)
    changed = w.clone()
    changed[..., :2, :] = 1000
    mask = torch.ones(1, 1, 40, 40)
    mask[..., :2, :] = 0
    op = CurlDivLoss(band_weights=[0, 1, 1], reduction="fair_crps")
    torch.testing.assert_close(op(w, mask=mask), op(changed, mask=mask))
    with pytest.raises(ValueError, match="K >= 2"):
        op(w[:1])
    with pytest.raises(ValueError, match="K >= 2"):
        op(w[0])


def test_curl_div_linearity_error_equals_matching():
    # div/curl are linear: the penalty on the error e = a − b equals matching a's
    # div/curl to b's — the algebraic identity behind phys.target=sims.
    torch.manual_seed(0)
    a, b = torch.randn(2, 2, 1, 20, 20), torch.randn(2, 2, 1, 20, 20)
    op = CurlDivLoss()

    def divcurl(w):
        u, v = w.float().reshape(-1, 2, 20, 20).unbind(1)
        u, v = u.unsqueeze(1), v.unsqueeze(1)
        return op._dx(u) + op._dy(v), op._dx(v) - op._dy(u)

    da, ca = divcurl(a)
    db, cb = divcurl(b)
    direct = ((da - db).square() + (ca - cb).square()).reshape(2, -1).mean(1)
    assert torch.allclose(op(a - b), direct, atol=1e-6)


def test_band_none_matches_single_scale():
    # band_weights=None is bit-identical to the single-scale full-res path.
    torch.manual_seed(1)
    f = torch.randn(2, 4, 2, 48, 48)
    assert torch.equal(CurlDivLoss()(f[:, list(UV)]), physics_loss(f, UV))


def test_swt_telescopes():
    # the à-trous bands sum back to the input exactly (Burt–Adelson identity).
    torch.manual_seed(2)
    op = CurlDivLoss(band_weights=[1.0, 1.0, 1.0, 1.0, 1.0])  # J=4
    f = torch.randn(3, 1, 96, 96)
    assert torch.allclose(torch.stack(op._swt(f)).sum(0), f, atol=1e-6)  # torch.stack().sum(), not builtin sum() (mypy)


def test_sinusoid_band_localization_and_shift_invariance():
    # A 6 px wavelength sinusoid lands its div energy overwhelmingly in band4 (4–8 px;
    # coarse-first naming: band1=coarse … band5=finest), and shifting it by 1 px changes
    # each band loss by ≪1% (shift-invariance — the property avg_pool2d lacked).
    y, x = torch.meshgrid(torch.arange(96.0), torch.arange(96.0), indexing="ij")
    op = CurlDivLoss(band_weights=[1.0] * 5)  # J=4: bands 2–4, 4–8, 8–16, 16–32 px + coarse

    def bands_for(shift: float) -> dict[str, torch.Tensor]:
        u = torch.sin(2 * torch.pi * (x + shift) / 6.0)
        w = torch.stack([u, torch.zeros_like(u)]).view(1, 2, 1, 96, 96)
        out: dict[str, torch.Tensor] = {}
        op(w, bands_out=out)
        return out

    b0 = bands_for(0.0)
    total = sum(float(v) for v in b0.values())
    assert max(b0, key=lambda k: float(b0[k])) == "band4"
    assert float(b0["band4"]) / total > 0.5
    b1 = bands_for(1.0)
    for k in b0:
        rel = abs(float(b1[k]) - float(b0[k])) / max(float(b0[k]), 1e-12)
        assert rel < 0.01, f"{k}: shift changed the band loss by {rel:.2%}"


def test_constant_field_zero_every_band():
    w = torch.stack([torch.full((32, 32), 3.0), torch.full((32, 32), -2.0)]).view(1, 2, 1, 32, 32)
    out: dict[str, torch.Tensor] = {}
    assert float(CurlDivLoss(band_weights=[1.0, 1.0, 1.0])(w, bands_out=out)) == 0.0
    assert all(float(v) == 0.0 for v in out.values())


def test_coarse_field_invariant_to_band_structure():
    # Solid-body rotation: curl is CONSTANT (2ω) → every detail band is exactly 0 and the
    # coarse residual (band1 = band_weights[0], coarse-first) carries it all, so any band
    # structure with coarse weight 1 returns the single-scale value 4ω² — units no longer
    # depend on the banding (unlike pool's p²).
    omega = 0.5
    y, x = torch.meshgrid(torch.arange(48.0), torch.arange(48.0), indexing="ij")
    w = torch.stack([-omega * y, omega * x]).view(1, 2, 1, 48, 48)
    ref = torch.tensor([4 * omega**2])
    assert torch.allclose(CurlDivLoss()(w), ref)
    assert torch.allclose(CurlDivLoss(band_weights=[1.0, 9.0])(w), ref, atol=1e-6)  # J=1, junk detail wt
    assert torch.allclose(CurlDivLoss(band_weights=[1.0, 5.0, 7.0, 3.0])(w), ref, atol=1e-6)  # J=3


def test_band_mask_no_leak_and_guards():
    import pytest

    # A spike confined to masked-out cells must not change ANY band term (stencil +
    # per-level erosion) — the strong no-leak property.
    torch.manual_seed(3)
    w = torch.randn(1, 2, 1, 64, 64)
    w2 = w.clone()
    w2[..., :2, :] = 100.0  # spike rows at the mask border
    mask = torch.ones(1, 1, 64, 64)
    mask[..., :2, :] = 0.0
    op = CurlDivLoss(band_weights=[1.0, 1.0, 1.0])  # J=2
    o1: dict[str, torch.Tensor] = {}
    o2: dict[str, torch.Tensor] = {}
    l1, l2 = op(w, mask=mask, bands_out=o1), op(w2, mask=mask, bands_out=o2)
    assert torch.allclose(l1, l2, atol=1e-5)
    for k in o1:
        assert torch.allclose(o1[k], o2[k], atol=1e-5), k
    with pytest.raises(ValueError, match=">= 2 entries"):
        CurlDivLoss(band_weights=[1.0])
    with pytest.raises(ValueError, match="too small"):
        CurlDivLoss(band_weights=[1.0] * 6)(torch.randn(1, 2, 1, 40, 40))  # J=5 needs > 64 px


def test_curl_div_mask_erosion():
    # A defect on the mask border must not leak into the penalty: value spikes at
    # masked-out cells (and anything within the 3x3 stencil of them) are ignored.
    y, x = torch.meshgrid(torch.arange(20.0), torch.arange(20.0), indexing="ij")
    w = torch.stack([3.0 * torch.ones_like(x), -2.0 * torch.ones_like(x)]).view(1, 2, 1, 20, 20)
    w2 = w.clone()
    w2[..., 0, :] = 100.0  # spike row at the mask border
    mask = torch.ones(1, 1, 20, 20)
    mask[..., 0, :] = 0.0  # spike row invalid
    op = CurlDivLoss()
    assert float(op(w2, mask=mask)) == 0.0  # eroded away → the uniform interior has zero div/curl
    assert float(op(w2)) > 0.0  # unmasked, the spike row bites
    assert op(w2, mask=mask).shape == (1,)
    # bool masks work too (the sketch's max_pool erosion needs float — handled inside)
    assert float(op(w2, mask=mask.bool())) == 0.0


# --- GradBandLoss: the scalar (t2m/td) analogue --------------------------------------


def test_grad_linear_ramp_analytic():
    # f = a·x + b·y → |∇f|² = a² + b² everywhere → loss = a² + b² (single-scale)
    from vernier.metrics import GradBandLoss

    a, b = 0.5, -0.25
    y, x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    f = (a * x + b * y).view(1, 1, 1, 16, 16)
    assert torch.allclose(GradBandLoss()(f), torch.tensor([a**2 + b**2]))


def test_grad_constant_blind():
    # constant offsets are invisible — levels stay station-anchored (the design point)
    from vernier.metrics import GradBandLoss

    torch.manual_seed(0)
    f = torch.randn(2, 2, 1, 32, 32)
    op = GradBandLoss(band_weights=[1.0, 1.0, 1.0])
    assert torch.allclose(op(f), op(f + 273.15), atol=1e-4)
    assert float(op(torch.full((1, 1, 1, 32, 32), 285.0))) == 0.0


def test_grad_equals_duplicated_curl_div_identity():
    # the delegation identity: for w=(f,f), 0.5·div² + 0.5·curl² = f_x² + f_y², per band
    from vernier.metrics import GradBandLoss

    torch.manual_seed(1)
    f = torch.randn(2, 1, 1, 48, 48)
    op = GradBandLoss(band_weights=[1.0, 1.0, 1.0])

    def manual(field):  # banded |∇f|² computed directly with the same stencils/ladder
        inner = op.op
        g = field.reshape(-1, 1, 48, 48)
        fx, fy = inner._dx(g), inner._dy(g)
        tot: torch.Tensor | float = 0.0
        for gx, gy in ((fx, fy),):
            for bx, by in zip(inner._swt(gx), inner._swt(gy)):
                tot = tot + (bx.square() + by.square()).reshape(2, -1).mean(1)
        return tot

    assert torch.allclose(op(f), manual(f), atol=1e-5)


def test_grad_multichannel_folds_to_mean():
    # (t2m, td) stacked → the per-sample loss is the mean of the per-channel losses
    from vernier.metrics import GradBandLoss

    torch.manual_seed(2)
    f1, f2 = torch.randn(1, 1, 1, 24, 24), torch.randn(1, 1, 1, 24, 24)
    op = GradBandLoss()
    both = op(torch.cat([f1, f2], dim=1))
    assert torch.allclose(both, (op(f1) + op(f2)) / 2.0, atol=1e-6)


def test_grad_band_localization_kills_speckle():
    # per-pixel noise is a FINE-band phenomenon: with the production [0,1,1,1,1] ladder a
    # noisy field pays >10x what its 8px-smoothed version pays — the anti-speckle mechanism.
    from vernier.metrics import GradBandLoss

    torch.manual_seed(3)
    noise = torch.randn(1, 1, 1, 96, 96)
    smooth = torch.nn.functional.avg_pool2d(noise.view(1, 1, 96, 96), 9, 1, 4).view(1, 1, 1, 96, 96)
    op = GradBandLoss(band_weights=[0.0, 1.0, 1.0, 1.0, 1.0])
    assert float(op(noise)) > 10.0 * float(op(smooth))


def test_grad_mask_and_differentiable():
    from vernier.metrics import GradBandLoss

    torch.manual_seed(4)
    f = torch.randn(2, 2, 1, 40, 40, requires_grad=True)
    op = GradBandLoss(band_weights=[1.0, 1.0, 1.0])
    full = op(f, mask=torch.ones(2, 1, 40, 40))
    assert torch.allclose(full, op(f), atol=1e-6)  # all-ones mask == no mask
    # spike confined to masked-out rows must not change any band (no-leak, as CurlDivLoss)
    f2 = f.detach().clone()
    f2[..., :2, :] = 1e3
    mask = torch.ones(2, 1, 40, 40)
    mask[..., :2, :] = 0.0
    assert torch.allclose(op(f.detach(), mask=mask), op(f2, mask=mask), atol=1e-4)
    out = op(f)
    assert out.shape == (2,)
    out.sum().backward()
    assert f.grad is not None and torch.isfinite(f.grad).all() and float(f.grad.abs().sum()) > 0
