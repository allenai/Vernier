"""Count-normalized per-band fair ES on signed joint div/curl fields."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vernier.metrics import CurlDivLoss


def _reference(op, w, mask, *, normalize=True):
    """Reuse only linear stencils/bands; score independent vectors in Python loops."""
    k, b, _, t, h, width = w.shape
    div, curl = op._grad_ops(w.float().flatten(0, 1))
    db = op._swt(div)[::-1] if op.band_weights is not None else [div]
    cb = op._swt(curl)[::-1] if op.band_weights is not None else [curl]
    masks: list[torch.Tensor | None] = [None] * len(db)
    if mask is not None:
        m = -F.max_pool2d(-mask.float().reshape(b * t, 1, h, width), 3, 1)
        if op.band_weights is None:
            masks = [m]
        else:
            details = []
            for j in range(op.J):
                m = op._erode(m, 2**j)
                details.append(m)
            masks = [details[-1], *details[::-1]]
    bands = []
    for d, c, band_mask in zip(db, cb, masks):
        vectors = torch.cat([op.lam_div * d, op.lam_curl * c], dim=1).reshape(k, b, t, 2, h - 2, width - 2)
        valid = (
            torch.ones(b, t, h - 2, width - 2, dtype=torch.bool)
            if band_mask is None
            else band_mask.reshape(b, t, h - 2, width - 2).bool()
        )
        samples = []
        for bi in range(b):
            frames = []
            for ti in range(t):
                if not valid[bi, ti].any():
                    continue
                x = vectors[:, bi, ti, :, valid[bi, ti]].reshape(k, -1)
                score = sum(torch.linalg.vector_norm(x[i]) for i in range(k)) / k
                score = score - sum(
                    torch.linalg.vector_norm(x[i] - x[j]) for i in range(k) for j in range(i + 1, k)
                ) / (k * (k - 1))
                if normalize:
                    score = score / x.shape[1] ** 0.5
                frames.append(score)
            samples.append(torch.stack(frames).mean() if frames else vectors[:, bi].sum() * 0)
        bands.append(torch.stack(samples))
    return sum(wt * term for wt, term in zip(op.band_weights or [1.0], bands)), bands


@pytest.mark.parametrize("members", [2, 4])
@pytest.mark.parametrize("band_weights", [None, [0.0, 1.0], [0.3, 0.7, 1.2]])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("normalization", [None, "sqrt_count"])
def test_joint_es_matches_loop_reference_and_gradients(members, band_weights, masked, normalization):
    torch.manual_seed(79)
    w = torch.randn(members, 3, 2, 2, 24, 24, requires_grad=True)
    mask = None
    if masked:
        mask = torch.ones(3, 2, 24, 24, dtype=torch.bool)
        mask[0, 0, :3] = False  # different counts, equal nonempty frame weighting
        mask[1, 1] = False  # skip this empty time, not half-weight the sample
        mask[2] = False  # all-empty patch is a finite differentiable zero
    op = CurlDivLoss(
        lam_div=0.5,
        lam_curl=2.0,
        band_weights=band_weights,
        reduction="fair_energy",
        **({} if normalization is None else {"energy_normalization": normalization}),
    )
    expected, bands = _reference(op, w, mask)
    actual_bands: dict[str, torch.Tensor] = {}
    actual = op(w, mask=mask, bands_out=actual_bands)
    torch.testing.assert_close(actual, expected)
    assert actual.shape == (3,)
    if band_weights is not None:
        assert list(actual_bands) == [f"band{i + 1}" for i in range(len(bands))]
        for i, band in enumerate(bands):
            torch.testing.assert_close(actual_bands[f"band{i + 1}"], band)
    grad = torch.autograd.grad(actual.sum(), w, retain_graph=True)[0]
    ref_grad = torch.autograd.grad(expected.sum(), w)[0]
    torch.testing.assert_close(grad, ref_grad, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    if masked:
        assert actual[2] == 0 and torch.count_nonzero(grad[:, 2]) == 0
    torch.testing.assert_close(op(w.flip(0), mask=mask), actual)


@pytest.mark.parametrize("size", [9, 17])
def test_es_default_normalizes_pixel_count_and_retains_signed_coefficients(size):
    # Unit divergence, zero curl: both channels count, giving RMS 1/sqrt(2).
    y, x = torch.meshgrid(torch.arange(float(size)), torch.arange(float(size)), indexing="ij")
    w = torch.stack([x, y * 0]).view(1, 2, 1, size, size)
    op = CurlDivLoss(reduction="fair_energy")
    assert op.energy_normalization == "sqrt_count"
    torch.testing.assert_close(op(torch.stack([w, w])), torch.tensor([2**-0.5]))
    # K=2 opposite signed coefficient vectors attain zero for this draw, even
    # though the individual fields have nonzero derivatives. Do not abs first.
    opposite = torch.stack([w, -w]).requires_grad_()
    score = op(opposite)
    torch.testing.assert_close(score, torch.zeros(1))
    score.sum().backward()
    assert opposite.grad is not None and torch.isfinite(opposite.grad).all()


@pytest.mark.parametrize("size", [9, 17, 144])
def test_normalized_es_counts_both_channels_and_removes_size_scaling(size):
    y, x = torch.meshgrid(torch.arange(float(size)), torch.arange(float(size)), indexing="ij")
    w = torch.stack([x, y * 0]).view(1, 2, 1, size, size)
    op = CurlDivLoss(reduction="fair_energy", energy_normalization="sqrt_count")
    # Unit div and zero curl are BOTH valid coordinates, so RMS is 1/sqrt(2).
    torch.testing.assert_close(op(torch.stack([w, w])), torch.tensor([2**-0.5]))


def test_normalized_es_matches_raw_weight_rescaling_in_every_production_band():
    torch.manual_seed(82)
    w = torch.randn(2, 1, 2, 1, 144, 144, requires_grad=True)
    norm = CurlDivLoss(reduction="fair_energy", band_weights=[0, 1, 1, 1, 1], energy_normalization="sqrt_count")
    nb: dict[str, torch.Tensor] = {}
    divisor = (2 * 142 * 142) ** 0.5
    # Historical raw scaling is computed only by the independent reference,
    # never by a selectable raw mode in the production DivCurl operator.
    raw, rb = _reference(norm, w, None, normalize=False)
    expected, actual = raw / divisor, norm(w, bands_out=nb)
    torch.testing.assert_close(actual, expected)
    for i, band in enumerate(rb):
        torch.testing.assert_close(nb[f"band{i + 1}"], band / divisor)
    g0 = torch.autograd.grad(expected.sum(), w, retain_graph=True)[0]
    g1 = torch.autograd.grad(actual.sum(), w)[0]
    torch.testing.assert_close(g1, g0)


@pytest.mark.parametrize("reduction", ["l1", "l2", "fair_crps"])
def test_energy_normalization_leaves_other_reductions_unchanged(reduction):
    torch.manual_seed(83)
    w = torch.randn(2, 1, 2, 1, 16, 16) if reduction == "fair_crps" else torch.randn(1, 2, 1, 16, 16)
    raw = CurlDivLoss(reduction=reduction, band_weights=[0, 1], energy_normalization="none")
    norm = CurlDivLoss(reduction=reduction, band_weights=[0, 1], energy_normalization="sqrt_count")
    assert torch.equal(raw(w), norm(w))


@pytest.mark.parametrize("normalization", ["none", "mean"])
def test_es_rejects_raw_and_unknown_normalization(normalization):
    with pytest.raises(ValueError, match="energy_normalization"):
        CurlDivLoss(reduction="fair_energy", energy_normalization=normalization)


def test_joint_es_couples_div_and_curl_not_separate_marginal_scores():
    y, x = torch.meshgrid(torch.arange(12.0), torch.arange(12.0), indexing="ij")
    divergence = torch.stack([x, y * 0]).view(1, 2, 1, 12, 12)
    curl = torch.stack([x * 0, x]).view(1, 2, 1, 12, 12)
    # Joint vectors (1,0), (0,1): every marginal fair CRPS is zero, joint ES>0.
    w = torch.stack([divergence, curl])
    assert CurlDivLoss(reduction="fair_crps")(w).item() == 0
    torch.testing.assert_close(CurlDivLoss(reduction="fair_energy")(w), torch.tensor([2**-0.5 - 0.5]))


@pytest.mark.parametrize("bad_value", [1000.0, float("nan")])
@pytest.mark.parametrize("normalization", [None, "sqrt_count"])
def test_es_mask_erosion_prevents_invalid_cells_leaking(bad_value, normalization):
    torch.manual_seed(80)
    w = torch.randn(2, 1, 2, 1, 32, 32)
    changed = w.clone()
    changed[..., :2, :] = bad_value
    changed.requires_grad_()
    mask = torch.ones(1, 1, 32, 32)
    mask[..., :2, :] = 0
    op = CurlDivLoss(
        band_weights=[0, 1, 1],
        reduction="fair_energy",
        **({} if normalization is None else {"energy_normalization": normalization}),
    )
    loss = op(changed, mask=mask)
    torch.testing.assert_close(loss, op(w, mask=mask))
    loss.sum().backward()
    assert changed.grad is not None and torch.isfinite(changed.grad).all()
    assert torch.count_nonzero(changed.grad[..., :2, :]) == 0


def test_es_rejects_missing_ensemble_and_bad_weights():
    op = CurlDivLoss(reduction="fair_energy")
    for shape in [(1, 2, 1, 8, 8), (1, 1, 2, 1, 8, 8)]:
        with pytest.raises(ValueError, match="K >= 2"):
            op(torch.zeros(shape))
    for weight in [-1.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="finite and nonnegative"):
            CurlDivLoss(lam_div=weight, reduction="fair_energy")
        with pytest.raises(ValueError, match="finite and nonnegative"):
            CurlDivLoss(lam_curl=weight, reduction="fair_energy")
    w = torch.randn(2, 1, 2, 1, 8, 8, requires_grad=True)
    zero = CurlDivLoss(lam_div=0, lam_curl=0, reduction="fair_energy")(w)
    zero.sum().backward()
    assert torch.equal(zero, torch.zeros_like(zero))
    assert w.grad is not None and torch.count_nonzero(w.grad) == 0


@pytest.mark.parametrize("normalization", [None, "sqrt_count"])
def test_production_144px_five_band_geometry_forward_backward(normalization):
    torch.manual_seed(81)
    w = torch.randn(2, 2, 2, 1, 144, 144, requires_grad=True)
    op = CurlDivLoss(
        band_weights=[0, 1, 1, 1, 1],
        reduction="fair_energy",
        **({} if normalization is None else {"energy_normalization": normalization}),
    )
    bands: dict[str, torch.Tensor] = {}
    loss = op(w, bands_out=bands).mean()
    assert set(bands) == {f"band{i}" for i in range(1, 6)}
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0
