"""Single-noise-channel terrain: the differentiable elevation->normals decode
(vs the vernier.data.derived registry conventions) and the per-channel loss weights
(count-pooling preserved)."""

from __future__ import annotations

import numpy as np
import torch

from vernier.data.derived import _surface_normal
from vernier.data.transforms import elevation_to_normals
from vernier.metrics import masked_mse, masked_mse_channel_sums


def test_decode_matches_derived_registry():
    """Plane z = a*east + b*north: torch decode == slope/aspect registry normals."""
    a, b, res = 0.12, -0.07, 100.0
    e = np.arange(32) * res
    n = np.arange(32) * res
    z = a * e[None, :] + b * n[:, None]  # rows ascend north, cols ascend east

    grad = np.hypot(a, b)
    slope = np.degrees(np.arctan(grad))
    d_e, d_n = -a / grad, -b / grad  # downslope unit vector
    aspect = np.degrees(np.arctan2(d_e, d_n)) % 360.0
    ref = np.stack(_surface_normal(np.full_like(z, slope), np.full_like(z, aspect)))

    std = 693.0  # decode from z-SCORED elevation: gradient is affine in the std
    out = elevation_to_normals(torch.tensor(z / std).reshape(1, 1, 32, 32), std=std, grid_res_m=res)
    got = out[:, 0].numpy()
    assert np.abs(got[:, 1:-1, 1:-1] - ref[:, 1:-1, 1:-1]).max() < 1e-5  # interior (edges replicate)
    assert np.abs(np.linalg.norm(got, axis=0) - 1.0).max() < 1e-6  # unit-norm everywhere


def test_decode_shapes_and_grad():
    x = torch.randn(2, 1, 3, 16, 16, requires_grad=True)
    n = elevation_to_normals(x, std=100.0, grid_res_m=100.0)
    assert n.shape == (2, 3, 3, 16, 16)
    n.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert elevation_to_normals(torch.randn(1, 1, 8, 8)).shape == (3, 1, 8, 8)  # (C=1,T,H,W) -> (3,T,H,W)


def test_masked_mse_channel_weights():
    g = torch.Generator().manual_seed(0)
    pred = torch.randn(2, 3, 4, 8, 8, generator=g)
    tgt = torch.randn(2, 3, 4, 8, 8, generator=g)
    mask = torch.rand(2, 3, 4, 8, 8, generator=g) > 0.7

    base = masked_mse(pred, tgt, mask)
    # all-ones weights reproduce the unweighted loss exactly
    assert torch.allclose(masked_mse(pred, tgt, mask, weights=torch.ones(3)), base)
    # zero weight drops a channel from the NUMERATOR only (raw-count divisor):
    # manual reference with channel 2 removed from the numerator
    m = mask.float()
    se = ((pred - tgt) ** 2 * m).sum(dim=(0, 2, 3, 4))
    ref = (se[0] + se[1]) / m.sum()
    w = torch.tensor([1.0, 1.0, 0.0])
    assert torch.allclose(masked_mse(pred, tgt, mask, weights=w), ref)
    # a weight is a true multiplier of its channel's contribution
    w2 = torch.tensor([2.0, 1.0, 1.0])
    ref2 = (2 * se[0] + se[1] + se[2]) / m.sum()
    assert torch.allclose(masked_mse(pred, tgt, mask, weights=w2), ref2)
    # no mask + weights: weighted numerator over the full cell count
    assert torch.allclose(
        masked_mse(pred, tgt, weights=w2),
        (2 * ((pred - tgt) ** 2)[:, 0].sum() + ((pred - tgt) ** 2)[:, 1:].sum()) / pred.numel(),
    )


def test_masked_mse_channel_sums_pool_partial_batches_with_weights():
    pred = torch.arange(1, 13, dtype=torch.float32).reshape(3, 2, 1, 1, 2)
    tgt = torch.zeros_like(pred)
    mask = torch.tensor(
        [
            [[[[1, 0]]], [[[1, 1]]]],
            [[[[0, 1]]], [[[0, 0]]]],
            [[[[1, 1]]], [[[1, 0]]]],
        ],
        dtype=torch.bool,
    )
    weights = torch.tensor([2.0, 0.5])

    nums, counts = [], []
    for sl in (slice(0, 2), slice(2, 3)):
        num, count = masked_mse_channel_sums(pred[sl], tgt[sl], mask[sl], weights=weights)
        nums.append(num)
        counts.append(count)

    total_num = torch.stack(nums).sum(dim=0)
    total_count = torch.stack(counts).sum(dim=0)
    pooled = total_num.sum() / total_count.sum()

    assert torch.equal(total_count, torch.tensor([4.0, 3.0]))
    assert torch.allclose(pooled, masked_mse(pred, tgt, mask, weights=weights))
    naive_batch_mean = torch.stack(
        [
            masked_mse(pred[:2], tgt[:2], mask[:2], weights=weights),
            masked_mse(pred[2:], tgt[2:], mask[2:], weights=weights),
        ]
    ).mean()
    assert not torch.allclose(pooled, naive_batch_mean)
