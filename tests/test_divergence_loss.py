"""divergence_loss / _divergence_2d (legacy div regularizer, PR #32) and the
masked_mae weights= extension — analytic fields with known divergence."""

import pytest
import torch

from vernier.metrics import _divergence_2d, divergence_loss, masked_mae, masked_mse


def _linear_field(b=2, t=1, n=16):
    """u = x, v = y → ∂u/∂x + ∂v/∂y = 2 everywhere (interior)."""
    y, x = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    w = torch.stack([x, y]).view(1, 2, 1, n, n).expand(b, 2, t, n, n).contiguous()
    return w


def test_divergence_2d_analytic():
    div = _divergence_2d(_linear_field(n=16))
    assert div.shape == (2, 1, 14, 14)
    assert torch.allclose(div, torch.full_like(div, 2.0))
    # rigid rotation u = -y, v = x is divergence-free
    w = _linear_field(n=16)
    rot = torch.stack([-w[:, 1], w[:, 0]], dim=1)
    assert torch.allclose(_divergence_2d(rot), torch.zeros(1))


def test_divergence_loss_zero_prior():
    w = _linear_field()
    assert torch.isclose(divergence_loss(w, (0, 1)), torch.tensor(4.0))  # div=2 → mean div² = 4
    rot = torch.stack([-w[:, 1], w[:, 0]], dim=1)
    assert divergence_loss(rot, (0, 1)) == 0.0


def test_divergence_loss_uv_idx_selects_channels():
    w = _linear_field()
    field = torch.cat([torch.randn_like(w[:, :1]), w], dim=1)  # junk channel 0, wind at 1,2
    assert torch.isclose(divergence_loss(field, (1, 2)), torch.tensor(4.0))


def test_divergence_loss_reference_matching():
    w = _linear_field()
    assert divergence_loss(w, (0, 1), reference=w) == 0.0  # matching own reference
    # ref = 2·field → div_ref = 4, so (2 − 4)² = 4
    assert torch.isclose(divergence_loss(w, (0, 1), reference=2 * w), torch.tensor(4.0))
    # ref_uv_idx: reference wind lives at other channel positions
    ref = torch.cat([torch.randn_like(w[:, :1]), 2 * w], dim=1)
    assert torch.isclose(divergence_loss(w, (0, 1), reference=ref, ref_uv_idx=(1, 2)), torch.tensor(4.0))


def test_divergence_loss_pool():
    # avg-pooling a linear field keeps the same gradient per POOLED pixel: the
    # pooled u still increases by `pool` per pooled step / `pool` px spacing → the
    # finite difference (in pooled px) becomes pool·1, div = 2·pool → loss (2·pool)².
    w = _linear_field(n=32)
    assert torch.isclose(divergence_loss(w, (0, 1), pool=2), torch.tensor(16.0))
    with pytest.raises(ValueError, match="< 3px"):
        divergence_loss(_linear_field(n=8), (0, 1), pool=4)  # 2px pooled grid


def test_masked_mae_weights_numerator_only():
    g = torch.Generator().manual_seed(0)
    pred, tgt = torch.randn(2, 3, 1, 8, 8, generator=g), torch.randn(2, 3, 1, 8, 8, generator=g)
    mask = torch.rand(2, 3, 1, 8, 8, generator=g) > 0.5
    w = torch.tensor([1.0, 2.0, 0.5])
    base = masked_mae(pred, tgt, mask)
    weighted = masked_mae(pred, tgt, mask, weights=w)
    # same contract as masked_mse: numerator scaled per-channel, divisor untouched
    manual = ((pred - tgt).abs() * w.view(1, -1, 1, 1, 1) * mask).sum() / mask.float().sum()
    assert torch.isclose(weighted, manual)
    assert not torch.isclose(weighted, base)
    # parity with masked_mse's weights semantics on a uniform weight: scales linearly
    assert torch.isclose(masked_mae(pred, tgt, mask, weights=torch.full((3,), 2.0)), 2 * base)
    assert torch.isclose(masked_mse(pred, tgt, mask, weights=torch.full((3,), 2.0)), 2 * masked_mse(pred, tgt, mask))
