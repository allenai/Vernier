"""Station losses are normalized by the GLOBAL valid count under DDP, so a run's objective (and its
gradient) does not depend on how valid stations are spread across ranks / the per-GPU batch."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from vernier.metrics import masked_fair_crps, masked_loss_sums, masked_mae, masked_mse


@pytest.mark.parametrize("kind,ref", [("l1", masked_mae), ("l2", masked_mse)])
def test_loss_sums_reproduce_the_masked_means(kind, ref):
    torch.manual_seed(0)
    p, t = torch.randn(3, 4, 2, 5, 5), torch.randn(3, 4, 2, 5, 5)
    m = torch.rand(3, 1, 2, 5, 5) > 0.6
    w = torch.tensor([1.0, 2.0, 0.5, 1.5])
    for mask, weights in ((m, w), (m, None), (None, w), (None, None)):
        num, cnt = masked_loss_sums(p, t, mask, weights, kind=kind)
        torch.testing.assert_close(num / cnt.clamp_min(1), ref(p, t, mask, weights))


def _fake_ddp(monkeypatch, total: float, world: int = 2):
    import vernier.train as train

    seen = []

    def fake_all_reduce(count, op):
        seen.append(float(count))
        count.fill_(total)

    monkeypatch.setattr(train.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(train.dist, "get_world_size", lambda: world)
    return seen


@pytest.mark.parametrize("kind,ref", [("l1", masked_mae), ("l2", masked_mse)])
def test_regression_loss_ddp_equals_concatenated_batch(monkeypatch, kind, ref):
    from vernier.train import _global_count_mean

    torch.manual_seed(1)
    p = torch.randn(6, 2, 1, 4, 4, requires_grad=True)
    t = torch.randn(6, 2, 1, 4, 4)
    m = torch.zeros(6, 1, 1, 4, 4, dtype=torch.bool)
    m[0, ..., 0, 0] = True  # rank 0 (samples 0-2): 2 valid cells x 2 channels
    m[1, ..., 1, 1] = True
    m[3:] = torch.rand(3, 1, 1, 4, 4) > 0.3  # rank 1: many valid cells
    total = float(m.expand_as(p).sum())
    seen = _fake_ddp(monkeypatch, total)
    rank_losses = [
        _global_count_mean(*masked_loss_sums(p[lo : lo + 3], t[lo : lo + 3], m[lo : lo + 3], kind=kind), True)
        for lo in (0, 3)
    ]
    ddp = torch.stack(rank_losses).mean()  # DDP averages rank gradients
    expected = ref(p, t, m)
    assert len(seen) == 2 and seen[0] != seen[1]  # the ranks really held different counts
    torch.testing.assert_close(ddp, expected)
    torch.testing.assert_close(torch.autograd.grad(ddp, p)[0], torch.autograd.grad(expected, p)[0])


def test_fair_crps_fast_path_ddp_equals_concatenated_batch(monkeypatch):
    from vernier.train import _fgn_station_loss

    cfg = OmegaConf.create({"fgn": {"station_loss": "fair_crps"}})
    torch.manual_seed(2)
    x = torch.randn(3, 6, 2, 1, 3, 3, requires_grad=True)
    y = torch.randn_like(x[0])
    mask = torch.rand(6, 2, 1, 3, 3) > 0.5
    mask[:3] &= torch.rand(3, 2, 1, 3, 3) > 0.7  # rank 0 sparser
    _fake_ddp(monkeypatch, float(mask.sum()))
    rank_losses = [
        _fgn_station_loss(cfg, x[:, lo : lo + 3], y[lo : lo + 3], mask[lo : lo + 3], distributed=True) for lo in (0, 3)
    ]
    ddp = torch.stack(rank_losses).mean()
    expected = masked_fair_crps(x, y, mask)
    torch.testing.assert_close(ddp, expected)
    torch.testing.assert_close(torch.autograd.grad(ddp, x)[0], torch.autograd.grad(expected, x)[0])
