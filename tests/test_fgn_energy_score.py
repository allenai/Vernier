"""Joint, count-normalized station ES without changing CRPS or DivCurl."""

import math

import pytest
import torch
from omegaconf import OmegaConf

from vernier.metrics import masked_fair_crps, masked_fair_energy_score, masked_fair_energy_score_sums
from vernier.train import _fgn_station_loss, load_cfg


def _reference(x, y, mask, weights, normalization):
    groups = []
    for b in range(y.shape[0]):
        for t in range(y.shape[2]):
            m = mask[b, :, t]
            n = int(m.sum())
            if not n:
                continue
            target = (y[b, :, t] * weights[:, None, None])[m]
            members = [(sample[b, :, t] * weights[:, None, None])[m] for sample in x]
            score = sum(torch.linalg.vector_norm(p - target) for p in members) / len(members)
            score -= sum(
                torch.linalg.vector_norm(members[i] - members[j])
                for i in range(len(members))
                for j in range(i + 1, len(members))
            ) / (len(members) * (len(members) - 1))
            groups.append(score / math.sqrt(n) if normalization == "sqrt_count" else score)
    return torch.stack(groups).mean()


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("normalization", ["sqrt_count", "none"])
def test_joint_es_matches_independent_ragged_reference_and_gradients(k, normalization):
    torch.manual_seed(821)
    x = torch.randn(k, 3, 2, 2, 3, 4, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(x[0])
    mask = torch.rand(y.shape) > 0.4
    mask[0, :, 0] = False
    weights = torch.tensor([2.0, 0.5], dtype=x.dtype)
    actual = masked_fair_energy_score(x, y, mask, weights, normalization=normalization)
    expected = _reference(x, y, mask, weights, normalization)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])


@pytest.mark.parametrize(("normalization", "expected"), [("sqrt_count", 4.0), ("none", 7.0)])
def test_unequal_counts_have_equal_group_weight_and_empty_groups_are_omitted(normalization, expected):
    x = torch.zeros(2, 3, 1, 1, 1, 4)
    x[:, 0] = 2
    x[:, 1] = 6
    y = torch.zeros_like(x[0])
    mask = torch.zeros_like(y, dtype=torch.bool)
    mask[0, ..., 0] = True  # One coordinate, normalized distance 2.
    mask[1] = True  # Four coordinates, normalized distance 6 (raw norm 12).
    numerator, count = masked_fair_energy_score_sums(x, y, mask, normalization=normalization)
    assert count == 2
    assert numerator == expected * 2
    assert masked_fair_energy_score(x, y, mask, normalization=normalization) == expected


def test_each_time_is_a_separate_joint_station_group():
    x = torch.tensor([2.0, 6.0]).view(1, 1, 1, 2, 1, 1).expand(2, -1, -1, -1, -1, -1)
    y = torch.zeros_like(x[0])
    assert masked_fair_energy_score(x, y) == 4  # Not sqrt((2**2 + 6**2) / 2).


def test_es_distinguishes_dependence_with_identical_scalar_marginals():
    y = torch.tensor([1.0, 1.0]).view(1, 1, 1, 1, 2)
    coherent = torch.tensor([[1.0, 1.0], [-1.0, -1.0]]).view(2, 1, 1, 1, 1, 2)
    incoherent = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]).view_as(coherent)
    torch.testing.assert_close(masked_fair_crps(coherent, y), masked_fair_crps(incoherent, y))
    assert masked_fair_energy_score(coherent, y) < masked_fair_energy_score(incoherent, y)


@pytest.mark.parametrize("normalization", ["sqrt_count", "none"])
def test_one_valid_scalar_reduces_to_weighted_fair_crps(normalization):
    x = torch.tensor([-2.0, 1.0, 3.0, 4.0]).view(4, 1, 1, 1, 1, 1)
    y = torch.ones_like(x[0]) * 0.5
    w = torch.tensor([2.0])
    torch.testing.assert_close(
        masked_fair_energy_score(x, y, weights=w, normalization=normalization), masked_fair_crps(x, y, weights=w)
    )


def test_coordinate_replication_does_not_change_normalized_score():
    torch.manual_seed(93)
    x, y = torch.randn(4, 2, 2, 1, 2, 3), torch.randn(2, 2, 1, 2, 3)
    torch.testing.assert_close(
        masked_fair_energy_score(x, y),
        masked_fair_energy_score(x.repeat_interleave(4, -1), y.repeat_interleave(4, -1)),
    )
    # Raw ES scales by sqrt(4), but the number/weight of patch-time groups is unchanged.
    torch.testing.assert_close(
        2 * masked_fair_energy_score(x, y, normalization="none"),
        masked_fair_energy_score(x.repeat_interleave(4, -1), y.repeat_interleave(4, -1), normalization="none"),
    )


@pytest.mark.parametrize("all_empty", [False, True])
@pytest.mark.parametrize("normalization", ["sqrt_count", "none"])
def test_masked_nonfinite_values_and_zero_norms_have_finite_zero_gradients(all_empty, normalization):
    y = torch.tensor([0.0, float("nan"), float("inf")]).view(1, 1, 1, 1, 3)
    x = y.unsqueeze(0).repeat(2, 1, 2, 1, 1, 1).requires_grad_()
    mask = torch.tensor([not all_empty, False, False]).view(1, 1, 1, 1, 3)
    y = y.expand_as(x[0])
    loss = masked_fair_energy_score(x, y, mask, normalization=normalization)
    assert loss == 0
    loss.backward()
    assert x.grad is not None
    assert torch.equal(x.grad, torch.zeros_like(x))


def test_broadcast_masks_member_permutation_and_bfloat16():
    torch.manual_seed(18)
    x, y = torch.randn(4, 2, 2, 1, 2, 3), torch.randn(2, 2, 1, 2, 3)
    mask = torch.rand(2, 1, 1, 2, 3) > 0.3
    torch.testing.assert_close(
        masked_fair_energy_score(x, y, mask),
        masked_fair_energy_score(x.flip(0), y, mask.expand_as(y)),
    )
    xb = x.to(torch.bfloat16).requires_grad_()
    loss = masked_fair_energy_score(xb, y, mask)
    assert loss.dtype == torch.float32
    loss.backward()
    assert xb.grad is not None
    assert torch.isfinite(xb.grad).all()


def test_invalid_inputs_fail_explicitly():
    x, y = torch.zeros(2, 1, 2, 1, 2, 3), torch.zeros(1, 2, 1, 2, 3)
    for bad_x, bad_y in [(x[:1], y), (x, y[..., :1]), (x.squeeze(1), y.squeeze(0))]:
        with pytest.raises(ValueError, match="fair energy score needs"):
            masked_fair_energy_score(bad_x, bad_y)
    for w in [torch.ones(3), torch.tensor([-1.0, 1.0]), torch.tensor([float("nan"), 1.0])]:
        with pytest.raises(ValueError, match="channel weights"):
            masked_fair_energy_score(x, y, weights=w)
    with pytest.raises(ValueError, match="normalization"):
        masked_fair_energy_score(x, y, normalization="unknown")


@pytest.mark.parametrize("normalization", ["sqrt_count", "none"])
def test_ddp_global_group_count_matches_concatenated_batch_gradient(monkeypatch, normalization):
    import vernier.train as train

    cfg = OmegaConf.create({"fgn": {"station_loss": "fair_energy", "energy_normalization": normalization}})
    torch.manual_seed(39)
    x = torch.randn(2, 6, 2, 1, 2, 3, requires_grad=True)
    y = torch.randn_like(x[0])
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[1:3] = False  # Rank 0 has one nonempty group; rank 1 has three.
    calls = []

    def fake_all_reduce(count, op):
        calls.append(float(count))
        count.fill_(4)

    monkeypatch.setattr(train.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(train.dist, "get_world_size", lambda: 2)
    rank_losses = [
        _fgn_station_loss(cfg, x[:, lo : lo + 3], y[lo : lo + 3], mask[lo : lo + 3], distributed=True) for lo in (0, 3)
    ]
    ddp_loss = torch.stack(rank_losses).mean()
    expected = masked_fair_energy_score(x, y, mask, normalization=normalization)
    assert calls == [1.0, 3.0]
    torch.testing.assert_close(ddp_loss, expected)
    torch.testing.assert_close(torch.autograd.grad(ddp_loss, x)[0], torch.autograd.grad(expected, x)[0])
