"""Physical wind-speed evaluation and whole-field member-pairing control."""

import itertools
import math

import pytest
import torch

from vernier.derived_metrics import non_calm_metric_key
from vernier.metrics import crps_fair_map, wind_speed_crps_sums
from vernier.train import _combine_val_metrics


def test_speed_matches_fair_crps_of_member_norms():
    x = torch.tensor([[[3.0, 4.0]], [[0.0, 0.0]]])
    y = torch.tensor([[0.0, 5.0]])
    out = wind_speed_crps_sums(x, y)
    assert out["val_ens/wind_speed/crps"] == (0.0, 1.0)
    # Norm of the ensemble mean would be 2.5, not the member speeds [5,0].
    assert torch.linalg.vector_norm(x.mean(0)).item() == 2.5


@pytest.mark.parametrize("k", [2, 3, 4])
def test_shuffle_is_exact_average_of_all_pairings(k):
    rng = torch.Generator().manual_seed(42)
    x, y = torch.randn(k, 7, 2, generator=rng), torch.randn(7, 2, generator=rng)
    before = torch.random.get_rng_state().clone()
    out = wind_speed_crps_sums(x, y)
    assert torch.equal(before, torch.random.get_rng_state())
    original = crps_fair_map(x.norm(dim=-1), y.norm(dim=-1)).sum()
    shuffled = []
    for p in itertools.permutations(range(k)):
        paired = torch.stack([x[:, :, 0], x[list(p), :, 1]], -1)
        shuffled.append(crps_fair_map(paired.norm(dim=-1), y.norm(dim=-1)).sum())
        # One permutation for every station, preserving each variable's fields.
        torch.testing.assert_close(paired.mean(0), x.mean(0))
    assert out["val_ens/wind_speed/crps"][0] == pytest.approx(float(original))
    assert out["val_ens/wind_speed/shuffle_crps_delta"][0] == pytest.approx(
        float(torch.stack(shuffled).mean() - original), abs=1e-6
    )


def test_pairing_benefit_can_detect_useful_coupling():
    # Across these two observations, the paired ensemble is the true speed
    # distribution; swapping v makes speed incorrectly deterministic sqrt(10).
    x = torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[3.0, 3.0], [3.0, 3.0]]])
    y = torch.tensor([[1.0, 1.0], [3.0, 3.0]])
    assert wind_speed_crps_sums(x, y)["val_ens/wind_speed/shuffle_crps_delta"][0] > 0


@pytest.mark.parametrize("k", [2, 4, 8])
def test_identical_members_have_zero_shuffle_effect(k):
    x = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]]).expand(k, -1, -1)
    out = wind_speed_crps_sums(x, torch.zeros(2, 2))
    assert out["val_ens/wind_speed/crps"] == (5.0, 2.0)
    assert out["val_ens/wind_speed/shuffle_crps_delta"][0] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("k", [4, 8])
def test_unequal_shards_pool_and_private_rng_is_reproducible(k):
    rng = torch.Generator().manual_seed(2)
    x, y = torch.randn(k, 9, 2, generator=rng), torch.randn(9, 2, generator=rng)
    before = torch.random.get_rng_state().clone()
    full = wind_speed_crps_sums(x, y)
    parts = [wind_speed_crps_sums(x[:, :2], y[:2]), wind_speed_crps_sums(x[:, 2:], y[2:])]
    assert full == wind_speed_crps_sums(x, y)
    assert torch.equal(before, torch.random.get_rng_state())
    pooled = _combine_val_metrics(
        {},
        0.0,
        {
            "sums": {key: sum(p[key][0] for p in parts) for key in full},
            "counts": {key: sum(p[key][1] for p in parts) for key in full},
        },
        0,
        False,
    )
    for key, (num, count) in full.items():
        final_key = non_calm_metric_key(key.removeprefix("non_calm/")) if key.startswith("non_calm/") else key
        assert pooled[final_key] == pytest.approx(num / count, abs=1e-6)


def test_finite_mask_is_joint_and_empty_cases_are_omitted():
    x = torch.ones(4, 3, 2)
    y = torch.zeros(3, 2)
    x[0, 0, 1] = float("nan")
    y[1, 0] = float("inf")
    out = wind_speed_crps_sums(x, y)
    assert all(count == 1 for _, count in out.values())
    assert wind_speed_crps_sums(x[:, :0], y[:0]) == {}
    assert wind_speed_crps_sums(x[:, :2], y[:2]) == {}


def test_scores_scale_with_physical_units():
    x = torch.tensor([[[1.0, 1.0]], [[3.0, 3.0]]])
    y = torch.ones(1, 2)
    out, scaled = wind_speed_crps_sums(x, y), wind_speed_crps_sums(2 * x, 2 * y)
    for key, (num, count) in out.items():
        if key.startswith("non_calm/"):  # A physical threshold changes membership when speeds scale.
            continue
        assert scaled[key] == pytest.approx((2 * num, count))


@pytest.mark.parametrize("shape", [(1, 3, 2), (2, 3, 3), (2, 2)])
def test_invalid_shapes_fail(shape):
    with pytest.raises(ValueError):
        wind_speed_crps_sums(torch.zeros(shape), torch.zeros(3, 2))

