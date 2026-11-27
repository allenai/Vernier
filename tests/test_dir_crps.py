import math

import torch

from vernier.derived_metrics import derived_metric_sums
from vernier.dir_crps import circular_fair_crps_map, dir_crps_sums


def _wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def test_circular_fair_crps_matches_bruteforce():
    g = torch.Generator().manual_seed(0)
    k, n = 5, 7
    members = (torch.rand(k, n, generator=g, dtype=torch.float64) - 0.5) * 2 * math.pi
    target = (torch.rand(n, generator=g, dtype=torch.float64) - 0.5) * 2 * math.pi
    obs = _wrap(members - target).abs().mean(0)
    pairs = sum(_wrap(members[i] - members[j]).abs() for i in range(k) for j in range(k) if i != j)
    expected = obs - pairs / (2 * k * (k - 1))
    torch.testing.assert_close(circular_fair_crps_map(members, target), expected)


def test_dir_crps_perfect_ensemble_is_zero_and_needs_two_members():
    y = torch.tensor([[3.0, 4.0], [-2.0, 1.0]])
    assert dir_crps_sums(y.unsqueeze(0), y) == {}
    out = dir_crps_sums(torch.stack([y, y]), y)
    assert out["val_ens/dir/crps"] == (0.0, 2.0)
    assert abs(out["val_ens/dir/circular_variance"][0]) < 1e-12


def test_derived_metric_sums_scores_direction_on_observed_non_calm_winds_only():
    g = torch.Generator().manual_seed(1)
    variables = ["t2m", "td", "u10", "v10"]
    target = torch.randn(2, 4, 1, 4, 4, generator=g) * 2
    members = [target + torch.randn(target.shape, generator=g) for _ in range(4)]
    out, _ = derived_metric_sums(iter(members), target, None, variables)
    uv = target[:, 2:4].movedim(1, -1)
    keep = torch.linalg.vector_norm(uv, dim=-1) >= 1.6
    assert 0 < int(keep.sum()) < keep.numel()  # the gate drops some calm pixels
    ref = dir_crps_sums(torch.stack([m[:, 2:4].movedim(1, -1)[keep] for m in members]), uv[keep])
    assert out["val_ens/dir/crps"] == ref["val_ens/dir/crps"]
    assert out["val_ens/dir/crps"][1] == float(keep.sum())
    det, _ = derived_metric_sums(iter(members[:1]), target, None, variables, deterministic=True)
    assert "val_ens/dir/crps" not in det
