"""fgn.energy_normalization=count: sqrt_count scale per group, fair-CRPS (coordinate-count) pooling."""

import torch

from vernier.metrics import masked_fair_crps_sums, masked_fair_energy_score_sums


def _case(seed=0, k=3, b=4, c=2, h=5, w=5):
    g = torch.Generator().manual_seed(seed)
    members = torch.randn(k, b, c, 1, h, w, generator=g, dtype=torch.float64)
    target = torch.randn(b, c, 1, h, w, generator=g, dtype=torch.float64)
    # very different station counts per tile: 1, 3, 10 and 24 valid cells (all channels valid)
    mask = torch.zeros(b, 1, 1, h, w, dtype=torch.bool)
    for i, n in enumerate((1, 3, 10, 24)):
        mask[i, 0, 0].view(-1)[:n] = True
    return members, target, mask.expand(b, c, 1, h, w)


def test_count_mode_pools_sqrt_count_scores_by_coordinate_count():
    members, target, mask = _case()
    raw_num, n_groups = masked_fair_energy_score_sums(members, target, mask, normalization="none")
    rms_num, n_groups2 = masked_fair_energy_score_sums(members, target, mask, normalization="sqrt_count")
    cnt_num, n_coords = masked_fair_energy_score_sums(members, target, mask, normalization="count")
    d = mask[:, :, 0].sum(dim=(1, 2, 3)).double()  # valid coordinates per (b, t=0) group
    assert n_groups == n_groups2 == 4 and float(n_coords) == float(d.sum()) == 2 * 38
    # per-group raw scores recovered from the none mode, group by group
    per_group = torch.stack(
        [
            masked_fair_energy_score_sums(
                members[:, i : i + 1], target[i : i + 1], mask[i : i + 1], normalization="none"
            )[0]
            for i in range(4)
        ]
    )
    torch.testing.assert_close(raw_num, per_group.sum())
    torch.testing.assert_close(rms_num, (per_group / d.sqrt()).sum())
    torch.testing.assert_close(cnt_num, (per_group * d.sqrt()).sum())
    # the pooled value is per-coordinate: obs-rich tiles weigh proportionally more
    pooled = cnt_num / n_coords
    torch.testing.assert_close(pooled, ((per_group / d.sqrt()) * d).sum() / d.sum())


def test_count_mode_reduces_to_pooled_fair_crps_for_single_coordinate_groups():
    g = torch.Generator().manual_seed(1)
    k, b = 4, 6
    members = torch.randn(k, b, 1, 1, 1, 1, generator=g, dtype=torch.float64)
    target = torch.randn(b, 1, 1, 1, 1, generator=g, dtype=torch.float64)
    mask = torch.ones(b, 1, 1, 1, 1, dtype=torch.bool)
    es_num, es_cnt = masked_fair_energy_score_sums(members, target, mask, normalization="count")
    crps_num, crps_cnt = masked_fair_crps_sums(members, target, mask)
    torch.testing.assert_close(es_num / es_cnt, crps_num / crps_cnt)


def test_count_mode_is_invariant_to_duplicating_the_station_set():
    """Doubling every tile's coordinates (same errors) leaves the count-pooled score unchanged,
    while the raw score grows by sqrt(2): the property that keeps the leash weight portable."""
    members, target, mask = _case(seed=2)

    def dup(x, dim):
        return torch.cat([x, x], dim=dim)

    m2, t2, k2 = dup(members, -1), dup(target, -1), dup(mask, -1)
    for mode, ratio in (("count", 1.0), ("none", 2**0.5)):
        n1, c1 = masked_fair_energy_score_sums(members, target, mask, normalization=mode)
        n2, c2 = masked_fair_energy_score_sums(m2, t2, k2, normalization=mode)
        torch.testing.assert_close((n2 / c2) / (n1 / c1), torch.tensor(ratio, dtype=torch.float64))
