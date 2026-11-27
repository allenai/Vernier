"""Observation-selected non-calm wind scores reuse the all-case pooling semantics."""

import math

import pytest
import torch

from tests.test_derived_metrics import finalize
from vernier.derived_metrics import derived_metric_sums, non_calm_metric_key
from vernier.metrics import rank_histogram_mcb, wind_speed_crps_sums
from vernier.validate import _as_test_key, _rank_histogram_figures


def fixture():
    g = torch.Generator().manual_seed(18)
    target = torch.randn(2, 4, 1, 16, 16, generator=g)
    target[:, 2:] *= 1.3
    members = torch.randn(3, *target.shape, generator=g) * 2 + target
    mask = torch.rand(target.shape, generator=g) > 0.1
    return members, target, mask


@pytest.mark.parametrize("deterministic", [True, False])
def test_non_calm_matches_explicit_station_subset_all_applicable_families(deterministic):
    x, y, mask = fixture()
    variables = ["t2m", "td", "u10", "v10"]
    if deterministic:
        x = x[:1]
    kw = dict(
        background=y + 1,
        analysis=y + 2,
        prior=y + 3,
        deterministic=deterministic,
        wf_reference=True,
        struct_bands=[(0, 3000)],
        lead_buckets=torch.tensor([0, 1]),
        lead_labels=["a", "b"],
    )
    raw = derived_metric_sums(iter(x), y, mask, variables, **kw)
    actual = finalize(raw)
    selected = mask & (y[:, 2:].norm(dim=1, keepdim=True) >= 1.6)
    reference = finalize(derived_metric_sums(iter(x), y, selected, variables, **kw))
    for key, value in reference.items():
        if not key.startswith(("val_ens_mean/", "val_ens/")) or "/fineband" in key:
            continue
        assert actual[non_calm_metric_key(key)] == pytest.approx(value, abs=1e-6), key
    assert actual["val_non_calm/count"] == selected[:, 2:].all(1).sum().item()
    assert not any("/t2m/" in k or "/td/" in k for k in actual if k.startswith("val_non_calm/"))
    assert not any("/fineband" in k for k in actual if k.startswith("val_non_calm/"))
    assert not any(k.startswith("val_calm/") for k in actual)
    assert not any(k.startswith("val_non_calm/det/") for k in actual)
    for name in ("u10", "v10", "dir"):
        assert f"val_non_calm/ens_mean/{name}/mae" in actual
        assert f"val_non_calm/ens_mean/{name}/rmse" in actual
        if not deterministic:
            assert f"val_non_calm/ens/{name}/crps" in actual
    if not deterministic:
        assert raw[1]["non_calm/wind_speed"] == derived_metric_sums(iter(x), y, selected, variables)[1]["wind_speed"]
        for product in ("wind_speed", "wind_speed_mean_members"):
            assert f"val_non_calm/ens_mean/{product}/mae" in actual
            assert f"val_non_calm/ens_mean/{product}/rmse" in actual
        assert "test_non_calm/ens_mean/wind_speed/mae" in {_as_test_key(k): v for k, v in actual.items()}


def test_inclusive_threshold_observed_speed_and_joint_component_validity():
    y = torch.zeros(1, 2, 1, 1, 6)
    y[:, 0] = torch.tensor([0, 1.599, 1.6, 1.601, 5.0, float("nan")])
    x = torch.ones(2, *y.shape) * 10  # forecast speeds never select the subset
    m = torch.ones_like(y, dtype=torch.bool)
    m[:, 1, ..., 4] = False
    raw = derived_metric_sums(iter(x), y, m, ["u10", "v10"])
    out = finalize(raw)
    assert out["val_non_calm/count"] == 2
    assert raw[0]["non_calm/val_ens/wind_speed/crps"][1] == 2
    # An empty subset has count zero and no invented skill or CRPS.
    empty = finalize(derived_metric_sums(iter(x), torch.zeros_like(y), m, ["u10", "v10"]))
    assert empty["val_non_calm/count"] == 0
    assert "val_non_calm/ens/wind_speed/crps" not in empty
    x[0, 0, 1, ..., 3] = float("nan")
    finite = finalize(derived_metric_sums(iter(x), y, m, ["u10", "v10"]))
    assert finite["val_non_calm/count"] == 1
    assert finite["val_non_calm/ens_mean/u10/count"] == 1
    assert finite["val_non_calm/ens/dir/count"] == 1
    assert all(math.isfinite(v) for k, v in finite.items() if k.startswith("val_non_calm/"))


def test_pooled_non_calm_metrics_match_unsplit_batches_and_leave_global_mcb_unchanged():
    x, y, mask = fixture()
    variables = ["t2m", "td", "u10", "v10"]
    raw = derived_metric_sums(iter(x), y, mask, variables)
    expected = finalize(raw)
    shards = [derived_metric_sums(iter(x[:, i : i + 1]), y[i : i + 1], mask[i : i + 1], variables)[0] for i in range(2)]
    pooled: dict[str, tuple[float, float]] = {}
    for shard in shards:
        for k, (s, n) in shard.items():
            a, b = pooled.get(k, (0, 0))
            pooled[k] = a + s, b + n
    actual = finalize((pooled, {}))
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], abs=1e-6)
    normal = {k: v for k, v in raw[1].items() if not k.startswith("non_calm/")}
    both = rank_histogram_mcb(raw[1])
    assert {k: v for k, v in both.items() if not k.startswith("val_non_calm/")} == rank_histogram_mcb(normal)
    assert "val_non_calm/ens/wind_speed/mcb" in both
    figs = _rank_histogram_figures(raw[1])
    assert {k for k, _ in figs} == {"val_ens/rank_histogram", "val_non_calm/ens/rank_histogram"}
    import matplotlib.pyplot as plt

    for _, fig in figs:
        plt.close(fig)


def test_pairing_shuffle_non_calm_reuses_same_permutations():
    g = torch.Generator().manual_seed(9)
    x = torch.randn(3, 7, 2, generator=g)
    y = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.6, 0.0], [2.0, 0.0], [0.0, 1.0], [float("nan"), 0.0], [0.1, 0.0]])
    result = wind_speed_crps_sums(x, y)
    selected = y.norm(dim=-1) >= 1.6
    ref = wind_speed_crps_sums(x[:, selected], y[selected])
    for key in ("crps", "shuffle_crps_delta"):
        assert result[f"non_calm/val_ens/wind_speed/{key}"] == pytest.approx(ref[f"val_ens/wind_speed/{key}"])


def test_components_match_direct_physical_reference_and_no_thermo():
    x, y, mask = fixture()
    selected = mask[:, 2:].all(1) & (y[:, 2:].norm(dim=1) >= 1.6)
    actual = finalize(derived_metric_sums(iter(x), y, mask, ["t2m", "td", "u10", "v10"]))
    for channel, name in ((2, "u10"), (3, "v10")):
        members, target = x[:, :, channel][:, selected].double(), y[:, channel][selected].double()
        mean = members.mean(0)
        error = mean - target
        pre = f"val_non_calm/ens_mean/{name}"
        assert actual[f"{pre}/mae"] == pytest.approx(float(error.abs().mean()))
        assert actual[f"{pre}/bias"] == pytest.approx(float(error.mean()))
        assert actual[f"{pre}/rmse"] == pytest.approx(float(error.square().mean().sqrt()))
        assert actual[f"{pre}/phys/corr"] == pytest.approx(float(torch.corrcoef(torch.stack((mean, target)))[0, 1]))
        k = len(members)
        pair = sum((members[i] - members[j]).abs() for i in range(k) for j in range(i))
        crps = (members - target).abs().mean(0) - pair / (k * (k - 1))
        assert actual[f"val_non_calm/ens/{name}/crps"] == pytest.approx(float(crps.mean()))
        assert actual[f"val_non_calm/ens/{name}/spread"] == pytest.approx(float(members.var(0).mean().sqrt()))
    assert not any("/_circ_" in key for key in actual)


def bearing_fields(degrees, speed=3.0):
    theta = torch.tensor(degrees, dtype=torch.float64) * (math.pi / 180)
    return torch.stack((-theta.sin(), -theta.cos()), 0).reshape(1, 2, 1, 1, -1) * speed


def test_direction_wrap_and_rotation_with_independent_circular_reference():
    observed, predicted = [359, 15, 70, 110, 160], [1, 30, 60, 100, 170]
    for rotation in (0, 123):
        y = bearing_fields([a + rotation for a in observed])
        p = bearing_fields([a + rotation for a in predicted])
        q = bearing_fields([a + rotation + 10 for a in predicted])
        actual = finalize(derived_metric_sums([p, q], y, None, ["u10", "v10"]))
        # Each mean bearing bisects the 10-degree separation. All errors are
        # short arcs, including 359 -> 6 degrees across the seam.
        errors = torch.tensor([7.0, 20.0, -5.0, -5.0, 15.0], dtype=torch.float64)
        pre = "val_non_calm/ens_mean/dir"
        assert actual[f"{pre}/mae"] == pytest.approx(float(errors.abs().mean()), abs=1e-5)
        assert actual[f"{pre}/bias"] == pytest.approx(float(errors.mean()), abs=1e-5)
        assert actual[f"{pre}/rmse"] == pytest.approx(float(errors.square().mean().sqrt()), abs=1e-5)
        expected_crps = (torch.stack(((errors - 5).abs(), (errors + 5).abs())).mean(0) - 5).mean()
        assert actual["val_non_calm/ens/dir/crps"] == pytest.approx(float(expected_crps), abs=1e-5)
        a = torch.tensor(predicted, dtype=torch.float64).add(5) * math.pi / 180
        b = torch.tensor(observed, dtype=torch.float64) * math.pi / 180
        ac = torch.sin(a - torch.atan2(a.sin().mean(), a.cos().mean()))
        bc = torch.sin(b - torch.atan2(b.sin().mean(), b.cos().mean()))
        corr = (ac * bc).sum() / (ac.square().sum() * bc.square().sum()).sqrt()
        assert actual[f"{pre}/corr"] == pytest.approx(float(corr), abs=1e-6)


def test_zero_member_direction_is_uniform_and_canceled_mean_is_not_a_bearing():
    y = bearing_fields([0, 90])
    zero = torch.zeros_like(y)
    out = finalize(derived_metric_sums([zero, zero], y, None, ["u10", "v10"]))
    assert out["val_non_calm/count"] == 2
    assert out["val_non_calm/ens/dir/crps"] == pytest.approx(45.0)
    assert out["val_non_calm/ens/dir/circular_variance"] == 1
    assert out["val_non_calm/ens_mean/dir/count"] == 0
    assert "val_non_calm/ens_mean/dir/mae" not in out
    assert "val_non_calm/ens_mean/dir/corr" not in out
    cancel = finalize(derived_metric_sums([y, -y], y, None, ["u10", "v10"]))
    assert cancel["val_non_calm/ens_mean/dir/count"] == 0
    assert cancel["val_non_calm/ens/dir/count"] == 2
