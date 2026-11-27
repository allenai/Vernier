"""Replacement wind CRPS: circular geometry, physical decode, counts and gradients."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from vernier.metrics import masked_fair_crps
from vernier.train import _fgn_station_loss, load_cfg
from vernier.wind_crps import (
    WindCRPSSpec,
    build_wind_crps_spec,
    circular_fair_crps_map,
    wind_crps_sums,
)


def config():
    return OmegaConf.create(
        {
            "target_mode": "residual",
            "residual_stats_name": "const:u10=2,v10=2",
            "fgn": {
                "enabled": True,
                "crps_mode": "derived",
                "station_loss": "fair_crps",
                "num_train_ensemble_members": 2,
            },
        }
    )


def spec(variables=("u10", "v10")):
    return WindCRPSSpec(variables, 2.0, math.pi / 2, 1.6, 1.0, 1.0)


def winds(speed, degrees):
    angle = torch.deg2rad(torch.as_tensor(degrees, dtype=torch.float64))
    speed = torch.as_tensor(speed, dtype=angle.dtype)
    # Mathematical or meteorological convention gives the same unsigned distances.
    return torch.stack((speed * angle.cos(), speed * angle.sin()), dim=-1)


def _fair_reference(x, y, distance):
    """Ordered off-diagonal double sum, independently of the implementation."""
    k = x.shape[0]
    return sum(distance(x[i], y) for i in range(k)) / k - sum(
        distance(x[i], x[j]) for i in range(k) for j in range(k) if i != j
    ) / (2 * k * (k - 1))


@pytest.mark.parametrize("k", [2, 4, 8])
def test_circular_score_wraps_north_in_both_terms_and_is_rotation_invariant(k):
    x = torch.deg2rad(torch.tensor([359.0, 1.0], dtype=torch.float64).repeat(k // 2))
    y = torch.tensor(0.0, dtype=x.dtype)

    def distance(a, b):
        delta = (a - b).abs() % (2 * math.pi)
        return torch.minimum(delta, 2 * math.pi - delta)

    expected = _fair_reference(x, y, distance)
    torch.testing.assert_close(circular_fair_crps_map(x, y), expected)
    for rotation in (0.0, 1.37, -4.18, 11 * math.pi):
        torch.testing.assert_close(circular_fair_crps_map(x + rotation, y + rotation), expected)


def test_identical_members_reduce_to_circular_absolute_error():
    x = torch.deg2rad(torch.tensor([[359.0, 90.0, 180.0]]).repeat(4, 1))
    score = circular_fair_crps_map(x, torch.zeros(3)) / (math.pi / 2)
    torch.testing.assert_close(score, torch.tensor([1 / 90, 1.0, 2.0]))


def test_uniform_forecasts_have_constant_45_degree_score():
    theta = torch.zeros(4, 5)
    y = torch.linspace(-math.pi, math.pi, 5)
    torch.testing.assert_close(
        circular_fair_crps_map(theta, y, torch.ones_like(theta, dtype=torch.bool)),
        torch.full_like(y, math.pi / 4),
    )


def test_replacement_counts_only_speed_and_direction_not_components():
    x = winds([5.0, 5.0], [90.0, 90.0]).reshape(2, 1, 2, 1, 1, 1).requires_grad_()
    y = winds(5.0, 0.0).reshape(1, 2, 1, 1, 1)
    # Speed is exact, direction error is 90 deg = one unit; two derived observations.
    numerator, count = wind_crps_sums(x, y, x, y, None, spec(), torch.tensor([900.0, 800.0]))
    assert count == 2
    torch.testing.assert_close(numerator / count, torch.tensor(0.5, dtype=x.dtype))
    # Changing component weights cannot alter the replacement objective.
    torch.testing.assert_close(numerator, wind_crps_sums(x, y, x, y, None, spec())[0])
    (numerator / count).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("order", [("t2m", "u10", "v10", "td"), ("v10", "td", "u10", "t2m")])
def test_four_variable_reference_weights_masks_counts_and_gradients(k, order):
    gen = torch.Generator().manual_seed(187)
    x = torch.randn(k, 3, 4, 1, 1, 4, generator=gen, dtype=torch.float64).requires_grad_()
    y = torch.randn(3, 4, 1, 1, 4, generator=gen, dtype=torch.float64)
    m = torch.rand(y.shape, generator=gen) > 0.2
    scale = x.new_tensor([2 if v in {"u10", "v10"} else 4 for v in order]).view(1, 4, 1, 1, 1)
    bg = x.new_tensor([6 if v in {"u10", "v10"} else 280 for v in order]).view(1, 4, 1, 1, 1)
    px, py = x * scale + bg, y * scale + bg
    s = replace(spec(order), speed_weight=0.5, direction_weight=1.5)
    weights = x.new_tensor([0.3, 2.0, 0.7, 1.2])
    num, count = wind_crps_sums(x, y, px, py, m, s, weights)
    iu, iv = order.index("u10"), order.index("v10")
    joint = m[:, iu] & m[:, iv]
    sx, sy = px[:, :, [iu, iv]].norm(dim=2), py[:, [iu, iv]].norm(dim=1)
    tx, ty = torch.atan2(px[:, :, iv], px[:, :, iu]), torch.atan2(py[:, iv], py[:, iu])
    direction_valid = joint & (sy >= s.min_speed)

    def arc(a, b):
        return torch.atan2((a - b).sin(), (a - b).cos()).abs()

    reference = 0.5 * (_fair_reference(sx / 2, sy / 2, lambda a, b: (a - b).abs()) * joint).sum()
    reference = reference + 1.5 * (_fair_reference(tx, ty, arc) * direction_valid).sum() / (math.pi / 2)
    expected_count = joint.sum() + direction_valid.sum()
    for i, name in enumerate(order):
        if name not in {"u10", "v10"}:
            reference = (
                reference
                + weights[i] * (_fair_reference(x[:, :, i], y[:, i], lambda a, b: (a - b).abs()) * m[:, i]).sum()
            )
            expected_count = expected_count + m[:, i].sum()
    assert count == expected_count
    torch.testing.assert_close(num, reference)
    torch.testing.assert_close(torch.autograd.grad(num, x, retain_graph=True)[0], torch.autograd.grad(reference, x)[0])


@pytest.mark.parametrize("empty", [False, True])
def test_calm_and_missing_winds_have_finite_zero_gradients(empty):
    x = torch.zeros(2, 1, 2, 1, 1, 4, requires_grad=True)
    y = torch.zeros_like(x[0])
    mask = torch.ones_like(y, dtype=torch.bool)
    with torch.no_grad():
        x[:, :, 1, ..., 1] = float("nan")
        y[:, 1, ..., 1] = float("nan")
        mask[:, 1, ..., 2] = False  # Single observed component must not be counted.
    if empty:
        mask[:] = False
    num, count = wind_crps_sums(x, y, x, y, mask, spec())
    assert num == 0 and count == (0 if empty else 2)  # Only speed at two calm sites.
    (num / count.clamp_min(1)).backward()
    assert x.grad is not None and torch.equal(x.grad, torch.zeros_like(x))


def test_zero_predicted_speed_does_not_remove_direction_from_count():
    x = torch.zeros(2, 1, 2, 1, 1, 1, requires_grad=True)
    y = winds(4, 45).float().reshape(1, 2, 1, 1, 1)
    num, count = wind_crps_sums(x, y, x, y, None, spec())
    assert count == 2
    # speed error / 2 = 2; uniform direction CRPS / 90deg = 0.5.
    torch.testing.assert_close(num, torch.tensor(2.5))
    num.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_speed_scores_member_speeds_not_speed_of_mean_vector():
    x = torch.tensor([5.0, 0, -5, 0]).reshape(2, 1, 2, 1, 1, 1)
    y = x[0]
    num, count = wind_crps_sums(x, y, x, y, None, replace(spec(), direction_weight=0))
    assert num == 0 and count == 2
    assert x.mean(0).norm() == 0  # Wrong product would incur a speed error of 5 m/s.


def test_gradients_match_finite_differences_away_from_angular_cusps():
    x = winds([3.1, 5.7], [24.0, 107.0]).reshape(2, 1, 2, 1, 1, 1).requires_grad_()
    y = winds(4.3, 72.0).reshape(1, 2, 1, 1, 1)
    assert torch.autograd.gradcheck(lambda p: wind_crps_sums(p, y, p, y, None, spec())[0], (x,))


def test_observed_speed_threshold_and_zero_weight_keep_raw_counts():
    x = winds([3.0, 3.0, 3.0], [0, 0, 0]).T.reshape(1, 2, 1, 1, 3).repeat(2, 1, 1, 1, 1, 1)
    y = winds([0.0, 1.59, 1.6], [0, 0, 90]).T.reshape(1, 2, 1, 1, 3)
    s = replace(spec(), direction_weight=0)
    num, count = wind_crps_sums(x, y, x, y, torch.ones(1, 1, 1, 1, 3, dtype=torch.bool), s)
    assert count == 4  # Three speed cells; direction at exactly the threshold.
    torch.testing.assert_close(num, torch.tensor((3 + 1.41 + 1.4) / 2, dtype=x.dtype))


def _route(cfg, x, y, mask, *, bg=None, distributed=False):
    s = build_wind_crps_spec(cfg, ["u10", "v10"], source_scales=(2, 2))
    bg = torch.full_like(y, 8) if bg is None else bg
    physical = x * 2 + bg
    return _fgn_station_loss(
        cfg,
        x,
        y,
        mask,
        wind_crps_spec=s,
        distributed=distributed,
        ph_out={"u_final": (physical[:, :, 0], physical[:, :, 1]), "u_bg": (bg[:, 0], bg[:, 1])},
        ph_spec={"head": SimpleNamespace(decode=lambda z: z * 2)},
    )


@pytest.mark.parametrize("empty_rank", [False, True])
def test_ddp_pools_all_derived_counts_and_physics_head_reconstructs_once(monkeypatch, empty_rank):
    import vernier.train as module

    gen = torch.Generator().manual_seed(41)
    x = torch.randn(4, 3, 2, 1, 2, 3, generator=gen, requires_grad=True)
    y = torch.randn(3, 2, 1, 2, 3, generator=gen)
    mask = torch.rand(y.shape, generator=gen) > 0.3
    if empty_rank:
        mask[0] = False
    cfg = config()
    whole = _route(cfg, x, y, mask)
    num, count = wind_crps_sums(x, y, x * 2 + 8, y * 2 + 8, mask, spec())
    torch.testing.assert_close(whole, num / count)
    monkeypatch.setattr(module.dist, "all_reduce", lambda n, **kw: n.copy_(count))
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 2)
    pooled = sum(_route(cfg, x[:, sl], y[sl], mask[sl], distributed=True) for sl in (slice(0, 1), slice(1, 3))) / 2
    torch.testing.assert_close(whole, pooled)
    torch.testing.assert_close(torch.autograd.grad(whole, x, retain_graph=True)[0], torch.autograd.grad(pooled, x)[0])


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("fgn.crps_mode", "typo", "components, derived, joint_wind, speed_dir_proper or polar"),
        ("fgn.enabled", False, "probabilistic FGN"),
        ("fgn.deterministic", True, "probabilistic FGN"),
        ("fgn.num_train_ensemble_members", 1, "K>=2"),
        ("fgn.station_loss", "fair_energy", "station_loss=fair_crps"),
        ("derived.enabled", True, "duplicate supervision"),
        ("ws.weight", 1, "legacy ws"),
        ("sims.xt_source", "sims", "station targets"),
        ("fgn.derived_wind.speed_scale", 0, "positive"),
        ("fgn.derived_wind.direction_scale_deg", float("inf"), "positive"),
        ("fgn.derived_wind.min_speed", -1, "nonnegative"),
        ("loss_weights.wind_direction", float("nan"), "nonnegative"),
    ],
)
def test_invalid_config_fails_early(path, value, match):
    cfg = config()
    OmegaConf.update(cfg, path, value, force_add=True)
    with pytest.raises(ValueError, match=match):
        build_wind_crps_spec(cfg, ["u10", "v10"], source_scales=(2, 2))


def test_missing_dependencies_and_unequal_scales_rejected_unless_explicit():
    with pytest.raises(ValueError, match="including u10 and v10"):
        build_wind_crps_spec(config(), ["wind_speed"])
    with pytest.raises(ValueError, match="explicit"):
        build_wind_crps_spec(config(), ["v10", "u10"], source_scales=(2, 3))
    cfg = config()
    cfg.fgn.derived_wind = {"speed_scale": 4, "direction_scale_deg": 45}
    s = build_wind_crps_spec(cfg, ["v10", "u10"], source_scales=(2, 3))
    assert isinstance(s, WindCRPSSpec) and s.speed_scale == 4 and s.direction_scale_rad == math.pi / 4


def test_circular_kernel_requires_multiple_members():
    with pytest.raises(ValueError, match="K>=2"):
        circular_fair_crps_map(torch.zeros(1, 4), torch.zeros(4))
