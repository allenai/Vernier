"""W4/W5 score references, invariances, calm handling and training integration."""

import itertools
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from vernier.train import _fgn_station_loss, load_cfg
from vernier.wind_crps import (
    PolarWindSpec,
    SpeedDirectionSpec,
    build_wind_crps_spec,
    circular_fair_crps_map,
    joint_wind_fair_energy_map,
    polar_wind_lift,
    wind_crps_sums,
)


def spec(mode, variables=("u10", "v10")):
    if mode == "speed_dir_proper":
        return SpeedDirectionSpec(variables, 2.5, 2.0, 1.0, 0.1)
    return PolarWindSpec(variables, 2.5, 1.0, 1.23, 1e-4, 0.01)


def reference(x, y, distance):
    k = len(x)
    return sum(distance(a, y) for a in x) / k - sum(
        distance(x[i], x[j]) for i in range(k) for j in range(k) if i != j
    ) / (2 * k * (k - 1))


def lift_reference(x):
    r = x.norm(dim=-1, keepdim=True)
    theta = torch.atan2(x[..., 1:], x[..., :1])
    a = (r + 0.01**2).sqrt() - 0.01
    return torch.cat((r, a * theta.cos(), a * theta.sin()), -1)


def distance(a, b):
    return ((a - b).square().sum(-1) + 1e-8).sqrt() - 1e-4


@pytest.mark.parametrize("k", [2, 3, 8])
def test_polar_matches_direct_formula_and_gradient(k):
    g = torch.Generator().manual_seed(718)
    x = torch.randn(k, 4, 2, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randn(4, 2, generator=g, dtype=torch.float64)
    actual = joint_wind_fair_energy_map(polar_wind_lift(x), polar_wind_lift(y))
    expected = reference(lift_reference(x), lift_reference(y), distance)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x, retain_graph=True)[0], torch.autograd.grad(expected.sum(), x)[0]
    )


def test_polar_float64_gradcheck():
    g = torch.Generator().manual_seed(74)
    x = torch.randn(3, 1, 2, 1, 1, 2, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randn(1, 2, 1, 1, 2, generator=g, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda p: wind_crps_sums(p, y, p, y, None, spec("polar"))[0], (x,))


def test_w4_direction_has_no_radial_gradient_and_uses_prior_weight():
    radii = torch.tensor([2.0, 7.0, 10.0], dtype=torch.float64, requires_grad=True)
    angles = torch.tensor([0.3, 0.7, 1.2], dtype=torch.float64, requires_grad=True)
    x = (radii[:, None] * torch.stack((angles.cos(), angles.sin()), -1)).reshape(3, 1, 2, 1, 1, 1)
    y = torch.tensor([3.0, 4.0], dtype=x.dtype).reshape(1, 2, 1, 1, 1)
    prior = torch.tensor([0.0, 5.0], dtype=x.dtype).reshape_as(y)
    s = replace(spec("speed_dir_proper"), speed_weight=0)
    num, count = wind_crps_sums(x, y, x, y, None, s, prior_wind=prior)
    expected = math.sqrt(4.01) * circular_fair_crps_map(angles, torch.atan2(y.flatten()[1], y.flatten()[0]))
    torch.testing.assert_close(num, expected)
    assert count == 2
    radial, angular = torch.autograd.grad(num, (radii, angles))
    torch.testing.assert_close(radial, torch.zeros_like(radial), atol=1e-14, rtol=0)
    assert angular.abs().sum() > 0


@pytest.mark.parametrize("mode,wind_slots", [("speed_dir_proper", 2), ("polar", 3)])
@pytest.mark.parametrize("order", [("t2m", "u10", "v10", "td"), ("v10", "td", "u10", "t2m")])
def test_masks_four_or_five_slots_and_nonwind_terms_unchanged(mode, wind_slots, order):
    g = torch.Generator().manual_seed(182)
    x = torch.randn(3, 2, 4, 1, 1, 4, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randn(2, 4, 1, 1, 4, generator=g, dtype=torch.float64)
    m = torch.ones_like(y, dtype=torch.bool)
    m[0, order.index("u10"), ..., 0] = False
    m[1, order.index("td"), ..., 1] = False
    scale = x.new_tensor([2.5 if v in {"u10", "v10"} else 4 for v in order]).view(1, 4, 1, 1, 1)
    bg = x.new_tensor([8 if v in {"u10", "v10"} else 280 for v in order]).view(1, 4, 1, 1, 1)
    px, py = x * scale + bg, y * scale + bg
    iu, iv = order.index("u10"), order.index("v10")
    prior = torch.full_like(py[:, [iu, iv]], 3.0)
    weights = x.new_tensor([0.7, 1.3, 0.5, 1.9])
    num, count = wind_crps_sums(x, y, px, py, m, spec(mode, order), weights, prior_wind=prior)
    wm = m[:, [iu, iv]]
    wind_num, wind_count = wind_crps_sums(
        x[:, :, [iu, iv]],
        y[:, [iu, iv]],
        px[:, :, [iu, iv]],
        py[:, [iu, iv]],
        wm,
        spec(mode),
        prior_wind=prior,
    )
    expected = wind_num
    expected_count = wind_slots * wm.all(1).sum()
    assert wind_count == expected_count
    for i, v in enumerate(order):
        if v not in {"u10", "v10"}:
            expected += weights[i] * (reference(x[:, :, i], y[:, i], lambda a, b: (a - b).abs()) * m[:, i]).sum()
            expected_count += m[:, i].sum()
    assert count == expected_count
    torch.testing.assert_close(num, expected)
    full_count = wind_crps_sums(x, y, px, py, None, spec(mode, order), prior_wind=prior)[1]
    assert full_count == (wind_slots + 2) * 8


@pytest.mark.parametrize("mode", ["speed_dir_proper", "polar"])
def test_rotation_reflection_invariance(mode):
    g = torch.Generator().manual_seed(92)
    x = torch.randn(4, 2, 2, 1, 2, 3, generator=g, dtype=torch.float64)
    y = torch.randn(2, 2, 1, 2, 3, generator=g, dtype=torch.float64)
    prior = 0.5 + y
    expected, count = wind_crps_sums(x, y, x, y, None, spec(mode), prior_wind=prior)
    for angle, sign in [(0.61, 1), (-1.53, 1), (0, -1)]:
        rot = x.new_tensor([[math.cos(angle), -math.sin(angle)], [sign * math.sin(angle), sign * math.cos(angle)]])
        rx = (x.movedim(2, -1) @ rot).movedim(-1, 2)
        ry = (y.movedim(1, -1) @ rot).movedim(-1, 1)
        rp = (prior.movedim(1, -1) @ rot).movedim(-1, 1)
        actual, rc = wind_crps_sums(rx, ry, rx, ry, None, spec(mode), prior_wind=rp)
        torch.testing.assert_close(actual, expected)
        assert rc == count


@pytest.mark.parametrize("mode,slots", [("speed_dir_proper", 2), ("polar", 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("empty", [False, True])
def test_zero_tiny_missing_and_coincident_winds_keep_slots_finite_gradients(mode, slots, dtype, empty):
    x = torch.zeros(3, 1, 2, 1, 1, 5, dtype=dtype, requires_grad=True)
    y = torch.zeros_like(x[0])
    m = torch.ones_like(y, dtype=torch.bool)
    with torch.no_grad():
        y[:, 0, ..., 1] = 1e-8  # Positive tiny speeds are not gated.
        x[:, :, 1, ..., 1] = 2e-8
        y[:, 0, ..., 2] = 0.5  # Also well below either legacy calm threshold.
        x[:, :, 0, ..., 2] = 1
        y[:, 0, ..., 3] = float("nan")
        x[:, :, 0, ..., 3] = float("nan")
        m[:, 0, ..., 4] = False
    prior = torch.zeros_like(y)
    prior[..., 3:] = float("nan")  # Missing coordinates cannot poison the loss.
    if empty:
        m[:] = False
    num, count = wind_crps_sums(x, y, x, y, m, spec(mode), prior_wind=prior)
    assert count == (0 if empty else 3 * slots)
    num.backward()
    assert torch.isfinite(num) and x.grad is not None and torch.isfinite(x.grad).all()
    assert not x.grad[..., 3:].any()
    if empty:
        assert num == 0 and not x.grad.any()


def test_uniform_observed_direction_keeps_pair_term_and_prior_floor():
    x = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64).reshape(2, 1, 2, 1, 1, 1)
    y = torch.zeros_like(x[0])
    s = replace(spec("speed_dir_proper"), speed_weight=0)
    # Uniform observed direction gives pi/2 observation distance; opposite members
    # subtract pi/2. Identical members have no subtraction, at fixed floor weight.
    n, c = wind_crps_sums(x, y, x, y, None, s, prior_wind=y)
    torch.testing.assert_close(n, n.new_tensor(0.0))
    xx = x[:1].expand_as(x)
    n, cc = wind_crps_sums(xx, y, xx, y, None, s, prior_wind=y)
    torch.testing.assert_close(n, n.new_tensor(0.1 * math.pi / 2))
    assert c == cc == 2


@pytest.mark.parametrize("mode", ["speed_dir_proper", "polar"])
def test_training_route_physical_wind_and_global_ddp_counts(monkeypatch, mode):
    import vernier.train as train

    g = torch.Generator().manual_seed(72)
    x = torch.randn(3, 3, 2, 1, 1, 3, generator=g, requires_grad=True)
    y = torch.randn(3, 2, 1, 1, 3, generator=g)
    m = torch.ones_like(y, dtype=torch.bool)
    m[0] = False  # Empty DDP shard.
    prior = torch.full_like(y, 4.0)
    cfg = OmegaConf.create({"fgn": {"station_loss": "fair_crps"}})

    def route(sl, distributed=False):
        xx, yy, mm = x[:, sl], y[sl], m[sl]
        p = xx * 2.5 + 8
        bg = torch.full_like(yy, 8)
        return _fgn_station_loss(
            cfg,
            xx,
            yy,
            mm,
            wind_crps_spec=spec(mode),
            distributed=distributed,
            ph_out={
                "u_final": (p[:, :, 0], p[:, :, 1]),
                "u_bg": (bg[:, 0], bg[:, 1]),
                "u_prior": (prior[sl, 0], prior[sl, 1]),
            },
            ph_spec={"head": SimpleNamespace(decode=lambda z: z * 2.5)},
        )

    whole = route(slice(None))
    num, count = wind_crps_sums(x, y, x * 2.5 + 8, y * 2.5 + 8, m, spec(mode), prior_wind=prior)
    torch.testing.assert_close(whole, num / count)
    monkeypatch.setattr(train.dist, "all_reduce", lambda n, **kw: n.copy_(count))
    monkeypatch.setattr(train.dist, "get_world_size", lambda: 2)
    pooled = (route(slice(0, 1), True) + route(slice(1, 3), True)) / 2
    torch.testing.assert_close(whole, pooled)
    torch.testing.assert_close(torch.autograd.grad(whole, x, retain_graph=True)[0], torch.autograd.grad(pooled, x)[0])


def test_polar_identifies_speed_direction_dependence():
    # Same speed and angle marginals, different coupling. Enumerate independent K=2 draws.
    truth = torch.tensor([[1.0, 0.0], [0.0, 3.0]], dtype=torch.float64)
    wrong = torch.tensor([[3.0, 0.0], [0.0, 1.0]], dtype=torch.float64)

    def expectation(law):
        return torch.stack(
            [
                joint_wind_fair_energy_map(polar_wind_lift(law[[i, j]]), polar_wind_lift(truth[o]))
                for i, j, o in itertools.product(range(2), repeat=3)
            ]
        ).mean()

    assert expectation(wrong) > expectation(truth) + 0.01
