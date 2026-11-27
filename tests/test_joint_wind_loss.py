"""W3 pointwise joint wind + speed: independent score/gradient references and routing."""

import itertools
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from vernier.train import _fgn_station_loss, load_cfg
from vernier.wind_crps import JointWindSpec, build_wind_crps_spec, joint_wind_fair_energy_map, wind_crps_sums


def config():
    return OmegaConf.create(
        {
            "target_mode": "residual",
            "residual_stats_name": "const:u10=2.5,v10=2.5",
            "fgn": {
                "enabled": True,
                "crps_mode": "joint_wind",
                "station_loss": "fair_crps",
                "num_train_ensemble_members": 2,
            },
        }
    )


def spec(variables=("u10", "v10")):
    return JointWindSpec(variables, 2.5, 1.0, 4 / math.pi, 1e-4)


def fair_reference(x, y, distance):
    k = x.shape[0]
    return sum(distance(x[i], y) for i in range(k)) / k - sum(
        distance(x[i], x[j]) for i in range(k) for j in range(k) if i != j
    ) / (2 * k * (k - 1))


def smooth_distance(a, b):
    return ((a - b).square().sum(-1) + 1e-8).sqrt() - 1e-4


def wind_reference(x, y):
    e = fair_reference(x / 2.5, y / 2.5, smooth_distance)
    c = fair_reference(x.norm(dim=-1) / 2.5, y.norm(dim=-1) / 2.5, lambda a, b: (a - b).abs())
    return 4 / math.pi * e + c


@pytest.mark.parametrize("k", [2, 4, 8])
def test_joint_energy_matches_ordered_pair_reference_and_gradients(k):
    g = torch.Generator().manual_seed(481)
    x = torch.randn(k, 3, 2, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randn(3, 2, generator=g, dtype=torch.float64)
    actual = joint_wind_fair_energy_map(x, y)
    expected = fair_reference(x, y, smooth_distance)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x, retain_graph=True)[0], torch.autograd.grad(expected.sum(), x)[0]
    )


@pytest.mark.parametrize("order", [("t2m", "u10", "v10", "td"), ("v10", "td", "u10", "t2m")])
def test_four_variable_counts_masks_weights_and_physical_speed(order):
    g = torch.Generator().manual_seed(833)
    x = torch.randn(4, 3, 4, 1, 1, 5, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randn(3, 4, 1, 1, 5, generator=g, dtype=torch.float64)
    m = torch.rand(y.shape, generator=g) > 0.2
    scales = x.new_tensor([2.5 if v in {"u10", "v10"} else 4 for v in order]).view(1, 4, 1, 1, 1)
    bg = x.new_tensor([8 if v in {"u10", "v10"} else 280 for v in order]).view(1, 4, 1, 1, 1)
    px, py = x * scales + bg, y * scales + bg
    weights = x.new_tensor([0.7, 1.3, 0.5, 1.9])
    num, count = wind_crps_sums(x, y, px, py, m, spec(order), weights)
    iu, iv = order.index("u10"), order.index("v10")
    joint = m[:, iu] & m[:, iv]
    reference = (wind_reference(px[:, :, [iu, iv]].movedim(2, -1), py[:, [iu, iv]].movedim(1, -1)) * joint).sum()
    expected_count = 3 * joint.sum()
    for i, v in enumerate(order):
        if v not in {"u10", "v10"}:
            c = fair_reference(x[:, :, i], y[:, i], lambda a, b: (a - b).abs())
            reference = reference + weights[i] * (c * m[:, i]).sum()
            expected_count = expected_count + m[:, i].sum()
    assert count == expected_count
    torch.testing.assert_close(num, reference)
    torch.testing.assert_close(torch.autograd.grad(num, x, retain_graph=True)[0], torch.autograd.grad(reference, x)[0])


def test_five_slots_and_component_weights_are_not_extra_supervision():
    # Identical members: two unit thermo errors, speed error=1, vector error=1.
    y = torch.tensor([0.0, 0, 5, 0]).reshape(1, 4, 1, 1, 1)
    x = torch.tensor([1.0, 1, 7.5, 0]).reshape(1, 1, 4, 1, 1, 1).repeat(2, 1, 1, 1, 1, 1)
    num, count = wind_crps_sums(x, y, x, y, None, spec(("t2m", "td", "u10", "v10")), x.new_tensor([1, 1, 90, 80]))
    assert count == 5
    expected = (3 + 4 / math.pi * (math.sqrt(1 + 1e-8) - 1e-4)) / 5
    torch.testing.assert_close(num / count, x.new_tensor(expected))


def test_rotation_and_reflection_preserve_joint_wind_score():
    g = torch.Generator().manual_seed(61)
    x = torch.randn(4, 2, 2, 1, 2, 3, generator=g, dtype=torch.float64)
    y = torch.randn(2, 2, 1, 2, 3, generator=g, dtype=torch.float64)
    expected, count = wind_crps_sums(x, y, x, y, None, spec())
    for angle, sign in [(0.61, 1), (-1.53, 1), (0, -1)]:
        rot = x.new_tensor([[math.cos(angle), -math.sin(angle)], [sign * math.sin(angle), sign * math.cos(angle)]])
        rx = (x.movedim(2, -1) @ rot).movedim(-1, 2)
        ry = (y.movedim(1, -1) @ rot).movedim(-1, 1)
        actual, rc = wind_crps_sums(rx, ry, rx, ry, None, spec())
        torch.testing.assert_close(actual, expected)
        assert rc == count


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("empty", [False, True])
def test_calm_coincident_members_and_missing_data_have_finite_gradients(dtype, empty):
    x = torch.zeros(4, 1, 2, 1, 1, 4, dtype=dtype, requires_grad=True)
    y = torch.zeros_like(x[0])
    m = torch.ones_like(y, dtype=torch.bool)
    with torch.no_grad():
        y[:, 0, ..., 0] = 3  # Identical zero members facing a nonzero target.
        x[:, :, 1, ..., 2] = float("nan")
        y[:, 1, ..., 2] = float("nan")
        m[:, 1, ..., 3] = False
    if empty:
        m[:] = False
    num, count = wind_crps_sums(x, y, x, y, m, spec())
    assert num.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert count == (0 if empty else 6)
    (num / count.clamp_min(1)).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert torch.equal(x.grad[..., 1:], torch.zeros_like(x.grad[..., 1:]))
    if empty:
        assert num == 0 and not x.grad.any()
    else:
        assert x.grad[..., 0].abs().sum() > 0


def test_no_calm_gate_and_speed_weight_zero_keeps_counts():
    y = torch.tensor([[0.0, 1.59, 1.6], [0.0, 0, 0]]).reshape(1, 2, 1, 1, 3)
    x = torch.ones(2, 1, 2, 1, 1, 3)
    num, count = wind_crps_sums(x, y, x, y, None, replace(spec(), speed_weight=0))
    assert count == 9
    expected = 4 / math.pi * smooth_distance((x[0] / 2.5).movedim(1, -1), (y / 2.5).movedim(1, -1)).sum()
    torch.testing.assert_close(num, expected)


def test_speed_term_scores_each_member_not_mean_vector_speed():
    x = torch.tensor([[5.0, 0], [-5, 0]]).reshape(2, 1, 2, 1, 1, 1)
    y = x[0]
    score, count = wind_crps_sums(x, y, x, y, None, spec())
    es_only, es_count = wind_crps_sums(x, y, x, y, None, replace(spec(), speed_weight=0))
    torch.testing.assert_close(score, es_only)  # Every member has the correct speed=5.
    assert count == es_count == 3 and x.mean(0).norm() == 0


def test_joint_energy_detects_dependence_with_identical_component_and_speed_marginals():
    # Independent K=2 draws, enumerated exactly, not Monte Carlo or fixed members.
    truth = torch.tensor([[1.0, 2], [-1, -2]], dtype=torch.float64)
    wrong = torch.tensor([[1.0, -2], [-1, 2]], dtype=torch.float64)

    def expected_score(forecast):
        scores = []
        for i, j, obs in itertools.product(range(2), repeat=3):
            x = forecast[[i, j]].reshape(2, 1, 2, 1, 1, 1)
            y = truth[obs].reshape(1, 2, 1, 1, 1)
            n, c = wind_crps_sums(x, y, x, y, None, spec())
            scores.append(n / c)
        return torch.stack(scores).mean()

    assert expected_score(wrong) > expected_score(truth) + 0.1


def test_negative_fair_scores_are_not_clamped_and_numerical_gradcheck():
    x = torch.tensor([[-1.0, 0], [1.0, 0]], dtype=torch.float64)
    assert joint_wind_fair_energy_map(x, torch.zeros(2, dtype=x.dtype)) < 0
    g = torch.Generator().manual_seed(11)
    x = torch.randn(3, 1, 2, 1, 1, 2, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randn(1, 2, 1, 1, 2, generator=g, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda p: wind_crps_sums(p, y, p, y, None, spec())[0], (x,))


@pytest.mark.parametrize("empty_rank", [False, True])
def test_ddp_count_pooling_matches_full_batch_with_empty_or_uneven_rank(monkeypatch, empty_rank):
    import vernier.train as module

    g = torch.Generator().manual_seed(41)
    x = torch.randn(3, 3, 2, 1, 2, 3, generator=g, requires_grad=True)
    y = torch.randn(3, 2, 1, 2, 3, generator=g)
    mask = torch.rand(y.shape, generator=g) > 0.3
    if empty_rank:
        mask[0] = False
    cfg = config()

    def route(sl, distributed=False):
        mx, my, mm = x[:, sl], y[sl], mask[sl]
        px = mx * 2.5 + 8
        bg = torch.full_like(my, 8)
        return _fgn_station_loss(
            cfg,
            mx,
            my,
            mm,
            wind_crps_spec=spec(),
            distributed=distributed,
            ph_out={"u_final": (px[:, :, 0], px[:, :, 1]), "u_bg": (bg[:, 0], bg[:, 1])},
            ph_spec={"head": SimpleNamespace(decode=lambda z: z * 2.5)},
        )

    whole = route(slice(None))
    total_count = 3 * mask.all(1).sum()
    monkeypatch.setattr(module.dist, "all_reduce", lambda n, **kw: n.copy_(total_count))
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 2)
    pooled = (route(slice(0, 1), True) + route(slice(1, 3), True)) / 2
    torch.testing.assert_close(whole, pooled)
    torch.testing.assert_close(torch.autograd.grad(whole, x, retain_graph=True)[0], torch.autograd.grad(pooled, x)[0])


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("fgn.enabled", False, "probabilistic FGN"),
        ("fgn.deterministic", True, "probabilistic FGN"),
        ("fgn.num_train_ensemble_members", 1, "K>=2"),
        ("fgn.station_loss", "fair_energy", "station_loss=fair_crps"),
        ("derived.enabled", True, "duplicate supervision"),
        ("ws.weight", 1, "legacy ws"),
        ("sims.xt_source", "sims", "station targets"),
        ("fgn.joint_wind.speed_scale", 0, "positive"),
        ("fgn.joint_wind.energy_epsilon", 0, "positive"),
        ("fgn.joint_wind.energy_epsilon", float("nan"), "positive"),
        ("fgn.joint_wind.energy_weight", 0, "positive"),
        ("fgn.joint_wind.energy_weight", float("inf"), "positive"),
        ("loss_weights.wind_speed", -1, "nonnegative"),
    ],
)
def test_invalid_config_fails_early(path, value, match):
    cfg = config()
    OmegaConf.update(cfg, path, value, force_add=True)
    with pytest.raises(ValueError, match=match):
        build_wind_crps_spec(cfg, ["u10", "v10"], source_scales=(2.5, 2.5))


def test_unequal_codec_scales_require_one_explicit_wind_scale():
    cfg = config()
    with pytest.raises(ValueError, match="explicit fgn.joint_wind.speed_scale"):
        build_wind_crps_spec(cfg, ["u10", "v10"], source_scales=(2, 3))
    cfg.fgn.joint_wind = {"speed_scale": 4}
    s = build_wind_crps_spec(cfg, ["u10", "v10"], source_scales=(2, 3))
    assert isinstance(s, JointWindSpec) and s.speed_scale == 4
