"""Derived fCRPS shares source units, weights and the station-count divisor."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from tests.test_derived_losses import config, example
from vernier.data.derived import DERIVED_VARS, DerivedVar
from vernier.derived_losses import build_derived_loss_spec, derived_prediction_loss, joint_derived_inputs
from vernier.metrics import masked_fair_crps
from vernier.temperature_targets import primary_scales
from vernier.train import _fgn_station_loss, load_cfg


def _reference(x, y, mask, weights):
    """Explicit marginal score; one denominator across u, v and derived cells."""
    x = torch.where(mask.unsqueeze(0), x, 0.0)
    y = torch.where(mask, y, 0.0)
    k = x.shape[0]
    score = (x - y).abs().mean(0)
    for i in range(k):
        for j in range(k):
            if i != j:
                score = score - (x[i] - x[j]).abs() / (2 * k * (k - 1))
    return (score * weights.view(1, -1, 1, 1, 1) * mask).sum() / mask.sum().clamp_min(1)


def _route(cfg, x, y, mask, *, scale=2.0, bg=None, distributed=False):
    spec = build_derived_loss_spec(cfg, ["u10", "v10"], source_scales=(scale, scale))
    assert spec is not None and spec.joint and spec.scales == (scale,)
    if bg is None:
        bg = torch.full_like(y, 8.0)
    px = x * scale + bg
    ph_out = {"u_final": (px[:, :, 0], px[:, :, 1]), "u_bg": (bg[:, 0], bg[:, 1])}
    return _fgn_station_loss(
        cfg,
        x,
        y,
        mask,
        x.new_tensor([(cfg.get("loss_weights") or {}).get(v, 1) for v in ("u10", "v10")]),
        derived_spec=spec,
        ph_out=ph_out,
        ph_spec={"head": SimpleNamespace(decode=lambda z: z * scale)},
        distributed=distributed,
    )


@pytest.mark.parametrize(
    "variables,temp,expected",
    [
        (["t2m", "td", "u10", "v10"], None, (3, 5, 2.5, 2.5)),
        (["v10", "t2m", "u10", "td"], None, (2.5, 3, 2.5, 5)),
        (["u10", "v10"], {"mode": "multi_xt", "std": (7, 9)}, (2.5, 2.5)),
        (["u10", "v10", "t2m", "td"], {"mode": "single_xt", "std": (7, 9)}, (2.5, 2.5, 7, 9)),
    ],
)
def test_physics_source_scales_follow_output_order_and_codec(variables, temp, expected):
    cfg = OmegaConf.create({"residual_stats_name": "const:t2m=3,td=5,u10=2,v10=2"})
    head = {"pred_vars": variables, "head": SimpleNamespace(resid_std=(2.5, 2.5)), "temperature": temp}
    assert primary_scales(head, cfg) == expected


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("weights", [(1.0, 1.0, 1.0), (2.0, 0.5, 3.0), (1.0, 1.0, 0.0)])
def test_training_values_and_gradients_match_one_scaled_count_pool(k, weights):
    cfg = config()
    cfg.loss_weights = dict(zip(("u10", "v10", "wind_speed"), weights))
    x, y, mask = example(k)
    x, y = x.float(), y.float()
    mask[0, 1, 0] = False  # Component and derived counts deliberately differ.
    actual = _route(cfg, x, y, mask)
    px, py = x * 2 + 8, y * 2 + 8
    ax = torch.cat((x, px.norm(dim=2, keepdim=True) / 2), dim=2)
    ay = torch.cat((y, py.norm(dim=1, keepdim=True) / 2), dim=1)
    am = torch.cat((mask, mask.all(1, keepdim=True)), dim=1)
    expected = _reference(ax, ay, am, x.new_tensor(weights))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, retain_graph=True)[0], torch.autograd.grad(expected, x)[0]
    )


def test_equal_weights_mean_three_normalized_marginals_not_two_means():
    cfg = config()
    x = torch.tensor([3.0, 4.0]).view(1, 1, 2, 1, 1, 1).expand(2, -1, -1, -1, -1, -1)
    y = torch.zeros_like(x[0])
    bg = torch.tensor([1.0, 2.0]).view_as(y)
    physical_speed_error = (2 * x[0] + bg).norm(dim=1) - bg.norm(dim=1)
    expected = (3 + 4 + physical_speed_error / 2).mean() / 3
    old_bug = (3 + 4) / 2 + physical_speed_error.mean()
    actual = _route(cfg, x, y, None, bg=bg)
    torch.testing.assert_close(actual, expected)
    assert not torch.isclose(actual, old_bug)
    # The count-normalization option only controls ES, never marginal CRPS.
    cfg.fgn.energy_normalization = "none"
    torch.testing.assert_close(_route(cfg, x, y, None, bg=bg), actual)


@pytest.mark.parametrize("loss", ["fair_crps", "fair_energy"])
@pytest.mark.parametrize("norm", ["sqrt_count", "none"])
def test_training_is_invariant_to_physical_unit_rescaling(loss, norm):
    cfg = config(loss, norm)
    x, y, mask = example()
    x, y = x.float(), y.float()
    bg = torch.full_like(y, 8)
    meters = _route(cfg, x, y, mask, bg=bg)
    centimeters = _route(cfg, x, y, mask, scale=200.0, bg=100 * bg)
    torch.testing.assert_close(meters, centimeters)
    torch.testing.assert_close(
        torch.autograd.grad(meters, x, retain_graph=True)[0], torch.autograd.grad(centimeters, x)[0]
    )


@pytest.mark.parametrize("empty", [False, True])
def test_partial_dependencies_nan_targets_and_calm_gradients(empty):
    x = torch.zeros(2, 1, 2, 1, 1, 3, requires_grad=True)
    y = torch.zeros_like(x[0])
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[:, 1, ..., 1] = False
    with torch.no_grad():
        x[:, :, 1, ..., 1] = float("nan")
        y[:, 1, ..., 1:] = float("nan")  # Also invalidate a target with a stale true mask.
    if empty:
        mask[:] = False
    value = _route(config(), x, y, mask, bg=torch.zeros_like(y))
    assert value == 0
    value.backward()
    assert x.grad is not None and torch.equal(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("empty_rank", [False, True])
def test_ddp_combines_source_and_derived_counts_with_unequal_shards(monkeypatch, empty_rank):
    import vernier.train as module

    cfg = config()
    x, y, mask = example()
    x, y = x.float(), y.float()
    if empty_rank:
        mask[0] = False
    whole = _route(cfg, x, y, mask)
    grad = torch.autograd.grad(whole, x, retain_graph=True)[0]
    total_count = mask.sum() + mask.all(1).sum()
    monkeypatch.setattr(module.dist, "all_reduce", lambda count, **kw: count.copy_(total_count))
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 2)
    pooled = sum(_route(cfg, x[:, sl], y[sl], mask[sl], distributed=True) for sl in (slice(0, 1), slice(1, 3))) / 2
    torch.testing.assert_close(pooled, whole)
    torch.testing.assert_close(torch.autograd.grad(pooled, x)[0], grad)


def test_future_derived_variables_use_the_same_scales_masks_and_weights(monkeypatch):
    monkeypatch.setitem(DERIVED_VARS, "wind_sum", DerivedVar(("u10", "v10"), lambda u, v: u + v, lambda u, v: u + v))
    cfg = config()
    cfg.derived.variables = ["wind_speed", "wind_sum"]
    cfg.derived.scales = {"wind_sum": 4.0}
    cfg.loss_weights = {"wind_speed": 0.5, "wind_sum": 2.0}
    spec = build_derived_loss_spec(cfg, ["u10", "v10"], source_scales=(2, 2))
    assert spec is not None and spec.joint and spec.scales == (2.0, 4.0)
    x, y, mask = example()
    px, py = x * 2 + 8, y * 2 + 8
    ax, ay, am, weights = joint_derived_inputs(x, y, px, py, mask, spec)
    joint_mask = mask.all(1, keepdim=True)
    expected = torch.where(joint_mask.unsqueeze(0), px.sum(dim=2, keepdim=True) / 4, 0.0)
    torch.testing.assert_close(ax[:, :, 3:4], expected)
    assert am.sum() == mask.sum() + 2 * joint_mask.sum()
    torch.testing.assert_close(weights, x.new_tensor([1, 1, 0.5, 2]))
    torch.testing.assert_close(masked_fair_crps(ax, ay, am, weights), _reference(ax, ay, am, weights))


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("fgn.station_loss", "fair_energy", "station_loss=fair_crps"),
        ("derived.warmup_steps", 10, "warmup"),
        ("derived.scales.wind_speed", 0, "positive"),
        ("loss_weights.u10", -1, "nonnegative"),
    ],
)
def test_incompatible_integrated_crps_configs_fail_early(path, value, match):
    cfg = config()
    OmegaConf.update(cfg, path, value, force_add=True)
    with pytest.raises(ValueError, match=match):
        build_derived_loss_spec(cfg, ["u10", "v10"])


@pytest.mark.parametrize("injection", ["addition", "spatial_adaln"])
def test_integrated_crps_backpropagates_without_new_model_channels(injection):
    from tests.test_fgn import _inputs, _model

    model = _model(injection=injection)
    parameter_keys = list(model.state_dict())
    xt, t, terrain, rough = _inputs(batch=1)
    prediction = model(xt, t, terrain=terrain, rough=rough, num_members=2)
    _route(config(), prediction, xt, None).backward()
    assert prediction.shape[2] == 2 and list(model.state_dict()) == parameter_keys
    assert any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.parameters())
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
