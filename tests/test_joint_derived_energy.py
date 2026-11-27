"""One weighted ES over source and physical-derived station coordinates."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from tests.test_derived_losses import config, example
from tests.test_fgn_energy_score import _reference
from vernier.derived_losses import (
    build_derived_loss_spec,
    derived_loss,
    derived_prediction_loss,
    joint_derived_inputs,
)
from vernier.metrics import masked_fair_crps, masked_fair_energy_score, masked_mae, masked_mse
from vernier.train import _fgn_station_loss, build_loss_weighting


def joint_setup(norm="sqrt_count", weights=None):
    cfg = config("fair_energy", norm)
    if weights is not None:
        cfg.loss_weights = dict(zip(("u10", "v10", "wind_speed"), weights))
    spec = build_derived_loss_spec(cfg, ["u10", "v10"], source_scales=(2.0, 2.0))
    assert spec is not None
    return cfg, spec


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("norm", ["sqrt_count", "none"])
@pytest.mark.parametrize("weights", [(1.0, 1.0, 1.0), (2.0, 0.5, 3.0)])
def test_joint_augmented_reference_values_gradients_and_count(k, norm, weights):
    _, spec = joint_setup(norm, weights)
    x, y, mask = example(k)
    mask[0, :, 0] = False
    # Physical winds differ from residuals by a nonzero background and scale.
    bg = torch.full_like(y, 7.0)
    px, py = x * 2 + bg, y * 2 + bg
    args = joint_derived_inputs(x, y, px, py, mask, spec, x.new_tensor(weights[:2]))
    actual = masked_fair_energy_score(*args, normalization=norm)
    ax = torch.cat((x, px.norm(dim=2, keepdim=True) / 2), dim=2)
    ay = torch.cat((y, py.norm(dim=1, keepdim=True) / 2), dim=1)
    am = torch.cat((mask, mask.all(1, keepdim=True)), dim=1)
    expected = _reference(ax, ay, am, x.new_tensor(weights), norm)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, retain_graph=True)[0], torch.autograd.grad(expected, x)[0]
    )
    assert torch.equal(args[2].sum(), mask.sum() + mask.all(1).sum())


@pytest.mark.parametrize("norm", ["sqrt_count", "none"])
def test_real_training_route_uses_physics_fields_once_and_no_separate_speed_es(norm):
    cfg, spec = joint_setup(norm)
    x, y, mask = example()
    x, y = x.float(), y.float()
    bg = torch.full_like(y, 8.0)
    px = x * 2 + bg
    py = y * 2 + bg
    ph_out = {"u_final": (px[:, :, 0], px[:, :, 1]), "u_bg": (bg[:, 0], bg[:, 1])}
    head = {"head": SimpleNamespace(decode=lambda z: z * 2)}
    actual = _fgn_station_loss(cfg, x, y, mask, derived_spec=spec, ph_out=ph_out, ph_spec=head)
    expected = masked_fair_energy_score(*joint_derived_inputs(x, y, px, py, mask, spec), normalization=norm)
    torch.testing.assert_close(actual, expected)
    wrong_separate = masked_fair_energy_score(x, y, mask, normalization=norm) + masked_fair_energy_score(
        px.norm(dim=2, keepdim=True) / 2,
        py.norm(dim=1, keepdim=True) / 2,
        mask.all(1, keepdim=True),
        normalization=norm,
    )
    assert not torch.isclose(actual, wrong_separate)
    with pytest.raises(ValueError, match="never as an auxiliary"):
        derived_prediction_loss(cfg, spec, x, y, mask, ph_out=ph_out, ph_spec=head)


def test_defaults_are_ones_shared_scale_and_unit_rescaling_invariant():
    _, spec = joint_setup()
    x, y, mask = example()
    px, py = x * 2 + 4, y * 2 + 4
    args = joint_derived_inputs(x, y, px, py, mask, spec)
    assert spec.scales == (2.0,)
    torch.testing.assert_close(args[3], torch.ones(3, dtype=x.dtype))
    cfg = config("fair_energy")
    scaled = build_derived_loss_spec(cfg, ["u10", "v10"], source_scales=(200.0, 200.0))
    assert scaled is not None
    scaled_args = joint_derived_inputs(x, y, px * 100, py * 100, mask, scaled)
    torch.testing.assert_close(masked_fair_energy_score(*args), masked_fair_energy_score(*scaled_args))


def test_speed_is_not_residual_magnitude_or_speed_of_mean():
    _, spec = joint_setup()
    x = torch.tensor([-2.0, 0.0, 2.0, 0.0]).view(2, 1, 2, 1, 1, 1)
    y = torch.zeros_like(x[0])
    bg = torch.tensor([1.0, 0.0]).view_as(y)
    args = joint_derived_inputs(x, y, x * 2 + bg, y * 2 + bg, None, spec)
    torch.testing.assert_close(args[0][:, :, 2].flatten(), torch.tensor([1.5, 2.5]))
    assert args[0][:, :, 2].mean() != (x.mean(0) * 2 + bg).norm(dim=1).mean() / 2


@pytest.mark.parametrize("empty", [False, True])
def test_partial_dependencies_masked_nans_and_calm_wind(empty):
    _, spec = joint_setup()
    x = torch.zeros(2, 1, 2, 1, 1, 2, requires_grad=True)
    y = torch.zeros_like(x[0])
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[:, 1, ..., 1] = False
    with torch.no_grad():
        x[:, :, 1, ..., 1] = float("nan")
        y[:, 1, ..., 1] = float("nan")
    if empty:
        mask[:] = False
    args = joint_derived_inputs(x, y, x * 2, y * 2, mask, spec)
    assert args[2].sum() == (0 if empty else 4)  # u,v,speed at cell 0; only u at cell 1
    value = masked_fair_energy_score(*args)
    assert value == 0
    value.backward()
    assert x.grad is not None
    assert torch.equal(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("norm", ["sqrt_count", "none"])
def test_joint_training_ddp_empty_rank_matches_unsplit(monkeypatch, norm):
    import vernier.train as module

    cfg, spec = joint_setup(norm)
    x, y, mask = example()
    x, y = x.float(), y.float()
    mask[0] = False
    bg = torch.zeros_like(y)

    def loss(sl, distributed=False):
        px = x[:, sl] * 2 + bg[sl]
        ph_out = {"u_final": (px[:, :, 0], px[:, :, 1]), "u_bg": (bg[sl, 0], bg[sl, 1])}
        return _fgn_station_loss(
            cfg,
            x[:, sl],
            y[sl],
            mask[sl],
            derived_spec=spec,
            ph_out=ph_out,
            ph_spec={"head": SimpleNamespace(decode=lambda z: z * 2)},
            distributed=distributed,
        )

    whole = loss(slice(None))
    grad = torch.autograd.grad(whole, x, retain_graph=True)[0]
    total_count = (mask.sum((1, 3, 4)) > 0).sum()
    monkeypatch.setattr(module.dist, "all_reduce", lambda count, **kw: count.copy_(total_count))
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 2)
    pooled = (loss(slice(0, 1), True) + loss(slice(1, 3), True)) / 2
    torch.testing.assert_close(pooled, whole)
    torch.testing.assert_close(torch.autograd.grad(pooled, x)[0], grad)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("derived.weight", 0, "removed"),
        ("derived.weight", 0.25, "removed"),
        ("derived.warmup_steps", 10, "warmup"),
        ("derived.energy_normalization", "none", "must agree"),
        ("fgn.station_loss", "fair_crps", "station_loss=fair_energy"),
        ("derived.scales", {"wind_speed": 0}, "positive"),
        ("loss_weights", {"u10": -1}, "nonnegative"),
        ("loss_weights", {"wind_speed": float("nan")}, "nonnegative"),
    ],
)
def test_joint_bad_config_fails_early(field, value, match):
    cfg, _ = joint_setup()
    OmegaConf.update(cfg, field, value, force_add=True)
    with pytest.raises(ValueError, match=match):
        build_derived_loss_spec(cfg, ["u10", "v10"], source_scales=(2, 2))


def test_unequal_source_scales_need_explicit_derived_scale():
    cfg, _ = joint_setup()
    with pytest.raises(ValueError, match="equal u/v"):
        build_derived_loss_spec(cfg, ["u10", "v10"], source_scales=(2, 3))
    cfg.derived.scales = {"wind_speed": 3}
    spec = build_derived_loss_spec(cfg, ["u10", "v10"], source_scales=(2, 3))
    assert spec is not None and spec.scales == (3.0,)


@pytest.mark.parametrize("loss", ["l1", "l2", "fair_crps", "fair_energy"])
def test_named_loss_weights_reach_source_and_derived_scores(monkeypatch, loss):
    import vernier.train as module

    cfg = config(loss)
    cfg.loss_weights = {"xt": 4.0, "u10": 2.0, "v10": 0.5, "wind_speed": 3.0}
    model = SimpleNamespace(input_configs={"xt": SimpleNamespace(size=(2, 1, 3, 4))})
    monkeypatch.setattr(module, "noise_stream_names", lambda model: ["xt"])
    monkeypatch.setattr(module, "_stream_variables", lambda cfg, model: {"xt": ["u10", "v10"]})
    _, _, _, stream_weights, channel_weights = build_loss_weighting(cfg, model, torch.device("cpu"))
    assert stream_weights == {"xt": 4.0}
    w = channel_weights["xt"]
    torch.testing.assert_close(w, torch.tensor([2.0, 0.5]))
    spec = build_derived_loss_spec(cfg, ["u10", "v10"])
    assert spec is not None and spec.channel_weights == (3.0,)
    x, y, mask = example()
    if loss in {"fair_energy", "fair_crps"}:
        args = joint_derived_inputs(x, y, x * 2, y * 2, mask, spec, w)
        torch.testing.assert_close(args[3], x.new_tensor([2.0, 0.5, 3.0]))
        if loss == "fair_energy":
            expected = _reference(*args, "sqrt_count")
            torch.testing.assert_close(masked_fair_energy_score(*args), expected)
        else:
            ax, ay, am, aw = args
            expected = (
                sum(
                    masked_fair_crps(ax[:, :, c : c + 1], ay[:, c : c + 1], am[:, c : c + 1])
                    * aw[c]
                    * am[:, c : c + 1].sum()
                    for c in range(3)
                )
                / am.sum()
            )
            torch.testing.assert_close(masked_fair_crps(*args), expected)
    else:
        fn = {"l1": masked_mae, "l2": masked_mse}[loss]
        actual = fn(x[0], y, mask, w)
        scalar = []
        for c in range(2):
            pc = x[0, :, c : c + 1]
            scalar.append(fn(pc, y[:, c : c + 1], mask[:, c : c + 1]) * w[c] * mask[:, c : c + 1].sum())
        torch.testing.assert_close(actual, sum(scalar) / mask.sum())
        unweighted_spec = build_derived_loss_spec(config(loss), ["u10", "v10"])
        assert unweighted_spec is not None
        torch.testing.assert_close(derived_loss(x, y, mask, spec), 3 * derived_loss(x, y, mask, unweighted_spec))


@pytest.mark.parametrize("loss", ["l1", "l2", "fair_crps", "fair_energy"])
def test_weights_default_one_and_zero_suppresses_numerator_not_count(loss):
    scorers: dict[str, Callable[..., torch.Tensor]] = {
        "l1": masked_mae,
        "l2": masked_mse,
        "fair_crps": masked_fair_crps,
        "fair_energy": masked_fair_energy_score,
    }
    fn = scorers[loss]
    x, y, mask = example()
    pred = x if loss.startswith("fair_") else x[0]
    torch.testing.assert_close(fn(pred, y, mask), fn(pred, y, mask, torch.ones(2)))
    assert fn(pred, y, mask, torch.zeros(2)) == 0


@pytest.mark.parametrize("injection", ["addition", "spatial_adaln"])
@pytest.mark.parametrize("divcurl_es", [False, True])
def test_joint_loss_backpropagates_to_fgn_without_output_changes(injection, divcurl_es):
    from tests.test_fgn import _inputs, _model
    from vernier.metrics import CurlDivLoss
    from vernier.phys_head import phys_head_losses

    cfg, spec = joint_setup("none" if divcurl_es else "sqrt_count")
    model = _model(injection=injection)
    keys = list(model.state_dict())
    xt, t, terrain, rough = _inputs(batch=1)
    prediction = model(xt, t, terrain=terrain, rough=rough, num_members=2)
    ph_out = {
        "u_final": (prediction[:, :, 0] * 2 + 1, prediction[:, :, 1] * 2 + 1),
        "u_bg": (torch.ones_like(xt[:, 0]), torch.ones_like(xt[:, 1])),
    }
    value = _fgn_station_loss(
        cfg,
        prediction,
        xt,
        None,
        derived_spec=spec,
        ph_out=ph_out,
        ph_spec={"head": SimpleNamespace(decode=lambda z: z * 2)},
    )
    if divcurl_es:
        # The raw/raw launch path: joint u/v/speed station ES plus joint banded
        # DivCurl ES. No new output channels, model weights or logging keys.
        ph_out.update(final_z=prediction, delta_z=prediction)
        loss, parts = phys_head_losses(
            ph_out,
            value,
            xt,
            None,
            {
                "struct_fc_w": 2.5,
                "struct_fc_scope": "member",
                "struct_loss": CurlDivLoss(band_weights=[0, 1], reduction="fair_energy"),
                "base_w": 0,
            },
            masked_mae,
        )
        torch.testing.assert_close(loss, value + 2.5 * parts["struct_fc"])
        assert set(parts) == {"final", "struct_fc", "band_diag"}
        value = loss
    value.backward()
    assert prediction.shape[2] == 2 and list(model.state_dict()) == keys
    assert any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.parameters())
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
