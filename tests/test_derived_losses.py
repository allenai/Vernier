"""Derived objectives share masks, ensemble fairness and physical reconstruction."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from vernier.data.derived import DERIVED_VARS, DerivedVar
from vernier.derived_losses import (
    build_derived_loss_spec,
    derived_loss,
    derived_loss_sums,
    derived_prediction_loss,
    joint_derived_inputs,
)
from vernier.metrics import masked_fair_crps_sums, masked_fair_energy_score_sums


def config(loss="fair_crps", norm="sqrt_count"):
    return OmegaConf.create(
        {
            "objective": "regression",
            "target_mode": "residual",
            "residual_stats_name": "const:u10=2,v10=2",
            "derived": {"enabled": True, "loss": loss, "energy_normalization": norm},
            "fgn": {
                "enabled": True,
                "num_train_ensemble_members": 2,
                "station_loss": "fair_energy" if str(loss).lower() in ("fair_energy", "fes") else "fair_crps",
                "energy_normalization": norm or "sqrt_count",
            },
        }
    )


def spec(loss="fair_crps", norm="sqrt_count"):
    result = build_derived_loss_spec(config(loss, norm), ["u10", "v10"])
    assert result is not None
    return result


def example(k=4):
    g = torch.Generator().manual_seed(18)
    x = torch.randn(k, 3, 2, 2, 3, 4, generator=g, dtype=torch.float64).requires_grad_()
    y = torch.randn(3, 2, 2, 3, 4, generator=g, dtype=torch.float64)
    m = torch.rand(y.shape, generator=g) > 0.3
    return x, y, m


@pytest.mark.parametrize("loss", ["l1", "l2", "fair_crps", "fair_energy"])
@pytest.mark.parametrize("norm", ["sqrt_count", "none"])
@pytest.mark.parametrize("k", [2, 4])
def test_matches_explicit_derived_scores(loss, norm, k):
    x, y, m = example(k)
    s = spec(loss, norm)
    speed = torch.linalg.vector_norm(x, dim=2, keepdim=True)
    obs = torch.linalg.vector_norm(y, dim=1, keepdim=True)
    joint = m.all(1, keepdim=True)
    if s.joint:
        # Fair-score coverage follows the retained integrated path, not the
        # removed speed-only API. Construct the reference coordinates explicitly.
        ax = torch.cat((x, speed / s.scales[0]), dim=2)
        ay = torch.cat((y, obs / s.scales[0]), dim=1)
        am = torch.cat((m, joint), dim=1)
        if loss == "fair_energy":
            num, count = masked_fair_energy_score_sums(ax, ay, am, normalization=norm)
            got_num, got_count = masked_fair_energy_score_sums(
                *joint_derived_inputs(x, y, x, y, m, s), normalization=norm
            )
        else:
            num, count = masked_fair_crps_sums(ax, ay, am)
            got_num, got_count = masked_fair_crps_sums(*joint_derived_inputs(x, y, x, y, m, s))
        actual = got_num / got_count
    else:
        err = speed - obs
        scores = (err.abs() if loss == "l1" else err.square()).mean(0)
        num, count = scores[joint].sum(), joint.sum()
        actual = derived_loss(x, y, m, s)
    torch.testing.assert_close(actual, num / count)
    actual.backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0
    invalid = ~m if s.joint else ~joint
    assert (x.grad * invalid.unsqueeze(0)).count_nonzero() == 0


@pytest.mark.parametrize("loss", ["l1", "l2", "fair_crps", "fair_energy"])
def test_empty_and_masked_nan_and_calm_gradients(loss):
    x = torch.zeros(2, 1, 2, 1, 1, 2, requires_grad=True)
    y = torch.zeros(1, 2, 1, 1, 2)
    m = torch.ones_like(y, dtype=torch.bool)
    m[..., 1] = False
    with torch.no_grad():
        x[..., 1] = float("nan")
        y[..., 1] = float("nan")
    for mask in (m, torch.zeros_like(m)):
        s = spec(loss)
        if s.joint:
            from vernier.train import _fgn_station_loss

            # Exercise the real route: CRPS requires the trainer's pre-kernel
            # sanitization of masked source coordinates, unlike the ES kernel.
            value = _fgn_station_loss(
                config(loss),
                x,
                y,
                mask,
                derived_spec=s,
                ph_out={
                    "u_final": (x[:, :, 0], x[:, :, 1]),
                    "u_bg": (torch.zeros_like(y[:, 0]), torch.zeros_like(y[:, 1])),
                },
                ph_spec={"head": SimpleNamespace(decode=lambda z: z)},
            )
        else:
            value = derived_loss(x, y, mask, s)
        assert value == 0
        value.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all() and x.grad.count_nonzero() == 0


def test_registry_extension_joint_energy_and_channel_weights(monkeypatch):
    monkeypatch.setitem(DERIVED_VARS, "wind_sum", DerivedVar(("u10", "v10"), lambda u, v: u + v, lambda u, v: u + v))
    cfg = config("fair_energy", "none")
    cfg.derived.variables = ["wind_speed", "wind_sum"]
    cfg.derived.scales = {"wind_sum": 1}
    cfg.loss_weights = {"wind_speed": 2.0, "wind_sum": 0.5}
    s = build_derived_loss_spec(cfg, ["u10", "v10"])
    assert s is not None
    x, y, m = example()
    dx = torch.stack((x.norm(dim=2) / 2, x.sum(2)), dim=2)
    dy = torch.stack((y.norm(dim=1) / 2, y.sum(1)), dim=1)
    dm = m.all(1, keepdim=True).expand_as(dy)
    num, count = masked_fair_energy_score_sums(
        torch.cat((x, dx), dim=2),
        torch.cat((y, dy), dim=1),
        torch.cat((m, dm), dim=1),
        torch.tensor([1.0, 1.0, 2.0, 0.5]),
        normalization="none",
    )
    actual_num, actual_count = masked_fair_energy_score_sums(
        *joint_derived_inputs(x, y, x, y, m, s), normalization="none"
    )
    torch.testing.assert_close(actual_num / actual_count, num / count)


@pytest.mark.parametrize("loss", ["l1", "l2"])
def test_ddp_global_count_gradient_equals_unsplit(monkeypatch, loss):
    import vernier.derived_losses as module

    x, y, m = example()
    m[0] = False  # one rank has no valid derived targets
    s = spec(loss)
    whole = derived_loss(x, y, m, s)
    grad = torch.autograd.grad(whole, x, retain_graph=True)[0]
    total_count = sum(derived_loss_sums(x[:, sl], y[sl], m[sl], s)[1] for sl in (slice(0, 1), slice(1, 3)))
    monkeypatch.setattr(module.dist, "all_reduce", lambda count, **kw: count.copy_(total_count))
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 2)
    losses = [derived_loss(x[:, sl], y[sl], m[sl], s, distributed=True) for sl in (slice(0, 1), slice(1, 3))]
    pooled = sum(losses) / 2
    assert isinstance(pooled, torch.Tensor)
    torch.testing.assert_close(pooled, whole)
    torch.testing.assert_close(torch.autograd.grad(pooled, x)[0], grad)


def test_fm_fractional_gate_is_not_clamped_to_one():
    x, y, m = example()
    x, y, m = x[:1, :1], y[:1], m[:1]
    s = spec("l2")
    torch.testing.assert_close(derived_loss(x, y, m, s, time=torch.tensor([0.001])), derived_loss(x, y, m, s))
    with pytest.raises(ValueError, match="only L1/L2"):
        derived_loss(x, y, m, spec(), time=torch.zeros(1))


@pytest.mark.parametrize("loss", ["fair_crps", "fair_energy"])
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("entrypoint", ["sums", "loss", "prediction"])
def test_standalone_fair_scores_are_rejected(loss, joint, entrypoint):
    # Even a hand-built stale spec cannot re-enable the removed auxiliary path.
    x, y, mask = example()
    s = replace(spec(loss), joint=joint)
    with pytest.raises(ValueError, match="only L1/L2|never as an auxiliary"):
        if entrypoint == "sums":
            derived_loss_sums(x, y, mask, s)
        elif entrypoint == "loss":
            derived_loss(x, y, mask, s)
        else:
            derived_prediction_loss(config(loss), s, x, y, mask, background=torch.zeros_like(y))


def test_physics_head_uses_full_wind_once():
    cfg = config("l1")
    s = spec("l1")
    x, y, m = example()
    bg = torch.full_like(y, 10.0)
    ph_out = {"u_final": (x[:, :, 0], x[:, :, 1]), "u_bg": (bg[:, 0], bg[:, 1])}
    ph_spec = {"head": SimpleNamespace(decode=lambda z: z * 2)}
    got = derived_prediction_loss(cfg, s, x, y, m, ph_out=ph_out, ph_spec=ph_spec)
    expected = derived_loss(x, y.float() * 2 + bg, m, s)
    torch.testing.assert_close(got, expected)


def test_fm_residual_prior_shift_restored_on_both_sides():
    from vernier.data.transforms import residual_to_absolute

    cfg = config("l1")
    cfg.fgn.enabled = False
    cfg.objective = "fm"
    cfg.residual_stats_name = "stations/residual/hrrr_an/nearest"
    cfg.bg_stats_name = "hrrr_an"
    s = build_derived_loss_spec(cfg, ["u10", "v10"])
    assert s is not None
    x, y, m = example()
    x = x[0].float()
    y = y.float()
    bg, shift = torch.ones_like(y), torch.full_like(y, 0.5)

    def phys(z):
        return residual_to_absolute(
            z + shift,
            bg,
            variables=["u10", "v10"],
            dim=1,
            resid_name=cfg.residual_stats_name,
            hrrr_name="hrrr_an",
            mode="nearest",
        )

    actual = derived_prediction_loss(cfg, s, x, y, m, background=bg, residual_shift=shift)
    torch.testing.assert_close(actual, derived_loss(phys(x).unsqueeze(0), phys(y), m, s))


@pytest.mark.parametrize("loss", ["L1", "L2", "fCRPS", "fES"])
def test_config_selectors_and_inheritance(loss):
    assert spec(loss).loss in ("l1", "l2", "fair_crps", "fair_energy")
    cfg = config(None, None)
    cfg.fgn.station_loss = "fair_energy"
    cfg.fgn.energy_normalization = "none"
    s = build_derived_loss_spec(cfg, ["u10", "v10"])
    assert s is not None and s.loss == "fair_energy" and s.energy_normalization == "none"
    assert build_derived_loss_spec(OmegaConf.create({}), []) is None
    cfg.derived.enabled = False
    assert build_derived_loss_spec(cfg, []) is None


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("derived.weight", 0.25, "removed"),
        ("derived.loss", "bad", "derived.loss"),
        ("derived.energy_normalization", "bad", "normalization"),
        ("derived.variables", ["wind_direction"], "differentiable"),
        ("derived.variables", [], "nonempty"),
        ("fgn.enabled", False, "FGN training ensemble"),
        ("fgn.num_train_ensemble_members", 1, "K>=2"),
        ("ws.weight", 1, "duplicate"),
        ("sims.xt_source", "sims", "station targets"),
    ],
)
def test_invalid_config_rejected(path, value, match):
    cfg = config()
    OmegaConf.update(cfg, path, value, force_add=True)
    with pytest.raises(ValueError, match=match):
        build_derived_loss_spec(cfg, ["u10", "v10"])


def test_l1_l2_are_memberwise_not_mean_error():
    x = torch.tensor([1.0, 3.0]).view(2, 1, 1, 1, 1, 1).expand(-1, -1, 2, -1, -1, -1).clone()
    x[:, :, 1] = 0
    y = torch.tensor([2.0, 0.0]).view(1, 2, 1, 1, 1)
    for loss in ("l1", "l2"):
        assert derived_loss(x, y, None, spec(loss)) == 1
    num, _ = masked_fair_crps_sums(x.norm(dim=2, keepdim=True), y.norm(dim=1, keepdim=True), None)
    assert num == 0  # Scalar fair CRPS differs from memberwise L1/L2.


@pytest.mark.parametrize("loss", ["l1", "l2", "fair_crps", "fair_energy"])
@pytest.mark.parametrize("injection", ["addition", "spatial_adaln"])
def test_fgn_backward_reaches_shared_weights_without_new_channels(loss, injection):
    from tests.test_fgn import _inputs, _model

    model = _model(injection=injection)
    parameter_keys = list(model.state_dict())
    xt, t, terrain, rough = _inputs(batch=1)
    prediction = model(xt, t, terrain=terrain, rough=rough, num_members=2)
    s = spec(loss)
    if s.joint:
        from vernier.train import _fgn_station_loss

        value = _fgn_station_loss(
            config(loss),
            prediction,
            xt,
            None,
            derived_spec=s,
            ph_out={"u_final": (prediction[:, :, 0], prediction[:, :, 1]), "u_bg": (xt[:, 0] * 0, xt[:, 1] * 0)},
            ph_spec={"head": SimpleNamespace(decode=lambda z: z)},
        )
    else:
        value = derived_loss(prediction, xt, None, s)
    value.backward()
    assert prediction.shape[2] == 2 and list(model.state_dict()) == parameter_keys
    assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in model.parameters())
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())


@pytest.mark.parametrize("raw, kind", [("mae", "l1"), ("MSE", "l2"), ("l1", "l1")])
def test_derived_loss_inherits_regression_loss_aliases(raw, kind):
    """Deterministic runs inherit regression_loss through the trainer's resolver, so the aliases it accepts work."""
    cfg = OmegaConf.create(
        {
            "objective": "regression",
            "regression_loss": raw,
            "target_mode": "residual",
            "residual_stats_name": "const:u10=2,v10=2",
            "derived": {"enabled": True},
        }
    )
    s = build_derived_loss_spec(cfg, ["u10", "v10"])
    assert s is not None and s.loss == kind


# --- speed + direction ("polar") wind objective -------------------------------------------------------------


def polar_spec(weight=2.0, eps=1e-6, loss="l2"):
    cfg = OmegaConf.create(
        {
            "objective": "regression",
            "regression_loss": loss,
            "target_mode": "residual",
            "residual_stats_name": "const:u10=2,v10=2",
            "derived": {
                "enabled": True,
                "variables": ["wind_speed"],
                "loss": loss,
                "polar_direction_weight": weight,
                "polar_eps": eps,
            },
        }
    )
    result = build_derived_loss_spec(cfg, ["u10", "v10"])
    assert result is not None
    return result


def polar_fields(scale=1.0, angle=0.7):
    g = torch.Generator().manual_seed(7)
    y = torch.randn(3, 2, 2, 3, 4, generator=g, dtype=torch.float64) * 3.0
    c, s = math.cos(angle), math.sin(angle)
    x = torch.stack([c * y[:, 0] - s * y[:, 1], s * y[:, 0] + c * y[:, 1]], 1).unsqueeze(0) * scale
    return x, y


def test_polar_matches_vector_error_when_speeds_equal():
    # rotated prediction with the observed speed: speed term 0, direction term x2 == |v^ - v|^2
    x, y = polar_fields()
    s = polar_spec(weight=2.0, eps=1e-9)
    num, cnt = derived_loss_sums(x, y, None, s)
    vec = (x[0] - y).square().sum(1)
    assert torch.allclose(num / cnt, vec.mean(), rtol=1e-6)


def test_polar_direction_term_carries_no_speed_gradient():
    # with the speed term weighted 0, rescaling the prediction leaves the loss unchanged (eps -> 0)
    x, y = polar_fields(scale=1.0)
    s = replace(polar_spec(weight=2.0, eps=1e-9), channel_weights=(1.0,))
    a = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    from vernier.derived_losses import _polar_direction_term

    term = _polar_direction_term(x * a, y, torch.ones(3, 1, 2, 3, 4, dtype=torch.bool), s)
    (g,) = torch.autograd.grad(term.sum(), a)
    assert abs(float(g)) < 1e-6
    # ...whereas the component (u/v) L2 rewards shrinking a rotated vector: d/da |a v^ - v|^2 > 0 at a = 1.3
    vec = (x * a - y.unsqueeze(0)).square().sum()
    (gv,) = torch.autograd.grad(vec, a)
    assert float(gv) > 0


def test_polar_finite_at_zero_prediction_and_calm_obs():
    s = polar_spec(weight=2.0, eps=0.5)
    y = torch.zeros(1, 2, 1, 1, 2, dtype=torch.float64)
    y[0, 0, 0, 0, 1] = 5.0  # one windy cell, one calm cell
    x = torch.zeros(1, 1, 2, 1, 1, 2, dtype=torch.float64, requires_grad=True)
    num, cnt = derived_loss_sums(x, y, None, s)
    (g,) = torch.autograd.grad(num / cnt, x)
    assert torch.isfinite(num) and torch.isfinite(g).all()
    calm = x.detach().clone().requires_grad_()
    from vernier.derived_losses import _polar_direction_term

    term = _polar_direction_term(calm + 1.0, torch.zeros_like(y), torch.ones(1, 1, 1, 1, 2, dtype=torch.bool), s)
    assert float(term.abs().max()) == 0.0  # calm observations carry no direction penalty


def test_polar_off_is_identical_to_speed_l2():
    x, y = polar_fields(scale=0.8)
    a = derived_loss_sums(x, y, None, polar_spec(weight=0.0))
    b = derived_loss_sums(x, y, None, replace(polar_spec(weight=0.0), polar_direction_weight=0.0))
    speed = torch.linalg.vector_norm(x[0], dim=1) - torch.linalg.vector_norm(y, dim=1)
    assert torch.allclose(a[0] / a[1], speed.square().mean()) and torch.allclose(a[0], b[0])


@pytest.mark.parametrize(
    "kw, match",
    [({"loss": "l1"}, "standalone L2"), ({"weight": -1.0}, "nonnegative"), ({"eps": 0.0}, "positive")],
)
def test_polar_invalid_config_rejected(kw, match):
    with pytest.raises(ValueError, match=match):
        polar_spec(**kw)


# --- L1 speed + direction (Ando's W4 point form) ---------------------------------------------------------------


def l1d_spec(speed="obs", weight=1.0, eps=0.5, loss="l1", polar=0.0):
    cfg = OmegaConf.create(
        {
            "objective": "regression",
            "regression_loss": loss,
            "target_mode": "residual",
            "residual_stats_name": "const:u10=2,v10=2",
            "derived": {
                "enabled": True,
                "variables": ["wind_speed"],
                "loss": loss,
                "l1_direction_weight": weight,
                "l1_direction_speed": speed,
                "polar_eps": eps,
                "polar_direction_weight": polar,
            },
        }
    )
    result = build_derived_loss_spec(cfg, ["u10", "v10"])
    assert result is not None
    return result


def _vecs(pairs, dtype=torch.float64):
    """(B=1, 2, T=1, H=1, W=N) field from [(u, v), ...]."""
    t = torch.tensor(pairs, dtype=dtype).T
    return t.reshape(1, 2, 1, 1, -1)


def _dirs(deg, speed=1.0):
    return [(speed * math.cos(math.radians(d)), speed * math.sin(math.radians(d))) for d in deg]


def test_l1dir_angle_is_shortest_arc_across_180():
    from vernier.derived_losses import _l1_direction_term

    s = l1d_spec(eps=1e-9)
    pred = _vecs(_dirs([179.0, 180.0, 0.0, 90.0, -170.0])).unsqueeze(0)
    obs = _vecs(_dirs([-179.0, -180.0, 180.0, -90.0, 170.0]))
    term = _l1_direction_term(pred, obs, torch.ones(1, 1, 1, 1, 5, dtype=torch.bool), s)[0, 0, 0, 0]
    want = torch.tensor([2.0, 0.0, 180.0, 180.0, 20.0], dtype=torch.float64) * math.pi / 180  # obs speed 1 = weight
    assert torch.allclose(term, want, atol=1e-9)


def test_l1dir_total_matches_formula():
    x, y = polar_fields(scale=0.8, angle=2.5)
    s = l1d_spec(weight=0.5, eps=1e-9)
    num, cnt = derived_loss_sums(x, y, None, s)
    sp, so = torch.linalg.vector_norm(x[0], dim=1), torch.linalg.vector_norm(y, dim=1)
    d = torch.atan2(x[0, :, 1], x[0, :, 0]) - torch.atan2(y[:, 1], y[:, 0])
    d = torch.remainder(d + math.pi, 2 * math.pi) - math.pi  # wrap to [-pi, pi)
    assert torch.allclose(num / cnt, ((sp - so).abs() + 0.5 * so * d.abs()).mean(), rtol=1e-9)


def test_l1dir_prior_weight_and_no_speed_incentive():
    from vernier.derived_losses import _l1_direction_term

    x, y = polar_fields(scale=1.0, angle=0.9)
    s = l1d_spec(speed="prior", eps=1e-9)
    prior = torch.full_like(y, 3.0 / math.sqrt(2))  # prior speed 3 m/s everywhere
    a = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
    m = torch.ones(3, 1, 2, 3, 4, dtype=torch.bool)
    term = _l1_direction_term(x * a, y, m, s, prior)
    assert torch.allclose(term, torch.full_like(term, 3.0 * 0.9), atol=1e-9)  # w = prior speed, |dtheta| = 0.9
    (g,) = torch.autograd.grad(term.sum(), a)
    assert abs(float(g)) < 1e-9  # rescaling the prediction cannot change the direction term
    with pytest.raises(ValueError, match="prior wind"):
        _l1_direction_term(x, y, m, s, None)


def test_l1dir_gradient_capped_at_small_predicted_speed():
    from vernier.derived_losses import _l1_direction_term

    obs = _vecs(_dirs([0.0], speed=5.0))
    for eps, tiny in ((0.5, 1e-4), (0.5, 0.3)):
        pred = _vecs(_dirs([90.0], speed=tiny)).unsqueeze(0).requires_grad_()
        term = _l1_direction_term(pred, obs, torch.ones(1, 1, 1, 1, 1, dtype=torch.bool), l1d_spec(eps=eps))
        (g,) = torch.autograd.grad(term.sum(), pred)
        assert torch.isfinite(g).all()
        assert float(g.norm()) <= 5.0 / eps + 1e-9  # |grad| <= w / eps; uncapped it would be w / |v^| = 5e4
    pred = _vecs(_dirs([90.0], speed=2.0)).unsqueeze(0).requires_grad_()
    term = _l1_direction_term(pred, obs, torch.ones(1, 1, 1, 1, 1, dtype=torch.bool), l1d_spec(eps=0.5))
    (g,) = torch.autograd.grad(term.sum(), pred)
    assert abs(float(g.norm()) - 5.0 / 2.0) < 1e-9  # above the cap: the exact w / |v^|


def test_l1dir_calm_scores_constant_half_pi():
    from vernier.derived_losses import _l1_direction_term

    s = l1d_spec(speed="prior", eps=0.5)
    obs = _vecs([(0.0, 0.0), (3.0, 0.0)])
    pred = _vecs([(1.0, 1.0), (0.0, 0.0)]).unsqueeze(0).requires_grad_()
    prior = _vecs([(2.0, 0.0), (2.0, 0.0)])
    term = _l1_direction_term(pred, obs, torch.ones(1, 1, 1, 1, 2, dtype=torch.bool), s, prior)
    assert torch.allclose(term[0, 0, 0, 0], torch.full((2,), 2.0 * math.pi / 2, dtype=torch.float64))
    (g,) = torch.autograd.grad(term.sum(), pred)
    assert float(g.abs().max()) == 0.0
    # the observed-speed weight drops a calm observation entirely
    obs_term = _l1_direction_term(pred, obs, torch.ones(1, 1, 1, 1, 2, dtype=torch.bool), l1d_spec(eps=0.5))
    assert float(obs_term[0, 0, 0, 0, 0]) == 0.0


def test_l1dir_off_is_identical_to_speed_l1():
    x, y = polar_fields(scale=0.8)
    a = derived_loss_sums(x, y, None, l1d_spec(weight=0.0))
    speed = torch.linalg.vector_norm(x[0], dim=1) - torch.linalg.vector_norm(y, dim=1)
    assert torch.allclose(a[0] / a[1], speed.abs().mean())


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"loss": "l2"}, "standalone L1"),
        ({"polar": 2.0}, "standalone L2"),  # the L2-only polar term cannot ride an L1 run
        ({"speed": "pred"}, "obs or prior"),
        ({"weight": -1.0}, "nonnegative"),
    ],
)
def test_l1dir_invalid_config_rejected(kw, match):
    with pytest.raises(ValueError, match=match):
        l1d_spec(**kw)
