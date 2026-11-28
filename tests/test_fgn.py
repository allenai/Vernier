"""Focused tests for the probabilistic MSEncoder (FGNMSEncoder): global and weather-conditioned noise."""

from __future__ import annotations

import pytest
import torch

from vernier.metrics import masked_fair_crps, masked_fair_crps_sums
from vernier.models.ms_encoder import MSEncoder, InputConfig
from vernier.models.fgn import FGNAdaLNModulation, FGNMSEncoder, is_fgn_noise_key
from vernier.train import (
    _combine_val_metrics,
    _ensemble_viz_label,
    _phys_head_member_views,
    _prepend_viz_mean,
    _structure_member_batch,
    _wandb_run_name,
    load_cfg,
)

NOISE = {
    "weather": {"mode": "spatial", "surface_source": "hrrr"},
    "global": {"mode": "fgn", "surface_source": None},
}


def _graph():
    return dict(
        inputs={
            "xt": InputConfig([2, 2, 8, 8], [1, 1, 1]),
            "terrain": InputConfig([3, 1, 8, 8], [1, 1, 1]),
            "hrrr": InputConfig([2, 2, 2, 2], [1, 4, 4]),
        },
        nodes={
            "p_xt": {"type": "patchify", "inputs": ["xt"], "dim": 16, "patch": [1, 2, 2]},
            "p_terrain": {
                "type": "patchify",
                "inputs": ["terrain"],
                "dim": 12,
                "patch": [1, 2, 2],
                "conv_type": "2d",
            },
            "p_hrrr": {"type": "patchify", "inputs": ["hrrr"], "dim": 4, "patch": [1, 1, 1]},
        },
        streams=["p_xt", "p_terrain", "p_hrrr"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_heads=2,
    )


def _model(noise="weather", *, zero_init_output=False, num_blocks=1, **fgn):
    return FGNMSEncoder(
        **_graph(),
        num_blocks=num_blocks,
        zero_init_output=zero_init_output,
        fgn={"rank": 3, "injection": "spatial_adaln", **NOISE[noise], **fgn},
    )


def _ms_encoder_model():
    return MSEncoder(**_graph(), num_blocks=1, zero_init_output=False)


def _inputs(batch=2):
    return (
        torch.randn(batch, 2, 2, 8, 8),
        torch.zeros(batch),
        {"terrain": torch.randn(batch, 3, 1, 8, 8), "hrrr": torch.randn(batch, 2, 2, 2, 2)},
    )


@pytest.mark.parametrize("noise", ["weather", "global"])
@pytest.mark.parametrize("members", [2, 4])
def test_fgn_vectorizes_members_through_batch(members, noise):
    model = _model(noise)
    xt, t, data = _inputs()
    z = torch.randn(members, xt.shape[0], model.fgn_rank)
    out = model(xt, t, **data, num_members=members, z=z)
    assert out.shape == (members, xt.shape[0], 2, 2, 8, 8)
    assert torch.equal(out, model(xt, t, **data, num_members=members, z=z))
    assert not torch.equal(out[0], out[1])
    singles = torch.cat([model(xt, t, **data, z=z[k : k + 1], num_members=1) for k in range(members)])
    torch.testing.assert_close(out, singles, atol=1e-5, rtol=1e-5)


def test_weather_noise_routes_through_independent_pointwise_block_heads():
    model = _model("weather", num_blocks=2)
    xt, t, data = _inputs(batch=1)
    state = model.encode_tokens(xt, t, **data)
    z = torch.randn(2, 1, model.fgn_rank)
    condition = model._noise_condition(state, z)

    assert condition.shape == (2, *state.stream_tokens[0].shape[1:])
    assert not torch.equal(condition[:, 0], condition[:, 1])
    assert model.latent_projection.bias is None and not hasattr(model, "latent_mlp")
    assert all(isinstance(block.spatial_modulation, FGNAdaLNModulation) for block in model.blocks)
    assert model.blocks[0].spatial_modulation is not model.blocks[1].spatial_modulation

    out = model(xt, t, **data, num_members=2, z=z)
    assert out.shape == (2, 1, 2, 2, 8, 8)
    assert not torch.equal(out[0], out[1])
    out.square().mean().backward()
    assert model.surface_fusion.weight.grad is not None
    assert model.latent_projection.weight.grad is not None
    for block in model.blocks:
        assert block.spatial_modulation is not None
        assert block.spatial_modulation.linear.weight.grad is not None


def test_global_noise_is_one_vector_per_member_and_reaches_every_block():
    model = _model("global", num_blocks=2)
    xt, t, data = _inputs(batch=1)
    state = model.encode_tokens(xt, t, **data)
    z = torch.randn(2, 1, model.fgn_rank)
    condition = model._noise_condition(state, z)

    assert condition.shape == (2, model.stream_infos[0].dim)
    assert torch.allclose(condition, model.latent_mlp(z).flatten(0, 1), atol=1e-6)
    assert not hasattr(model, "surface_fusion") and not hasattr(model, "latent_projection")
    assert all(isinstance(block.spatial_modulation, FGNAdaLNModulation) for block in model.blocks)
    assert model.blocks[0].spatial_modulation is not model.blocks[1].spatial_modulation

    out = model(xt, t, **data, num_members=2, z=z)
    assert out.shape == (2, 1, 2, 2, 8, 8)
    assert not torch.equal(out[0], out[1])
    out.square().mean().backward()
    assert model.latent_mlp[0].weight.grad is not None
    assert model.latent_mlp[2].weight.grad is not None
    for block in model.blocks:
        assert block.spatial_modulation is not None
        assert block.spatial_modulation.linear.weight.grad is not None


@pytest.mark.parametrize("noise", ["weather", "global"])
def test_noise_keys_are_exactly_the_parameters_added_to_ms_encoder(noise):
    torch.manual_seed(3)
    plain = _ms_encoder_model()
    torch.manual_seed(3)
    model = _model(noise)
    added = [k for k in model.state_dict() if k not in plain.state_dict()]
    assert added and all(is_fgn_noise_key(k) for k in added)
    assert not any(is_fgn_noise_key(k) for k in plain.state_dict())
    # the shared architecture keeps its seeded initial values: the noise modules are built last
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in plain.state_dict().items())


def test_latents_are_drawn_when_not_given_and_validated_when_given():
    model = _model("global")
    xt, t, data = _inputs()
    torch.manual_seed(0)
    drawn = model(xt, t, **data, num_members=3)
    torch.manual_seed(0)
    z = torch.randn(3, 2, model.fgn_rank)
    assert torch.equal(drawn, model(xt, t, **data, num_members=3, z=z))
    with pytest.raises(ValueError, match="z must have shape"):
        model(xt, t, **data, num_members=2, z=z)
    with pytest.raises(ValueError, match="num_members"):
        model(xt, t, **data, num_members=0)


def test_non_fgn_ms_encoder_has_no_spatial_parameters_or_behavior():
    model = _ms_encoder_model()
    xt, t, data = _inputs()
    state = model.encode_tokens(xt, t, **data)
    assert state.spatial_condition is None
    assert all(block.spatial_modulation is None for block in model.blocks)
    direct = model(xt, t, **data)
    split = model.decode_tokens(model.run_backbone(state), state)
    assert torch.equal(direct, split)


def test_unsupported_noise_settings_fail_loudly():
    with pytest.raises(ValueError, match="fgn.injection"):
        _model(injection="addition")
    with pytest.raises(ValueError, match="mode"):
        _model(mode="some_future_mode")
    with pytest.raises(ValueError, match="surface_source"):
        _model("global", surface_source="hrrr")
    with pytest.raises(ValueError, match="unknown option"):
        _model(some_future_option=1)
    with pytest.raises(ValueError, match="fgn.rank"):
        _model(rank=0)


def test_masked_fair_crps_matches_manual_formula_and_backpropagates():
    members = torch.tensor([[[[[[0.0, 9.0]]]]], [[[[[2.0, 9.0]]]]]], requires_grad=True)
    target = torch.tensor([[[[[1.0, 0.0]]]]])
    mask = torch.tensor([[[[[True, False]]]]])
    loss = masked_fair_crps(members, target, mask)
    # At the only valid cell: mean(|0-1|, |2-1|) - |0-2|/2 = 0.
    assert torch.allclose(loss, torch.tensor(0.0))
    loss.backward()
    assert members.grad is not None and torch.isfinite(members.grad).all()


@pytest.mark.parametrize("sparse", [False, True])
def test_masked_fair_crps_sparse_matches_dense_with_broadcast_mask_and_weights(sparse, monkeypatch):
    import vernier.metrics
    from vernier.metrics import crps_fair_map

    if sparse:  # the station-selecting path large (Searchlight) domains take
        monkeypatch.setattr(vernier.metrics, "_SPARSE_CRPS_MIN_NUMEL", 0)
    gen = torch.Generator().manual_seed(77)
    values = torch.randn(4, 2, 3, 4, 5, generator=gen)
    target = torch.randn(2, 3, 4, 5, generator=gen)
    mask = torch.zeros(2, 1, 4, 5)
    mask[:, :, 1, 2] = 1
    mask[0, :, 3, 4] = 0.25
    weights = torch.tensor([1.0, 0.5, 2.0])
    dense_members = values.clone().requires_grad_()
    dense = crps_fair_map(dense_members, target) * weights.view(1, 3, 1, 1)
    expected_num = (dense * mask).sum()
    expected_count = mask.expand_as(target).sum()
    sparse_members = values.clone().requires_grad_()
    actual_num, actual_count = masked_fair_crps_sums(sparse_members, target, mask, weights)
    torch.testing.assert_close(actual_num, expected_num)
    torch.testing.assert_close(actual_count, expected_count)
    torch.testing.assert_close(
        torch.autograd.grad(actual_num, sparse_members)[0], torch.autograd.grad(expected_num, dense_members)[0]
    )
    empty_num, empty_count = masked_fair_crps_sums(sparse_members, target, torch.zeros_like(mask), weights)
    assert empty_count == 0
    assert empty_num.requires_grad


def test_fgn_val_loss_is_exactly_pooled_training_space_fair_crps():
    members = torch.tensor([[[0.0, 4.0], [2.0, 8.0]], [[2.0, 6.0], [4.0, 10.0]]])
    target = torch.tensor([[1.0, 5.0], [3.0, 100.0]])
    mask = torch.tensor([[True, True], [True, False]])
    weights = torch.tensor([2.0, 0.5])
    multiplier = 1.25
    num, count = masked_fair_crps_sums(members, target, mask, weights)
    payload = _combine_val_metrics(
        {},
        0.0,
        {"sums": {"val/loss": multiplier * float(num)}, "counts": {"val/loss": float(count)}},
        0,
        False,
    )
    assert payload["val/loss"] == pytest.approx(multiplier * float(masked_fair_crps(members, target, mask, weights)))


def test_structure_diagnostics_flatten_members_and_repeat_observations():
    members, batch, time, height, width = 2, 3, 1, 4, 5
    u = torch.randn(members, batch, time, height, width)
    v = torch.randn_like(u)
    obs = torch.randn(batch, 2, time, height, width)
    mask = torch.ones_like(obs, dtype=torch.bool)
    generated, repeated_obs, repeated_mask = _structure_member_batch(u, v, obs, mask)
    assert generated.shape == repeated_obs.shape == repeated_mask.shape == (members * batch, 2, time, height, width)
    assert torch.equal(repeated_obs[:batch], obs)
    assert torch.equal(repeated_obs[batch:], obs)


def test_physics_viz_exposes_one_deterministic_shaped_view_per_member():
    members, batch, channels, time, height, width = 4, 2, 2, 1, 3, 5
    out = {
        "final_z": torch.randn(members, batch, channels, time, height, width),
        "delta_z": torch.randn(members, batch, channels, time, height, width),
        "delta": torch.randn(members, batch, channels, time, height, width),
        "u_final": (
            torch.randn(members, batch, time, height, width),
            torch.randn(members, batch, time, height, width),
        ),
        "u_bg": (torch.randn(batch, time, height, width), torch.randn(batch, time, height, width)),
    }
    views = _phys_head_member_views(out)
    assert len(views) == members + 1
    assert all(view["final_z"].shape == (batch, channels, time, height, width) for view in views)
    assert all(view["u_final"][0].shape == (batch, time, height, width) for view in views)
    assert all(view["u_bg"] is out["u_bg"] for view in views)
    assert isinstance(out["final_z"], torch.Tensor)
    assert torch.equal(views[4]["final_z"], out["final_z"][3])
    for key in ("final_z", "delta_z", "delta"):
        field = out[key]
        assert isinstance(field, torch.Tensor)
        torch.testing.assert_close(views[0][key], field.mean(0))
    assert isinstance(out["u_final"], tuple)
    for i in range(2):
        torch.testing.assert_close(views[0]["u_final"][i], out["u_final"][i].mean(0))


@pytest.mark.parametrize("members", [1, 2, 4])
def test_viz_mean_first_preserves_individual_fields(members):
    fields = [torch.full((2, 1, 3, 3), float(i)) for i in range(members)]
    views = _prepend_viz_mean(fields)
    assert len(views) == members + 1
    torch.testing.assert_close(views[0], torch.stack(fields).mean(0))
    assert all(view is field for view, field in zip(views[1:], fields, strict=True))
    assert _ensemble_viz_label(0, members) == f"ensemble mean ({members} members)"
    assert _ensemble_viz_label(members, members) == f"ensemble member {members}/{members}"


def test_deterministic_physics_viz_does_not_duplicate_prediction():
    out = {"final_z": torch.zeros(1, 2, 1, 3, 3)}
    assert _phys_head_member_views(out)[0] is out
    assert len(_phys_head_member_views(out)) == 1


def test_wandb_mean_first_captions_survive_grouping(monkeypatch):
    from types import SimpleNamespace

    import vernier.validate as validate

    monkeypatch.setattr(validate, "_wandb_media", lambda fig, *, caption=None: caption)
    labels = [_ensemble_viz_label(i, 4) for i in range(5)]
    figures = [("val/samples/0_t00", SimpleNamespace(_wwm_ensemble_caption=label)) for label in labels]
    assert validate._wandb_media_payload(figures)["val/samples/0_t00"] == labels


def test_wandb_groups_fm_or_fgn_ensemble_figures_as_one_indexed_media_key(monkeypatch):
    import vernier.validate as validate

    monkeypatch.setattr(
        validate,
        "_wandb_media",
        lambda fig, *, caption=None: {"figure": fig, "caption": caption},
    )
    payload = validate._wandb_media_payload(
        [("val/samples/00", "m0"), ("val/samples/00", "m1"), ("val/curve", "curve")]
    )
    assert payload["val/samples/00"] == [
        {"figure": "m0", "caption": "ensemble member 1/2"},
        {"figure": "m1", "caption": "ensemble member 2/2"},
    ]
    assert payload["val/curve"] == {"figure": "curve", "caption": None}
