"""Focused tests for the DiT-only low-rank surface-conditioned ensemble."""

from __future__ import annotations

import pytest
import torch

from vernier.metrics import masked_fair_crps, masked_fair_crps_sums
from vernier.models.earthdit import EarthDiT, EarthDiTBlock, InputConfig
from vernier.models.fgn import FGNAdaLNModulation, FGNEarthDiT, SpAdaLNModulation, SpatialAdaLNModulation
from vernier.train import (
    _combine_val_metrics,
    _ensemble_viz_label,
    _phys_head_member_views,
    _prepend_viz_mean,
    _structure_member_batch,
    _wandb_run_name,
    load_cfg,
)


def _model(
    *,
    mode=None,
    surfaces=("terrain", "rough"),
    injection="addition",
    zero_init_output=False,
    num_blocks=1,
    global_inputs=None,
    pyramid=None,
):
    fgn = {"rank": 3, "surface_inputs": list(surfaces)}
    if mode is not None:
        fgn["mode"] = mode
    if injection is not None:
        fgn["injection"] = injection
    if global_inputs is not None:
        fgn["global_adaln_inputs"] = global_inputs
    if pyramid is not None:
        fgn["pyramid"] = pyramid
    return FGNEarthDiT(
        inputs={
            "xt": InputConfig([2, 2, 8, 8], [1, 1, 1]),
            "terrain": InputConfig([3, 1, 8, 8], [1, 1, 1]),
            "rough": InputConfig([1, 1, 8, 8], [1, 1, 1]),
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
            "p_rough": {
                "type": "patchify",
                "inputs": ["rough"],
                "dim": 4,
                "patch": [1, 2, 2],
                "conv_type": "2d",
            },
        },
        streams=["p_xt", "p_terrain", "p_rough"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=num_blocks,
        num_heads=2,
        pos_embed_type="sincos",
        zero_init_output=zero_init_output,
        fgn=fgn,
    )


def _earthdit_model():
    return EarthDiT(
        inputs={
            "xt": InputConfig([2, 2, 8, 8], [1, 1, 1]),
            "terrain": InputConfig([3, 1, 8, 8], [1, 1, 1]),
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
        },
        streams=["p_xt", "p_terrain"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=1,
        num_heads=2,
        pos_embed_type="sincos",
        zero_init_output=False,
    )


def _inputs(batch=2):
    return (
        torch.randn(batch, 2, 2, 8, 8),
        torch.zeros(batch),
        torch.randn(batch, 3, 1, 8, 8),
        torch.randn(batch, 1, 1, 8, 8),
    )


@pytest.mark.parametrize("members", [2, 4])
def test_fgn_vectorizes_members_through_batch(members):
    model = _model()
    xt, t, terrain, rough = _inputs()
    z = torch.randn(members, xt.shape[0], model.fgn_rank)
    out = model(xt, t, terrain=terrain, rough=rough, num_members=members, z=z)
    assert out.shape == (members, xt.shape[0], 2, 2, 8, 8)
    assert torch.equal(out, model(xt, t, terrain=terrain, rough=rough, num_members=members, z=z))
    assert not torch.equal(out[0], out[1])


def test_noise_is_exact_surface_times_projected_latent_before_backbone():
    model = _model()
    xt, t, terrain, rough = _inputs(batch=1)
    state = model.encode_tokens(xt, t, terrain=terrain, rough=rough)
    z = torch.randn(2, 1, model.fgn_rank)
    ensemble = model._ensemble_state(state, 2, z)
    surface = model.surface_fusion(torch.cat([state.node_outputs["p_terrain"], state.node_outputs["p_rough"]], -1))
    surface = surface.repeat(1, model.stream_infos[0].grid_shape[0], 1)
    expected = surface.unsqueeze(0) * model.latent_projection(z).unsqueeze(2)
    baseline = state.stream_tokens[0].repeat(2, 1, 1).reshape_as(ensemble.stream_tokens[0])
    assert torch.allclose(ensemble.stream_tokens[0] - baseline, expected.flatten(0, 1), atol=1e-6)
    assert ensemble.spatial_condition is None
    assert model.surface_fusion.in_features == 12 + 4
    assert model.latent_projection.bias is None


def test_explicit_addition_is_identical_to_the_backward_compatible_default():
    torch.manual_seed(41)
    implicit = _model(injection=None)
    torch.manual_seed(41)
    explicit = _model(injection="addition")
    assert implicit.state_dict().keys() == explicit.state_dict().keys()
    assert all(torch.equal(a, b) for a, b in zip(implicit.state_dict().values(), explicit.state_dict().values()))

    xt, t, terrain, rough = _inputs()
    z = torch.randn(2, xt.shape[0], implicit.fgn_rank)
    out_implicit = implicit(xt, t, terrain=terrain, rough=rough, num_members=2, z=z)
    out_explicit = explicit(xt, t, terrain=terrain, rough=rough, num_members=2, z=z)
    assert torch.equal(out_implicit, out_explicit)


def test_explicit_spatial_mode_is_identical_to_the_backward_compatible_default():
    torch.manual_seed(43)
    implicit = _model()
    torch.manual_seed(43)
    explicit = _model(mode="spatial")
    assert implicit.state_dict().keys() == explicit.state_dict().keys()
    assert all(torch.equal(a, b) for a, b in zip(implicit.state_dict().values(), explicit.state_dict().values()))

    xt, t, terrain, rough = _inputs()
    z = torch.randn(2, xt.shape[0], implicit.fgn_rank)
    assert torch.equal(
        implicit(xt, t, terrain=terrain, rough=rough, num_members=2, z=z),
        explicit(xt, t, terrain=terrain, rough=rough, num_members=2, z=z),
    )


def test_spatial_adaln_routes_noise_through_independent_pointwise_block_heads():
    model = _model(injection="spatial_adaln", num_blocks=2)
    xt, t, terrain, rough = _inputs(batch=1)
    state = model.encode_tokens(xt, t, terrain=terrain, rough=rough)
    z = torch.randn(2, 1, model.fgn_rank)
    ensemble = model._ensemble_state(state, 2, z)

    baseline = state.stream_tokens[0].repeat(2, 1, 1)
    assert torch.equal(ensemble.stream_tokens[0], baseline)
    assert ensemble.spatial_condition is not None
    assert ensemble.spatial_condition.shape == ensemble.stream_tokens[0].shape
    assert not torch.equal(ensemble.spatial_condition[:, 0], ensemble.spatial_condition[:, 1])
    assert all(isinstance(block.spatial_modulation, SpatialAdaLNModulation) for block in model.blocks)
    assert model.blocks[0].spatial_modulation is not model.blocks[1].spatial_modulation

    out = model(xt, t, terrain=terrain, rough=rough, num_members=2, z=z)
    assert out.shape == (2, 1, 2, 2, 8, 8)
    assert not torch.equal(out[0], out[1])
    out.square().mean().backward()
    assert model.surface_fusion.weight.grad is not None
    assert model.latent_projection.weight.grad is not None
    for block in model.blocks:
        assert block.spatial_modulation is not None
        assert block.spatial_modulation.linear.weight.grad is not None


def test_vanilla_fgn_addition_broadcasts_an_mlp_projected_latent_to_every_token():
    model = _model(mode="fgn", surfaces=())
    xt, t, terrain, rough = _inputs(batch=1)
    state = model.encode_tokens(xt, t, terrain=terrain, rough=rough)
    z = torch.randn(2, 1, model.fgn_rank)
    ensemble = model._ensemble_state(state, 2, z)

    baseline = state.stream_tokens[0].repeat(2, 1, 1)
    expected = model.latent_mlp(z).flatten(0, 1).unsqueeze(1)
    actual = ensemble.stream_tokens[0] - baseline
    assert torch.allclose(actual, expected.expand_as(actual), atol=1e-6)
    assert ensemble.spatial_condition is None
    assert model.fgn_surface_inputs == ()
    assert not hasattr(model, "surface_fusion")
    assert not hasattr(model, "latent_projection")


def test_vanilla_fgn_adaln_is_global_and_reaches_every_block():
    model = _model(mode="fgn", surfaces=(), injection="spatial_adaln", num_blocks=2)
    xt, t, terrain, rough = _inputs(batch=1)
    state = model.encode_tokens(xt, t, terrain=terrain, rough=rough)
    z = torch.randn(2, 1, model.fgn_rank)
    ensemble = model._ensemble_state(state, 2, z)

    assert torch.equal(ensemble.stream_tokens[0], state.stream_tokens[0].repeat(2, 1, 1))
    assert ensemble.spatial_condition is not None
    assert ensemble.spatial_condition.shape == (2, model.stream_infos[0].dim)
    assert torch.allclose(ensemble.spatial_condition, model.latent_mlp(z).flatten(0, 1), atol=1e-6)
    assert all(isinstance(block.spatial_modulation, FGNAdaLNModulation) for block in model.blocks)
    assert model.blocks[0].spatial_modulation is not model.blocks[1].spatial_modulation

    out = model(xt, t, terrain=terrain, rough=rough, num_members=2, z=z)
    assert out.shape == (2, 1, 2, 2, 8, 8)
    assert not torch.equal(out[0], out[1])
    out.square().mean().backward()
    assert model.latent_mlp[0].weight.grad is not None
    assert model.latent_mlp[2].weight.grad is not None
    for block in model.blocks:
        assert block.spatial_modulation is not None
        assert block.spatial_modulation.linear.weight.grad is not None


def test_spadaln_backward_compatible_class_name():
    assert SpatialAdaLNModulation is SpAdaLNModulation is FGNAdaLNModulation


def test_non_fgn_earthdit_has_no_spatial_parameters_or_behavior():
    model = _earthdit_model()
    xt, t, terrain, _ = _inputs()
    state = model.encode_tokens(xt, t, terrain=terrain)
    assert state.spatial_condition is None
    assert all(block.spatial_modulation is None for block in model.blocks)
    assert all(block.global_modulations is None for block in model.blocks)
    assert state.global_conditions is None
    direct = model(xt, t, terrain=terrain)
    split = model.decode_tokens(model.run_backbone(state), state)
    assert torch.equal(direct, split)


@pytest.mark.parametrize("injection", ["addition", "spatial_adaln"])
def test_empty_global_injection_preserves_legacy_weights_and_outputs(injection):
    torch.manual_seed(45)
    legacy = _model(injection=injection)
    torch.manual_seed(45)
    explicit = _model(injection=injection, global_inputs=[])
    explicit.load_state_dict(legacy.state_dict(), strict=True)
    assert legacy.state_dict().keys() == explicit.state_dict().keys()
    xt, t, terrain, rough = _inputs()
    z = torch.randn(2, xt.shape[0], 3)
    assert torch.equal(
        legacy(xt, t, terrain=terrain, rough=rough, z=z, num_members=2),
        explicit(xt, t, terrain=terrain, rough=rough, z=z, num_members=2),
    )


@pytest.mark.parametrize("pos_embed", ["sincos", "rope_phys2d_1d"])
def test_hrrr_global_adaln_shares_latent_and_modulates_only_selected_streams(pos_embed):
    from dataclasses import replace

    # Unequal widths, resolutions and reordered HRRR streams catch index/grid assumptions.
    names = ["xt", "hrrr_cond", "terrain", "hrrr"]
    dims = [16, 8, 12, 4]
    sizes = [[2, 1, 8, 8], [6, 1, 2, 2], [3, 1, 8, 8], [2, 1, 2, 2]]
    model = FGNEarthDiT(
        inputs={n: InputConfig(s, [1, 1, 1]) for n, s in zip(names, sizes)},
        nodes={
            f"p_{n}": {
                "type": "patchify",
                "inputs": [n],
                "dim": d,
                "patch": [1, 2, 2] if n in ("xt", "terrain") else [1, 1, 1],
                "conv_type": "2d" if n == "terrain" else "3d",
            }
            for n, d in zip(names, dims)
        },
        streams=[f"p_{n}" for n in names],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=2,
        num_heads=2,
        pos_embed_type=pos_embed,
        zero_init_output=False,
        fgn={
            "rank": 3,
            "surface_inputs": ["terrain"],
            "injection": "spatial_adaln",
            "global_adaln_inputs": ["hrrr", "hrrr_cond"],
        },
    )
    data = {n: torch.randn(1, *s) for n, s in zip(names, sizes)}
    xt = data.pop("xt")
    t = torch.zeros(1)
    z = torch.randn(2, 1, 3)
    state = model.encode_tokens(xt, t, metadata=None, token_masks=None, **data)
    ens = model._ensemble_state(state, 2, z)
    assert ens.global_conditions is not None
    assert set(ens.global_conditions) == {1, 3}
    for name, idx in model._fgn_global_indices.items():
        assert torch.equal(ens.global_conditions[idx], model.global_latent_projections[name](z).flatten(0, 1))
        assert ens.global_conditions[idx].shape == (2, dims[idx])
    assert model.blocks[0].global_modulations is not model.blocks[1].global_modulations

    captured = []
    first_block = model.blocks[0]
    assert isinstance(first_block, EarthDiTBlock)
    handle = first_block.attn.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    out = model.decode_tokens(model.run_backbone(ens), ens)
    # Freeze xt noise to isolate the effect of weather-stream modulation.
    clean = replace(ens, global_conditions=None)
    clean_out = model.decode_tokens(model.run_backbone(clean), clean)
    assert isinstance(out, torch.Tensor) and isinstance(clean_out, torch.Tensor)
    handle.remove()
    for idx in (0, 2):
        assert torch.equal(captured[0][idx], captured[1][idx])
    for idx in (1, 3):
        assert not torch.equal(captured[0][idx], captured[1][idx])
    assert not torch.equal(out, clean_out)
    out.square().mean().backward()
    for projection in model.global_latent_projections.values():
        assert isinstance(projection, torch.nn.Linear)
        assert projection.weight.grad is not None
        assert projection.weight.grad.abs().sum() > 0
    for block in model.blocks:
        assert isinstance(block, EarthDiTBlock) and block.global_modulations is not None
        for head in block.global_modulations.values():
            assert isinstance(head, FGNAdaLNModulation)
            assert head.linear.weight.grad is not None
            assert head.linear.weight.grad.abs().sum() > 0
    full = model(xt, t, **data, z=z, num_members=2)
    singles = torch.cat([model(xt, t, **data, z=z[k : k + 1], num_members=1) for k in range(2)])
    torch.testing.assert_close(full, singles, atol=1e-5, rtol=1e-5)


def test_surface_selection_and_alignment_fail_loudly():
    with pytest.raises(ValueError, match="not enabled"):
        _model(surfaces=("aef",))

    with pytest.raises(ValueError, match="fgn.injection"):
        _model(injection="some_future_mode")

    with pytest.raises(ValueError, match="fgn.mode"):
        _model(mode="some_future_mode")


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
