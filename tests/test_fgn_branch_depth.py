"""Late FGN branching: actual batch sizes, member independence and shared gradients."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from vernier.models.earthdit import InputConfig
from vernier.models.fgn import FGNEarthDiT
from vernier.train import load_cfg


def _model(
    *,
    branch_depth=None,
    mode="spatial",
    injection="spatial_adaln",
    pert="backbone",
    pixel=False,
    global_inputs=False,
    cross=False,
    coarse_frames=1,
    pos_embed_type="sincos",
):
    inputs = {
        "xt": InputConfig([2, 1, 6, 6], [1, 1, 1]),
        "terrain": InputConfig([3, 1, 6, 6], [1, 1, 1]),
        "hrrr": InputConfig([2, coarse_frames, 6, 6], [1, 1, 1]),
    }
    return FGNEarthDiT(
        inputs=inputs,
        nodes={
            name + "_patch": {
                "type": "patchify",
                "inputs": [name],
                "dim": 8,
                "patch": [1, 2, 2],
                **({"conv_type": "2d"} if name == "terrain" else {}),
            }
            for name in inputs
        },
        streams=[name + "_patch" for name in inputs],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=4,
        num_heads=2,
        pos_embed_type=pos_embed_type,
        rope_temporal_anchor="last",
        zero_init_output=False,
        conditionals_attention="cross" if cross else "joint",
        pixel_decoder={
            "embed_dim": 8,
            "depth": 2,
            "patch": 2,
            "attn_kernel": 3,
            "activation_checkpointing": True,
            "na_backend": "dense",
        }
        if pixel
        else None,
        fgn={
            "rank": 3,
            "mode": mode,
            "injection": injection,
            "surface_inputs": ["terrain"],
            "pert": pert,
            "branch_depth": branch_depth,
            "global_adaln_inputs": ["hrrr"] if global_inputs else [],
        },
    )


def _inputs(coarse_frames=1):
    return (
        torch.randn(2, 2, 1, 6, 6),
        {"terrain": torch.randn(2, 3, 1, 6, 6), "hrrr": torch.randn(2, 2, coarse_frames, 6, 6)},
        torch.randn(3, 2, 3),
    )


@pytest.mark.parametrize("depth", [1, 2, 4])
@pytest.mark.parametrize(
    "mode,injection",
    [("spatial", "spatial_adaln"), ("fgn", "spatial_adaln"), ("spatial", "addition"), ("fgn", "addition")],
)
def test_only_tail_branches_and_batched_gradients_match_independent_members(depth, mode, injection):
    torch.manual_seed(12)
    model = _model(branch_depth=depth, mode=mode, injection=injection)
    reference = deepcopy(model)
    xt, data, z = _inputs()
    calls = []

    def record(module, args, kwargs):
        calls.append((args[0][0].shape[0], kwargs["spatial_condition"] is not None))

    hooks = [block.register_forward_pre_hook(record, with_kwargs=True) for block in model.blocks]
    actual = model(xt, torch.zeros(2), num_members=3, z=z, **data)
    for hook in hooks:
        hook.remove()
    assert calls == [(2, False)] * (4 - depth) + [(6, injection == "spatial_adaln")] * depth
    assert not torch.equal(actual[0], actual[1])
    expected = torch.cat([reference(xt, torch.zeros(2), num_members=1, z=z[k : k + 1], **data) for k in range(3)])
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for (name, param), (other_name, other) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert name == other_name
        assert (param.grad is None) == (other.grad is None), name
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()
            torch.testing.assert_close(param.grad, other.grad, atol=2e-6, rtol=2e-4)
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.blocks[0].parameters())
    assert all(p.requires_grad for p in model.blocks[0].parameters())
    if injection == "spatial_adaln":
        assert [b.spatial_modulation is not None for b in model.blocks] == [False] * (4 - depth) + [True] * depth


def test_shared_prefix_is_latent_independent_and_noise_reaches_only_tail_weather_heads():
    model = _model(branch_depth=2, global_inputs=True).eval()
    xt, data, z = _inputs()
    seen = []
    handle = model.blocks[1].register_forward_hook(lambda _m, _a, output: seen.append(output[0].detach().clone()))
    a = model(xt, torch.zeros(2), num_members=3, z=z, **data)
    b = model(xt, torch.zeros(2), num_members=3, z=z + 1, **data)
    handle.remove()
    assert torch.equal(seen[0], seen[1]) and not torch.equal(a, b)
    assert not any("global_modulations" in key or "spatial_modulation" in key for key in model.blocks[0].state_dict())
    assert len(model.blocks[-1].global_modulations) == 1
    b.square().mean().backward()
    assert model.blocks[-1].global_modulations["2"].linear.weight.grad.norm() > 0


def test_default_and_explicit_full_depth_preserve_legacy_path_and_state_dict():
    torch.manual_seed(42)
    model = _model()
    torch.manual_seed(42)
    explicit = _model(branch_depth=4)
    assert model.state_dict().keys() == explicit.state_dict().keys()
    for name, value in model.state_dict().items():
        assert torch.equal(value, explicit.state_dict()[name])
    xt, data, z = _inputs()
    state = model.encode_tokens(xt, torch.zeros(2), **data)
    ens = model._ensemble_state(state, 3, z)
    legacy = model.decode_tokens(model.run_backbone(ens), ens).reshape(3, 2, 2, 1, 6, 6)
    assert torch.equal(model(xt, torch.zeros(2), num_members=3, z=z, **data), legacy)
    assert torch.equal(explicit(xt, torch.zeros(2), num_members=3, z=z, **data), legacy)


@pytest.mark.parametrize("pert", ["backbone", "both"])
def test_late_branch_with_checkpointed_pixel_decoder(pert):
    model = _model(branch_depth=2, pert=pert, pixel=True)
    xt, data, z = _inputs()
    out = model(xt, torch.zeros(2), num_members=3, z=z, **data)
    assert out.shape == (3, 2, 2, 1, 6, 6) and not torch.equal(out[0], out[1])
    out.square().mean().backward()
    assert model.pixel_decoder.embed.weight.grad.norm() > 0
    assert model.blocks[-1].spatial_modulation.linear.weight.grad.norm() > 0
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.blocks[0].parameters())
    if pert == "both":
        assert model.pixel_decoder.blocks[-1].noise_modulation.linear.weight.grad.norm() > 0


def test_additive_cross_attention_keeps_original_conditioning_across_split():
    model = _model(branch_depth=2, injection="addition", cross=True)
    xt, data, z = _inputs()
    calls = []
    handles = [b.register_forward_pre_hook(lambda _b, args: calls.append(args[0].shape[0])) for b in model.blocks]
    actual = model(xt, torch.zeros(2), num_members=3, z=z, **data)
    for h in handles:
        h.remove()
    assert calls == [2, 2, 6, 6]
    expected = torch.cat([model(xt, torch.zeros(2), num_members=1, z=z[k : k + 1], **data) for k in range(3)])
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert model.latent_projection.weight.grad.norm() > 0


def test_backbone_ranges_compose_without_reembedding_and_validate_bounds():
    model = _model(branch_depth=2)
    xt, data, _ = _inputs()
    state = model.encode_tokens(xt, torch.zeros(2), **data)
    whole = model.run_backbone(state)
    middle = replace(state, stream_tokens=model.run_backbone(state, end_block=2))
    split = model.run_backbone(middle, start_block=2)
    for a, b in zip(whole, split, strict=True):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="block range"):
        model.run_backbone(state, start_block=3, end_block=2)


@pytest.mark.parametrize("pixel", [False, True])
def test_late_branch_fullgraph_compile_backward_matches_eager(pixel):
    model = _model(branch_depth=2, pixel=pixel)
    compiled_model = deepcopy(model)
    compiled = torch.compile(compiled_model, backend="aot_eager", fullgraph=True)
    xt, data, z = _inputs()
    expected = model(xt, torch.zeros(2), num_members=3, z=z, **data)
    actual = compiled(xt, torch.zeros(2), num_members=3, z=z, **data)
    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for p, q in zip(model.parameters(), compiled_model.parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad)


@pytest.mark.parametrize("depth", [0, -1, 5, 1.5, True, "2"])
def test_invalid_depth_fails_before_training(depth):
    with pytest.raises(ValueError, match="branch_depth"):
        _model(branch_depth=depth)


@pytest.mark.parametrize("members", [2, 4])
def test_t5_late_branch_preserves_temporal_rope_and_member_gradients(members):
    torch.manual_seed(42)
    model = _model(branch_depth=2, coarse_frames=5, pos_embed_type="rope_phys2d_1d")
    reference = deepcopy(model)
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    xt, data, _ = _inputs(coarse_frames=5)
    z = torch.randn(members, 2, 3)
    actual = compiled(xt, torch.zeros(2), num_members=members, z=z, **data)
    expected = torch.cat([reference(xt, torch.zeros(2), num_members=1, z=z[k : k + 1], **data) for k in range(members)])
    torch.testing.assert_close(actual, expected)
    assert actual.shape == (members, 2, 2, 1, 6, 6)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4)
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.blocks[0].parameters())
