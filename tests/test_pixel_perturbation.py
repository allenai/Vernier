"""Decoder-only FGN: shared backbone, member independence, and gradient flow."""

from copy import deepcopy

import pytest
import torch

from vernier.models.earthdit import InputConfig
from vernier.models.fgn import FGNEarthDiT
from vernier.train import load_cfg


def _model(*, checkpointing=False, mode="bilinear_dw", noise_mode="fgn", patch=1, fgn=None, **kwargs):
    return FGNEarthDiT(
        inputs={
            "xt": InputConfig([2, 2, 6, 6], [1, 1, 1]),
            "terrain": InputConfig([3, 1, 6, 6], [1, 1, 1]),
        },
        nodes={
            "xt_patch": {"type": "patchify", "inputs": ["xt"], "dim": 16, "patch": [1, 2, 2]},
            "terrain_patch": {
                "type": "patchify",
                "inputs": ["terrain"],
                "dim": 12,
                "patch": [1, 2, 2],
                "conv_type": "2d",
            },
        },
        streams=["xt_patch", "terrain_patch"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=2,
        num_heads=2,
        pos_embed_type="sincos",
        zero_init_output=False,
        pixel_decoder={
            "embed_dim": 8,
            "depth": 4,
            "num_heads": 2,
            "attn_kernel": 3,
            "na_backend": "dense",
            "adaln_mode": mode,
            "activation_checkpointing": checkpointing,
            "patch": patch,
        },
        fgn={
            "rank": 3,
            "mode": noise_mode,
            "surface_inputs": ["terrain"],
            "injection": "spatial_adaln",
            "pert": "pix",
            **(fgn or {}),
        },
        **kwargs,
    )


def _inputs(members=3):
    return torch.randn(2, 2, 2, 6, 6), torch.randn(2, 3, 1, 6, 6), torch.randn(members, 2, 3)


@pytest.mark.parametrize("members", [1, 2, 4])
@pytest.mark.parametrize("noise_mode", ["fgn", "spatial"])
def test_backbone_and_deterministic_conditioning_run_at_batch_b(members, noise_mode):
    model = _model(noise_mode=noise_mode)
    xt, terrain, z = _inputs(members)
    backbone_batches, pixel_batches, conditioning_batches = [], [], []
    hooks = [
        block.register_forward_pre_hook(lambda module, args: backbone_batches.append(args[0][0].shape[0]))
        for block in model.blocks
    ]
    for block in model.pixel_decoder.blocks:
        hooks.append(block.register_forward_pre_hook(lambda module, args: pixel_batches.append(args[0].shape[0])))
        hooks.append(
            block.adaln_dw.register_forward_pre_hook(lambda module, args: conditioning_batches.append(args[0].shape[0]))
        )
    output = model(xt, torch.zeros(2), terrain=terrain, num_members=members, z=z)
    for hook in hooks:
        hook.remove()
    assert output.shape == (members, 2, 2, 2, 6, 6)
    assert backbone_batches == [2, 2]
    assert pixel_batches == [members * 2 * 2] * 4  # K * B * T
    assert conditioning_batches == [2 * 2] * 4  # B * T, no K
    assert all(getattr(block, "spatial_modulation", None) is None for block in model.blocks)
    if noise_mode == "fgn":
        assert model.latent_mlp[-1].out_features == model.pixel_decoder.embed_dim
    else:
        assert (
            model.surface_fusion.out_features == model.latent_projection.out_features == model.pixel_decoder.embed_dim
        )
        assert model.latent_projection.bias is None
    if members > 1:
        assert not torch.equal(output[0], output[1])


@pytest.mark.parametrize("mode", ["bilinear_dw", "pixel_proj"])
@pytest.mark.parametrize("noise_mode", ["fgn", "spatial"])
@pytest.mark.parametrize("patch", [1, 2])
def test_members_match_individual_decodes_and_latent_permutations(mode, noise_mode, patch):
    torch.manual_seed(7)
    model = _model(mode=mode, noise_mode=noise_mode, patch=patch).eval()
    xt, terrain, z = _inputs()
    kwargs = {"terrain": terrain}
    actual = model(xt, torch.zeros(2), **kwargs, num_members=3, z=z)
    individual = torch.cat([model(xt, torch.zeros(2), **kwargs, num_members=1, z=zk.unsqueeze(0)) for zk in z])
    torch.testing.assert_close(actual, individual)
    permutation = [2, 0, 1]
    permuted = model(xt, torch.zeros(2), **kwargs, num_members=3, z=z[permutation])
    torch.testing.assert_close(permuted, actual[permutation])
    identical = model(xt, torch.zeros(2), **kwargs, num_members=3, z=z[:1].expand(3, -1, -1))
    assert torch.equal(identical[0], identical[1])


@pytest.mark.parametrize("noise_mode", ["fgn", "spatial"])
def test_changing_latent_leaves_backbone_output_bitwise_unchanged(noise_mode):
    model = _model(noise_mode=noise_mode).eval()
    xt, terrain, z = _inputs()
    captured = []
    hook = model.blocks[-1].register_forward_hook(
        lambda module, args, output: captured.append([v.detach().clone() for v in output])
    )
    a = model(xt, torch.zeros(2), terrain=terrain, num_members=3, z=z)
    b = model(xt, torch.zeros(2), terrain=terrain, num_members=3, z=z + 1)
    hook.remove()
    assert all(torch.equal(x, y) for x, y in zip(*captured, strict=True))
    assert not torch.equal(a, b)


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("noise_mode", ["fgn", "spatial"])
def test_member_gradients_are_independent_and_shared_backbone_trains(checkpointing, noise_mode):
    model = _model(checkpointing=checkpointing, noise_mode=noise_mode)
    # Open the backbone's deterministic AdaLN-Zero gates to check gradients
    # through attention/MLPs too, as after the first optimizer update.
    for block in model.blocks:
        for modulation in block.ada_mods:
            torch.nn.init.normal_(modulation.linear.weight, std=0.01)
            torch.nn.init.normal_(modulation.linear.bias, std=0.01)
    xt, terrain, z = _inputs()
    z.requires_grad_()
    output = model(xt, torch.zeros(2), terrain=terrain, num_members=3, z=z)
    output[1].square().mean().backward()
    assert z.grad is not None and z.grad[1].norm() > 0
    assert torch.count_nonzero(z.grad[[0, 2]]) == 0
    assert all(p.requires_grad for p in model.blocks.parameters())
    # The last terrain output is not decoded or read by a later block, so its
    # output projection/MLP is structurally unused (also in ordinary EarthDiT).
    unused = {name for name, p in model.blocks.named_parameters() if p.grad is None}
    assert unused == {
        "1.attn.to_out.1.weight",
        "1.ffns.1.fc1.weight",
        "1.ffns.1.fc1.bias",
        "1.ffns.1.fc2.weight",
        "1.ffns.1.fc2.bias",
    }
    backbone_grads = [p.grad for p in model.blocks.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in backbone_grads)
    assert sum(g.square().sum() for g in backbone_grads) > 0
    assert model.blocks[0].attn.to_out[0].weight.grad.norm() > 0
    for block in model.pixel_decoder.blocks:
        grad = block.noise_modulation.linear.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
    if noise_mode == "spatial":
        for param in [model.surface_fusion.weight, model.latent_projection.weight]:
            assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.norm() > 0


@pytest.mark.parametrize("noise_mode", ["fgn", "spatial"])
@pytest.mark.parametrize("mode", ["bilinear_dw", "pixel_proj"])
@pytest.mark.parametrize("pert", ["pix", "both"])
def test_checkpointing_preserves_whole_model_outputs_and_gradients(noise_mode, mode, pert):
    torch.manual_seed(19)
    reference = _model(noise_mode=noise_mode, mode=mode, fgn={"pert": pert})
    if pert == "both":
        for block in reference.pixel_decoder.blocks:
            torch.nn.init.normal_(block.noise_modulation.linear.weight, std=0.01)
    checked = deepcopy(reference)
    checked.pixel_decoder.activation_checkpointing = True
    xt, terrain, z = _inputs(2)
    za, zb = z.clone().requires_grad_(), z.clone().requires_grad_()
    expected = reference(xt, torch.zeros(2), terrain=terrain, num_members=2, z=za)
    actual = checked(xt, torch.zeros(2), terrain=terrain, num_members=2, z=zb)
    torch.testing.assert_close(actual, expected)
    weight = torch.randn_like(actual)
    (expected * weight).sum().backward()
    (actual * weight).sum().backward()
    torch.testing.assert_close(zb.grad, za.grad)
    for (name, param), (other_name, other) in zip(
        reference.named_parameters(), checked.named_parameters(), strict=True
    ):
        assert name == other_name
        if param.grad is None:
            assert other.grad is None
        else:
            torch.testing.assert_close(other.grad, param.grad)


@pytest.mark.parametrize("mode", ["bilinear_dw", "pixel_proj"])
@pytest.mark.parametrize("pert", ["backbone", "pix", "both"])
@pytest.mark.parametrize("noise_mode", ["fgn", "spatial"])
def test_compiled_checkpoints_are_separate_and_preserve_gradients(monkeypatch, mode, pert, noise_mode):
    """AOT backward must be per block while every shared input keeps its gradient."""
    from torch._dynamo.backends.registry import lookup_backend

    from vernier.models import pixel_decoder

    torch.compiler.reset()
    torch.manual_seed(37)
    reference = _model(noise_mode=noise_mode, mode=mode, fgn={"pert": pert})
    if pert == "both":
        for block in reference.pixel_decoder.blocks:
            torch.nn.init.normal_(block.noise_modulation.linear.weight, std=0.01)
    checked = deepcopy(reference)
    checked.pixel_decoder.activation_checkpointing = True
    checked.pixel_decoder.checkpoint_separate_blocks = True
    checkpoint_counts, block_calls = [], []
    aot_eager = lookup_backend("aot_eager")

    def backend(graph, inputs):
        checkpoint_counts.append(
            sum(n.target == torch.ops.higher_order.tag_activation_checkpoint for n in graph.graph.nodes)
        )
        return aot_eager(graph, inputs)

    compiled_block = torch.compile(pixel_decoder._checkpoint_pixel_block, backend=backend, fullgraph=True)

    def call_block(block, *args):
        block_calls.append(block)
        return compiled_block(block, *args)

    monkeypatch.setattr(pixel_decoder, "_compiled_checkpoint_pixel_block", call_block)
    compiled_model = torch.compile(checked, backend="aot_eager")
    xt, terrain, z = _inputs(2)
    ref_inputs = [v.clone().requires_grad_() for v in (xt, terrain, z)]
    actual_inputs = [v.clone().requires_grad_() for v in (xt, terrain, z)]
    expected = reference(ref_inputs[0], torch.zeros(2), terrain=ref_inputs[1], num_members=2, z=ref_inputs[2])
    actual = compiled_model(
        actual_inputs[0], torch.zeros(2), terrain=actual_inputs[1], num_members=2, z=actual_inputs[2]
    )
    torch.testing.assert_close(actual, expected)
    weight = torch.randn_like(actual)
    (expected * weight).sum().backward()
    (actual * weight).sum().backward()
    assert block_calls == list(checked.pixel_decoder.blocks)
    assert checkpoint_counts and all(count == 1 for count in checkpoint_counts)
    assert reference.state_dict().keys() == checked.state_dict().keys()
    for index, (ref_input, actual_input) in enumerate(zip(ref_inputs, actual_inputs, strict=True)):
        torch.testing.assert_close(actual_input.grad, ref_input.grad)
        # Global decoder noise has no surface path; the deterministic backbone
        # gates are zero at initialization, so terrain has no gradient yet.
        if not (index == 1 and noise_mode == "fgn" and pert == "pix"):
            assert actual_input.grad.norm() > 0
    for (name, param), (other_name, other) in zip(
        reference.named_parameters(), checked.named_parameters(), strict=True
    ):
        assert name == other_name
        if param.grad is None:
            # AOT can materialize zeros for unused final conditioning-stream
            # outputs at a graph boundary. No gradient may reach those weights.
            assert other.grad is None or torch.count_nonzero(other.grad) == 0, name
        else:
            torch.testing.assert_close(other.grad, param.grad)
    torch.compiler.reset()


@pytest.mark.parametrize("fgn", [{"injection": "addition"}, {"global_adaln_inputs": ["hrrr"]}])
def test_model_rejects_unsupported_pixel_noise(fgn):
    with pytest.raises(ValueError, match="pert=pix"):
        _model(fgn=fgn)


def test_spatial_noise_varies_per_pixel_is_coherent_in_time_and_reuses_surface_embedding():
    model = _model(noise_mode="spatial").eval()
    xt, terrain, z = _inputs()
    conditions, surface_batches = [], []
    hooks = [model.surface_fusion.register_forward_pre_hook(lambda module, args: surface_batches.append(args[0].shape))]
    for block in model.pixel_decoder.blocks:
        hooks.append(block.noise_modulation.register_forward_pre_hook(lambda module, args: conditions.append(args[0])))
    model(xt, torch.zeros(2), terrain=terrain, num_members=3, z=z)
    for hook in hooks:
        hook.remove()
    assert surface_batches == [torch.Size([2, 9, 12])]  # B, coarse pixels, existing embedding width
    assert len(conditions) == 4
    for condition in conditions:
        field = condition.reshape(3, 2, 2, 36, 8)  # K, B, T, pixels, E
        assert torch.equal(field[:, :, 0], field[:, :, 1])
        assert field.std(dim=3).min() > 0  # actual spatial variation, not broadcast global AdaLN
        assert not torch.equal(field[0], field[1])
        torch.testing.assert_close(condition, conditions[0])  # same coherent field in every block


@pytest.mark.parametrize("patch", [1, 2])
def test_constant_surface_reduces_to_global_pixel_noise(patch):
    model = _model(patch=patch).eval()
    xt, terrain, z = _inputs()
    state = model.encode_tokens(xt, torch.zeros(2), terrain=terrain)
    tokens = model.run_backbone(state)[0]
    q = model.latent_mlp(z).flatten(0, 1)
    decoder = model.pixel_decoder
    kwargs = dict(num_members=3, noise_condition=q)
    expected = decoder(xt, tokens, (2, 3, 3), **kwargs)
    actual = decoder(xt, tokens, (2, 3, 3), noise_surface=torch.ones(2, 9, 8), **kwargs)
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="noise_surface must have shape"):
        decoder(xt, tokens, (2, 3, 3), noise_surface=torch.ones(2, 36, 8), **kwargs)
    with pytest.raises(ValueError, match="noise_surface requires noise_condition"):
        decoder(xt, tokens, (2, 3, 3), noise_surface=torch.ones(2, 9, 8))


def test_spatial_pixel_noise_requires_surface_inputs():
    with pytest.raises(ValueError, match="surface_inputs"):
        _model(noise_mode="spatial", fgn={"surface_inputs": []})
