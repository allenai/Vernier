"""Backbone and pixel noise share one latent without expanding members twice."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tests.test_pixel_perturbation import _inputs, _model
from vernier.train import load_cfg


def _both(**kwargs):
    return _model(fgn={"pert": "both"}, **kwargs)


def _open_pixel_noise(model):
    for block in model.pixel_decoder.blocks:
        torch.nn.init.normal_(block.noise_modulation.linear.weight, std=0.01)


@pytest.mark.parametrize("noise_mode", ["spatial", "fgn"])
@pytest.mark.parametrize("mode", ["bilinear_dw", "pixel_proj"])
def test_zero_pixel_heads_preserve_backbone_parameters_and_predictions(noise_mode, mode):
    torch.manual_seed(81)
    reference = _model(noise_mode=noise_mode, mode=mode, fgn={"pert": "backbone"})
    torch.manual_seed(81)
    combined = _both(noise_mode=noise_mode, mode=mode)
    for key, value in reference.state_dict().items():
        assert torch.equal(value, combined.state_dict()[key]), key
    for block in combined.pixel_decoder.blocks:
        assert torch.count_nonzero(block.noise_modulation.linear.weight) == 0
        assert torch.count_nonzero(block.noise_modulation.linear.bias) == 0
    xt, terrain, z = _inputs(4)
    expected = reference(xt, torch.zeros(2), terrain=terrain, z=z, num_members=4)
    actual = combined(xt, torch.zeros(2), terrain=terrain, z=z, num_members=4)
    torch.testing.assert_close(actual, expected)
    assert not torch.equal(actual[0], actual[1])


@pytest.mark.parametrize("members", [1, 2, 4])
@pytest.mark.parametrize("noise_mode", ["spatial", "fgn"])
def test_one_draw_shared_by_two_projections_and_correct_batch_boundaries(members, noise_mode):
    model = _both(noise_mode=noise_mode)
    xt, terrain, _ = _inputs(members)
    backbone_batches, embedding_batches, conditioning_batches, pixel_batches = [], [], [], []
    latents, surfaces = [], []
    hooks = [
        block.register_forward_pre_hook(lambda module, args: backbone_batches.append(args[0][0].shape[0]))
        for block in model.blocks
    ]
    hooks.append(
        model.pixel_decoder.embed.register_forward_pre_hook(
            lambda module, args: embedding_batches.append(args[0].shape[0])
        )
    )
    for block in model.pixel_decoder.blocks:
        hooks.append(
            block.adaln_dw.register_forward_pre_hook(lambda module, args: conditioning_batches.append(args[0].shape[0]))
        )
        hooks.append(block.register_forward_pre_hook(lambda module, args: pixel_batches.append(args[0].shape[0])))
    projections = (
        (model.latent_projection, model.pixel_latent_projection)
        if noise_mode == "spatial"
        else (model.latent_mlp, model.pixel_latent_mlp)
    )
    for projection in projections:
        hooks.append(projection.register_forward_pre_hook(lambda module, args: latents.append(args[0].detach())))
    if noise_mode == "spatial":
        for projection in (model.surface_fusion, model.pixel_surface_fusion):
            hooks.append(projection.register_forward_pre_hook(lambda module, args: surfaces.append(args[0].shape[0])))
    with patch("torch.randn", wraps=torch.randn) as draw:
        out = model(xt, torch.zeros(2), terrain=terrain, num_members=members)
    for hook in hooks:
        hook.remove()
    assert draw.call_count == 1
    assert len(latents) == 2 and torch.equal(latents[0], latents[1])
    assert latents[0].shape == (members, 2, 3)
    assert backbone_batches == [members * 2] * 2
    assert embedding_batches == [2 * 2]  # B*T, once before member expansion
    assert conditioning_batches == pixel_batches == [members * 2 * 2] * 4
    assert surfaces == ([2, 2] if noise_mode == "spatial" else [])
    assert out.shape == (members, 2, 2, 2, 6, 6)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("noise_mode", ["spatial", "fgn"])
@pytest.mark.parametrize("mode", ["bilinear_dw", "pixel_proj"])
def test_learned_direct_noise_preserves_independent_members_and_order(noise_mode, mode):
    model = _both(noise_mode=noise_mode, mode=mode).eval()
    _open_pixel_noise(model)
    xt, terrain, z = _inputs(3)
    z.requires_grad_()
    actual = model(xt, torch.zeros(2), terrain=terrain, num_members=3, z=z)
    independent = torch.cat([model(xt, torch.zeros(2), terrain=terrain, num_members=1, z=zk.unsqueeze(0)) for zk in z])
    torch.testing.assert_close(actual, independent)
    permutation = [2, 0, 1]
    permuted = model(xt, torch.zeros(2), terrain=terrain, num_members=3, z=z[permutation])
    torch.testing.assert_close(permuted, actual[permutation])
    actual[1].square().mean().backward()
    assert z.grad[1].norm() > 0
    assert torch.count_nonzero(z.grad[[0, 2]]) == 0


@pytest.mark.parametrize("noise_mode", ["spatial", "fgn"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_zero_heads_learn_first_then_pixel_projections_receive_gradients(noise_mode, checkpointing):
    model = _both(noise_mode=noise_mode, checkpointing=checkpointing)
    xt, terrain, z = _inputs(2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    if noise_mode == "spatial":
        upstream = [model.pixel_latent_projection.weight, model.pixel_surface_fusion.weight]
    else:
        upstream = [model.pixel_latent_mlp[0].weight, model.pixel_latent_mlp[2].weight]
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        out = model(xt, torch.zeros(2), terrain=terrain, num_members=2, z=z)
        out.square().mean().backward()
        for block in model.pixel_decoder.blocks:
            grad = block.noise_modulation.linear.weight.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
        for parameter in upstream:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            if step == 0:
                assert torch.count_nonzero(parameter.grad) == 0
            else:
                assert parameter.grad.norm() > 0
        for block in model.blocks:
            assert block.spatial_modulation.linear.weight.grad.norm() > 0
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()


@pytest.mark.parametrize("pert", ["pix", "both"])
def test_global_pixel_noise_compiles_with_checkpointed_backward(pert):
    torch.compiler.reset()
    reference = _model(noise_mode="fgn", checkpointing=True, fgn={"pert": pert})
    _open_pixel_noise(reference)
    checked = deepcopy(reference)
    compiled = torch.compile(checked, backend="aot_eager", fullgraph=True)
    xt, terrain, z = _inputs(2)
    expected = reference(xt, torch.zeros(2), terrain=terrain, num_members=2, z=z)
    actual = compiled(xt, torch.zeros(2), terrain=terrain, num_members=2, z=z)
    torch.testing.assert_close(actual, expected)
    weights = torch.randn_like(expected)
    (expected * weights).sum().backward()
    (actual * weights).sum().backward()
    for name, parameter in reference.named_parameters():
        grad = dict(checked.named_parameters())[name].grad
        if parameter.grad is None:
            assert grad is None
        else:
            torch.testing.assert_close(grad, parameter.grad)
    torch.compiler.reset()

