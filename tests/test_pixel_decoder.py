"""PixelDiT decoder (STRATA-style pixel de-aliasing head) — shapes, zero-init identity,
neighbourhood locality, and its use as the primary head of EarthDiT / FGN."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from vernier.models.earthdit import EarthDiT, InputConfig, modulate
from vernier.models.fgn import FGNEarthDiT
from vernier.models.pixel_decoder import NeighborhoodAttention2D, PixelDiTBlock, PixelDiTDecoder

B = 2


def _tokens(b=B, h=4, w=4, dim=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, h * w, dim, generator=g)


@pytest.mark.parametrize("adaln_mode", ["bilinear_dw", "pixel_proj"])
@pytest.mark.parametrize("patch", [1, 2])
def test_decoder_shapes_and_zero_init(adaln_mode, patch):
    dec = PixelDiTDecoder(
        2, 3, cond_dim=16, embed_dim=16, depth=2, patch=patch, attn_kernel=3, adaln_mode=adaln_mode, backbone_patch=2
    )
    x = torch.randn(B, 2, 1, 8, 8)
    out = dec(x, _tokens(), (1, 4, 4))
    assert out.shape == (B, 3, 1, 8, 8)
    assert torch.count_nonzero(out) == 0  # zero-init head → exactly 0 at start
    dec.head.weight.data.normal_()
    out2 = dec(x, _tokens(), (1, 4, 4))
    assert torch.isfinite(out2).all() and torch.count_nonzero(out2) > 0


def test_pixel_proj_needs_backbone_patch():
    with pytest.raises(ValueError, match="backbone_patch"):
        PixelDiTDecoder(2, 2, cond_dim=16, embed_dim=16, depth=1, adaln_mode="pixel_proj")


@pytest.mark.parametrize("adaln_mode", ["bilinear_dw", "pixel_proj"])
def test_checkpointing_preserves_outputs_and_all_gradients(adaln_mode):
    """All four blocks recompute, with identical parameter and backbone-token gradients."""
    torch.manual_seed(9)
    reference = PixelDiTDecoder(
        2,
        2,
        cond_dim=12,
        embed_dim=8,
        num_heads=2,
        depth=4,
        attn_kernel=3,
        adaln_mode=adaln_mode,
        backbone_patch=2,
        na_backend="dense",
        zero_init_output=False,
    )
    recomputed = deepcopy(reference)
    recomputed.activation_checkpointing = True
    inputs = (torch.randn(2, 2, 1, 6, 6), torch.randn(2, 9, 12))
    ref_inputs = tuple(x.clone().requires_grad_() for x in inputs)
    ckpt_inputs = tuple(x.clone().requires_grad_() for x in inputs)
    calls = [0] * 4

    def count_forward(index):
        def hook(module, args):
            calls[index] += 1

        return hook

    hooks = [block.register_forward_pre_hook(count_forward(i)) for i, block in enumerate(recomputed.blocks)]
    expected = reference(*ref_inputs, (1, 3, 3))
    actual = recomputed(*ckpt_inputs, (1, 3, 3))
    torch.testing.assert_close(actual, expected)
    weight = torch.randn_like(expected)
    expected_grads = torch.autograd.grad((expected * weight).sum(), (*ref_inputs, *reference.parameters()))
    actual_grads = torch.autograd.grad((actual * weight).sum(), (*ckpt_inputs, *recomputed.parameters()))
    for hook in hooks:
        hook.remove()
    assert calls == [2] * 4
    assert actual_grads[1].norm() > 0  # Gradient back through shared upsampling to backbone tokens.
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        assert torch.isfinite(actual_grad).all()
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("training,grad_enabled", [(False, True), (True, False)])
def test_checkpointing_bypassed_outside_gradient_enabled_training(monkeypatch, training, grad_enabled):
    decoder = PixelDiTDecoder(
        2,
        2,
        cond_dim=16,
        embed_dim=8,
        depth=4,
        attn_kernel=3,
        activation_checkpointing=True,
        zero_init_output=False,
    ).train(training)

    def unexpected_checkpoint(*args, **kwargs):
        raise AssertionError("Checkpointing must be bypassed for evaluation or no-grad")

    monkeypatch.setattr("vernier.models.pixel_decoder.checkpoint", unexpected_checkpoint)
    with torch.set_grad_enabled(grad_enabled):
        output = decoder(torch.randn(B, 2, 1, 8, 8), _tokens(), (1, 4, 4))
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("channels_last", [False, True])
def test_chunked_smoothing_matches_output_and_gradients(monkeypatch, channels_last):
    """Force the CUDA index limit at a small size, including an uneven last chunk."""
    torch.manual_seed(4)
    block = PixelDiTBlock(8, 4, 2, pixels_per_patch=1, na_backend="dense").double()
    block.adaln_dw.weight.data.normal_()
    assert block.adaln_dw.bias is not None
    block.adaln_dw.bias.data.normal_()
    x = torch.randn(5, 4, 7, 9, dtype=torch.float64)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    x.requires_grad_()
    weight = torch.randn_like(x)
    reference = block.adaln_dw(x)
    parameters = (x, block.adaln_dw.weight, block.adaln_dw.bias)
    reference_grads = torch.autograd.grad((reference * weight).sum(), parameters)
    # Two padded samples fit. The batch splits as 2, 2, 1.
    monkeypatch.setattr("vernier.models.pixel_decoder._REPLICATION_PAD_MAX_ELEMENTS", 2 * 4 * 11 * 13)
    batches = []
    hook = block.adaln_dw.register_forward_pre_hook(lambda module, args: batches.append(args[0].shape[0]))
    result = block._smooth_cond(x)
    hook.remove()
    assert batches == [2, 2, 1]
    grads = torch.autograd.grad((result * weight).sum(), parameters)
    torch.testing.assert_close(result, reference)
    for actual, expected in zip(grads, reference_grads, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("channels_last", [False, True])
def test_chunked_conditioning_upsample_matches_output_and_gradients(monkeypatch, channels_last):
    torch.manual_seed(5)
    tokens = torch.randn(5, 6, 4, dtype=torch.float64)
    if not channels_last:
        tokens = tokens.transpose(1, 2).contiguous().transpose(1, 2)
    tokens.requires_grad_()
    reference = PixelDiTBlock.upsample_cond(tokens, (2, 3), (7, 9))
    weight = torch.randn_like(reference)
    (reference_grad,) = torch.autograd.grad((reference * weight).sum(), (tokens,))
    monkeypatch.setattr("vernier.models.pixel_decoder._BILINEAR_MAX_ELEMENTS", 2 * 4 * 7 * 9)
    interpolate = torch.nn.functional.interpolate
    batches = []

    def bounded_interpolate(x, *args, **kwargs):
        assert x.shape[0] <= 2  # Simulate the native kernel's output-size limit.
        batches.append(x.shape[0])
        return interpolate(x, *args, **kwargs)

    monkeypatch.setattr("vernier.models.pixel_decoder.F.interpolate", bounded_interpolate)
    result = PixelDiTBlock.upsample_cond(tokens, (2, 3), (7, 9))
    (grad,) = torch.autograd.grad((result * weight).sum(), (tokens,))
    assert batches == [2, 2, 1]
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close(grad, reference_grad)


def test_neighbourhood_attention_is_local():
    """Dense backend: a pixel's output depends only on its k×k neighbourhood."""
    torch.manual_seed(0)
    na = NeighborhoodAttention2D(dim=8, num_heads=2, attn_kernel=3, backend="dense")
    h = w = 6
    x = torch.randn(1, h * w, 8)
    ref = na(x, (h, w))
    far = x.clone()
    far[0, 0] += 5.0  # corner pixel (0,0)
    out_far = na(far, (h, w))
    centre = 3 * w + 3  # pixel (3,3): |Δ| = 3 > 1 → untouched
    assert torch.allclose(out_far[0, centre], ref[0, centre], atol=1e-6)
    assert not torch.allclose(out_far[0, 0], ref[0, 0])
    near = x.clone()
    near[0, 2 * w + 2] += 5.0  # pixel (2,2) is a neighbour of (3,3)
    out_near = na(near, (h, w))
    assert not torch.allclose(out_near[0, centre], ref[0, centre])


def test_full_attention_when_kernel_minus_one():
    na = NeighborhoodAttention2D(dim=8, num_heads=2, attn_kernel=-1)
    x = torch.randn(1, 16, 8)
    assert na(x, (4, 4)).shape == (1, 16, 8)
    with pytest.raises(ValueError):
        NeighborhoodAttention2D(dim=8, num_heads=2, attn_kernel=4)


def _mk(cls, **extra):
    kw = dict(
        inputs={
            "xt": InputConfig([2, 1, 8, 8], [1, 1, 1]),
            "terrain": InputConfig([3, 1, 8, 8], [1, 1, 1]),
        },
        nodes={
            "p_xt": {"type": "patchify", "inputs": ["xt"], "dim": 16, "patch": [1, 2, 2]},
            "p_terrain": {"type": "patchify", "inputs": ["terrain"], "dim": 12, "patch": [1, 2, 2], "conv_type": "2d"},
        },
        streams=["p_xt", "p_terrain"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=1,
        num_heads=2,
        pos_embed_type="sincos",
        pixel_decoder={"embed_dim": 16, "depth": 1, "patch": 1, "attn_kernel": 3},
    )
    kw.update(extra)
    return cls(**kw)


def test_earthdit_with_pixel_decoder_head():
    m = _mk(EarthDiT)  # zero_init_output default True → decoder head zero too
    xt, ter = torch.randn(B, 2, 1, 8, 8), torch.randn(B, 3, 1, 8, 8)
    out = m(xt, torch.zeros(B), {}, terrain=ter)
    assert out.shape == (B, 2, 1, 8, 8)
    assert torch.count_nonzero(out) == 0
    m2 = _mk(EarthDiT, zero_init_output=False)
    out2 = m2(xt, torch.zeros(B), {}, terrain=ter)
    assert torch.count_nonzero(out2) > 0 and torch.isfinite(out2).all()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("pert", ["backbone", "pix", "both"])
def test_temporary_final_modulation_preserves_raw_xt_and_member_alignment(enabled, pert):
    model = _mk(
        FGNEarthDiT,
        zero_init_output=False,
        fgn={"rank": 3, "surface_inputs": ["terrain"], "injection": "spatial_adaln", "pert": pert},
        pixel_decoder={
            "embed_dim": 16,
            "depth": 2,
            "attn_kernel": 3,
            "na_backend": "dense",
            "activation_checkpointing": True,
            "use_final_modulation": enabled,
        },
    )
    torch.nn.init.normal_(model.final_modulations[0].linear.weight, std=0.03)
    xt, terrain = torch.randn(B, 2, 1, 8, 8), torch.randn(B, 3, 1, 8, 8)
    z, t = torch.randn(3, B, 3), torch.tensor([0.2, 0.7])
    state = model.encode_tokens(xt, t, {}, terrain=terrain)
    if pert == "pix":
        tokens = model.run_backbone(state)
        cond = state.cond
    else:
        ensemble, tokens = model._branched_backbone(state, 3, z)
        cond = ensemble.cond
    expected = tokens[0]
    if enabled:
        shift, scale = model.final_modulations[0](cond)
        expected = modulate(model.final_norms[0](expected), shift, scale)
    seen = []
    hook = model.pixel_decoder.register_forward_pre_hook(lambda _, args: seen.append(args))
    out = model(xt, t, terrain=terrain, num_members=3, z=z)
    hook.remove()
    expected_xt = xt.repeat(3, 1, 1, 1, 1) if pert == "backbone" else xt
    torch.testing.assert_close(seen[0][0], expected_xt, rtol=0, atol=0)
    torch.testing.assert_close(seen[0][1], expected, rtol=0, atol=0)
    individual = torch.cat([model(xt, t, terrain=terrain, num_members=1, z=zk[None]) for zk in z])
    torch.testing.assert_close(out, individual, rtol=1e-5, atol=1e-6)
    out.square().mean().backward()
    grad = model.final_modulations[0].linear.weight.grad
    assert (grad is not None) == enabled
    if enabled:
        assert grad.abs().sum() > 0 and torch.isfinite(grad).all()


@pytest.mark.parametrize("checkpointing", [False, True])
def test_fgn_with_pixel_decoder_head(checkpointing):
    m = _mk(
        FGNEarthDiT,
        zero_init_output=False,
        fgn={"rank": 3, "surface_inputs": ["terrain"]},
        pixel_decoder={
            "embed_dim": 16,
            "depth": 4,
            "patch": 1,
            "attn_kernel": 3,
            "activation_checkpointing": checkpointing,
        },
    )
    xt, ter = torch.randn(B, 2, 1, 8, 8), torch.randn(B, 3, 1, 8, 8)
    out = m(xt, torch.zeros(B), {}, terrain=ter, num_members=3)
    assert out.shape == (3, B, 2, 1, 8, 8)
    assert not torch.equal(out[0], out[1])
    out.square().mean().backward()
    assert m.pixel_decoder is not None
    for block in m.pixel_decoder.blocks:
        grad = block.adaln_linear().weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
