"""Q/K-only normalization selection, compatibility, and PixelDiT independence."""

import pytest
import torch

from tests.test_earthdit import _make_2stream, _make_equal_t_2stream
from tests.test_earthdit_cross import _make_cross
from tests.test_pixel_decoder import _mk
from vernier.models.earthdit import CrossAttention, JointAttention, RMSNorm
from vernier.models.fgn import FGNEarthDiT
from vernier.train import load_cfg


def _qk_norms(model):
    for attention in model.blocks.modules():
        if isinstance(attention, JointAttention):
            yield from attention.q_norms
            yield from attention.k_norms
        elif isinstance(attention, CrossAttention):
            yield attention.q_norm
            yield from attention.k_norms


@pytest.mark.parametrize("factory", [_make_2stream, _make_cross, _make_equal_t_2stream])
@pytest.mark.parametrize("norm_type,block_rms", [("rms", False), ("layer", True)])
def test_explicit_qk_type_is_independent_of_block_norm(factory, norm_type, block_rms):
    extra = {"attention_type": "divided_space_time"} if factory is _make_equal_t_2stream else {}
    model = factory(qk_norm=True, qk_norm_type=norm_type, use_rmsnorm=block_rms, **extra)
    norms = list(_qk_norms(model))
    assert norms
    expected = RMSNorm if norm_type == "rms" else torch.nn.LayerNorm
    assert all(isinstance(n, expected) for n in norms)
    if factory is _make_2stream:
        block_type = RMSNorm if block_rms else torch.nn.LayerNorm
        assert all(isinstance(n, block_type) for b in model.blocks for n in b.attn_norms)


@pytest.mark.parametrize("legacy_rms", [False, True])
def test_unspecified_type_preserves_legacy_enabled_norm(legacy_rms):
    model = _make_2stream(qk_norm=True, use_rmsnorm=legacy_rms)
    expected = RMSNorm if legacy_rms else torch.nn.LayerNorm
    assert all(isinstance(n, expected) for n in _qk_norms(model))
    explicit = _make_2stream(qk_norm=True, qk_norm_type="rms" if legacy_rms else "layer", use_rmsnorm=legacy_rms)
    explicit.load_state_dict(model.state_dict(), strict=True)


def test_default_has_no_qk_parameters():
    model = _make_2stream()
    assert all(not a.qk_norm for a in model.blocks.modules() if isinstance(a, JointAttention))
    assert not any("q_norm" in key or "k_norm" in key for key in model.state_dict())


@pytest.mark.parametrize("enabled,norm_type", [(False, "rms"), (False, "layer"), (True, "unknown")])
def test_invalid_selection_fails_early(enabled, norm_type):
    with pytest.raises(ValueError, match="qk_norm_type"):
        _make_2stream(qk_norm=enabled, qk_norm_type=norm_type)


def test_all_stream_rms_weights_receive_finite_nonzero_attention_gradients():
    model = _make_2stream(qk_norm=True, qk_norm_type="rms")
    attention = model.blocks[0].attn
    device = next(model.parameters()).device
    inputs = (torch.randn(2, 5, 32, device=device), torch.randn(2, 3, 32, device=device))
    outputs = attention(inputs)
    sum(y.square().mean() for y in outputs).backward()
    for norm in [*attention.q_norms, *attention.k_norms]:
        assert norm.weight.grad is not None
        assert torch.isfinite(norm.weight.grad).all() and norm.weight.grad.norm() > 0


@pytest.mark.parametrize("backbone_rms,decoder_rms", [(False, False), (True, False), (False, True), (True, True)])
def test_fgn_pixel_decoder_switch_is_independent(backbone_rms, decoder_rms):
    model = _mk(
        FGNEarthDiT,
        qk_norm=backbone_rms,
        qk_norm_type="rms" if backbone_rms else None,
        zero_init_output=False,
        fgn={"rank": 3, "surface_inputs": ["terrain"], "mode": "spatial", "injection": "spatial_adaln"},
        pixel_decoder={
            "embed_dim": 16,
            "depth": 1,
            "patch": 1,
            "attn_kernel": 3,
            "na_backend": "dense",
            "qk_norm": decoder_rms,
            "activation_checkpointing": True,
        },
    )
    assert all(a.qk_norm == backbone_rms for a in model.blocks.modules() if isinstance(a, JointAttention))
    decoder_type = torch.nn.RMSNorm if decoder_rms else torch.nn.Identity
    assert isinstance(model.pixel_decoder.blocks[0].attn.q_norm, decoder_type)
    y = model(torch.randn(2, 2, 1, 8, 8), torch.zeros(2), terrain=torch.randn(2, 3, 1, 8, 8), num_members=2)
    assert y.shape == (2, 2, 2, 1, 8, 8) and torch.isfinite(y).all()
    y.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

