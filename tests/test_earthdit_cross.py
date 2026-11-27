"""Tests for the cross-attention EarthDiT (conditionals_attention='cross')."""

from __future__ import annotations

import os

import pytest
import torch

from vernier.models.earthdit import EarthDiT, EarthDiTCrossBlock, InputConfig
from vernier.models.embed import (
    AdaLNEmbedder,
    FrameEmbedder,
    LatLonEmbedder,
    SolarInsolationEmbedder,
    TimeOfDayEmbedder,
    TimestepEmbedder,
)

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
B = 1
D = 32
NUM_HEADS = 2
NUM_BLOCKS = 2


def _make_cross(pos_embed_type="alibi_phys", **kw):
    """Noise (3D, T=4) + one conditioning stream (3D, T=2), cross-attention."""
    return EarthDiT(
        conditionals_attention="cross",
        inputs={
            "noise": InputConfig([2, 4, 8, 8], [1, 1, 1]),
            "cond": InputConfig([2, 2, 2, 2], [2, 2, 2]),
        },
        nodes={
            "patchify_0": {
                "type": "patchify",
                "inputs": ["noise"],
                "dim": D,
                "patch": [1, 2, 2],
            },
            "patchify_1": {
                "type": "patchify",
                "inputs": ["cond"],
                "dim": D,
                "patch": [1, 1, 1],
            },
        },
        streams=["patchify_0", "patchify_1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        pos_embed_type=pos_embed_type,
        num_blocks=NUM_BLOCKS,
        num_heads=NUM_HEADS,
        **kw,
    ).to(DEVICE)


def _fwd_cross(model):
    noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
    cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
    t = torch.randn(B, device=DEVICE)
    return model(noise, t, cond=cond)


def _make_cross_3stream(pos_embed_type="sincos", **kw):
    """Noise (dim 64) + two heterogeneous-dim conditioning streams (64, 32)."""
    return EarthDiT(
        conditionals_attention="cross",
        inputs={
            "noise": InputConfig([3, 8, 32, 32], [1, 1, 1]),
            "cond": InputConfig([2, 8, 32, 32], [1, 1, 1]),
            "lowres": InputConfig([1, 4, 16, 16], [2, 2, 2]),
        },
        nodes={
            "patchify_noise": {
                "type": "patchify",
                "inputs": ["noise"],
                "dim": 64,
                "patch": [1, 4, 4],
            },
            "patchify_cond": {
                "type": "patchify",
                "inputs": ["cond"],
                "dim": 64,
                "patch": [1, 4, 4],
            },
            "patchify_low": {
                "type": "patchify",
                "inputs": ["lowres"],
                "dim": 32,
                "patch": [1, 4, 4],
            },
        },
        streams=["patchify_noise", "patchify_cond", "patchify_low"],
        outputs=[{"stream_idx": 0, "out_channels": 3}],
        pos_embed_type=pos_embed_type,
        num_blocks=NUM_BLOCKS,
        num_heads=NUM_HEADS,
        **kw,
    ).to(DEVICE)


def _fwd_cross_3stream(model):
    noise = torch.randn(B, 3, 8, 32, 32, device=DEVICE)
    cond = torch.randn(B, 2, 8, 32, 32, device=DEVICE)
    lowres = torch.randn(B, 1, 4, 16, 16, device=DEVICE)
    t = torch.randn(B, device=DEVICE)
    return model(noise, t, cond=cond, lowres=lowres)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


class TestDispatcher:
    def test_cross_builds_cross(self):
        model = _make_cross()
        assert model.conditionals_attention == "cross"
        assert isinstance(model.blocks[0], EarthDiTCrossBlock)

    def test_default_is_joint(self):
        model = EarthDiT(
            inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1])},
            nodes={
                "p0": {
                    "type": "patchify",
                    "inputs": ["noise"],
                    "dim": D,
                    "patch": [1, 2, 2],
                }
            },
            streams=["p0"],
            outputs=[{"stream_idx": 0, "out_channels": 2}],
            pos_embed_type="sincos",
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        )
        assert model.conditionals_attention == "joint"

    def test_unknown_raises(self):
        with pytest.raises(AssertionError, match="conditionals_attention"):
            EarthDiT(
                conditionals_attention="bogus",
                inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1])},
                nodes={
                    "p0": {
                        "type": "patchify",
                        "inputs": ["noise"],
                        "dim": D,
                        "patch": [1, 2, 2],
                    }
                },
                streams=["p0"],
                outputs=[{"stream_idx": 0, "out_channels": 2}],
                num_blocks=NUM_BLOCKS,
                num_heads=NUM_HEADS,
            )


# ---------------------------------------------------------------------------
# Forward: pos-embed types, stream configs, flags
# ---------------------------------------------------------------------------


class TestCrossForward:
    @pytest.mark.parametrize("pos_embed_type", ["alibi_phys", "alibi", "sincos", "rope_3d", "rope_phys_3d"])
    def test_pos_embed_types(self, pos_embed_type):
        assert _fwd_cross(_make_cross(pos_embed_type=pos_embed_type)).shape == (
            B,
            2,
            4,
            8,
            8,
        )

    def test_3stream_different_dims(self):
        assert _fwd_cross_3stream(_make_cross_3stream()).shape == (B, 3, 8, 32, 32)

    @pytest.mark.parametrize(
        "flags",
        [
            pytest.param({"qk_norm": True}, id="qk_norm"),
            pytest.param({"use_rmsnorm": True}, id="rmsnorm"),
            pytest.param({"use_swiglu": True}, id="swiglu"),
            pytest.param({"attn_fp32": True}, id="attn_fp32"),
            pytest.param({"qkv_bias": False}, id="no_qkv_bias"),
            pytest.param({"attn_drop": 0.1}, id="attn_drop"),
            pytest.param(
                {
                    "qk_norm": True,
                    "use_rmsnorm": True,
                    "use_swiglu": True,
                    "attn_fp32": True,
                },
                id="all_flags",
            ),
        ],
    )
    def test_flag_combos(self, flags):
        assert _fwd_cross(_make_cross(**flags)).shape == (B, 2, 4, 8, 8)

    def test_forward_backward(self):
        model = _make_cross(pos_embed_type="rope_3d", qk_norm=True, use_swiglu=True)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE, requires_grad=True)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.rand(B, device=DEVICE)
        out = model(noise, t, cond=cond)
        out.pow(2).mean().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)


# ---------------------------------------------------------------------------
# Conditioning
# ---------------------------------------------------------------------------


class TestCrossConditioning:
    def test_multi_adaln_embedder(self):
        adaln = AdaLNEmbedder(
            embedder_list=[
                TimestepEmbedder(D),
                LatLonEmbedder(D, keys=["lats", "lons"]),
                SolarInsolationEmbedder(dim=D // 4, keys=("lats", "doy")),
            ],
            dim=D,
        )
        model = _make_cross(pos_embed_type="sincos", adaln_embedder=adaln)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        meta = {
            "lats": torch.rand(B, device=DEVICE) * 180 - 90,
            "lons": torch.rand(B, device=DEVICE) * 360 - 180,
            "doy": torch.rand(B, device=DEVICE) * 365,
        }
        assert model(noise, t, metadata=meta, cond=cond).shape == (B, 2, 4, 8, 8)

    def test_frame_embedder(self):
        frame_emb = FrameEmbedder(embedder_list=[TimeOfDayEmbedder(dim=D, keys="frame")])
        model = _make_cross(pos_embed_type="sincos", frame_embedder=frame_emb)
        assert _fwd_cross(model).shape == (B, 2, 4, 8, 8)


# ---------------------------------------------------------------------------
# Static 2D conditioning -> temporally-neutral cross-attention ALiBi
# ---------------------------------------------------------------------------


class TestCrossStaticALiBi:
    def _make(self):
        # noise (3D, T=3) + aef (2D static, T=1), same 2x2 spatial grid
        return EarthDiT(
            conditionals_attention="cross",
            inputs={
                "noise": InputConfig([2, 3, 8, 8], [1, 1, 1]),
                "aef": InputConfig([2, 1, 8, 8], [1, 1, 1]),
            },
            nodes={
                "p_noise": {
                    "type": "patchify",
                    "inputs": ["noise"],
                    "dim": D,
                    "patch": [1, 4, 4],
                },
                "p_aef": {
                    "type": "patchify",
                    "inputs": ["aef"],
                    "dim": D,
                    "patch": [1, 4, 4],
                    "conv_type": "2d",
                },
            },
            streams=["p_noise", "p_aef"],
            outputs=[{"stream_idx": 0, "out_channels": 2}],
            pos_embed_type="alibi_phys",
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        ).to(DEVICE)

    def test_static_flag(self):
        model = self._make()
        assert model.stream_infos[0].static is False
        assert model.stream_infos[1].static is True

    def test_cross_bias_temporally_neutral(self):
        model = self._make()
        # self bias: (1,H,12,12) over noise; cross bias: (1,H,12,4) noise->aef
        cb = model.cross_attn_bias
        assert tuple(cb.shape) == (1, NUM_HEADS, 12, 4)
        # noise token idx = t*4 + h*2 + w; aef key col 0 = (h0,w0)
        noise_t0 = 0  # t=0,h=0,w=0
        noise_t1 = 4  # t=1,h=0,w=0
        # aef is static -> same spatial, neutral temporal -> equal bias to both frames
        assert torch.allclose(cb[0, :, noise_t0, 0], cb[0, :, noise_t1, 0])
        # self-attn keeps real temporal distance between noise frames at same (y,x)
        sb = model.self_attn_bias
        assert (sb[0, :, noise_t0, noise_t1] < 0).all()

    def test_forward(self):
        model = self._make()
        noise = torch.randn(B, 2, 3, 8, 8, device=DEVICE)
        aef = torch.randn(B, 2, 1, 8, 8, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        assert model(noise, t, aef=aef).shape == (B, 2, 3, 8, 8)


# ---------------------------------------------------------------------------
# HRRR config with conditionals_attention overridden to "cross"
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# JiT-style bottleneck patch-embed (applies to both joint and cross)
# ---------------------------------------------------------------------------


class TestBottleneck:
    @pytest.mark.parametrize("mode", ["joint", "cross"])
    def test_two_stage_patchify_and_forward(self, mode):
        import torch.nn as nn

        model = EarthDiT(
            conditionals_attention=mode,
            inputs={
                "noise": InputConfig([2, 4, 8, 8], [1, 1, 1]),
                "cond": InputConfig([2, 2, 2, 2], [2, 2, 2]),
            },
            nodes={
                "patchify_0": {
                    "type": "patchify",
                    "inputs": ["noise"],
                    "dim": D,
                    "patch": [1, 2, 2],
                },
                "patchify_1": {
                    "type": "patchify",
                    "inputs": ["cond"],
                    "dim": D,
                    "patch": [1, 1, 1],
                },
            },
            streams=["patchify_0", "patchify_1"],
            outputs=[{"stream_idx": 0, "out_channels": 2}],
            pos_embed_type="sincos",
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
            bottleneck_dim=16,
        ).to(DEVICE)

        # patchify becomes a 2-stage bottleneck (patchify conv -> 1x1 conv)
        patch_mod = model.node_modules["patchify_0"]
        assert isinstance(patch_mod, nn.Sequential)
        assert len(patch_mod) == 2

        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE, requires_grad=True)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.rand(B, device=DEVICE)
        out = model(noise, t, cond=cond)
        assert out.shape == (B, 2, 4, 8, 8)

        out.pow(2).mean().backward()
        stage0, stage1 = patch_mod[0], patch_mod[1]
        assert stage0.weight.grad is not None and stage1.weight.grad is not None

    def test_default_is_single_conv(self):
        import torch.nn as nn

        model = _make_cross(pos_embed_type="sincos")  # no bottleneck_dim
        assert not isinstance(model.node_modules["patchify_0"], nn.Sequential)


# ---------------------------------------------------------------------------
# Space-time (divided) noise self-attention in the cross path
# ---------------------------------------------------------------------------


class TestCrossDividedSpaceTime:
    @pytest.mark.parametrize("pos_embed_type", ["alibi_phys", "alibi", "sincos", "rope_2d1d", "rope_phys2d_1d"])
    def test_forward(self, pos_embed_type):
        model = _make_cross(pos_embed_type=pos_embed_type, attention_type="divided_space_time")
        assert _fwd_cross(model).shape == (B, 2, 4, 8, 8)

    def test_self_attn_class_switches(self):
        from vernier.models.earthdit import (
            CrossAttention,
            JointAttention,
            SpaceTimeJointAttention,
        )

        m_div = _make_cross(attention_type="divided_space_time")
        m_joint = _make_cross(attention_type="joint_space_time")
        # attention_type affects only the noise self-attention
        assert isinstance(m_div.blocks[0].self_attn, SpaceTimeJointAttention)
        assert isinstance(m_joint.blocks[0].self_attn, JointAttention)
        # cross-attention is unaffected
        assert isinstance(m_div.blocks[0].cross_attn, CrossAttention)
        assert isinstance(m_joint.blocks[0].cross_attn, CrossAttention)

    def test_3stream_divided(self):
        model = _make_cross_3stream(pos_embed_type="alibi_phys", attention_type="divided_space_time")
        assert _fwd_cross_3stream(model).shape == (B, 3, 8, 32, 32)

    def test_forward_backward(self):
        model = _make_cross(
            pos_embed_type="rope_2d1d",
            attention_type="divided_space_time",
            qk_norm=True,
            use_swiglu=True,
        )
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE, requires_grad=True)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.rand(B, device=DEVICE)
        model(noise, t, cond=cond).pow(2).mean().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
