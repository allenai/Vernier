"""Tests for the single-file EarthDiT. Tiny model, all configs of importance."""

from __future__ import annotations

import pytest
import torch

from vernier.models.earthdit import EarthDiT, InputConfig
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


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------


def _make_2stream(pos_embed_type="alibi_phys", **kw):
    """Two equal-dim streams, unequal T (4 vs 2) and unequal spatial res."""
    return EarthDiT(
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


def _fwd_2stream(model):
    noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
    cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
    t = torch.randn(B, device=DEVICE)
    return model(noise, t, cond=cond)


def _make_equal_t_2stream(pos_embed_type="sincos", **kw):
    """Two equal-dim, equal-T streams (required by divided_space_time)."""
    return EarthDiT(
        inputs={
            "noise": InputConfig([2, 4, 8, 8], [1, 1, 1]),
            "cond": InputConfig([2, 4, 4, 4], [1, 1, 1]),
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
                "patch": [1, 2, 2],
            },
        },
        streams=["patchify_0", "patchify_1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        pos_embed_type=pos_embed_type,
        num_blocks=NUM_BLOCKS,
        num_heads=NUM_HEADS,
        **kw,
    ).to(DEVICE)


def _make_3stream_diff_dims(pos_embed_type="sincos", **kw):
    """Three streams with heterogeneous dims (64/64/32) — joint attention only."""
    return EarthDiT(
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


def _fwd_3stream(model):
    noise = torch.randn(B, 3, 8, 32, 32, device=DEVICE)
    cond = torch.randn(B, 2, 8, 32, 32, device=DEVICE)
    lowres = torch.randn(B, 1, 4, 16, 16, device=DEVICE)
    t = torch.randn(B, device=DEVICE)
    return model(noise, t, cond=cond, lowres=lowres)


# ---------------------------------------------------------------------------
# Positional embeddings
# ---------------------------------------------------------------------------


class TestPositionalEmbeddings:
    @pytest.mark.parametrize("pos_embed_type", ["alibi_phys", "alibi", "sincos", "rope_3d", "rope_phys_3d"])
    def test_pos_embed_types(self, pos_embed_type):
        out = _fwd_2stream(_make_2stream(pos_embed_type=pos_embed_type))
        assert out.shape == (B, 2, 4, 8, 8)


# ---------------------------------------------------------------------------
# Attention modes
# ---------------------------------------------------------------------------


class TestAttentionModes:
    def test_joint_space_time(self):
        out = _fwd_2stream(_make_2stream(attention_type="joint_space_time"))
        assert out.shape == (B, 2, 4, 8, 8)

    @pytest.mark.parametrize("pos_embed_type", ["sincos", "rope_2d1d", "rope_phys2d_1d", "alibi_phys"])
    def test_divided_space_time_equal_t(self, pos_embed_type):
        model = _make_equal_t_2stream(pos_embed_type, attention_type="divided_space_time")
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 4, 4, 4, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        out = model(noise, t, cond=cond)
        assert out.shape == (B, 2, 4, 8, 8)

    def test_divided_space_time_rejects_unequal_t(self):
        # joint conditionals + divided attention with unequal temporal token depth
        # is impossible — caught at BUILD time (not at the first forward).
        with pytest.raises(ValueError, match="equal temporal token depth"):
            _make_2stream(pos_embed_type="sincos", attention_type="divided_space_time")


# ---------------------------------------------------------------------------
# Stream configurations
# ---------------------------------------------------------------------------


class TestStreamConfigs:
    def test_single_stream(self):
        model = EarthDiT(
            inputs={"noise": InputConfig([3, 8, 32, 32], [1, 1, 1])},
            nodes={
                "p0": {
                    "type": "patchify",
                    "inputs": ["noise"],
                    "dim": 64,
                    "patch": [1, 4, 4],
                }
            },
            streams=["p0"],
            outputs=[{"stream_idx": 0, "out_channels": 3}],
            pos_embed_type="sincos",
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        ).to(DEVICE)
        noise = torch.randn(B, 3, 8, 32, 32, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        assert model(noise, t).shape == (B, 3, 8, 32, 32)

    def test_2stream_equal_dim(self):
        assert _fwd_2stream(_make_2stream()).shape == (B, 2, 4, 8, 8)

    def test_3stream_different_dims(self):
        assert _fwd_3stream(_make_3stream_diff_dims()).shape == (B, 3, 8, 32, 32)

    def test_mlp_fusion(self):
        model = EarthDiT(
            inputs={
                "noise": InputConfig([3, 8, 32, 32], [1, 1, 1]),
                "cond": InputConfig([2, 8, 32, 32], [1, 1, 1]),
                "lowres": InputConfig([1, 4, 16, 16], [2, 2, 2]),
            },
            nodes={
                "patchify_0": {
                    "type": "patchify",
                    "inputs": ["noise"],
                    "dim": 64,
                    "patch": [1, 4, 4],
                },
                "patchify_1": {
                    "type": "patchify",
                    "inputs": ["cond"],
                    "dim": 64,
                    "patch": [1, 4, 4],
                },
                "patchify_2": {
                    "type": "patchify",
                    "inputs": ["lowres"],
                    "dim": 32,
                    "patch": [1, 4, 4],
                },
                "mlp_0": {
                    "type": "mlp",
                    "inputs": ["patchify_0", "patchify_1"],
                    "dim": 96,
                },
            },
            streams=["mlp_0", "patchify_2"],
            outputs=[{"stream_idx": 0, "out_channels": 3}],
            pos_embed_type="sincos",
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        ).to(DEVICE)
        assert _fwd_3stream(model).shape == (B, 3, 8, 32, 32)

    def test_concat_patchify(self):
        model = EarthDiT(
            inputs={
                "noise": InputConfig([3, 8, 32, 32], [1, 1, 1]),
                "cond": InputConfig([2, 8, 32, 32], [1, 1, 1]),
            },
            nodes={
                "patchify_0": {
                    "type": "patchify",
                    "inputs": ["noise", "cond"],
                    "dim": 128,
                    "patch": [1, 4, 4],
                }
            },
            streams=["patchify_0"],
            outputs=[{"stream_idx": 0, "out_channels": 3}],
            pos_embed_type="sincos",
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        ).to(DEVICE)
        noise = torch.randn(B, 3, 8, 32, 32, device=DEVICE)
        cond = torch.randn(B, 2, 8, 32, 32, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        assert model(noise, t, cond=cond).shape == (B, 3, 8, 32, 32)


# ---------------------------------------------------------------------------
# No time dimension (T=1, conv_type='2d')
# ---------------------------------------------------------------------------


class TestNoTimeDimension:
    def _make_2d_2stream(self, pos_embed_type="sincos", **kw):
        return EarthDiT(
            inputs={
                "noise": InputConfig([2, 1, 16, 16], [1, 1, 1]),
                "cond": InputConfig([2, 1, 8, 8], [1, 2, 2]),
            },
            nodes={
                "patchify_0": {
                    "type": "patchify",
                    "inputs": ["noise"],
                    "dim": D,
                    "patch": [1, 4, 4],
                    "conv_type": "2d",
                },
                "patchify_1": {
                    "type": "patchify",
                    "inputs": ["cond"],
                    "dim": D,
                    "patch": [1, 2, 2],
                    "conv_type": "2d",
                },
            },
            streams=["patchify_0", "patchify_1"],
            outputs=[{"stream_idx": 0, "out_channels": 2, "conv_type": "2d"}],
            pos_embed_type=pos_embed_type,
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
            **kw,
        ).to(DEVICE)

    @pytest.mark.parametrize("pos_embed_type", ["alibi_phys", "alibi", "sincos", "rope_3d", "rope_phys_3d"])
    def test_2stream_2d(self, pos_embed_type):
        model = self._make_2d_2stream(pos_embed_type)
        noise = torch.randn(B, 2, 1, 16, 16, device=DEVICE)
        cond = torch.randn(B, 2, 1, 8, 8, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        assert model(noise, t, cond=cond).shape == (B, 2, 1, 16, 16)

    def test_single_stream_2d(self):
        model = EarthDiT(
            inputs={"noise": InputConfig([3, 1, 16, 16], [1, 1, 1])},
            nodes={
                "p0": {
                    "type": "patchify",
                    "inputs": ["noise"],
                    "dim": D,
                    "patch": [1, 4, 4],
                    "conv_type": "2d",
                }
            },
            streams=["p0"],
            outputs=[{"stream_idx": 0, "out_channels": 3, "conv_type": "2d"}],
            pos_embed_type="sincos",
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        ).to(DEVICE)
        noise = torch.randn(B, 3, 1, 16, 16, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        assert model(noise, t).shape == (B, 3, 1, 16, 16)

    def test_divided_space_time_t1(self):
        """divided_space_time with T=1 is trivially equal-T."""
        model = self._make_2d_2stream("sincos", attention_type="divided_space_time")
        noise = torch.randn(B, 2, 1, 16, 16, device=DEVICE)
        cond = torch.randn(B, 2, 1, 8, 8, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        assert model(noise, t, cond=cond).shape == (B, 2, 1, 16, 16)


# ---------------------------------------------------------------------------
# Flags (qk_norm / rmsnorm / swiglu / attn_fp32)
# ---------------------------------------------------------------------------


class TestFlags:
    @pytest.mark.parametrize(
        "flags",
        [
            pytest.param({"qk_norm": True}, id="qk_norm"),
            pytest.param({"use_rmsnorm": True}, id="rmsnorm"),
            pytest.param({"use_swiglu": True}, id="swiglu"),
            pytest.param({"attn_fp32": True}, id="attn_fp32"),
            pytest.param({"qkv_bias": False}, id="no_qkv_bias"),
            pytest.param({"attn_drop": 0.1}, id="attn_drop"),
            pytest.param({"qk_norm": True, "use_rmsnorm": True}, id="qk_norm+rmsnorm"),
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
        assert _fwd_2stream(_make_2stream(**flags)).shape == (B, 2, 4, 8, 8)

    @pytest.mark.parametrize("pos_embed_type", ["alibi_phys", "sincos", "rope_3d", "rope_phys_3d"])
    def test_all_flags_with_pos_embed(self, pos_embed_type):
        flags = {
            "qk_norm": True,
            "use_rmsnorm": True,
            "use_swiglu": True,
            "attn_fp32": True,
        }
        assert _fwd_2stream(_make_2stream(pos_embed_type=pos_embed_type, **flags)).shape == (B, 2, 4, 8, 8)

    def test_flags_3stream_diff_dims(self):
        model = _make_3stream_diff_dims(use_rmsnorm=True, use_swiglu=True, qk_norm=True)
        assert _fwd_3stream(model).shape == (B, 3, 8, 32, 32)

    def test_flags_divided_space_time(self):
        model = _make_equal_t_2stream(
            "sincos",
            attention_type="divided_space_time",
            use_rmsnorm=True,
            use_swiglu=True,
            qk_norm=True,
        )
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 4, 4, 4, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        assert model(noise, t, cond=cond).shape == (B, 2, 4, 8, 8)


# ---------------------------------------------------------------------------
# Conditioning (multi AdaLN embedder + frame embedder)
# ---------------------------------------------------------------------------


class TestAdaLNZeroInit:
    """JiT-style adaLN-Zero: blocks identity AND output exactly zero at init
    (zero-init final modulation + unpatchify head), gradients still flowing."""

    def test_output_exactly_zero_at_init_joint(self):
        out = _fwd_2stream(_make_2stream())
        assert torch.equal(out, torch.zeros_like(out))

    def test_output_exactly_zero_at_init_cross(self):
        model = _make_2stream(conditionals_attention="cross")
        out = _fwd_2stream(model)
        assert torch.equal(out, torch.zeros_like(out))

    def test_zero_init_output_flag_opt_out(self):
        """zero_init_output=False keeps the head's default init -> non-zero init output
        (blocks are still gated shut; only the head differs)."""
        model = _make_2stream(zero_init_output=False)
        out = _fwd_2stream(model)
        assert not torch.equal(out, torch.zeros_like(out))

    def test_head_and_blocks_receive_gradients(self):
        # At init only the zero-init head itself gets gradient (everything upstream is
        # cut off by the zero head weights — the DiT/JiT "fade-in"). Once the head is
        # non-zero, gradient reaches the final modulation too.
        model = _make_2stream()
        out = _fwd_2stream(model)
        out.sum().backward()
        head = model.unpatchify_modules[0]
        assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0
        model.zero_grad()
        torch.nn.init.normal_(model.unpatchify_modules[0].weight, std=0.02)
        out = _fwd_2stream(model)
        out.sum().backward()
        final_mod = model.final_modulations[0]
        assert final_mod.linear.weight.grad is not None and final_mod.linear.weight.grad.abs().sum() > 0

    def test_final_modulation_conditions_output(self):
        """Once the final modulation + head are non-zero, the output must respond to the
        diffusion timestep through the FINAL norm alone (blocks still gated shut)."""
        torch.manual_seed(0)
        model = _make_2stream()
        torch.nn.init.normal_(model.unpatchify_modules[0].weight, std=0.02)
        torch.nn.init.normal_(model.final_modulations[0].linear.weight, std=0.02)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        out_a = model(noise, torch.zeros(B, device=DEVICE), cond=cond)
        out_b = model(noise, torch.ones(B, device=DEVICE), cond=cond)
        assert not torch.allclose(out_a, out_b, atol=1e-6)


class TestConditioning:
    def test_multi_adaln_embedder(self):
        adaln = AdaLNEmbedder(
            embedder_list=[
                TimestepEmbedder(D),
                LatLonEmbedder(D, keys=["lats", "lons"]),
                SolarInsolationEmbedder(dim=D // 4, keys=("lats", "doy")),
            ],
            dim=D,
        )
        model = _make_2stream(pos_embed_type="sincos", adaln_embedder=adaln)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        metadata = {
            "lats": torch.rand(B, device=DEVICE) * 180 - 90,
            "lons": torch.rand(B, device=DEVICE) * 360 - 180,
            "doy": torch.rand(B, device=DEVICE) * 365,
        }
        out = model(noise, t, metadata=metadata, cond=cond)
        assert out.shape == (B, 2, 4, 8, 8)

    def test_frame_embedder(self):
        frame_emb = FrameEmbedder(embedder_list=[TimeOfDayEmbedder(dim=D, keys="frame")])
        model = _make_2stream(pos_embed_type="sincos", frame_embedder=frame_emb)
        out = _fwd_2stream(model)
        assert out.shape == (B, 2, 4, 8, 8)


# ---------------------------------------------------------------------------
# Token masking in SDPA (joint_space_time)
# ---------------------------------------------------------------------------


class TestTokenMasking:
    def _stream_token_counts(self, model):
        return [s.num_tokens for s in model.stream_infos]

    def test_token_masks_run(self):
        """Per-stream boolean keep-masks flow into SDPA and produce valid output."""
        model = _make_2stream(pos_embed_type="sincos")
        n0, n1 = self._stream_token_counts(model)
        masks = (
            torch.ones(B, n0, dtype=torch.bool, device=DEVICE),
            torch.ones(B, n1, dtype=torch.bool, device=DEVICE),
        )
        masks[1][:, n1 // 2 :] = False  # mask out half of stream 1's tokens as keys
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        out = model(noise, t, token_masks=masks, cond=cond)
        assert out.shape == (B, 2, 4, 8, 8)

    def test_token_masks_change_output(self):
        """Masking keys actually changes the attention result (not a no-op).

        Tested directly on JointAttention: the block's zero-init AdaLN gate
        would otherwise null out the attention contribution at init.
        """
        from vernier.models.earthdit import JointAttention

        torch.manual_seed(0)
        attn = JointAttention((D, D), heads=NUM_HEADS).eval().to(DEVICE)
        x0 = torch.randn(B, 6, D, device=DEVICE)
        x1 = torch.randn(B, 5, D, device=DEVICE)
        full = (
            torch.ones(B, 6, dtype=torch.bool, device=DEVICE),
            torch.ones(B, 5, dtype=torch.bool, device=DEVICE),
        )
        partial = (full[0], full[1].clone())
        partial[1][:, 2:] = False  # mask out stream-1 keys
        with torch.no_grad():
            out_full = attn((x0, x1), masks=full)
            out_partial = attn((x0, x1), masks=partial)
        # masking some keys changes the attention distribution for both streams
        assert not torch.allclose(out_full[0], out_partial[0])

    def test_token_masks_combine_with_alibi(self):
        """Masks coexist with an ALiBi bias (not mutually exclusive with bias)."""
        model = _make_2stream(pos_embed_type="alibi_phys")
        n0, n1 = self._stream_token_counts(model)
        masks = (None, torch.ones(B, n1, dtype=torch.bool, device=DEVICE))
        masks[1][:, :1] = False
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        out = model(noise, t, token_masks=masks, cond=cond)
        assert out.shape == (B, 2, 4, 8, 8)

    def test_token_masks_rejected_for_divided(self):
        model = _make_equal_t_2stream("sincos", attention_type="divided_space_time")
        n0, n1 = self._stream_token_counts(model)
        masks = (
            torch.ones(B, n0, dtype=torch.bool, device=DEVICE),
            torch.ones(B, n1, dtype=torch.bool, device=DEVICE),
        )
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 4, 4, 4, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        with pytest.raises(ValueError, match="not supported with divided"):
            model(noise, t, token_masks=masks, cond=cond)


# ---------------------------------------------------------------------------
# Static 2D streams (conv_type='2d') and temporally-neutral ALiBi
# ---------------------------------------------------------------------------


def _make_static_plus_3d(pos_embed_type="alibi_phys", noise_t=3, **kw):
    """A 3D stream (noise, T=noise_t) + a static 2D stream (aef, T=1), same grid."""
    return EarthDiT(
        inputs={
            "noise": InputConfig([2, noise_t, 8, 8], [1, 1, 1]),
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
        pos_embed_type=pos_embed_type,
        num_blocks=NUM_BLOCKS,
        num_heads=NUM_HEADS,
        **kw,
    ).to(DEVICE)


class TestStatic2DStream:
    def test_static_flag_from_conv_type(self):
        model = _make_static_plus_3d()
        assert model.stream_infos[0].static is False  # noise, conv 3d
        assert model.stream_infos[1].static is True  # aef, conv 2d

    def test_alibi_temporally_neutral_for_static(self):
        """A static stream's tokens are equidistant in time from every frame."""
        model = _make_static_plus_3d(pos_embed_type="alibi_phys", noise_t=3)
        bias = model.attn_bias  # (1, H, N, N); N = 12 noise + 4 aef
        # token order: noise idx = t*4 + h*2 + w (t in 0..2); aef starts at 12
        aef_h0w0 = 12
        noise_t0_h0w0 = 0  # t=0,h=0,w=0
        noise_t1_h0w0 = 4  # t=1,h=0,w=0
        # aef <-> the two noise frames at the SAME (y,x): temporal dist neutralized,
        # spatial dist zero -> both biases equal (and ~0).
        assert torch.allclose(bias[0, :, aef_h0w0, noise_t0_h0w0], bias[0, :, aef_h0w0, noise_t1_h0w0])
        assert torch.allclose(
            bias[0, :, aef_h0w0, noise_t0_h0w0],
            torch.zeros_like(bias[0, :, aef_h0w0, noise_t0_h0w0]),
            atol=1e-5,
        )
        # sanity: a real 3D pair across frames keeps a nonzero (negative) temporal bias
        assert (bias[0, :, noise_t0_h0w0, noise_t1_h0w0] < 0).all()

    def test_static_stream_forward(self):
        model = _make_static_plus_3d(noise_t=3)
        noise = torch.randn(B, 2, 3, 8, 8, device=DEVICE)
        aef = torch.randn(B, 2, 1, 8, 8, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        out = model(noise, t, aef=aef)
        assert out.shape == (B, 2, 3, 8, 8)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrors:
    def test_dim_not_divisible_by_heads(self):
        with pytest.raises(AssertionError, match="divisible"):
            EarthDiT(
                inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1])},
                nodes={
                    "p0": {
                        "type": "patchify",
                        "inputs": ["noise"],
                        "dim": 30,
                        "patch": [1, 2, 2],
                    }
                },
                streams=["p0"],
                outputs=[{"stream_idx": 0, "out_channels": 2}],
                pos_embed_type="sincos",
                num_blocks=NUM_BLOCKS,
                num_heads=4,  # 30 % 4 != 0 -> must raise
            )

    def test_invalid_pos_embed_type(self):
        with pytest.raises(AssertionError):
            _make_2stream(pos_embed_type="bogus")

    def test_invalid_attention_type(self):
        with pytest.raises(AssertionError):
            _make_2stream(attention_type="bogus")

    def test_missing_input_raises(self):
        model = _make_2stream(pos_embed_type="sincos")
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        with pytest.raises(ValueError, match="was not provided"):
            model(noise, t)  # missing 'cond'

    def test_cycle_in_graph_raises(self):
        with pytest.raises(ValueError, match="Cycle"):
            EarthDiT(
                inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1])},
                nodes={
                    "a": {"type": "mlp", "inputs": ["b"], "dim": D},
                    "b": {"type": "mlp", "inputs": ["a"], "dim": D},
                },
                streams=["a"],
                outputs=[{"stream_idx": 0, "out_channels": 2}],
                num_blocks=NUM_BLOCKS,
                num_heads=NUM_HEADS,
            )


# ---------------------------------------------------------------------------
# Batched-ensemble equivalence (the val CRPS path packs all members into ONE
# euler_sample by tiling cond + stacking per-member noise — only valid if the
# model is batch-independent across the batch dim).


def test_euler_sample_batch_independence():
    """Member m of a tiled euler_sample (cond repeated E times, per-member noise
    concatenated, then sliced by member-major blocks) must equal an isolated
    single-member sample. This is the invariant the batched val ensemble relies on."""
    from vernier.sample import euler_sample

    torch.manual_seed(0)
    model = _make_2stream().eval()
    E, nfe = 3, 4
    cond = torch.randn(1, 2, 2, 2, 2, device=DEVICE)
    noises = [torch.randn(1, 2, 4, 8, 8, device=DEVICE) for _ in range(E)]
    singles = [
        euler_sample(model, {"noise": n}, cond_streams={"cond": cond}, nfe=nfe, progress=False)["noise"] for n in noises
    ]
    batched = euler_sample(
        model,
        {"noise": torch.cat(noises, 0)},
        cond_streams={"cond": cond.repeat(E, 1, 1, 1, 1)},
        nfe=nfe,
        progress=False,
    )["noise"]
    for m in range(E):
        assert torch.allclose(batched[m : m + 1], singles[m], atol=1e-5), f"member {m} differs when batched"


class TestConvDecodeChannels:
    """conv_decoder.channels: listed channels come from a token-only shallow conv decoder —
    same output shape, exactly zero at init, gradient reaches the tokens, and a single
    token's footprint on that channel spans MORE than its own patch (neighbours mix)."""

    def test_shape_and_zero_init(self):
        model = _make_2stream(conv_decoder={"channels": [1]})
        out = _fwd_2stream(model)
        assert out.shape == (B, 2, 4, 8, 8)
        assert torch.equal(out, torch.zeros_like(out))

    def test_footprint_wider_than_patch_and_grad_flows(self):
        torch.manual_seed(0)
        model = _make_2stream(conv_decoder={"channels": [1]}, zero_init_output=False)
        dec = model.conv_decoders[0]
        with torch.no_grad():
            nn_init = torch.nn.init
            nn_init.normal_(dec.out.weight, std=1.0)
        tok = torch.zeros(1, dec.proj.in_channels, 1, 4, 4, device=DEVICE, requires_grad=True)
        with torch.no_grad():
            tok[0, :, 0, 1, 1] = 1.0
        base = dec(torch.zeros_like(tok))
        fp = (dec(tok) - base)[0, 0, 0].abs() > 1e-9
        assert fp.shape == (8, 8)
        assert int(fp.sum()) > 2 * 2  # strictly wider than the 2x2 patch this token owns
        dec(tok).sum().backward()
        assert tok.grad is not None and torch.isfinite(tok.grad).all()

    def test_other_channels_untouched(self):
        torch.manual_seed(0)
        a = _make_2stream(zero_init_output=False)
        # the conv decoder's own zero_init_output overrides the model's (a subset channel
        # starts at exactly zero while the unpatchify channels keep their live init)
        b = _make_2stream(conv_decoder={"channels": [1], "zero_init_output": True}, zero_init_output=False)
        b.load_state_dict(a.state_dict(), strict=False)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        oa, ob = a(noise, t, cond=cond), b(noise, t, cond=cond)
        assert torch.allclose(oa[:, 0], ob[:, 0], atol=1e-5)  # channel 0 still from the standard head
        assert torch.equal(ob[:, 1], torch.zeros_like(ob[:, 1]))  # channel 1 from the zero-init conv decoder


class TestConvDecodeSkip:
    """conv_decoder.skip_inputs: the conv decoder re-reads raw inputs at full resolution. Still zero at
    init; with live output weights the skip input CHANGES the decoded channel and receives a
    gradient; a static (T=1) skip broadcasts over the frames; other channels are untouched."""

    def test_shape_and_zero_init(self):
        model = _make_2stream(conv_decoder={"channels": [1], "skip_inputs": ["cond"]})
        assert model.conv_decoders[0].skip_ch == 2
        out = _fwd_2stream(model)
        assert out.shape == (B, 2, 4, 8, 8)
        assert torch.equal(out, torch.zeros_like(out))

    def test_skip_changes_output_and_gets_grad(self):
        torch.manual_seed(0)
        model = _make_2stream(conv_decoder={"channels": [1], "skip_inputs": ["cond"]}, zero_init_output=False)
        with torch.no_grad():
            torch.nn.init.normal_(model.conv_decoders[0].out.weight, std=1.0)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        c1 = torch.randn(B, 2, 2, 2, 2, device=DEVICE, requires_grad=True)
        c2 = c1.detach() + 1.0
        o1, o2 = model(noise, t, cond=c1), model(noise, t, cond=c2)
        assert not torch.allclose(o1[:, 1], o2[:, 1])  # the skip input reaches the conv-decoded channel
        o1[:, 1].sum().backward()
        assert c1.grad is not None and torch.isfinite(c1.grad).all() and c1.grad.abs().sum() > 0

    def test_static_skip_broadcasts_over_frames(self):
        from vernier.models.earthdit import ConvTokenDecoder

        dec = ConvTokenDecoder(dim=D, out_ch=1, patch=2, hidden=8, skip_ch=3).to(DEVICE)
        tok = torch.randn(B, D, 4, 4, 4, device=DEVICE)
        skip = torch.randn(B, 3, 1, 8, 8, device=DEVICE)  # static field, T=1, already at output res
        out = dec(tok, skip)
        assert out.shape == (B, 1, 4, 8, 8)
        with torch.no_grad():
            torch.nn.init.normal_(dec.out.weight, std=1.0)
        assert not torch.allclose(dec(tok, skip), dec(tok, skip * 0))

    def test_requires_known_input_and_valid_channels(self):
        with pytest.raises(ValueError, match="not enabled model inputs"):
            _make_2stream(conv_decoder={"channels": [1], "skip_inputs": ["nope"]})
        with pytest.raises(ValueError, match="distinct indices"):
            _make_2stream(conv_decoder={"channels": [2]})
        # every channel listed == the all-channel decoder: the bypassed unpatchify is frozen
        full = _make_2stream(conv_decoder={"channels": [0, 1], "skip_inputs": ["cond"]})
        assert full.conv_decode_channels is None and full.conv_decoders[0].out.out_channels == 2
        assert not any(p.requires_grad for p in full.unpatchify_modules[0].parameters())
        sub_ = _make_2stream(conv_decoder={"channels": [1]})
        assert all(p.requires_grad for p in sub_.unpatchify_modules[0].parameters())

    def test_dynamic_skip_frames_nearest(self):
        from vernier.models.earthdit import ConvTokenDecoder, align_frames

        x = torch.arange(2.0).view(1, 1, 2, 1, 1)
        assert align_frames(x, 4).flatten().tolist() == [0.0, 0.0, 1.0, 1.0]  # nearest frame
        assert align_frames(x[:, :, :1], 3).shape == (1, 1, 3, 1, 1)  # static broadcasts
        dec = ConvTokenDecoder(dim=D, out_ch=1, patch=2, hidden=8, skip_ch=3, skip_mode="film").to(DEVICE)
        tok = torch.randn(B, D, 3, 4, 4, device=DEVICE)
        for ts in (1, 3, 2):  # static, same grid, other grid (nearest-frame resample)
            assert dec(tok, torch.randn(B, 3, ts, 8, 8, device=DEVICE)).shape == (B, 1, 3, 8, 8)

    def test_skip_inputs_with_different_frame_counts(self):
        from vernier.models.earthdit import ConvTokenDecoder

        # noise (T=4) and dyn (T=2) as skips: both > 1 and unequal -> each goes to the token grid
        torch.manual_seed(0)
        model = EarthDiT(
            inputs={
                "noise": InputConfig([2, 4, 8, 8], [1, 1, 1]),
                "cond": InputConfig([2, 2, 2, 2], [2, 2, 2]),
                "dyn": InputConfig([1, 2, 8, 8], [1, 1, 1]),
            },
            nodes={
                "patchify_0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
                "patchify_1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 1, 1]},
                "patchify_2": {"type": "patchify", "inputs": ["dyn"], "dim": D, "patch": [1, 2, 2]},
            },
            streams=["patchify_0", "patchify_1", "patchify_2"],
            outputs=[{"stream_idx": 0, "out_channels": 2}],
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
            conv_decoder={"channels": [1], "skip_inputs": ["dyn", "noise"]},
            zero_init_output=False,
        ).to(DEVICE)
        dec = model.conv_decoders[0]
        assert isinstance(dec, ConvTokenDecoder) and dec.skip_ch == 3
        with torch.no_grad():
            torch.nn.init.normal_(dec.out.weight, std=1.0)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        dyn = torch.randn(B, 1, 2, 8, 8, device=DEVICE)
        out = model(noise, torch.randn(B, device=DEVICE), cond=cond, dyn=dyn)
        assert out.shape == (B, 2, 4, 8, 8) and torch.isfinite(out).all()

    def test_skip_inputs_with_different_spatial_sizes(self):
        """cond (2x2 px, T=2) and noise (8x8 px, T=4) as skips: each part is resized to the
        output size before the channel concat, and the result matches resizing cond by hand."""
        import torch.nn.functional as F

        torch.manual_seed(0)
        model = _make_2stream(conv_decoder={"channels": [1], "skip_inputs": ["cond", "noise"]}, zero_init_output=False)
        dec = model.conv_decoders[0]
        with torch.no_grad():
            torch.nn.init.normal_(dec.out.weight, std=1.0)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        out = model(noise, t, cond=cond)
        assert out.shape == (B, 2, 4, 8, 8) and torch.isfinite(out).all()
        seen: list[torch.Tensor] = []
        hook = dec.register_forward_pre_hook(lambda _m, args: seen.append(args[1]))
        model(noise, t, cond=cond)
        hook.remove()
        from vernier.models.earthdit import align_frames

        c = align_frames(cond, 4).reshape(B, 2 * 4, 2, 2)
        want = F.interpolate(c, size=(8, 8), mode="bilinear", align_corners=False).reshape(B, 2, 4, 8, 8)
        assert torch.allclose(seen[0][:, :2], want) and torch.equal(seen[0][:, 2:], noise)


class TestConvDecodeSkipFilm:
    """conv_decoder.skip_mode='film': the skip predicts a per-pixel scale and shift. Zero-init makes
    gamma == 1 / beta == 0, so the FiLM decoder equals the token-only decoder at step 0 even with a
    live output layer; once the gamma head is perturbed the skip changes the output and gets a grad."""

    def test_identity_at_init_then_modulates(self):
        from vernier.models.earthdit import ConvTokenDecoder

        torch.manual_seed(0)
        plain = ConvTokenDecoder(dim=D, out_ch=2, patch=2, hidden=8).to(DEVICE)
        film = ConvTokenDecoder(dim=D, out_ch=2, patch=2, hidden=8, skip_ch=3, skip_mode="film").to(DEVICE)
        film.load_state_dict(plain.state_dict(), strict=False)  # shared trunk + out, film heads stay zero
        with torch.no_grad():
            for m in (plain.out, film.out):
                torch.nn.init.normal_(m.weight, std=1.0)
            film.out.load_state_dict(plain.out.state_dict())
        tok = torch.randn(B, D, 4, 4, 4, device=DEVICE)
        skip = torch.randn(B, 3, 1, 8, 8, device=DEVICE, requires_grad=True)
        assert torch.allclose(film(tok, skip), plain(tok), atol=1e-6)  # gamma 1, beta 0 -> identity
        with torch.no_grad():
            torch.nn.init.normal_(film.film_gamma.weight, std=1.0)
        out = film(tok, skip)
        assert not torch.allclose(out, plain(tok))
        out.sum().backward()
        assert skip.grad is not None and skip.grad.abs().sum() > 0

    def test_model_knob_and_zero_init(self):
        model = _make_2stream(conv_decoder={"channels": [1], "skip_inputs": ["cond"], "skip_mode": "film"})
        assert model.conv_decoders[0].skip_mode == "film"
        out = _fwd_2stream(model)
        assert out.shape == (B, 2, 4, 8, 8)
        assert torch.equal(out, torch.zeros_like(out))
        with pytest.raises(AssertionError):
            _make_2stream(conv_decoder={"channels": [1], "skip_inputs": ["cond"], "skip_mode": "gate"})


class TestFilmStats:
    """film mode records the RMS of its two terms on every EVAL forward (validation reads them);
    train-mode forwards and concat mode record nothing."""

    def test_film_records_terms_and_beta_frac(self):
        from vernier.models.earthdit import ConvTokenDecoder

        torch.manual_seed(0)
        dec = ConvTokenDecoder(dim=D, out_ch=2, patch=2, hidden=8, skip_ch=3, skip_mode="film").to(DEVICE).eval()
        tok = torch.randn(B, D, 4, 4, 4, device=DEVICE)
        skip = torch.randn(B, 3, 1, 8, 8, device=DEVICE)
        dec(tok, skip)
        st = dec.film_stats
        assert set(st) == {"x_rms", "gamma_x_rms", "beta_rms", "beta_frac"}
        assert st["gamma_x_rms"] == 0.0 and st["beta_rms"] == 0.0 and st["beta_frac"] == 0.0  # zero-init heads
        with torch.no_grad():
            torch.nn.init.normal_(dec.film_beta.weight, std=1.0)
        dec(tok, skip)
        assert dec.film_stats["beta_rms"] > 0 and dec.film_stats["beta_frac"] > 0.99  # beta-only -> share ~1

    def test_train_mode_skips_stats(self):
        from vernier.models.earthdit import ConvTokenDecoder

        dec = ConvTokenDecoder(dim=D, out_ch=2, patch=2, hidden=8, skip_ch=3, skip_mode="film").to(DEVICE)
        assert dec.training
        dec(torch.randn(B, D, 4, 4, 4, device=DEVICE), torch.randn(B, 3, 1, 8, 8, device=DEVICE))
        assert dec.film_stats == {}

    def test_concat_has_no_stats(self):
        from vernier.models.earthdit import ConvTokenDecoder

        dec = ConvTokenDecoder(dim=D, out_ch=2, patch=2, hidden=8, skip_ch=3, skip_mode="concat").to(DEVICE).eval()
        dec(torch.randn(B, D, 4, 4, 4, device=DEVICE), torch.randn(B, 3, 1, 8, 8, device=DEVICE))
        assert dec.film_stats == {}


class TestConvDecodeFullCoverage:
    """Every output channel conv-decoded: the unpatchify output is not computed, but its parameters
    stay registered (same state_dict keys) and the output matches the overwrite path exactly."""

    @pytest.mark.parametrize("channels", [[0, 1], [1, 0]])
    def test_matches_overwrite_path_and_keeps_keys(self, channels):
        torch.manual_seed(0)
        model = _make_2stream(conv_decoder={"channels": channels}, zero_init_output=False)
        assert model.conv_decode_channels is None
        assert "unpatchify_modules.0.weight" in model.state_dict()
        assert set(model.state_dict()) == set(_make_2stream(conv_decoder={"channels": [1]}).state_dict())
        with torch.no_grad():
            torch.nn.init.normal_(model.conv_decoders[0].out.weight, std=1.0)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 2, 2, 2, 2, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        fast = model(noise, t, cond=cond)
        model.conv_decode_channels = [0, 1]  # force the unpatchify + overwrite path
        slow = model(noise, t, cond=cond)
        assert torch.equal(fast, slow)
        model.conv_decode_channels = None
        model(noise, t, cond=cond).square().sum().backward()
        assert all(p.grad is None for p in model.unpatchify_modules[0].parameters())
        assert model.conv_decoders[0].out.weight.grad is not None
