"""Tests for the single-file MSEncoder. Tiny model, all configs of importance."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

from vernier.models.covariate_decoder import CovariateDecoder
from vernier.models.ms_encoder import (
    ConvTokenDecoder,
    MSEncoder,
    InputConfig,
    JointAttention,
    PermutedBlockMask,
    align_frames,
    flex_sdpa,
    sdpa,
)
from vernier.models.embed import (
    AdaLNEmbedder,
    DayOfYearEmbedder,
    FrameEmbedder,
    LeadHourEmbedder,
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


def _make_2stream(**kw):
    """Two equal-dim streams, unequal T (4 vs 2) and unequal spatial res."""
    return MSEncoder(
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
        num_blocks=NUM_BLOCKS,
        num_heads=NUM_HEADS,
        **kw,
    ).to(DEVICE)


def _inputs_2stream():
    return (
        torch.randn(B, 2, 4, 8, 8, device=DEVICE),
        torch.randn(B, device=DEVICE),
        torch.randn(B, 2, 2, 2, 2, device=DEVICE),
    )


def _fwd_2stream(model):
    noise, t, cond = _inputs_2stream()
    return model(noise, t, cond=cond)


def _open_gates(model, seed=0):
    """Perturb every parameter: the AdaLN-zero blocks are an identity at init."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g).to(p.device))
    return model


def _make_3stream_diff_dims(**kw):
    """Three streams with heterogeneous dims (64/64/32)."""
    return MSEncoder(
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
# Stream graphs
# ---------------------------------------------------------------------------


class TestStreamConfigs:
    def test_single_stream(self):
        model = MSEncoder(
            inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1])},
            nodes={"p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]}},
            streams=["p0"],
            outputs=[{"stream_idx": 0, "out_channels": 2}],
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        ).to(DEVICE)
        out = model(torch.randn(B, 2, 4, 8, 8, device=DEVICE), torch.randn(B, device=DEVICE))
        assert out.shape == (B, 2, 4, 8, 8)

    def test_2stream_unequal_frames_and_resolution(self):
        assert _fwd_2stream(_make_2stream()).shape == (B, 2, 4, 8, 8)

    def test_3stream_different_dims(self):
        assert _fwd_3stream(_make_3stream_diff_dims()).shape == (B, 3, 8, 32, 32)

    def test_concat_patchify_and_input_without_a_stream(self):
        """One node patchifies two inputs (channel concat); an input no node reads is still a model
        input (it can feed the decoder skip) but adds no tokens."""
        model = MSEncoder(
            inputs={
                "noise": InputConfig([2, 4, 8, 8], [1, 1, 1]),
                "cond": InputConfig([3, 4, 8, 8], [1, 1, 1]),
                "extra": InputConfig([1, 1, 8, 8], [1, 1, 1]),
            },
            nodes={"p0": {"type": "patchify", "inputs": ["noise", "cond"], "dim": D, "patch": [1, 2, 2]}},
            streams=["p0"],
            outputs=[{"stream_idx": 0, "out_channels": 2}],
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        ).to(DEVICE)
        assert model.node_modules["p0"].in_channels == 5 and model.noise_stream_names == ["noise"]
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(B, 3, 4, 8, 8, device=DEVICE)
        extra = torch.randn(B, 1, 1, 8, 8, device=DEVICE)
        assert model(noise, torch.randn(B, device=DEVICE), cond=cond, extra=extra).shape == (B, 2, 4, 8, 8)

    def test_bottleneck_patch_embed(self):
        model = _make_2stream(bottleneck_dim=8)
        assert isinstance(model.node_modules["patchify_0"], torch.nn.Sequential)
        assert _fwd_2stream(model).shape == (B, 2, 4, 8, 8)

    def test_two_outputs(self):
        model = MSEncoder(
            inputs={"noise": InputConfig([2, 1, 8, 8], [1, 1, 1]), "other": InputConfig([3, 1, 8, 8], [1, 1, 1])},
            nodes={
                "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
                "p1": {"type": "patchify", "inputs": ["other"], "dim": D, "patch": [1, 2, 2]},
            },
            streams=["p0", "p1"],
            outputs=[{"stream_idx": 0, "out_channels": 2}, {"stream_idx": 1, "out_channels": 3}],
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        ).to(DEVICE)
        assert model.noise_stream_names == ["noise", "other"] and model.n_noise_outputs == 2
        out = model(
            torch.randn(B, 2, 1, 8, 8, device=DEVICE),
            torch.randn(B, device=DEVICE),
            other=torch.randn(B, 3, 1, 8, 8, device=DEVICE),
        )
        assert [tuple(o.shape) for o in out] == [(B, 2, 1, 8, 8), (B, 3, 1, 8, 8)]


class TestFlags:
    @pytest.mark.parametrize(
        "flags",
        [
            pytest.param({"use_rmsnorm": True}, id="rmsnorm"),
            pytest.param({"attn_fp32": True}, id="attn_fp32"),
            pytest.param({"qkv_bias": False}, id="no_qkv_bias"),
            pytest.param({"attn_drop": 0.1}, id="attn_drop"),
            pytest.param({"mlp_ratio": 2.0}, id="mlp_ratio"),
            pytest.param({"use_rmsnorm": True, "attn_fp32": True, "qkv_bias": False}, id="all_flags"),
        ],
    )
    def test_flag_combos(self, flags):
        assert _fwd_2stream(_make_2stream(**flags)).shape == (B, 2, 4, 8, 8)

    def test_flags_3stream_diff_dims(self):
        assert _fwd_3stream(_make_3stream_diff_dims(use_rmsnorm=True)).shape == (B, 3, 8, 32, 32)


class TestFixedOptions:
    """Options with one supported value: the value the run configs carry is accepted, any other is refused."""

    def test_config_values_are_accepted(self):
        model = _make_2stream(
            conditionals_attention="joint",
            pos_embed_type="rope_phys2d_1d",
            attention_type="joint_space_time",
            qk_norm=False,
            qk_norm_type=None,
            fuse_terrain_aef=False,
            pixel_decoder=None,
            alibi_time_to_space=36.0,
        )
        assert _fwd_2stream(model).shape == (B, 2, 4, 8, 8)

    @pytest.mark.parametrize(
        "option",
        [
            {"conditionals_attention": "cross"},
            {"pos_embed_type": "alibi_phys"},
            {"pos_embed_type": "sincos"},
            {"pos_embed_type": "rope_3d"},
            {"attention_type": "divided_space_time"},
            {"qk_norm": True},
            {"qk_norm_type": "rms"},
            {"fuse_terrain_aef": True},
            {"pixel_decoder": {"embed_dim": 8}},
            {"use_swiglu": True},
            {"noise_isolation": True},
        ],
    )
    def test_other_values_and_unknown_options_are_refused(self, option):
        with pytest.raises(ValueError, match=next(iter(option))):
            _make_2stream(**option)


# ---------------------------------------------------------------------------
# AdaLN-zero initialisation
# ---------------------------------------------------------------------------


class TestAdaLNZeroInit:
    """JiT-style adaLN-Zero: blocks identity AND output exactly zero at init
    (zero-init final modulation + unpatchify head), gradients still flowing."""

    def test_output_exactly_zero_at_init(self):
        out = _fwd_2stream(_make_2stream())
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


# ---------------------------------------------------------------------------
# Conditioning (multi AdaLN embedder + frame embedder)
# ---------------------------------------------------------------------------


class TestConditioning:
    def test_multi_adaln_embedder(self):
        adaln = AdaLNEmbedder(
            embedder_list=[
                TimestepEmbedder(D),
                TimeOfDayEmbedder(D, keys="hour"),
                SolarInsolationEmbedder(dim=D // 4, keys=("lat", "doy")),
                LeadHourEmbedder(D, keys="lead_hour"),
            ],
            dim=D,
        )
        model = _make_2stream(adaln_embedder=adaln)
        noise, t, cond = _inputs_2stream()
        metadata = {
            "hour": torch.rand(B, device=DEVICE) * 24,
            "lat": torch.rand(B, device=DEVICE) * 180 - 90,
            "doy": torch.rand(B, device=DEVICE) * 365,
            "lead_hour": torch.rand(B, device=DEVICE) * 48,
        }
        out = model(noise, t, metadata=metadata, cond=cond)
        assert out.shape == (B, 2, 4, 8, 8)
        with pytest.raises(KeyError, match="Missing metadata key"):
            model(noise, t, metadata={"hour": metadata["hour"]}, cond=cond)

    def test_frame_embedder_reaches_the_multi_frame_streams_only(self):
        """Per-frame hour / day-of-year embeddings are added to the tokens of every stream that carries the
        window; a single-frame stream is left untouched."""
        frame_emb = FrameEmbedder(
            embedder_list=[
                TimeOfDayEmbedder(dim=D // 2, keys="hour_frames"),
                DayOfYearEmbedder(dim=D // 2, keys="doy_frames"),
            ],
            dim=D,
        )
        kw = dict(
            inputs={
                "noise": InputConfig([2, 1, 8, 8], [1, 1, 1]),
                "cond": InputConfig([2, 3, 2, 2], [1, 4, 4]),
            },
            nodes={
                "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
                "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 1, 1]},
            },
            streams=["p0", "p1"],
            outputs=[{"stream_idx": 0, "out_channels": 2}],
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        )
        torch.manual_seed(0)
        model = MSEncoder(**kw, frame_embedder=frame_emb)
        plain = MSEncoder(**kw)
        plain.load_state_dict(model.state_dict(), strict=False)
        noise, t, cond = torch.randn(B, 2, 1, 8, 8), torch.zeros(B), torch.randn(B, 2, 3, 2, 2)
        meta = {"hour_frames": torch.tensor([[1.0, 2.0, 3.0]]), "doy_frames": torch.tensor([[10.0, 10.0, 10.0]])}
        with_frames = model.encode_tokens(noise, t, metadata=meta, cond=cond)
        without = plain.encode_tokens(noise, t, cond=cond)
        assert torch.equal(with_frames.stream_tokens[0], without.stream_tokens[0])
        delta = (with_frames.stream_tokens[1] - without.stream_tokens[1]).reshape(B, 3, 4, D)
        torch.testing.assert_close(delta, model.frame_embedder(meta)[:, :, None, :].expand_as(delta), atol=1e-6, rtol=0)
        assert model(noise, t, metadata=meta, cond=cond).shape == (B, 2, 1, 8, 8)

    def test_frame_embedder_dim_must_match_the_multi_frame_streams(self):
        frame_emb = FrameEmbedder(embedder_list=[TimeOfDayEmbedder(dim=D // 2, keys="frame")])
        model = _make_2stream(frame_embedder=frame_emb)
        with pytest.raises(ValueError, match="frame_embedder dim"):
            _fwd_2stream(model)


class TestInputDropout:
    def test_whole_input_is_zeroed_per_sample_in_training_only(self):
        torch.manual_seed(0)
        model = _open_gates(_make_2stream(input_dropout={"cond": 0.5}, zero_init_output=False))
        noise = torch.randn(8, 2, 4, 8, 8, device=DEVICE)
        cond = torch.randn(8, 2, 2, 2, 2, device=DEVICE)
        t = torch.zeros(8, device=DEVICE)
        state = model.train().encode_tokens(noise, t, cond=cond)
        absent = model.eval().encode_tokens(noise, t, cond=torch.zeros_like(cond)).stream_tokens[1]
        present = model.encode_tokens(noise, t, cond=cond).stream_tokens[1]
        dropped = [bool(torch.equal(state.stream_tokens[1][i], absent[i])) for i in range(8)]
        kept = [bool(torch.equal(state.stream_tokens[1][i], present[i])) for i in range(8)]
        assert all(d != k for d, k in zip(dropped, kept)) and any(dropped) and any(kept)
        assert torch.equal(model.eval().encode_tokens(noise, t, cond=cond).stream_tokens[1], present)

    @pytest.mark.parametrize("bad", [{"cond": 1.0}, {"nope": 0.3}, {"noise": 0.3}])
    def test_invalid_settings_are_refused(self, bad):
        with pytest.raises(ValueError, match="input_dropout"):
            _make_2stream(input_dropout=bad)


# ---------------------------------------------------------------------------
# Attention masks: per-stream token masks and the inference attention override
# ---------------------------------------------------------------------------


class TestAttentionMasks:
    def _stream_token_counts(self, model):
        return [s.num_tokens for s in model.stream_infos]

    def test_token_masks_run(self):
        """Per-stream boolean keep-masks flow into SDPA and produce valid output."""
        model = _make_2stream()
        n0, n1 = self._stream_token_counts(model)
        masks = (
            torch.ones(B, n0, dtype=torch.bool, device=DEVICE),
            torch.ones(B, n1, dtype=torch.bool, device=DEVICE),
        )
        masks[1][:, n1 // 2 :] = False  # mask out half of stream 1's tokens as keys
        noise, t, cond = _inputs_2stream()
        out = model(noise, t, token_masks=masks, cond=cond)
        assert out.shape == (B, 2, 4, 8, 8)
        assert model(noise, t, token_masks=(None, masks[1]), cond=cond).shape == (B, 2, 4, 8, 8)

    def test_token_masks_change_output(self):
        """Masking keys actually changes the attention result (not a no-op).

        Tested directly on JointAttention: the block's zero-init AdaLN gate
        would otherwise null out the attention contribution at init.
        """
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

    def test_flex_sdpa_matches_dense_sdpa(self):
        torch.manual_seed(0)
        n = 256
        q, k, v = (torch.randn(1, 2, n, 16) for _ in range(3))
        keep = (torch.rand(n, n) > 0.5) | torch.eye(n, dtype=torch.bool)
        bm = create_block_mask(lambda b, h, q_idx, kv_idx: keep[q_idx, kv_idx], None, None, n, n, device="cpu")
        torch.testing.assert_close(flex_sdpa(q, k, v, bm), sdpa(q, k, v, attn_bias=keep), atol=1e-5, rtol=1e-4)

    def test_attention_override_dense_and_permuted_block_mask_agree(self):
        """The inference override restricts the joint attention: an all-True mask is the full attention, a
        partial mask changes the output, and its PermutedBlockMask form gives the dense result."""
        torch.manual_seed(0)
        model = _open_gates(_make_2stream(zero_init_output=False)).eval().cpu()
        noise, t, cond = (x.cpu() for x in _inputs_2stream())
        n = sum(self._stream_token_counts(model))
        with torch.no_grad():
            ref = model(noise, t, cond=cond)
            model.attention_override = torch.ones(1, 1, n, n, dtype=torch.bool)
            torch.testing.assert_close(model(noise, t, cond=cond), ref, atol=1e-6, rtol=1e-5)
            keep = (torch.rand(n, n) > 0.4) | torch.eye(n, dtype=torch.bool)
            model.attention_override = keep[None, None]
            dense = model(noise, t, cond=cond)
            assert not torch.allclose(dense, ref, atol=1e-4)
            perm = torch.randperm(n)
            kp = keep[perm][:, perm]
            bm = create_block_mask(lambda b, h, q_idx, kv_idx: kp[q_idx, kv_idx], None, None, n, n, device="cpu")
            model.attention_override = PermutedBlockMask(bm, perm, torch.argsort(perm))
            torch.testing.assert_close(model(noise, t, cond=cond), dense, atol=1e-5, rtol=1e-4)
            with pytest.raises(ValueError, match="attention_override"):
                model(noise, t, token_masks=(None, torch.ones(B, 8, dtype=torch.bool)), cond=cond)
        assert "attention_override" not in model.state_dict()


# ---------------------------------------------------------------------------
# Static 2D streams (conv_type='2d')
# ---------------------------------------------------------------------------


def _make_static_plus_3d(noise_t=3, **kw):
    """A 3D stream (noise, T=noise_t) + a static 2D stream (aef, T=1), same grid."""
    return MSEncoder(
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
        num_blocks=NUM_BLOCKS,
        num_heads=NUM_HEADS,
        **kw,
    ).to(DEVICE)


class TestStatic2DStream:
    def test_static_flag_from_conv_type(self):
        model = _make_static_plus_3d()
        assert model.stream_infos[0].static is False  # noise, conv 3d
        assert model.stream_infos[1].static is True  # aef, conv 2d

    @pytest.mark.parametrize("squeezed", [False, True])
    def test_static_stream_forward(self, squeezed):
        """A static input may come as (B, C, 1, H, W) or already without its time axis."""
        model = _make_static_plus_3d(noise_t=3)
        noise = torch.randn(B, 2, 3, 8, 8, device=DEVICE)
        aef = torch.randn(B, 2, 8, 8, device=DEVICE) if squeezed else torch.randn(B, 2, 1, 8, 8, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        out = model(noise, t, aef=aef)
        assert out.shape == (B, 2, 3, 8, 8)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrors:
    def test_dim_not_divisible_by_heads(self):
        with pytest.raises(AssertionError, match="divisible"):
            MSEncoder(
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
                num_blocks=NUM_BLOCKS,
                num_heads=4,  # 30 % 4 != 0 -> must raise
            )

    def test_missing_input_raises(self):
        model = _make_2stream()
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        with pytest.raises(ValueError, match="was not provided"):
            model(noise, t)  # missing 'cond'

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"nodes": {"a": {"type": "mlp", "inputs": ["noise"], "dim": D}}, "streams": ["a"]}, "Unknown node type"),
            (
                {
                    "nodes": {"a": {"type": "patchify", "inputs": ["nope"], "dim": D, "patch": [1, 2, 2]}},
                    "streams": ["a"],
                },
                "unknown input",
            ),
            ({"streams": ["missing"]}, "not found"),
            ({"outputs": [{"stream_idx": 0, "out_channels": 2, "clean": True}]}, "outputs entries"),
            ({"rope_calibration": "bogus"}, "rope_calibration"),
        ],
    )
    def test_invalid_graphs_are_refused(self, change, match):
        kw = dict(
            inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1])},
            nodes={"p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]}},
            streams=["p0"],
            outputs=[{"stream_idx": 0, "out_channels": 2}],
            num_blocks=NUM_BLOCKS,
            num_heads=NUM_HEADS,
        )
        kw.update(change)
        with pytest.raises((ValueError, AssertionError), match=match):
            MSEncoder(**kw)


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


class TestConvDecoder:
    """conv_decoder (head: conv): every output channel comes from a shallow conv decoder that mixes
    neighbouring tokens — same output shape, exactly zero at init, gradient reaches the tokens. The
    bypassed unpatchify keeps its state-dict keys but is frozen."""

    def test_shape_zero_init_and_frozen_unpatchify(self):
        model = _make_2stream(conv_decoder={})
        out = _fwd_2stream(model)
        assert out.shape == (B, 2, 4, 8, 8)
        assert torch.equal(out, torch.zeros_like(out))
        assert isinstance(model.conv_decoders[0], ConvTokenDecoder) and model.conv_decoders[0].out.out_channels == 2
        assert "unpatchify_modules.0.weight" in model.state_dict()
        assert not any(p.requires_grad for p in model.unpatchify_modules[0].parameters())
        _fwd_2stream(_make_2stream(conv_decoder={}, zero_init_output=False)).square().sum().backward()

    def test_footprint_wider_than_patch_and_grad_flows(self):
        torch.manual_seed(0)
        model = _make_2stream(conv_decoder={}, zero_init_output=False)
        dec = model.conv_decoders[0]
        with torch.no_grad():
            torch.nn.init.normal_(dec.out.weight, std=1.0)
        tok = torch.zeros(1, dec.proj.in_channels, 1, 4, 4, device=DEVICE, requires_grad=True)
        with torch.no_grad():
            tok[0, :, 0, 1, 1] = 1.0
        base = dec(torch.zeros_like(tok))
        fp = (dec(tok) - base)[0, 0, 0].abs() > 1e-9
        assert fp.shape == (8, 8)
        assert int(fp.sum()) > 2 * 2  # strictly wider than the 2x2 patch this token owns
        dec(tok).sum().backward()
        assert tok.grad is not None and torch.isfinite(tok.grad).all()

    def test_own_zero_init_output_overrides_the_models(self):
        model = _make_2stream(conv_decoder={"zero_init_output": True}, zero_init_output=False)
        out = _fwd_2stream(model)
        assert torch.equal(out, torch.zeros_like(out))


class TestConvDecoderSkip:
    """conv_decoder.skip_inputs: the decoder re-reads raw inputs at full resolution. Still zero at
    init; with live output weights the skip input CHANGES the output and receives a
    gradient; a static (T=1) skip broadcasts over the frames."""

    def test_shape_and_zero_init(self):
        model = _make_2stream(conv_decoder={"skip_inputs": ["cond"]})
        assert model.conv_decoders[0].skip_ch == 2
        out = _fwd_2stream(model)
        assert out.shape == (B, 2, 4, 8, 8)
        assert torch.equal(out, torch.zeros_like(out))

    def test_skip_changes_output_and_gets_grad(self):
        torch.manual_seed(0)
        model = _make_2stream(conv_decoder={"skip_inputs": ["cond"]}, zero_init_output=False)
        with torch.no_grad():
            torch.nn.init.normal_(model.conv_decoders[0].out.weight, std=1.0)
        noise = torch.randn(B, 2, 4, 8, 8, device=DEVICE)
        t = torch.randn(B, device=DEVICE)
        c1 = torch.randn(B, 2, 2, 2, 2, device=DEVICE, requires_grad=True)
        c2 = c1.detach() + 1.0
        o1, o2 = model(noise, t, cond=c1), model(noise, t, cond=c2)
        assert not torch.allclose(o1, o2)  # the skip input reaches the output
        o1.sum().backward()
        assert c1.grad is not None and torch.isfinite(c1.grad).all() and c1.grad.abs().sum() > 0

    def test_static_skip_broadcasts_over_frames(self):
        dec = ConvTokenDecoder(dim=D, out_ch=1, patch=2, hidden=8, skip_ch=3).to(DEVICE)
        tok = torch.randn(B, D, 4, 4, 4, device=DEVICE)
        skip = torch.randn(B, 3, 1, 8, 8, device=DEVICE)  # static field, T=1, already at output res
        out = dec(tok, skip)
        assert out.shape == (B, 1, 4, 8, 8)
        with torch.no_grad():
            torch.nn.init.normal_(dec.out.weight, std=1.0)
        assert not torch.allclose(dec(tok, skip), dec(tok, skip * 0))

    def test_invalid_settings_are_refused(self):
        with pytest.raises(ValueError, match="not enabled model inputs"):
            _make_2stream(conv_decoder={"skip_inputs": ["nope"]})
        with pytest.raises(ValueError, match="distinct"):
            _make_2stream(conv_decoder={"skip_inputs": ["cond", "cond"]})
        with pytest.raises(ValueError, match="conv_decoder.head"):
            _make_2stream(conv_decoder={"head": "simple"})
        with pytest.raises(ValueError, match="unknown option 'channels'"):
            _make_2stream(conv_decoder={"channels": [1]})

    def test_dynamic_skip_frames_nearest(self):
        x = torch.arange(2.0).view(1, 1, 2, 1, 1)
        assert align_frames(x, 4).flatten().tolist() == [0.0, 0.0, 1.0, 1.0]  # nearest frame
        assert align_frames(x[:, :, :1], 3).shape == (1, 1, 3, 1, 1)  # static broadcasts
        dec = ConvTokenDecoder(dim=D, out_ch=1, patch=2, hidden=8, skip_ch=3, skip_mode="film").to(DEVICE)
        tok = torch.randn(B, D, 3, 4, 4, device=DEVICE)
        for ts in (1, 3, 2):  # static, same grid, other grid (nearest-frame resample)
            assert dec(tok, torch.randn(B, 3, ts, 8, 8, device=DEVICE)).shape == (B, 1, 3, 8, 8)

    def test_skip_inputs_with_different_frame_counts(self):
        # noise (T=4) and dyn (T=2) as skips: both > 1 and unequal -> each goes to the token grid
        torch.manual_seed(0)
        model = MSEncoder(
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
            conv_decoder={"skip_inputs": ["dyn", "noise"]},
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
        torch.manual_seed(0)
        model = _make_2stream(conv_decoder={"skip_inputs": ["cond", "noise"]}, zero_init_output=False)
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
        c = align_frames(cond, 4).reshape(B, 2 * 4, 2, 2)
        want = F.interpolate(c, size=(8, 8), mode="bilinear", align_corners=False).reshape(B, 2, 4, 8, 8)
        assert torch.allclose(seen[0][:, :2], want) and torch.equal(seen[0][:, 2:], noise)


class TestConvDecodeSkipFilm:
    """conv_decoder.skip_mode='film': the skip predicts a per-pixel scale and shift. Zero-init makes
    gamma == 1 / beta == 0, so the FiLM decoder equals the token-only decoder at step 0 even with a
    live output layer; once the gamma head is perturbed the skip changes the output and gets a grad."""

    def test_identity_at_init_then_modulates(self):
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
        model = _make_2stream(conv_decoder={"skip_inputs": ["cond"], "skip_mode": "film"})
        assert model.conv_decoders[0].skip_mode == "film"
        out = _fwd_2stream(model)
        assert out.shape == (B, 2, 4, 8, 8)
        assert torch.equal(out, torch.zeros_like(out))
        with pytest.raises(AssertionError):
            _make_2stream(conv_decoder={"skip_inputs": ["cond"], "skip_mode": "gate"})


class TestFilmStats:
    """film mode records the RMS of its two terms on every EVAL forward (validation reads them);
    train-mode forwards and concat mode record nothing."""

    def test_film_records_terms_and_beta_frac(self):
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
        dec = ConvTokenDecoder(dim=D, out_ch=2, patch=2, hidden=8, skip_ch=3, skip_mode="film").to(DEVICE)
        assert dec.training
        dec(torch.randn(B, D, 4, 4, 4, device=DEVICE), torch.randn(B, 3, 1, 8, 8, device=DEVICE))
        assert dec.film_stats == {}

    def test_concat_has_no_stats(self):
        dec = ConvTokenDecoder(dim=D, out_ch=2, patch=2, hidden=8, skip_ch=3, skip_mode="concat").to(DEVICE).eval()
        dec(torch.randn(B, D, 4, 4, 4, device=DEVICE), torch.randn(B, 3, 1, 8, 8, device=DEVICE))
        assert dec.film_stats == {}


def _make_covariate(conv_decoder=None, **kw):
    """xt (the prior, 2 ch) + two static inputs; covariate head with the options the run configs carry."""
    cd = {
        "hidden": 128,
        "skip_inputs": ["terrain", "aef", "xt"],
        "skip_mode": "film",
        "head": "covariate",
        "k": 4,
        "coarse": "token",
        "smooth_px": 0.0,
        "prior_gain": False,
        "static_bands": 1,
        "psi_prior_bands": True,
        "token_proj": False,
        "token_context": False,
        "phi_split": True,
        "psi_use_static": False,
        "psi_band_sigmas": [],
    }
    cd.update(conv_decoder or {})
    return MSEncoder(
        inputs={
            "xt": InputConfig([2, 1, 8, 8], [1, 1, 1]),
            "terrain": InputConfig([3, 1, 8, 8], [1, 1, 1]),
            "aef": InputConfig([5, 1, 8, 8], [1, 1, 1]),
        },
        nodes={
            "p_xt": {"type": "patchify", "inputs": ["xt"], "dim": D, "patch": [1, 2, 2]},
            "p_terrain": {"type": "patchify", "inputs": ["terrain"], "dim": D, "patch": [1, 2, 2], "conv_type": "2d"},
            "p_aef": {"type": "patchify", "inputs": ["aef"], "dim": D, "patch": [1, 2, 2], "conv_type": "2d"},
        },
        streams=["p_xt", "p_terrain", "p_aef"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=NUM_BLOCKS,
        num_heads=NUM_HEADS,
        conv_decoder=cd,
        **kw,
    )


class TestCovariateHead:
    """conv_decoder.head=covariate: the primary input's skip channels are the prior, every other skip input is
    one static group; the options with one supported value are checked."""

    def test_layout_follows_the_skip_inputs_and_starts_at_zero(self):
        model = _make_covariate()
        dec = model.conv_decoders[0]
        assert isinstance(dec, CovariateDecoder) and dec.phi_group_names == ("terrain", "aef")
        assert dec.static_idx.tolist() == list(range(8)) and dec.prior_idx.tolist() == [8, 9]
        assert dec.phi_idx0.tolist() == [0, 1, 2] and dec.phi_idx1.tolist() == [3, 4, 5, 6, 7]
        assert dec.head_c.in_channels == D and dec.head_a.out_channels == 2 * 2 * 4
        data = {"terrain": torch.randn(B, 3, 1, 8, 8), "aef": torch.randn(B, 5, 1, 8, 8)}
        out = model(torch.randn(B, 2, 1, 8, 8), torch.zeros(B), **data)
        assert out.shape == (B, 2, 1, 8, 8) and torch.equal(out, torch.zeros_like(out))

    def test_terms_and_head_init_std_reach_the_decoder(self):
        dec = _make_covariate({"terms": ["c"], "head_init_std": 0.01}).conv_decoders[0]
        assert dec.terms == ("c",) and all(float(h.weight.detach().abs().max()) > 0 for h in dec.output_heads())
        assert _make_covariate().conv_decoders[0].terms == ("c", "aphi", "bpsi")

    def test_zero_init_output_false_warns_that_the_heads_still_start_at_zero(self):
        with pytest.warns(UserWarning, match="head_init_std"):
            _make_covariate(zero_init_output=False)

    @pytest.mark.parametrize(
        "option",
        [
            {"smooth_px": 4.0},
            {"prior_gain": True},
            {"static_bands": 5},
            {"psi_prior_bands": False},
            {"token_proj": True},
            {"token_context": True},
            {"phi_split": False},
            {"psi_use_static": True},
            {"psi_band_sigmas": [0.75, 1.5]},
            {"coarse": "pixel"},
            {"group_mode": "split"},
            {"ctx": {"c": ["xt"]}},
        ],
    )
    def test_other_values_and_unknown_options_are_refused(self, option):
        with pytest.raises(ValueError, match=next(iter(option))):
            _make_covariate(option)

    def test_needs_the_prior_and_a_static_input_in_the_skip(self):
        with pytest.raises(ValueError, match="head=covariate needs skip_inputs"):
            _make_covariate({"skip_inputs": ["terrain", "aef"]})
        with pytest.raises(ValueError, match="head=covariate needs skip_inputs"):
            _make_covariate({"skip_inputs": ["xt"]})

    def test_conv_head_takes_the_same_node(self):
        """head=conv on the covariate node: the conv decoder reads hidden / skip_mode and the skip inputs."""
        dec = _make_covariate({"head": "conv", "hidden": 16}).conv_decoders[0]
        assert isinstance(dec, ConvTokenDecoder) and dec.skip_mode == "film" and dec.skip_ch == 10
        assert dec.proj.out_channels == 16
