"""Tests for the rotary position embedding: scale-aware 2-D spatial RoPE + temporal token-index 1-D RoPE.

Covers the core guarantees (relative-position invariance, cross-resolution scale
consistency, static-temporal pinning, calibration) and the packed joint-attention buffers.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from vernier.models.ms_encoder import MSEncoder, InputConfig
from vernier.models.embed import (
    anchor_index,
    compute_rope_cos_sin_1d,
    compute_rope_cos_sin_2d_phys,
    default_rope_dims_tyx,
    rotate_half,
)

DEVICE = torch.device("cpu")
B, D, H, NB = 1, 32, 2, 2
TOL = 1e-5


def _joint2(**kw):
    """A 4-frame fine stream and a 2-frame coarse stream (unequal T, unequal resolution)."""
    return MSEncoder(
        inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 2, 2, 2], [2, 2, 2])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 1, 1]},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=NB,
        num_heads=H,
        **kw,
    ).to(DEVICE)


def _fwd_joint2(m):
    return m(torch.randn(B, 2, 4, 8, 8), torch.randn(B), cond=torch.randn(B, 2, 2, 2, 2))


def _apply_rope(vec, cos, sin):
    """Rotate a single ``(dim_head,)`` vector by the RoPE row ``cos/sin`` ``(dim_head,)``."""
    return vec * cos + rotate_half(vec) * sin


# ---------------------------------------------------------------------------
# Core property: relative-position invariance (translation equivariance)
# ---------------------------------------------------------------------------


def test_relative_rotation_translation_invariant():
    """q.k after RoPE depends only on the physical separation, not absolute position."""
    torch.manual_seed(0)
    q, k = torch.randn(D), torch.randn(D)
    delta = 7.0
    logits = []
    for s in (0.0, 13.0, 100.0):
        coords = torch.tensor([[s, 0.0], [s + delta, 0.0]])  # two tokens, y differs by delta
        cos, sin = compute_rope_cos_sin_2d_phys(coords, D, mode="banded", lam_min=2.0, lam_max=512.0)
        cos, sin = cos[0, 0], sin[0, 0]  # (2, D)
        rq = _apply_rope(q, cos[0], sin[0])
        rk = _apply_rope(k, cos[1], sin[1])
        logits.append((rq * rk).sum())
    for lg in logits[1:]:
        assert torch.allclose(lg, logits[0], atol=1e-4), f"{lg} vs {logits[0]}"


def test_scale_aware_same_physical_separation_same_phase():
    """A fixed physical displacement yields the same relative rotation regardless of the
    grid spacing it is sampled on (MuViT / CRPA 'one attention, one scale')."""
    torch.manual_seed(1)
    q, k = torch.randn(D), torch.randn(D)
    band: dict[str, Any] = dict(mode="banded", lam_min=2.0, lam_max=512.0)
    sep = 12.0
    # fine grid spacing 4 -> tokens at 0,4,8,12,...; coarse grid spacing 12 -> 0,12,24,...
    fine = torch.tensor([[0.0, 0.0], [0.0, sep]])
    coarse = torch.tensor([[0.0, 0.0], [0.0, sep]])  # same physical pair, different "stream"
    cf, sf = compute_rope_cos_sin_2d_phys(fine, D, **band)
    cc, sc = compute_rope_cos_sin_2d_phys(coarse, D, **band)
    lf = (_apply_rope(q, cf[0, 0, 0], sf[0, 0, 0]) * _apply_rope(k, cf[0, 0, 1], sf[0, 0, 1])).sum()
    lc = (_apply_rope(q, cc[0, 0, 0], sc[0, 0, 0]) * _apply_rope(k, cc[0, 0, 1], sc[0, 0, 1])).sum()
    assert torch.allclose(lf, lc, atol=1e-5)


def test_fixed_calibration_divides_the_coordinates_by_the_reference_stride():
    coords = torch.tensor([[0.0, 3.0], [8.0, 16.0]])
    c1, s1 = compute_rope_cos_sin_2d_phys(coords, D, mode="fixed", coord_scale=4.0)
    c2, s2 = compute_rope_cos_sin_2d_phys(coords / 4.0, D, mode="fixed", coord_scale=1.0)
    assert torch.allclose(c1, c2, atol=TOL) and torch.allclose(s1, s2, atol=TOL)
    with pytest.raises(ValueError):
        compute_rope_cos_sin_2d_phys(coords, D, mode="bogus")
    with pytest.raises(ValueError):
        compute_rope_cos_sin_2d_phys(coords, D, mode="banded")  # needs lam_max


def test_default_dims_tyx_sums_and_even():
    for dh in (16, 24, 32, 64):
        d_t, d_y, d_x = default_rope_dims_tyx(dh)
        assert d_t + d_y + d_x == dh
        assert all(d % 2 == 0 for d in (d_t, d_y, d_x))
        assert d_y == d_x


# ---------------------------------------------------------------------------
# The packed joint-attention buffers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("calibration", ["fixed", "banded"])
def test_joint_forward_with_unequal_frame_counts(calibration):
    m = _joint2(rope_calibration=calibration)
    n_tokens = sum(s.num_tokens for s in m.stream_infos)
    assert m.rope_cos.shape == m.rope_sin.shape == (1, 1, n_tokens, m._dim_head)
    assert _fwd_joint2(m).shape == (B, 2, 4, 8, 8)


def test_buffers_are_temporal_index_rope_next_to_physical_spatial_rope():
    """Head dims [d_t | d_y + d_x]: 1-D RoPE of the temporal token index, 2-D RoPE of the physical (y, x)."""
    m = _joint2()
    d_t, d_y, d_x = default_rope_dims_tyx(m._dim_head)
    token_t = torch.cat([c[:, 0] for c in m._stream_token_coords_3d()])
    cos_t, sin_t = compute_rope_cos_sin_1d(token_t, d_t, theta=m.rope_theta)
    yx = torch.cat([c[:, 1:] for c in m._stream_coords_3d(physical=True)])
    cos_s, sin_s = compute_rope_cos_sin_2d_phys(yx, d_y + d_x, **m._rope_band_kwargs())
    assert torch.equal(m.rope_cos, torch.cat([cos_t, cos_s], -1))
    assert torch.equal(m.rope_sin, torch.cat([sin_t, sin_s], -1))


def test_cross_stream_consistency_in_model():
    """Tokens of two streams at the same physical position get the same spatial rotation."""
    m = MSEncoder(
        inputs={"noise": InputConfig([2, 1, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 1, 4, 4], [1, 2, 2])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 1, 1]},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=NB,
        num_heads=H,
    )
    n0 = m.stream_infos[0].num_tokens  # both streams: 4x4 tokens of 2 px on the same footprint
    assert torch.allclose(m.rope_cos[0, 0, :n0], m.rope_cos[0, 0, n0:], atol=TOL)
    assert torch.allclose(m.rope_sin[0, 0, :n0], m.rope_sin[0, 0, n0:], atol=TOL)


def test_banded_lam_max_covers_extent():
    """The banded calibration keeps lam_max >= the largest field extent (no wraparound)."""
    m = _joint2(rope_calibration="banded")
    band = m._rope_band_kwargs()
    extents = []
    for s in m.stream_infos:
        _, nh, nw = s.grid_shape
        extents.append(max(nh * s.patch[1] * s.resolution[1], nw * s.patch[2] * s.resolution[2]))
    assert band["lam_max"] >= max(extents)


@pytest.mark.parametrize(("norm", "scale"), [("primary", 2.0), ("max", 2.0), ("min", 2.0), (3.0, 3.0)])
def test_rope_norm_sets_the_reference_stride(norm, scale):
    assert _joint2(rope_norm=norm)._rope_band_kwargs()["coord_scale"] == scale


def test_static_stream_pinned_to_token_center():
    """A static (T=1, conv 2d) stream is pinned to the temporal TOKEN centre: its
    temporal sub-block equals that of a dynamic token at the centre token index."""
    m = MSEncoder(
        inputs={"noise": InputConfig([2, 3, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 1, 8, 8], [1, 1, 1])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 2, 2], "conv_type": "2d"},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=NB,
        num_heads=H,
    )
    assert m.stream_infos[1].static
    d_t = default_rope_dims_tyx(m._dim_head)[0]
    cos = m.rope_cos[0, 0]
    tok = m._stream_token_coords_3d()
    n_noise = tok[0].shape[0]
    # noise token whose temporal TOKEN index == the centre (n_t=3 -> centre 1.0)
    centre_idx = int((tok[0][:, 0] == m._token_t_center()).nonzero()[0].item())
    static_rows = cos[n_noise:, :d_t]
    centre_row = cos[centre_idx, :d_t]
    assert torch.allclose(static_rows, centre_row.expand_as(static_rows), atol=TOL)


def test_temporal_block_uses_pooled_token_indices():
    """A temporal patch of 3 over 6 frames gives token indices 0, 1 (not frame numbers)."""
    m = MSEncoder(
        inputs={"noise": InputConfig([2, 6, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 6, 8, 8], [1, 1, 1])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [3, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [3, 2, 2]},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=NB,
        num_heads=H,
    )
    d_t = default_rope_dims_tyx(m._dim_head)[0]
    expected_cos, expected_sin = compute_rope_cos_sin_1d(torch.arange(2).float(), d_t, theta=m.rope_theta)
    per_frame = m.stream_infos[0].num_tokens // 2
    assert torch.allclose(m.rope_cos[0, 0, [0, per_frame], :d_t], expected_cos[0, 0], atol=TOL)
    assert torch.allclose(m.rope_sin[0, 0, [0, per_frame], :d_t], expected_sin[0, 0], atol=TOL)


def _anchor_model(**kw):
    """5-frame conditioner, single-frame primary (the multi-hour forecast window shape) + a static stream."""
    return MSEncoder(
        inputs={
            "noise": InputConfig([2, 1, 8, 8], [1, 1, 1]),
            "cond": InputConfig([2, 5, 8, 8], [1, 1, 1]),
            "static": InputConfig([2, 1, 8, 8], [1, 1, 1]),
        },
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 2, 2]},
            "p2": {"type": "patchify", "inputs": ["static"], "dim": D, "patch": [1, 2, 2], "conv_type": "2d"},
        },
        streams=["p0", "p1", "p2"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=NB,
        num_heads=H,
        **kw,
    )


def test_temporal_anchor_centre_aligns_the_window_centres_and_last_puts_the_reference_frame_on_xt():
    """rope_temporal_anchor: `centre` puts the 5 frames at -2..2 around the single-frame product; `last` puts
    frame 4 — the reference frame a ref_frame=last product describes — on the product's own temporal coordinate."""
    assert anchor_index("centre", 5) == 2.0 and anchor_index("last", 5) == 4.0 and anchor_index("first", 5) == 0.0
    assert anchor_index(-1, 5) == 4.0 and anchor_index("1", 5) == 1.0 and anchor_index("last", 1) == 0.0
    tok_c = _anchor_model()._stream_token_coords_3d()
    tok_l = _anchor_model(rope_temporal_anchor="last")._stream_token_coords_3d()
    frames_c = sorted(set(tok_c[1][:, 0].tolist()))
    frames_l = sorted(set(tok_l[1][:, 0].tolist()))
    assert frames_c == [-2.0, -1.0, 0.0, 1.0, 2.0] and tok_c[0][:, 0].unique().tolist() == [0.0]
    assert frames_l == [-4.0, -3.0, -2.0, -1.0, 0.0] and tok_l[0][:, 0].unique().tolist() == [0.0]
    # spatial coordinates are untouched by the temporal anchor
    assert torch.equal(tok_c[1][:, 1:], tok_l[1][:, 1:])
    # the physical coordinates follow the same anchor
    phys_l = _anchor_model(rope_temporal_anchor="last")._stream_coords_3d(physical=True)
    assert sorted(set(phys_l[1][:, 0].tolist())) == [-4.0, -3.0, -2.0, -1.0, 0.0]


def test_static_temporal_none_zeroes_the_static_tokens_temporal_rope_block_only():
    """rope_static_temporal=none: the static stream's cos AND sin are 0 on the d_t sub-block (so its
    rotated q/k carry no temporal component — neutral to every frame), its spatial sub-block and every
    dynamic token are untouched; `centre` (the default) pins the static tokens to the anchor frame."""
    m0, m1 = _anchor_model(), _anchor_model(rope_static_temporal="none")
    d_t = default_rope_dims_tyx(m1._dim_head)[0]
    n0, n1 = (int(c.shape[0]) for c in m1._stream_token_coords_3d()[:2])
    cos1, sin1 = m1.rope_cos[0, 0], m1.rope_sin[0, 0]
    cos0, sin0 = m0.rope_cos[0, 0], m0.rope_sin[0, 0]
    static = slice(n0 + n1, None)
    assert torch.all(cos1[static, :d_t] == 0) and torch.all(sin1[static, :d_t] == 0)
    assert torch.equal(cos1[static, d_t:], cos0[static, d_t:]) and torch.equal(sin1[static, d_t:], sin0[static, d_t:])
    assert torch.equal(cos1[: n0 + n1], cos0[: n0 + n1]) and torch.equal(sin1[: n0 + n1], sin0[: n0 + n1])
    assert torch.any(cos0[static, :d_t] != 0)  # the pin is a real rotation
    with pytest.raises(ValueError):
        _anchor_model(rope_static_temporal="zero")
    with pytest.raises(ValueError):
        _anchor_model(rope_temporal_anchor="middle")
    # both knobs run end to end
    m = _anchor_model(rope_temporal_anchor="last", rope_static_temporal="none").to(DEVICE).eval()
    x = {"noise": torch.randn(1, 2, 1, 8, 8), "cond": torch.randn(1, 2, 5, 8, 8), "static": torch.randn(1, 2, 1, 8, 8)}
    with torch.no_grad():
        out = m(x["noise"], torch.tensor([0.5]), metadata=None, cond=x["cond"], static=x["static"])
    assert tuple(out.shape[-2:]) == (8, 8)


def test_set_rope_spatial_coords_replaces_positions_and_keeps_time():
    """Real token positions: a common shift of every stream changes no relative rotation, so the output is
    unchanged; moving one stream against the other changes it. The temporal sub-block never moves."""
    torch.manual_seed(0)
    m = _joint2(zero_init_output=False).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    d_t = default_rope_dims_tyx(m._dim_head)[0]
    x, t, cond = torch.randn(B, 2, 4, 8, 8), torch.zeros(B), torch.randn(B, 2, 2, 2, 2)
    cos0 = m.rope_cos.clone()
    with torch.no_grad():
        ref = m(x, t, cond=cond)
        yx = [c[:, 1:] for c in m._stream_coords_3d(physical=True)]
        m.set_rope_spatial_coords([p + 40.0 for p in yx])
        assert torch.equal(m.rope_cos[..., :d_t], cos0[..., :d_t]) and not torch.equal(m.rope_cos, cos0)
        torch.testing.assert_close(m(x, t, cond=cond), ref, atol=2e-4, rtol=1e-3)
        m.set_rope_spatial_coords([yx[0], yx[1] + 5.0])
        assert not torch.allclose(m(x, t, cond=cond), ref, atol=1e-3)
    with pytest.raises(ValueError):
        m.set_rope_spatial_coords(yx[:1])
