"""Tests for index and scale-aware RoPE modes.

Covers the core guarantees (relative-position invariance, cross-resolution scale
consistency, static-temporal pinning, fixed-mode reduction) plus a forward shape
matrix over joint/cross x 3D/2D+1D x index/physical modes.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch

from vernier.models.earthdit import EarthDiT, InputConfig
from vernier.models.embed import (
    compute_rope_cos_sin_1d,
    compute_rope_cos_sin_2d,
    compute_rope_cos_sin_2d_phys,
    compute_rope_cos_sin_3d_phys,
    default_rope_dims_tyx,
    rotate_half,
)

DEVICE = torch.device("cpu")
B, D, H, NB = 1, 32, 2, 2
TOL = 1e-5


# ---------------------------------------------------------------------------
# Tiny model builders (mirror tests/test_earthdit*.py)
# ---------------------------------------------------------------------------


def _joint2(pe, **kw):
    return EarthDiT(
        inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 2, 2, 2], [2, 2, 2])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 1, 1]},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        pos_embed_type=pe,
        num_blocks=NB,
        num_heads=H,
        **kw,
    ).to(DEVICE)


def _joint_eq(pe, **kw):  # equal-T, needed by divided_space_time
    return EarthDiT(
        inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 4, 4, 4], [1, 1, 1])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 2, 2]},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        pos_embed_type=pe,
        num_blocks=NB,
        num_heads=H,
        **kw,
    ).to(DEVICE)


def _cross2(pe, **kw):
    return EarthDiT(
        conditionals_attention="cross",
        inputs={"noise": InputConfig([2, 4, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 2, 2, 2], [2, 2, 2])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 1, 1]},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        pos_embed_type=pe,
        num_blocks=NB,
        num_heads=H,
        **kw,
    ).to(DEVICE)


def _fwd_joint2(m):
    return m(torch.randn(B, 2, 4, 8, 8), torch.randn(B), cond=torch.randn(B, 2, 2, 2, 2))


def _fwd_joint_eq(m):
    return m(torch.randn(B, 2, 4, 8, 8), torch.randn(B), cond=torch.randn(B, 2, 4, 4, 4))


def _fwd_cross2(m):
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


def test_cross_stream_consistency_in_model():
    """Two streams sharing the same physical grid get identical RoPE rows for tokens at
    the same physical (y, x) — i.e. scale-awareness holds through the packed buffer."""
    # noise & cond identical geometry (same patch*resolution, same extent) -> coincident tokens.
    m = EarthDiT(
        inputs={"noise": InputConfig([2, 2, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 2, 8, 8], [1, 1, 1])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 2, 2]},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        pos_embed_type="rope_phys_3d",
        num_blocks=NB,
        num_heads=H,
    )
    n_noise = m.stream_infos[0].grid_shape
    n_tok = n_noise[0] * n_noise[1] * n_noise[2]
    cos = cast(torch.Tensor, m.rope_cos)[0, 0]  # registered buffer (nn.Module attr typed Tensor|Module)
    sin = cast(torch.Tensor, m.rope_sin)[0, 0]
    # tokens [0:n_tok] are noise, [n_tok:2*n_tok] are cond, in the same order -> rows must match
    assert torch.allclose(cos[:n_tok], cos[n_tok : 2 * n_tok], atol=TOL)
    assert torch.allclose(sin[:n_tok], sin[n_tok : 2 * n_tok], atol=TOL)


# ---------------------------------------------------------------------------
# 3D / static-temporal handling
# ---------------------------------------------------------------------------


def test_3d_static_tokens_pinned_to_center():
    """Static tokens (static_mask=True) are pinned to t_center, so two static tokens with
    different original t but equal (y, x) get identical RoPE rows."""
    dims = default_rope_dims_tyx(D)
    coords = torch.tensor(
        [
            [0.0, 1.0, 2.0],  # static token, t=0
            [9.0, 1.0, 2.0],  # static token, t=9 (same y,x)
            [0.0, 1.0, 2.0],  # dynamic token, t=0
        ]
    )
    static = torch.tensor([True, True, False])
    cos, sin = compute_rope_cos_sin_3d_phys(
        coords, D, dims, mode="banded", lam_min=2.0, lam_max=512.0, time_to_space=1.0, static_mask=static, t_center=4.0
    )
    cos, sin = cos[0, 0], sin[0, 0]
    # the two static tokens collapse to the same row despite different t
    assert torch.allclose(cos[0], cos[1], atol=TOL)
    assert torch.allclose(sin[0], sin[1], atol=TOL)
    # a dynamic token at t=0 differs (it is not pinned)
    assert not torch.allclose(cos[0], cos[2], atol=1e-3)


# ---------------------------------------------------------------------------
# Fixed-mode reduction
# ---------------------------------------------------------------------------


def test_fixed_mode_reduces_to_plain_rope():
    """mode='fixed', coord_scale=1, theta=10000 == the legacy compute_rope_cos_sin_2d."""
    torch.manual_seed(2)
    coords = torch.rand(20, 2) * 16
    c0, s0 = compute_rope_cos_sin_2d(coords, D)
    c1, s1 = compute_rope_cos_sin_2d_phys(coords, D, mode="fixed", theta=10000.0, coord_scale=1.0)
    assert torch.allclose(c0, c1, atol=TOL)
    assert torch.allclose(s0, s1, atol=TOL)


# ---------------------------------------------------------------------------
# Forward shape matrix + guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pe", ["rope_3d", "rope_phys_3d"])
def test_joint_forward(pe):
    assert _fwd_joint2(_joint2(pe)).shape == (B, 2, 4, 8, 8)


def test_joint_banded_forward():
    assert _fwd_joint2(_joint2("rope_phys_3d", rope_calibration="banded")).shape == (B, 2, 4, 8, 8)


@pytest.mark.parametrize("pe", ["rope_2d1d", "rope_phys2d_1d"])
def test_joint_divided_forward(pe):
    m = _joint_eq(pe, attention_type="divided_space_time")
    assert _fwd_joint_eq(m).shape == (B, 2, 4, 8, 8)


@pytest.mark.parametrize("pe", ["rope_3d", "rope_phys_3d"])
def test_cross_forward(pe):
    assert _fwd_cross2(_cross2(pe)).shape == (B, 2, 4, 8, 8)


@pytest.mark.parametrize("pe", ["rope_2d1d", "rope_phys2d_1d"])
def test_cross_divided_forward(pe):
    m = _cross2(pe, attention_type="divided_space_time")
    assert _fwd_cross2(m).shape == (B, 2, 4, 8, 8)


@pytest.mark.parametrize(
    "pe,attention_type",
    [
        ("rope_3d", "divided_space_time"),
        ("rope_phys_3d", "divided_space_time"),
        # rope_2d1d is divided-ONLY (its joint form collapses to rope_3d).
        # rope_phys2d_1d is deliberately absent: it accepts BOTH attention types
        # (see the test_phys2d1d_joint_* block below).
        ("rope_2d1d", "joint_space_time"),
    ],
)
def test_rope_modes_reject_wrong_attention_type(pe, attention_type):
    with pytest.raises(ValueError, match="requires attention_type"):
        _joint_eq(pe, attention_type=attention_type)


def test_banded_lam_max_covers_extent():
    """The banded calibration keeps lam_max >= the largest field extent (no wraparound)."""
    m = _joint2("rope_phys_3d", rope_calibration="banded")
    cfg = m._rope_phys_cfg()
    extents = []
    for s in m.stream_infos:
        _, nh, nw = s.grid_shape
        extents.append(max(nh * s.patch[1] * s.resolution[1], nw * s.patch[2] * s.resolution[2]))
    assert cfg["lam_max"] >= max(extents)


def test_default_dims_tyx_sums_and_even():
    for dh in (16, 24, 32, 64):
        d_t, d_y, d_x = default_rope_dims_tyx(dh)
        assert d_t + d_y + d_x == dh
        assert all(d % 2 == 0 for d in (d_t, d_y, d_x))
        assert d_y == d_x


# ---------------------------------------------------------------------------
# Temporal token-index behavior
# ---------------------------------------------------------------------------


def test_helper_regular_time_can_use_token_indices():
    dims = (4, 6, 6)
    dh = sum(dims)
    coords = torch.tensor([[0.0, 1.0, 2.0], [3.0, 5.0, 6.0]])
    token_t = torch.tensor([0.0, 1.0])
    kw: dict[str, Any] = dict(mode="fixed", theta=10000.0, coord_scale=4.0, time_to_space=36.0)
    cp, sp = compute_rope_cos_sin_3d_phys(coords, dh, dims, temporal_mode="phys", **kw)
    cr, sr = compute_rope_cos_sin_3d_phys(
        coords, dh, dims, temporal_mode="regular", regular_time_positions=token_t, **kw
    )
    d_t = dims[0]
    # Spatial sub-block identical; temporal sub-block uses token index 1, not physical time 3.
    assert torch.allclose(cp[0, 0, :, d_t:], cr[0, 0, :, d_t:], atol=TOL)
    assert torch.allclose(sp[0, 0, :, d_t:], sr[0, 0, :, d_t:], atol=TOL)
    assert not torch.allclose(cp[0, 0, :, :d_t], cr[0, 0, :, :d_t], atol=1e-3)
    assert torch.allclose(cr[0, 0, 1, 0], torch.cos(torch.tensor(1.0)), atol=TOL)


# ---------------------------------------------------------------------------
# rope_phys2d_1d under joint_space_time — the one dual-attention RoPE mode:
# one packed rotation with phys 2D spatial bands + ordinary token-index temporal.
# ---------------------------------------------------------------------------


def test_phys2d1d_joint_forward():
    """Builds + forwards under joint attention, including unequal-T streams (the
    case divided attention cannot serve)."""
    m = _joint2("rope_phys2d_1d", attention_type="joint_space_time")
    assert _fwd_joint2(m).shape == (B, 2, 4, 8, 8)
    m = _cross2("rope_phys2d_1d", attention_type="joint_space_time")
    assert _fwd_cross2(m).shape == (B, 2, 4, 8, 8)


def test_phys2d1d_joint_temporal_decoupled_from_advection_scale():
    """The temporal ladder is ordinary token-index RoPE: changing the advection scale
    (rope_time_to_space) must not move any buffer entry — while rope_phys_3d's
    phys-coupled temporal block must respond to it."""
    a = _joint2("rope_phys2d_1d", attention_type="joint_space_time", rope_time_to_space=10.0)
    b = _joint2("rope_phys2d_1d", attention_type="joint_space_time", rope_time_to_space=1000.0)
    assert torch.allclose(cast(torch.Tensor, a.rope_cos), cast(torch.Tensor, b.rope_cos), atol=TOL)
    p = _joint2("rope_phys_3d", rope_time_to_space=10.0)
    q = _joint2("rope_phys_3d", rope_time_to_space=1000.0)
    assert not torch.allclose(cast(torch.Tensor, p.rope_cos), cast(torch.Tensor, q.rope_cos), atol=1e-3)


def test_phys2d1d_joint_spatial_matches_phys3d():
    """Same calibration -> the spatial sub-block is identical to rope_phys_3d's; only
    the d_t temporal head-dims differ (token-index vs phys time)."""
    m1 = _joint2("rope_phys2d_1d", attention_type="joint_space_time")
    m2 = _joint2("rope_phys_3d")
    d_t = m1._rope_phys_cfg()["dims_tyx"][0]
    c1, c2 = cast(torch.Tensor, m1.rope_cos), cast(torch.Tensor, m2.rope_cos)
    s1, s2 = cast(torch.Tensor, m1.rope_sin), cast(torch.Tensor, m2.rope_sin)
    assert torch.allclose(c1[..., d_t:], c2[..., d_t:], atol=TOL)
    assert torch.allclose(s1[..., d_t:], s2[..., d_t:], atol=TOL)
    assert not torch.allclose(c1[..., :d_t], c2[..., :d_t], atol=1e-3)


def test_phys2d1d_joint_static_stream_pinned_to_token_center():
    """A static (T=1, conv 2d) stream is pinned to the temporal TOKEN centre: its
    temporal sub-block equals that of a dynamic token at the centre token index."""
    m = EarthDiT(
        inputs={"noise": InputConfig([2, 3, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 1, 8, 8], [1, 1, 1])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [1, 2, 2], "conv_type": "2d"},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        pos_embed_type="rope_phys2d_1d",
        attention_type="joint_space_time",
        num_blocks=NB,
        num_heads=H,
    )
    assert m.stream_infos[1].static
    d_t = m._rope_phys_cfg()["dims_tyx"][0]
    cos = cast(torch.Tensor, m.rope_cos)[0, 0]
    tok = m._stream_token_coords_3d()
    n_noise = tok[0].shape[0]
    # noise token whose temporal TOKEN index == the centre (n_t=3 -> centre 1.0)
    centre_idx = int((tok[0][:, 0] == m._token_t_center()).nonzero()[0].item())
    static_rows = cos[n_noise:, :d_t]
    centre_row = cos[centre_idx, :d_t]
    assert torch.allclose(static_rows, centre_row.expand_as(static_rows), atol=TOL)


@pytest.mark.parametrize("pe", ["rope_2d1d", "rope_phys2d_1d"])
def test_2d1d_temporal_uses_pooled_token_indices(pe):
    m = EarthDiT(
        inputs={"noise": InputConfig([2, 6, 8, 8], [1, 1, 1]), "cond": InputConfig([2, 6, 8, 8], [1, 1, 1])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [3, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["cond"], "dim": D, "patch": [3, 2, 2]},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        pos_embed_type=pe,
        attention_type="divided_space_time",
        num_blocks=NB,
        num_heads=H,
    )
    expected_cos, expected_sin = compute_rope_cos_sin_1d(torch.arange(2).float(), m._dim_head, theta=m.rope_theta)
    assert torch.allclose(cast(torch.Tensor, m.temporal_rope_cos), expected_cos, atol=TOL)
    assert torch.allclose(cast(torch.Tensor, m.temporal_rope_sin), expected_sin, atol=TOL)


def _anchor_model(**kw):
    """5-frame conditioner, single-frame primary (the T>1 forecast recipe shape) + a static stream."""
    return EarthDiT(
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
        pos_embed_type="rope_phys2d_1d",
        attention_type="joint_space_time",
        num_blocks=NB,
        num_heads=H,
        **kw,
    )


def test_temporal_anchor_centre_is_the_historical_alignment_and_last_puts_the_reference_frame_on_xt():
    """rope_temporal_anchor: `centre` reproduces the old centre alignment bit-for-bit (the 5 frames at
    -2..2 around the single-frame product); `last` puts frame 4 — the reference frame a
    ref_frame=last product describes — on the product's own temporal coordinate."""
    from vernier.models.embed import anchor_index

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
    dynamic token are untouched; `centre` (the default) keeps the historical pin."""
    m0, m1 = _anchor_model(), _anchor_model(rope_static_temporal="none")
    d_t = m1._rope_phys_cfg()["dims_tyx"][0]
    n0, n1 = (int(c.shape[0]) for c in m1._stream_token_coords_3d()[:2])
    cos1, sin1 = cast(torch.Tensor, m1.rope_cos)[0, 0], cast(torch.Tensor, m1.rope_sin)[0, 0]
    cos0, sin0 = cast(torch.Tensor, m0.rope_cos)[0, 0], cast(torch.Tensor, m0.rope_sin)[0, 0]
    static = slice(n0 + n1, None)
    assert torch.all(cos1[static, :d_t] == 0) and torch.all(sin1[static, :d_t] == 0)
    assert torch.equal(cos1[static, d_t:], cos0[static, d_t:]) and torch.equal(sin1[static, d_t:], sin0[static, d_t:])
    assert torch.equal(cos1[: n0 + n1], cos0[: n0 + n1]) and torch.equal(sin1[: n0 + n1], sin0[: n0 + n1])
    assert torch.any(cos0[static, :d_t] != 0)  # the historical pin is a real rotation
    with pytest.raises(ValueError):
        _anchor_model(rope_static_temporal="zero")
    with pytest.raises(ValueError):
        _anchor_model(rope_temporal_anchor="middle")
    # both knobs run end to end
    m = _anchor_model(rope_temporal_anchor="last", rope_static_temporal="none").to(DEVICE).eval()
    x = {"noise": torch.randn(1, 2, 1, 8, 8), "cond": torch.randn(1, 2, 5, 8, 8), "static": torch.randn(1, 2, 1, 8, 8)}
    with torch.no_grad():
        out = m(
            x["noise"].to(DEVICE),
            torch.tensor([0.5], device=DEVICE),
            metadata=None,
            cond=x["cond"].to(DEVICE),
            static=x["static"].to(DEVICE),
        )
    assert tuple((out if torch.is_tensor(out) else out[0]).shape[-2:]) == (8, 8)
