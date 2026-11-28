"""Multi-stream Encoder (``MSEncoder``): a multi-stream DiT with joint attention over all streams, in one file.

Small helpers first (``modulate``, ``RMSNorm``, ``sdpa``, the feed-forward), then the joint
attention, the transformer block and the full model.

Forward signature (``xt`` is the primary stream's input; every other input is a keyword)::

    out = model(xt, t, metadata=metadata, terrain=terrain, hrrr=hrrr, ...)

Inputs become token streams through a small graph (``inputs`` / ``nodes`` / ``streams`` /
``outputs``): each node patchifies one or more inputs, optionally through a two-stage
``bottleneck_dim`` patch embed. Every block mixes all streams in ONE scaled-dot-product attention
(MMDiT style) with per-stream AdaLN-zero modulation. Positions are rotary: a scale-aware 2-D
rotation of the physical token centres plus a 1-D rotation of the temporal token index
(:mod:`vernier.models.embed`, which also holds the conditioning embedders).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch.nn import ModuleList
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from .conv_decoder import ConvTokenDecoder, align_frames
from .covariate_decoder import CovariateDecoder
from .embed import (
    AdaLNEmbedder,
    TimestepEmbedder,
    anchor_index,
    compute_rope_cos_sin_1d,
    compute_rope_cos_sin_2d_phys,
    default_rope_dims_tyx,
    generate_coords_center_aligned_thw,
    generate_coords_thw,
    res,
    rotate_half,
    thw,
)
from .member_dropout import DropoutConfig, MemberContext, MemberDropout

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def check_fixed_options(where: str, given: Mapping[str, Any], fixed: Mapping[str, tuple | None]) -> None:
    """Validate options that have a single supported value.

    The run configs (and the config stored next to every checkpoint) carry these keys, so they are
    accepted and checked. ``fixed`` maps a key to its supported values, or to ``None`` for a key that
    is accepted with any value and has no effect. Unknown keys and unsupported values raise."""
    for key, value in given.items():
        if key not in fixed:
            raise ValueError(f"{where}: unknown option {key!r} (known: {sorted(fixed)})")
        allowed = fixed[key]
        if allowed is None:
            continue
        if isinstance(value, Sequence) and not isinstance(value, str):
            value = list(value)
        if not any(value == a for a in allowed):
            raise ValueError(f"{where}.{key}={value!r} is not supported (supported: {list(allowed)})")


def _token_parameter(x: Tensor) -> Tensor:
    """Make global ``(B,D)`` or spatial ``(B,N,D)`` modulation broadcastable."""
    if x.ndim == 2:
        return x.unsqueeze(1)
    if x.ndim == 3:
        return x
    raise ValueError(f"token modulation parameters must have shape (B,D) or (B,N,D), got {tuple(x.shape)}")


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """AdaLN affine with global ``(B,D)`` or spatial ``(B,N,D)`` parameters."""
    return x * (1 + _token_parameter(scale)) + _token_parameter(shift)


@dataclass
class MSEncoderState:
    """Tokenized forward state exposed for thin MSEncoder variants.

    Variants may adjust spatially aligned token representations between
    :meth:`MSEncoder.encode_tokens` and :meth:`MSEncoder.run_backbone` without
    duplicating MSEncoder's graph, positional encoding, or output heads.
    """

    node_outputs: dict[str, Tensor]
    stream_tokens: list[Tensor]
    cond: Tensor
    token_masks: tuple[Tensor | None, ...] | None
    batch_size: int
    # Optional variant-owned conditioning of the primary stream, global (B,D) or tokenwise (B,N,D):
    # every block adds the AdaLN deltas its ``spatial_modulation`` head predicts from it.
    spatial_condition: Tensor | None = None
    # Raw model inputs re-read by the decoder skip (conv_decoder.skip_inputs):
    # {input_name: (B, C, T_or_1, H, W)}. None when unused.
    decoder_skips: dict[str, Tensor] | None = None
    dropout_context: MemberContext | None = None


class RMSNorm(nn.Module):
    """RMSNorm over the last dim with a learnable scale (fp32 internals)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dt)


def make_norm(dim: int, use_rmsnorm: bool) -> nn.Module:
    """Block norm: RMSNorm or non-affine LayerNorm (AdaLN supplies the affine)."""
    if use_rmsnorm:
        return RMSNorm(dim)
    return nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)


def sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_bias: Tensor | None = None,
    scale: float | None = None,
    fp32: bool = False,
    dropout_p: float = 0.0,
) -> Tensor:
    """Scaled dot-product attention.

    ``attn_bias`` is an attention mask broadcastable to ``(B, H, N, N)``: an additive float
    mask or a boolean keep-mask (True = attend).
    When ``fp32`` is set, q/k/v are upcast to float32 for the attention matmul
    (numerical stability under mixed precision). ``dropout_p`` is the attention
    dropout probability (the caller is responsible for zeroing it at eval time).
    """
    orig_dtype = q.dtype
    if fp32:
        q, k, v = q.float(), k.float(), v.float()
    if attn_bias is not None:
        if attn_bias.ndim == 3:
            attn_bias = attn_bias.unsqueeze(1)
        if attn_bias.dtype != torch.bool:
            attn_bias = attn_bias.to(q.dtype)
    # Inside an enclosing autocast region SDPA re-casts fp32 inputs to the autocast dtype, which would
    # make `fp32` a silent no-op: run it with autocast off.
    with torch.autocast(device_type=q.device.type, enabled=False) if fp32 else nullcontext():
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=scale, dropout_p=dropout_p)
    return out.to(orig_dtype)


_FLEX_COMPILED = None


def flex_sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_mask: BlockMask,
    scale: float | None = None,
    fp32: bool = False,
) -> Tensor:
    """flex_attention with a precomputed :class:`BlockMask`.

    A dense SDPA ``attn_mask`` drops attention off the flash backend, while a BlockMask
    keeps block-sparse flash-class kernels on GPU. No dropout.
    """
    orig_dtype = q.dtype
    if fp32:
        q, k, v = q.float(), k.float(), v.float()
    if torch.compiler.is_compiling() or not q.is_cuda:
        fn = flex_attention  # outer compile traces the HOP; eager CPU for tests
    else:
        global _FLEX_COMPILED
        if _FLEX_COMPILED is None:
            _FLEX_COMPILED = torch.compile(flex_attention, dynamic=False)
        fn = _FLEX_COMPILED
    # As in `sdpa`: the upcast only takes effect with the enclosing autocast off.
    with torch.autocast(device_type=q.device.type, enabled=False) if fp32 else nullcontext():
        out = cast(Tensor, fn(q, k, v, block_mask=block_mask, scale=scale))
    return out.to(orig_dtype)


@dataclass
class PermutedBlockMask:
    """A flex :class:`BlockMask` defined over a PERMUTED packed token order.

    Inference-only (domain attention of tiled inference): ``perm`` reorders the packed
    ``[stream0 | stream1 | ...]`` tokens into spatially compact groups so that
    128-token blocks can be skipped; ``inverse`` restores the packed order. The
    permutation is applied to q/k/v after RoPE, so positions are unaffected.
    """

    block_mask: BlockMask
    perm: Tensor
    inverse: Tensor


class MLP(nn.Module):
    """Standard GELU feed-forward (tanh-approx GELU, à la SD3)."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = MemberDropout()

    def forward(self, x: Tensor, dropout_context: MemberContext | None = None) -> Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x)), dropout_context))


class AdaLNModulation(nn.Module):
    """Project conditioning -> 6 modulation params (zero-init -> identity at start)."""

    def __init__(self, dim: int, dim_cond: int):
        super().__init__()
        self.linear = nn.Linear(dim_cond, 6 * dim, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, cond: Tensor) -> tuple[Tensor, ...]:
        if cond.dim() == 1:
            cond = cond.unsqueeze(0)
        return self.linear(F.silu(cond)).chunk(6, dim=-1)


class FinalLayerModulation(nn.Module):
    """Conditioning -> 2 modulation params (shift/scale) for the FINAL norm — the
    DiT/JiT ``FinalLayer`` adaLN (no gate; the output head is zero-init instead).
    Zero-init -> the final norm starts unmodulated."""

    def __init__(self, dim: int, dim_cond: int):
        super().__init__()
        self.linear = nn.Linear(dim_cond, 2 * dim, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, cond: Tensor) -> tuple[Tensor, ...]:
        if cond.dim() == 1:
            cond = cond.unsqueeze(0)
        return self.linear(F.silu(cond)).chunk(2, dim=-1)


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class InputConfig:
    """A raw data tensor from the dataloader.

    ``size`` is ``[C, T, H, W]``; ``resolution`` is the physical extent
    multiplier ``[R_t, R_h, R_w]`` used by the physical RoPE.
    """

    size: list[int]
    resolution: list[int] = field(default_factory=lambda: [1, 1, 1])
    # Optional channel view of a loader stream. Splitting after normalization/crop
    # shares one source read and preserves per-variable station masks.
    source_stream: str | None = None
    source_channels: list[int] | None = None

    @property
    def channels(self) -> int:
        return self.size[0]

    @property
    def spatial_size(self) -> list[int]:
        return self.size[1:]


@dataclass
class StreamInfo:
    """Derived per-stream geometry (computed at construction).

    ``static`` marks a time-invariant stream (a ``conv_type=='2d'`` patchify, always
    ``T==1``). The temporal RoPE pins static tokens to the anchor frame, or leaves them
    temporally neutral (``rope_static_temporal``).
    """

    dim: int
    grid_shape: tuple[int, int, int]
    patch: list[int]
    resolution: list[int]
    spatial_size: list[int]
    static: bool = False

    @property
    def num_tokens(self) -> int:
        t, h, w = self.grid_shape
        return t * h * w


def _build_patchify(name, cfg, input_configs, bottleneck_dim: int | None = None) -> tuple[nn.Module, StreamInfo]:
    """3D (or 2D for T-axis) conv that turns raw inputs into a token sequence.

    When ``bottleneck_dim`` is set, the patch embed is a JiT-style two-stage
    bottleneck: a patchify conv ``channels -> bottleneck_dim`` followed by a
    ``1`` (1x1 / 1x1x1) conv ``bottleneck_dim -> dim``.
    """
    inp_names = cfg["inputs"]
    dim = cfg["dim"]
    patch = cfg["patch"]
    conv_type = cfg.get("conv_type", "3d")

    total_channels = 0
    ref_spatial = ref_resolution = None
    for inp_name in inp_names:
        if inp_name not in input_configs:
            raise ValueError(f"Patchify '{name}' references unknown input '{inp_name}' ({list(input_configs)})")
        icfg = input_configs[inp_name]
        total_channels += icfg.channels
        if ref_spatial is None:
            ref_spatial, ref_resolution = icfg.spatial_size, icfg.resolution
        else:
            if icfg.spatial_size != ref_spatial:
                raise ValueError(f"Patchify '{name}': input '{inp_name}' spatial {icfg.spatial_size} != {ref_spatial}")
            if icfg.resolution != ref_resolution:
                raise ValueError(
                    f"Patchify '{name}': input '{inp_name}' resolution {icfg.resolution} != {ref_resolution}"
                )
    assert ref_spatial is not None and ref_resolution is not None, f"Patchify '{name}': no inputs"
    assert all(s >= p for s, p in zip(ref_spatial, patch)), (
        f"Patchify '{name}': patch {list(patch)} exceeds input size {list(ref_spatial)} (zero tokens)"
    )
    grid_shape = tuple(s // p for s, p in zip(ref_spatial, patch))
    Conv = nn.Conv2d if conv_type == "2d" else nn.Conv3d
    kernel = patch[1:] if conv_type == "2d" else patch
    module: nn.Module
    if bottleneck_dim is None:
        module = Conv(total_channels, dim, kernel_size=kernel, stride=kernel)
    else:
        module = nn.Sequential(
            Conv(
                total_channels,
                bottleneck_dim,
                kernel_size=kernel,
                stride=kernel,
                bias=False,
            ),
            Conv(bottleneck_dim, dim, kernel_size=1, stride=1),
        )

    # A 2D patchify is a spatial-only (static) stream.
    info = StreamInfo(
        dim,
        grid_shape,
        list(patch),
        list(ref_resolution),  # type: ignore[arg-type]
        list(ref_spatial),  # type: ignore[arg-type]
        static=(conv_type == "2d"),
    )
    return module, info


# ---------------------------------------------------------------------------
# Joint attention: N streams, independent dims, one SDPA
# ---------------------------------------------------------------------------


class JointAttention(nn.Module):
    """Joint attention over the concatenation of all streams' tokens.

    Each stream projects its own ``dim_m`` into a shared inner dim
    ``dim_head * heads``, q/k/v are concatenated along the token axis, a single
    SDPA mixes everything, then outputs are split back and projected to each
    stream's own dim. Supports heterogeneous stream dims.
    """

    def __init__(
        self,
        dim_inputs: tuple[int, ...],
        heads: int,
        attn_fp32: bool = False,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        assert dim_inputs[0] % heads == 0, f"Primary stream dim {dim_inputs[0]} must be divisible by heads={heads}"
        self.num_inputs = len(dim_inputs)
        self.heads = heads
        # JiT-style: head dim is derived from num_heads (primary stream sets it).
        self.dim_head = dim_inputs[0] // heads
        self.scale = self.dim_head**-0.5
        self.attn_fp32 = attn_fp32
        self.attn_drop = attn_drop

        dim_inner = self.dim_head * heads
        self.to_qkv = ModuleList([nn.Linear(d, dim_inner * 3, bias=qkv_bias) for d in dim_inputs])
        self.to_out = ModuleList([nn.Linear(dim_inner, d, bias=False) for d in dim_inputs])

    def _build_attn_mask(
        self,
        masks: tuple[Tensor | None, ...] | None,
        split_sizes: list[int],
        B: int,
        device,
        dtype,
        keep_mask: Tensor | None = None,
    ) -> Tensor | None:
        """The additive attention mask, or ``None`` without any mask.

        ``masks`` is one ``(B, N_m)`` boolean keep-mask per stream (True = attend),
        or ``None`` entries for unmasked streams; it gives a mask of shape
        ``(B, 1, 1, N_total)`` over the keys. ``keep_mask`` is an optional dense
        ``(1, 1, N, N)`` boolean keep-mask over query/key pairs.
        """
        attn_mask = None
        if keep_mask is not None:
            attn_mask = torch.zeros(1, 1, *keep_mask.shape[-2:], dtype=dtype, device=device)
            attn_mask = attn_mask.masked_fill(~keep_mask.to(device), float("-inf"))
        if masks is None:
            return attn_mask
        keep_parts = [
            torch.ones(B, n, dtype=torch.bool, device=device) if m is None else m.to(device=device, dtype=torch.bool)
            for m, n in zip(masks, split_sizes)
        ]
        keep = torch.cat(keep_parts, dim=1)  # (B, N_total)
        additive = torch.zeros(B, 1, 1, keep.shape[1], dtype=dtype, device=device)
        additive = additive.masked_fill(~keep[:, None, None, :], float("-inf"))
        return additive if attn_mask is None else attn_mask + additive

    def forward(
        self,
        inputs: tuple[Tensor, ...],
        masks: tuple[Tensor | None, ...] | None = None,
        rope_freqs: tuple[Tensor, Tensor] | None = None,
        keep_mask: Tensor | PermutedBlockMask | None = None,
    ) -> tuple[Tensor, ...]:
        assert len(inputs) == self.num_inputs

        all_q, all_k, all_v, split_sizes = [], [], [], []
        for x, to_qkv in zip(inputs, self.to_qkv):
            q, k, v = to_qkv(x).chunk(3, dim=-1)
            q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
            k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
            v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
            all_q.append(q)
            all_k.append(k)
            all_v.append(v)
            split_sizes.append(q.shape[2])

        q = torch.cat(all_q, dim=2)
        k = torch.cat(all_k, dim=2)
        v = torch.cat(all_v, dim=2)

        if rope_freqs is not None:
            cos, sin = rope_freqs
            cos, sin = cos.to(q.dtype), sin.to(q.dtype)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin

        if isinstance(keep_mask, PermutedBlockMask):
            assert masks is None, "a PermutedBlockMask takes no token masks"
            perm, inverse = keep_mask.perm.to(q.device), keep_mask.inverse.to(q.device)
            q, k, v = q[:, :, perm], k[:, :, perm], v[:, :, perm]
            out = flex_sdpa(q, k, v, keep_mask.block_mask, scale=self.scale, fp32=self.attn_fp32)[:, :, inverse]
        else:
            attn_mask = self._build_attn_mask(masks, split_sizes, q.shape[0], q.device, q.dtype, keep_mask=keep_mask)
            dropout_p = self.attn_drop if self.training else 0.0
            out = sdpa(
                q,
                k,
                v,
                attn_bias=attn_mask,
                scale=self.scale,
                fp32=self.attn_fp32,
                dropout_p=dropout_p,
            )
        out = rearrange(out, "b h n d -> b n (h d)")
        outs = torch.split(out, split_sizes, dim=1)
        return tuple(to_out(o) for o, to_out in zip(outs, self.to_out))


# ---------------------------------------------------------------------------
# Coordinate / frame-embedding helpers
# ---------------------------------------------------------------------------


def stream_coords_3d(stream_infos, physical: bool, t_anchor="centre") -> list[Tensor]:
    """Per-stream ``(N_m, 3)`` ``[t, y, x]`` voxel-center coords, center-aligned
    to stream 0 in space and anchored on ``t_anchor`` in time (:func:`anchor_index`).
    ``physical=False`` uses unit resolution (token indices).
    """
    primary = stream_infos[0]
    p_thw = thw(primary.spatial_size, primary.patch)
    p_res = res(primary.patch, primary.resolution if physical else (1, 1, 1))
    coords = [generate_coords_thw(p_thw, p_res)]
    for s in stream_infos[1:]:
        s_thw = thw(s.spatial_size, s.patch)
        s_res = res(s.patch, s.resolution if physical else (1, 1, 1))
        coords.append(generate_coords_center_aligned_thw(s_thw, s_res, p_thw, p_res, t_anchor))
    return coords


def spatial_yx(stream_infos, coords_3d: list[Tensor]) -> Tensor:
    """Packed ``(S_total, 2)`` ``(y, x)`` coords from the first frame of each stream."""
    spatial = []
    for sinfo, c in zip(stream_infos, coords_3d):
        _, n_h, n_w = sinfo.grid_shape
        spatial.append(c[: n_h * n_w, 1:])
    return torch.cat(spatial, dim=0)


def map_frame_embed_to_stream_time(frame_embed: Tensor, stream_time_tokens: int) -> Tensor:
    if frame_embed.ndim != 3:
        raise ValueError("frame_embed must have shape (B, T, D)")
    if frame_embed.shape[1] == stream_time_tokens:
        return frame_embed
    return F.interpolate(
        frame_embed.transpose(1, 2),
        size=stream_time_tokens,
        mode="linear",
        align_corners=False,
    ).transpose(1, 2)


def add_frame_embeddings_multiframe(
    tokens: list[Tensor], stream_infos, frame_embed: Tensor, names=None
) -> list[Tensor]:
    """Add a ``(B, T, D)`` per-frame embedding to the MULTI-FRAME streams only.

    A single-frame stream (terrain, AEF, xt, the physics mean) is temporally neutral by
    construction, and interpolating T frames down to one would inject an averaged time signal
    into a static field — so it is left untouched. Every stream that does carry the window must
    share the embedder's dim (the coarse hrrr + aux do); a mismatch raises. This rule is shared by
    MSEncoder and FGNMSEncoder."""
    out, bad = [], []
    for i, (tok, info) in enumerate(zip(tokens, stream_infos)):
        if info.grid_shape[0] < 2:
            out.append(tok)
        elif info.dim != frame_embed.shape[-1]:
            bad.append(f"{names[i] if names else i} (dim {info.dim})")
            out.append(tok)
        else:
            out.append(add_frame_embeddings([tok], [info], frame_embed)[0])
    if bad:
        raise ValueError(
            f"frame_embedder dim {frame_embed.shape[-1]} does not match multi-frame streams {bad}; "
            "every stream carrying a time window must share the frame embedder's dim"
        )
    return out


def add_frame_embeddings(tokens: list[Tensor], stream_infos, frame_embed: Tensor) -> list[Tensor]:
    """Add a ``(B, T, D)`` per-frame embedding to each stream's tokens along time."""
    updated = []
    for tok, sinfo in zip(tokens, stream_infos):
        n_t, n_h, n_w = sinfo.grid_shape
        stream_frame = map_frame_embed_to_stream_time(frame_embed, n_t)
        if stream_frame.shape[-1] != tok.shape[-1]:
            raise ValueError(f"frame_embed dim {stream_frame.shape[-1]} != token dim {tok.shape[-1]}")
        tok_grid = tok.reshape(tok.shape[0], n_t, n_h, n_w, tok.shape[-1])
        tok_grid = tok_grid + stream_frame[:, :, None, None, :]
        updated.append(tok_grid.reshape(tok.shape[0], -1, tok.shape[-1]))
    return updated


# ---------------------------------------------------------------------------
# Transformer block (MMDiT-style, per-modality AdaLN-zero)
# ---------------------------------------------------------------------------


class MSEncoderBlock(nn.Module):
    def __init__(
        self,
        dim_modalities: tuple[int, ...],
        dim_cond: int,
        heads: int,
        use_rmsnorm: bool = False,
        attn_fp32: bool = False,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.num_modalities = len(dim_modalities)

        self.ada_mods = ModuleList([AdaLNModulation(d, dim_cond) for d in dim_modalities])
        self.attn_norms = ModuleList([make_norm(d, use_rmsnorm) for d in dim_modalities])
        self.ff_norms = ModuleList([make_norm(d, use_rmsnorm) for d in dim_modalities])

        self.attn = JointAttention(dim_modalities, heads, attn_fp32, qkv_bias, attn_drop)

        self.ffns = ModuleList([MLP(d, mlp_ratio) for d in dim_modalities])
        # Thin MSEncoder variants may attach a pointwise module here. Keeping the
        # hook null adds no parameters or state-dict keys to ordinary MSEncoder.
        self.spatial_modulation: nn.Module | None = None

    def forward(
        self,
        tokens: list[Tensor],
        cond: Tensor,
        rope_freqs: tuple[Tensor, Tensor] | None = None,
        modality_masks: tuple[Tensor | None, ...] | None = None,
        keep_mask: Tensor | PermutedBlockMask | None = None,
        spatial_condition: Tensor | None = None,
        dropout_context: MemberContext | None = None,
    ) -> list[Tensor]:
        # Modulation parameters of every stream from the shared (B, D) conditioning vector.
        mods = [m(cond) for m in self.ada_mods]
        if spatial_condition is not None:
            if self.spatial_modulation is None:
                raise RuntimeError("FGN block conditioning was provided without an AdaLN modulation module")
            expected = {(tokens[0].shape[0], tokens[0].shape[-1]), tuple(tokens[0].shape)}
            if tuple(spatial_condition.shape) not in expected:
                raise ValueError(
                    "primary FGN AdaLN conditioning must be global (B,D) or match the primary token shape (B,N,D); "
                    f"got {tuple(spatial_condition.shape)}, expected one of {sorted(expected)}"
                )
            spatial_deltas = self.spatial_modulation(spatial_condition)
            if len(spatial_deltas) != 6:
                raise ValueError(f"FGN AdaLN modulation must return 6 tensors, got {len(spatial_deltas)}")
            mods[0] = tuple(
                _token_parameter(base) + _token_parameter(delta) for base, delta in zip(mods[0], spatial_deltas)
            )
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = zip(*mods)

        normed = [modulate(norm(t), sh, sc) for norm, t, sh, sc in zip(self.attn_norms, tokens, shift_msa, scale_msa)]
        attn_outs = self.attn(tuple(normed), masks=modality_masks, rope_freqs=rope_freqs, keep_mask=keep_mask)
        # Gate + Residual
        tokens = [t + _token_parameter(g) * a for t, g, a in zip(tokens, gate_msa, attn_outs)]
        # Pre-FF norm + modulate
        ff_normed = [modulate(norm(t), sh, sc) for norm, t, sh, sc in zip(self.ff_norms, tokens, shift_mlp, scale_mlp)]
        ff_outs = [ff(x, dropout_context) for ff, x in zip(self.ffns, ff_normed)]
        # Gate + Residual
        tokens = [t + _token_parameter(g) * f for t, g, f in zip(tokens, gate_mlp, ff_outs)]
        return tokens


# ---------------------------------------------------------------------------
# MSEncoder
# ---------------------------------------------------------------------------

# Model options with a single supported value (None: accepted, no effect); see check_fixed_options.
_FIXED_MODEL_OPTIONS: dict[str, tuple | None] = {
    "conditionals_attention": ("joint",),
    "pos_embed_type": ("rope_phys2d_1d",),
    "attention_type": ("joint_space_time",),
    "qk_norm": (False,),
    "qk_norm_type": (None,),
    "fuse_terrain_aef": (False,),
    "pixel_decoder": (None,),
    "alibi_time_to_space": None,
}

# ``conv_decoder`` options of ``head: covariate`` with a single supported value. Together they
# select the decoder :class:`CovariateDecoder` implements.
_FIXED_COVARIATE_OPTIONS: dict[str, tuple | None] = {
    "coarse": ("token",),
    "smooth_px": (0,),
    "prior_gain": (False,),
    "static_bands": (1,),
    "psi_prior_bands": (True,),
    "psi_band_sigmas": ([],),
    "psi_use_static": (False,),
    "token_proj": (False,),
    "token_context": (False,),
    "phi_split": (True,),
}


class MSEncoder(nn.Module):
    """Multi-stream DiT: MMDiT-style joint attention over all streams with per-stream
    AdaLN-zero blocks, physical 2-D + temporal-index 1-D RoPE, a final-norm + output head
    per entry of ``outputs``.

    ``conv_decoder`` replaces the per-patch unpatchify by a decoder that reads the final
    tokens and the raw ``skip_inputs`` at output resolution (``head: covariate`` or ``conv``).
    ``input_dropout`` zeroes whole inputs per sample in training. ``attention_override``
    (an attribute, inference only) restricts the joint attention to a dense keep-mask or a
    :class:`PermutedBlockMask`; :meth:`set_rope_spatial_coords` replaces the centre-aligned
    token positions by real ones.
    """

    VALID_ROPE_CALIBRATION = ("fixed", "banded")

    rope_cos: Tensor
    rope_sin: Tensor

    def __init__(
        self,
        inputs: dict[str, InputConfig | dict],
        nodes: dict[str, dict],
        streams: list[str],
        outputs: list[dict],
        rope_norm: str | float = "primary",
        rope_calibration: str = "fixed",
        rope_theta: float = 10000.0,
        rope_temporal_anchor: str | int = "centre",
        rope_static_temporal: str = "centre",
        adaln_embedder: nn.Module | None = None,
        frame_embedder: nn.Module | None = None,
        num_blocks: int = 8,
        num_heads: int = 8,
        use_rmsnorm: bool = False,
        attn_fp32: bool = False,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        mlp_ratio: float = 4.0,
        bottleneck_dim: int | None = None,
        zero_init_output: bool = True,
        conv_decoder: Mapping[str, Any] | None = None,
        dropout: Mapping[str, Any] | None = None,
        input_dropout: Mapping[str, float] | None = None,
        **fixed_options: Any,
    ) -> None:
        super().__init__()
        check_fixed_options("model", fixed_options, _FIXED_MODEL_OPTIONS)
        # JiT/DiT FinalLayer "-Zero": zero-init the unpatchify heads so the model
        # output is exactly 0 at init (the optimal constant v-predictor for centered
        # targets). False -> heads keep their default init (non-zero init output);
        # the block/final adaLN modulations stay zero-init either way.
        self.zero_init_output = bool(zero_init_output)
        if adaln_embedder is None:
            adaln_embedder = AdaLNEmbedder(embedder_list=[TimestepEmbedder(64)])

        self.bottleneck_dim = bottleneck_dim

        # -- normalise InputConfigs --
        self.input_configs: dict[str, InputConfig] = {}
        for name, cfg in inputs.items():
            self.input_configs[name] = cfg if isinstance(cfg, InputConfig) else InputConfig(**cfg)
        # input_dropout: {input: p}, TRAINING ONLY. The raw input is zeroed for a random p of the
        # samples (all channels, frames and pixels) BEFORE both the backbone patchify and the decoder
        # skip, so encoder and decoder see the same absent input and the model learns the input-free path.
        self.input_dropout = {str(k): float(v) for k, v in dict(input_dropout or {}).items()}
        bad_p = [f"{k}={v}" for k, v in self.input_dropout.items() if not 0.0 <= v < 1.0]
        if bad_p:
            raise ValueError(f"input_dropout rates must be in [0, 1), got {bad_p}")
        bad_in = [k for k in self.input_dropout if k not in self.input_configs]
        if bad_in:
            raise ValueError(f"input_dropout names {bad_in}, not model inputs {list(self.input_configs)}")
        if next(iter(self.input_configs), None) in self.input_dropout:
            raise ValueError("input_dropout cannot drop the primary (xt) input: only static / conditioning inputs")

        self.node_defs = dict(nodes)
        self.stream_names = list(streams)
        self.output_defs = list(outputs)
        # -- scale-aware RoPE config --
        assert rope_calibration in self.VALID_ROPE_CALIBRATION, (
            f"Invalid rope_calibration '{rope_calibration}'. Must be one of {self.VALID_ROPE_CALIBRATION}"
        )
        self.rope_norm = rope_norm
        self.rope_calibration = rope_calibration
        self.rope_theta = float(rope_theta)
        # Temporal placement of the streams:
        #  rope_temporal_anchor — which frame of a multi-frame stream sits on the primary's frame:
        #    centre | last | first | <int>. A single-frame product at
        #    forecast_corrector.ref_frame=last wants `last`.
        #  rope_static_temporal — static (conv 2d) tokens: centre = pinned to the anchor frame
        #    | none = temporally NEUTRAL (their d_t q/k sub-block is zeroed).
        anchor_index(rope_temporal_anchor, 1)  # validates the spelling
        self.rope_temporal_anchor = rope_temporal_anchor
        if str(rope_static_temporal) not in ("centre", "center", "none"):
            raise ValueError(f"rope_static_temporal must be centre|none, got {rope_static_temporal!r}")
        self.rope_static_temporal = str(rope_static_temporal)
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.adaln_embed_dim = cast(int, adaln_embedder.dim)

        # -- build graph (the bottleneck applies to every patchify) --
        self.node_order = list(self.node_defs)
        self.node_modules = nn.ModuleDict()
        self.node_infos: dict[str, StreamInfo] = {}
        self._node_input_names: dict[str, list[str]] = {}
        for node_name in self.node_order:
            cfg = self.node_defs[node_name]
            if cfg["type"] != "patchify":
                raise ValueError(f"Unknown node type '{cfg['type']}' for node '{node_name}' (only 'patchify')")
            self._node_input_names[node_name] = cfg.get("inputs", [])
            module, info = _build_patchify(node_name, cfg, self.input_configs, self.bottleneck_dim)
            self.node_modules[node_name] = module
            self.node_infos[node_name] = info

        for sname in self.stream_names:
            if sname not in self.node_infos:
                raise ValueError(f"Stream '{sname}' not found. Available: {list(self.node_infos)}")
        self.stream_infos = [self.node_infos[s] for s in self.stream_names]

        dit_dims = tuple(s.dim for s in self.stream_infos)
        assert dit_dims[0] % num_heads == 0, (
            f"Primary stream dim {dit_dims[0]} must be divisible by num_heads={num_heads}"
        )
        self._dim_head = dit_dims[0] // num_heads

        # -- positional embeddings --
        cos, sin = self._rope_cos_sin(self._stream_coords_3d(physical=True))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.adaln_embedder = adaln_embedder
        self.frame_embedder = frame_embedder

        # -- transformer blocks --
        self.blocks = ModuleList(
            [
                MSEncoderBlock(
                    dit_dims,
                    self.adaln_embed_dim,
                    num_heads,
                    use_rmsnorm,
                    attn_fp32,
                    qkv_bias,
                    attn_drop,
                    mlp_ratio,
                )
                for _ in range(num_blocks)
            ]
        )

        # -- final norms + unpatchify heads (one per output) --
        # JiT-style FinalLayer: the final norm is adaLN-modulated (shift/scale from
        # cond, zero-init) and the unpatchify head is zero-init when
        # zero_init_output=True (default; see _initialize_weights), so the model
        # output is EXACTLY zero at init.
        self.final_norms = ModuleList()
        self.final_modulations = ModuleList()
        self.unpatchify_modules = ModuleList()
        self._output_stream_indices: list[int] = []
        for out_cfg in self.output_defs:
            unknown = sorted(set(out_cfg) - {"stream_idx", "out_channels"})
            if unknown:
                raise ValueError(f"outputs entries take stream_idx and out_channels, got {unknown}")
            sidx = out_cfg["stream_idx"]
            sinfo = self.stream_infos[sidx]
            self._output_stream_indices.append(sidx)
            self.final_norms.append(RMSNorm(sinfo.dim))
            self.final_modulations.append(FinalLayerModulation(sinfo.dim, self.adaln_embed_dim))
            self.unpatchify_modules.append(
                nn.ConvTranspose3d(sinfo.dim, out_cfg["out_channels"], kernel_size=sinfo.patch, stride=sinfo.patch)
            )
        self.output_channels = self.output_defs[0]["out_channels"]

        # Inference-only joint-attention mask (domain attention of tiled inference): a dense keep
        # mask (1,1,N,N) or a PermutedBlockMask. Not a parameter/buffer; None = full attention.
        self.attention_override: Tensor | PermutedBlockMask | None = None

        self._initialize_weights()

        # -- decoder of the output tokens (built after the weight init above: it owns its init) --
        self.conv_decoders = nn.ModuleList()
        self.conv_skip_inputs: tuple[str, ...] = ()
        if conv_decoder is not None:
            cd = dict(conv_decoder)
            self.conv_skip_inputs = tuple(cd.pop("skip_inputs", None) or ())
            if len(set(self.conv_skip_inputs)) != len(self.conv_skip_inputs):
                raise ValueError("conv_decoder.skip_inputs must be distinct")
            # Any model input may be a skip: static fields (terrain / embedding) and the primary xt
            # itself (the physics mean in the regression recipes). Dynamic skips take the nearest
            # frame per token frame.
            missing = [name for name in self.conv_skip_inputs if name not in self.input_configs]
            if missing:
                raise ValueError(
                    f"Conv decoder skips {missing} are not enabled model inputs {list(self.input_configs)}"
                )
            head = str(cd.pop("head", "conv"))
            if head not in ("conv", "covariate"):
                raise ValueError(f"conv_decoder.head must be conv|covariate, got {head!r}")
            zero_init = bool(cd.pop("zero_init_output", self.zero_init_output))
            # read by head=conv
            conv_options = {"hidden": int(cd.pop("hidden", 64)), "skip_mode": str(cd.pop("skip_mode", "concat"))}
            # read by head=covariate
            covariate_options = {
                "k": int(cd.pop("k", 8)),
                "head_init_std": float(cd.pop("head_init_std", 0.0) or 0.0),
                "terms": tuple(cd.pop("terms", None) or ("c", "aphi", "bpsi")),
            }
            check_fixed_options("model.conv_decoder", cd, _FIXED_COVARIATE_OPTIONS)
            skip_ch = sum(self.input_configs[name].channels for name in self.conv_skip_inputs)
            for out, sidx, unpatch in zip(self.output_defs, self._output_stream_indices, self.unpatchify_modules):
                info = self.stream_infos[sidx]
                if info.patch[0] != 1 or info.patch[1] != info.patch[2]:
                    raise ValueError("Conv decoder requires temporal patch 1 and equal spatial patches")
                n_out, patch = out["out_channels"], int(info.patch[-1])
                if head == "covariate":
                    self.conv_decoders.append(
                        self._covariate_decoder(info.dim, n_out, patch, zero_init, **covariate_options)
                    )
                else:
                    self.conv_decoders.append(
                        ConvTokenDecoder(
                            info.dim, n_out, patch, skip_ch=skip_ch, zero_init_output=zero_init, **conv_options
                        )
                    )
                # The bypassed unpatchify head keeps its checkpoint keys but is not optimized.
                unpatch.requires_grad_(False)

        self.configure_dropout(dropout)

    def configure_dropout(self, config: Mapping[str, Any] | None) -> None:
        """Attach parameter-free FFN masks without changing existing weight keys."""
        self.dropout_config = DropoutConfig.parse(config)
        for block in self.blocks:
            for ffn in block.ffns:
                ffn.drop = MemberDropout().train(self.training)
        if self.dropout_config.p == 0:
            return
        if self.dropout_config.blocks != "all":
            raise ValueError(f"dropout.blocks={self.dropout_config.blocks!r} is not supported (supported: 'all')")
        indices = []
        for name in self.dropout_config.streams:
            if name not in (*self.noise_stream_names, "terrain", "aef", "hrrr"):
                raise ValueError("dropout.streams supports fine target inputs, terrain, aef and optional hrrr")
            matches = [i for i, node in enumerate(self.stream_names) if self._node_input_names[node] == [name]]
            if len(matches) != 1:
                raise ValueError(f"Dropout input {name!r} needs one enabled dedicated stream")
            indices.append((name, matches[0]))
        for block_idx, block in enumerate(self.blocks):
            for name, stream_idx in indices:
                block.ffns[stream_idx].drop = MemberDropout(
                    self.dropout_config, site=f"block:{block_idx}:input:{name}:ffn"
                ).train(self.training)

    @property
    def noise_stream_names(self) -> list[str]:
        """Input names of the noise/target streams, one per output (in ``output_defs``
        order). The first is the primary (streams[0]), fed positionally as ``xt``; the
        rest are passed as keyword data inputs."""
        return [self._node_input_names[self.stream_names[od["stream_idx"]]][0] for od in self.output_defs]

    @property
    def n_noise_outputs(self) -> int:
        """Number of outputs in the forward's result list."""
        return len(self.output_defs)

    def _initialize_weights(self) -> None:
        """JiT-style weight init (model_jit.py ``initialize_weights``).

        Basic pass: xavier-uniform every backbone ``nn.Linear`` (zero bias) and the
        patchify convs as flattened linears (the DiT/JiT patch-embed treatment).
        Then RE-ZERO the adaLN-Zero pieces the sweep clobbered — block/final
        modulations and the unpatchify heads — so every residual branch AND the
        model output are exactly zero at init. The adaln/frame embedders own their
        init (std=0.02 sinusoidal MLPs, set in their constructors) and are skipped.
        """
        skip: set[int] = {id(m) for m in self.adaln_embedder.modules()}
        if self.frame_embedder is not None:
            skip |= {id(m) for m in self.frame_embedder.modules()}
        for m in self.modules():
            if id(m) in skip:
                continue
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for module in self.node_modules.values():
            for conv in (mm for mm in module.modules() if isinstance(mm, (nn.Conv2d, nn.Conv3d))):
                w = conv.weight.data
                nn.init.xavier_uniform_(w.view(w.shape[0], -1))
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
        # Re-assert adaLN-Zero: every modulation projection -> 0; output heads -> 0
        # unless zero_init_output=False (heads then keep their default init).
        for m in self.modules():
            if isinstance(m, (AdaLNModulation, FinalLayerModulation)):
                nn.init.zeros_(m.linear.weight)
                nn.init.zeros_(m.linear.bias)
        if self.zero_init_output:
            for module in self.unpatchify_modules:
                head = cast(nn.ConvTranspose3d, module)
                nn.init.zeros_(head.weight)
                if head.bias is not None:
                    nn.init.zeros_(head.bias)

    # ------------------------------------------------------------------
    # Positional embeddings
    # ------------------------------------------------------------------

    def _stream_coords_3d(self, physical: bool) -> list[Tensor]:
        return stream_coords_3d(self.stream_infos, physical, self.rope_temporal_anchor)

    def _stream_token_coords_3d(self) -> list[Tensor]:
        """Per-stream post-pooling token coordinates in a shared index frame.

        These are deliberately independent of input patch size and physical resolution:
        time is ``0..T_tokens-1`` and spatial axes are unit-spaced token centers, with
        secondary streams center-aligned to the primary token grid.
        """
        primary = self.stream_infos[0]
        p_thw = primary.grid_shape
        p_res = (1.0, 1.0, 1.0)
        coords = [generate_coords_thw(p_thw, p_res)]
        for s in self.stream_infos[1:]:
            coords.append(
                generate_coords_center_aligned_thw(s.grid_shape, p_res, p_thw, p_res, self.rope_temporal_anchor)
            )
        return coords

    def _token_t_center(self) -> float:
        """The primary stream's anchor frame in the token-index frame — where static tokens are pinned."""
        return float(anchor_index(self.rope_temporal_anchor, int(self.stream_infos[0].grid_shape[0])))

    def _rope_band_kwargs(self) -> dict:
        """Calibration of the spatial RoPE ladder (the kwargs of ``compute_rope_cos_sin_2d_phys``).

        ``coord_scale`` (``rope_norm``: the primary / coarsest / finest stream's token stride, or a
        literal) is the reference token stride for ``mode="fixed"``; ``lam_min``/``lam_max`` bound
        the wavelength ladder for ``mode="banded"``.
        """

        def sp_spacing(s) -> float:
            return float(min(s.patch[1] * s.resolution[1], s.patch[2] * s.resolution[2]))

        def sp_extent(s) -> float:
            _, n_h, n_w = s.grid_shape
            return float(max(n_h * s.patch[1] * s.resolution[1], n_w * s.patch[2] * s.resolution[2]))

        if self.rope_norm == "primary":
            coord_scale = sp_spacing(self.stream_infos[0])
        elif self.rope_norm == "max":
            coord_scale = max(sp_spacing(s) for s in self.stream_infos)
        elif self.rope_norm == "min":
            coord_scale = min(sp_spacing(s) for s in self.stream_infos)
        else:
            coord_scale = float(self.rope_norm)

        finest = min(sp_spacing(s) for s in self.stream_infos)
        max_extent = max(sp_extent(s) for s in self.stream_infos)
        return {
            "mode": self.rope_calibration,
            "theta": self.rope_theta,
            "coord_scale": float(coord_scale),
            "lam_min": float(2.0 * finest),  # Nyquist of the finest stream
            "lam_max": float(2.0 * max_extent),  # the lowest frequency turns <= half a cycle across the field
        }

    def _rope_cos_sin(self, coords_3d: list[Tensor]) -> tuple[Tensor, Tensor]:
        """Packed ``(1, 1, N_total, dim_head)`` cos/sin for per-stream physical ``[t, y, x]`` token coords.

        The head dims split as ``(d_t, d_y, d_x)`` (:func:`default_rope_dims_tyx`): the temporal
        sub-block is an ordinary 1-D RoPE over temporal TOKEN indices (static tokens sit on the
        primary's anchor frame, or are temporally neutral with ``rope_static_temporal="none"``:
        zero cos AND sin there, so no temporal term enters any dot product of theirs); the spatial
        sub-block is the scale-aware 2-D RoPE of the physical ``(y, x)`` positions.
        """
        d_t, d_y, d_x = default_rope_dims_tyx(self._dim_head)
        static = torch.cat(
            [torch.full((c.shape[0],), s.static, dtype=torch.bool) for c, s in zip(coords_3d, self.stream_infos)]
        )
        token_t = torch.cat([c[:, 0] for c in self._stream_token_coords_3d()]).float()
        token_t = torch.where(static, torch.full_like(token_t, self._token_t_center()), token_t)
        cos_t, sin_t = compute_rope_cos_sin_1d(token_t, d_t, theta=self.rope_theta)
        if self.rope_static_temporal == "none":
            cos_t[:, :, static] = 0.0
            sin_t[:, :, static] = 0.0
        yx = torch.cat([c[:, 1:] for c in coords_3d], dim=0)
        cos_s, sin_s = compute_rope_cos_sin_2d_phys(yx, d_y + d_x, **self._rope_band_kwargs())
        return torch.cat([cos_t, cos_s], dim=-1), torch.cat([sin_t, sin_s], dim=-1)

    def set_rope_spatial_coords(self, yx: list[Tensor]) -> None:
        """Replace each stream's spatial token coords.

        Training centre-aligns streams, exact for its concentric crops. A large inference
        domain (tiled inference) passes the REAL token-centre positions instead, ``(N_s, 2)``
        ``(y, x)`` per stream in the same physical units as ``resolution`` (fine pixels). The
        rotation is relative, so only offsets between tokens matter; time coords are unchanged.
        """
        coords = self._stream_coords_3d(physical=True)
        if len(yx) != len(coords) or any(c.shape[0] != p.shape[0] for c, p in zip(coords, yx)):
            raise ValueError("one (N_s, 2) coordinate tensor per stream is required")
        coords = [torch.cat([c[:, :1], p.to(c.dtype)], dim=1) for c, p in zip(coords, yx)]
        cos, sin = self._rope_cos_sin(coords)
        device = self.rope_cos.device
        self.rope_cos, self.rope_sin = cos.to(device), sin.to(device)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _input_dropout(self, all_data: dict[str, Tensor]) -> dict[str, Tensor]:
        """``model.input_dropout``: in training, zero each named input for a random p of the samples."""
        if not self.training:
            return all_data
        for name, p in self.input_dropout.items():
            if p > 0:
                x = all_data[name]
                keep = (torch.rand(x.shape[0], device=x.device) >= p).to(x.dtype)
                all_data[name] = x * keep.view(-1, *([1] * (x.dim() - 1)))
        return all_data

    def encode_tokens(
        self,
        xt: Tensor,
        t: Tensor,
        metadata: dict[str, Any] | None = None,
        token_masks: tuple[Tensor | None, ...] | None = None,
        **data_inputs: Tensor,
    ) -> MSEncoderState:
        """Patchify the inputs, add the frame embeddings and embed the conditioning."""
        all_data = {next(iter(self.input_configs)): xt, **data_inputs}
        for inp_name in self.input_configs:
            if inp_name not in all_data:
                raise ValueError(f"Input '{inp_name}' is configured but was not provided. Got keys: {set(all_data)}")
        all_data = self._input_dropout(all_data)

        B = xt.shape[0]
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(B)

        adaln_meta: dict[str, Any] = {"timestep": t}
        if metadata is not None:
            adaln_meta.update(metadata)
        cond = self.adaln_embedder(adaln_meta)

        # -- run graph --
        node_outputs: dict[str, Tensor] = {}
        for node_name in self.node_order:
            inp_names = self._node_input_names[node_name]
            module = self.node_modules[node_name]
            # A single input is used as is: `cat` would copy it (large for a wide inference domain).
            x = all_data[inp_names[0]] if len(inp_names) == 1 else torch.cat([all_data[n] for n in inp_names], dim=1)
            if self.node_defs[node_name].get("conv_type", "3d") == "2d":
                squeeze_t = x.ndim == 5
                if squeeze_t:
                    x = x.squeeze(2)
                x = module(x)
                if squeeze_t:
                    x = x.unsqueeze(2)
                x = x.flatten(2).transpose(1, 2)
            else:
                x = module(x).flatten(2).transpose(1, 2)
            node_outputs[node_name] = x

        stream_tokens = [node_outputs[s] for s in self.stream_names]

        # -- frame embeddings --
        if self.frame_embedder is not None:
            # the window = the widest stream's T (xt may be single-frame)
            num_frames = max(int(s.grid_shape[0]) for s in self.stream_infos)
            frame_indices = torch.arange(num_frames, device=xt.device).unsqueeze(0).repeat(B, 1)
            frame_meta: dict[str, Any] = {"frame": frame_indices}
            if metadata is not None:
                frame_meta.update(metadata)
            stream_tokens = add_frame_embeddings_multiframe(
                stream_tokens, self.stream_infos, self.frame_embedder(frame_meta), self.stream_names
            )

        return MSEncoderState(
            node_outputs=node_outputs,
            stream_tokens=stream_tokens,
            cond=cond,
            token_masks=token_masks,
            batch_size=B,
            decoder_skips={name: all_data[name] for name in self.conv_skip_inputs} or None,
        )

    def run_backbone(self, state: MSEncoderState) -> list[Tensor]:
        """Run the transformer blocks on the state's tokens. No embedding or final head is applied here."""
        if self.attention_override is not None and state.token_masks is not None:
            raise ValueError("attention_override does not combine with token masks")
        tokens = state.stream_tokens
        for block in self.blocks:
            tokens = block(
                tokens,
                state.cond,
                rope_freqs=(self.rope_cos, self.rope_sin),
                modality_masks=state.token_masks,
                keep_mask=self.attention_override,
                spatial_condition=state.spatial_condition,
                dropout_context=state.dropout_context,
            )
        return tokens

    def _covariate_decoder(
        self, dim: int, n_out: int, patch: int, zero_init: bool, k: int, head_init_std: float, terms: tuple[str, ...]
    ) -> CovariateDecoder:
        """``conv_decoder.head: covariate``: the primary input's skip channels are the prior (ψ's
        input); every other skip input is one group of static covariates with its own φ basis
        (channel positions follow ``skip_inputs`` order)."""
        if not zero_init and head_init_std == 0.0:
            # zero_init_output=false is meant to make ensemble members differ at init, but the
            # covariate head's C / A / B heads start at zero regardless, so from scratch every
            # member is identical at step 0 and the noise parameters get no gradient.
            warnings.warn(
                "zero_init_output=false has no effect on the covariate decoder: its heads start at zero unless "
                "conv_decoder.head_init_std > 0 (or the weights are warm-started)",
                stacklevel=3,
            )
        primary = next(iter(self.input_configs))
        static_groups: dict[str, list[int]] = {}
        prior_idx: list[int] = []
        pos = 0
        for name in self.conv_skip_inputs:
            ch = int(self.input_configs[name].channels)
            if name == primary:
                prior_idx = list(range(pos, pos + ch))
            else:
                static_groups[str(name)] = list(range(pos, pos + ch))
            pos += ch
        if len(prior_idx) != n_out or not static_groups:
            raise ValueError(
                f"conv_decoder.head=covariate needs skip_inputs with {primary!r} (the prior, {n_out} channels) and "
                f"at least one static input, got {list(self.conv_skip_inputs)}"
            )
        return CovariateDecoder(
            dim, n_out, patch, static_groups, prior_idx, k=k, head_init_std=head_init_std, terms=terms
        )

    def _decoder_skip(self, state: MSEncoderState, grid_hw: tuple[int, int], patch) -> Tensor | None:
        """The decoder's skip: every ``conv_decoder.skip_inputs`` tensor resized to the
        output grid (AEF / terrain / xt may differ in resolution but share the crop extent),
        static (T=1) inputs broadcast to the widest T, concatenated on channels."""
        if not self.conv_skip_inputs:
            return None
        assert state.decoder_skips is not None, "conv decoder skips set but the state carries none"
        hw = (grid_hw[0] * int(patch[1]), grid_hw[1] * int(patch[2]))
        parts = []
        for name in self.conv_skip_inputs:
            p = state.decoder_skips[name]
            if tuple(p.shape[-2:]) != hw:
                b, c, t = p.shape[:3]
                p = F.interpolate(p.flatten(1, 2), size=hw, mode="bilinear", align_corners=False)
                p = p.reshape(b, c, t, *hw)
            parts.append(p)
        t_max = max(int(p.shape[2]) for p in parts)
        parts = [align_frames(p, t_max) for p in parts]
        return torch.cat(parts, dim=1)

    def decode_tokens(self, final_tokens: list[Tensor], state: MSEncoderState) -> Tensor | list[Tensor]:
        """Decode the output streams' tokens: final RMSNorm + metadata AdaLN, then the decoder
        (``conv_decoder``) or the per-patch unpatchify."""
        results: list[Tensor] = []
        for out_idx, (sidx, norm, final_mod, unpatch) in enumerate(
            zip(self._output_stream_indices, self.final_norms, self.final_modulations, self.unpatchify_modules)
        ):
            shift, scale = final_mod(state.cond)
            tok = modulate(norm(final_tokens[sidx]), shift, scale)
            sinfo = self.stream_infos[sidx]
            n_t, n_h, n_w = sinfo.grid_shape
            x = tok.transpose(1, 2).reshape(state.batch_size, sinfo.dim, n_t, n_h, n_w)
            if self.conv_decoders:
                results.append(self.conv_decoders[out_idx](x, self._decoder_skip(state, (n_h, n_w), sinfo.patch)))
            else:
                results.append(unpatch(x))

        return results[0] if len(results) == 1 else results

    def forward(
        self,
        xt: Tensor,
        t: Tensor,
        metadata: dict[str, Any] | None = None,
        token_masks: tuple[Tensor | None, ...] | None = None,
        *,
        dropout_context: MemberContext | None = None,
        **data_inputs: Tensor,
    ) -> Tensor | list[Tensor]:
        """Run the standard MSEncoder encode/backbone/decode path."""
        state = self.encode_tokens(xt, t, metadata, token_masks, **data_inputs)
        state = replace(state, dropout_context=dropout_context)
        return self.decode_tokens(self.run_backbone(state), state)
