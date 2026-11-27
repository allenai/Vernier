"""EarthDiT — a multi-stream 3D DiT for spatiotemporal diffusion, in one file.

Layout mirrors LTH14/JiT's ``model_jit.py``: small helpers first (``modulate``,
``RMSNorm``, ``sdpa``, FFNs), then attention, then the transformer blocks, then
the full model. A single :class:`EarthDiT` selects its conditioning attention:

- ``conditionals_attention="joint"`` (default): MMDiT-style joint attention over
  all streams (``EarthDiTBlock`` + ``JointAttention`` / ``SpaceTimeJointAttention``).
- ``conditionals_attention="cross"``: a single noise stream through the backbone
  with one cross-attention to read-only conditioning per block (``EarthDiTCrossBlock``
  + ``CrossAttention``).

Forward signature (``xt`` is the noised input for the primary stream)::

    out = model(xt, t, metadata=metadata, cond=cond, lowres=lowres)

Streams/inputs are a small DAG (``inputs`` / ``nodes`` / ``streams`` / ``outputs``);
patch embeds optionally use a JiT-style ``bottleneck_dim``. Attention uses PyTorch
SDPA only. Positional embeddings (``alibi_phys`` / ``alibi`` / ``sincos`` / RoPE modes)
live in :mod:`earth_dit.earthdit.pos_embed`; conditioning embedders in
:mod:`earth_dit.earthdit.meta_embedding`.
"""

from __future__ import annotations

import hashlib
import math
import os
import warnings
from collections import deque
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
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from .conv_decoder import ConvTokenDecoder, align_frames
from .covariate_decoder import CovariateDecoder
from .embed import (
    AdaLNEmbedder,
    Alibi,
    TimestepEmbedder,
    anchor_index,
    compute_rope_cos_sin_1d,
    compute_rope_cos_sin_1d_phys,
    compute_rope_cos_sin_2d,
    compute_rope_cos_sin_2d_phys,
    compute_rope_cos_sin_3d_phys,
    default_rope_dims_tyx,
    generate_coords_center_aligned_thw,
    generate_coords_thw,
    get_3d_sincos_pos_embed,
    res,
    rotate_half,
    thw,
)
from .member_dropout import DropoutConfig, MemberContext, MemberDropout, _mix32
from .pixel_decoder import PixelDiTDecoder
from .simple_decoder import SimpleCovariateDecoder

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
class EarthDiTState:
    """Tokenized forward state exposed for thin EarthDiT variants.

    Variants may adjust spatially aligned token representations between
    :meth:`EarthDiT.encode_tokens` and :meth:`EarthDiT.run_backbone` without
    duplicating EarthDiT's graph, positional encoding, or output heads.
    """

    node_outputs: dict[str, Tensor]
    stream_tokens: list[Tensor]
    cond: Tensor
    block_cond: Tensor | list[Tensor]
    cond_neutral: Tensor | None
    token_masks: tuple[Tensor | None, ...] | None
    batch_size: int
    # Optional variant-owned, primary-stream conditioning. It may be global
    # (B,D) or tokenwise (B,N,D). Base EarthDiT and additive FGN leave this
    # unset, preserving their original block path.
    spatial_condition: Tensor | None = None
    # Optional variant-owned global conditions keyed by conditioning-stream index.
    global_conditions: dict[int, Tensor] | None = None
    # The raw primary (xt) input at pixel resolution — read by the optional
    # PixelDiT decoder head (vernier/models/pixel_decoder.py) in place of unpatchify.
    primary_input: Tensor | None = None
    # Raw model inputs re-read by the convolutional decoder skip (conv_decoder.skip_inputs):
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


def make_qk_norm(dim_head: int, use_rmsnorm: bool) -> nn.Module:
    """Per-head q/k norm (affine), applied over ``dim_head``."""
    if use_rmsnorm:
        return RMSNorm(dim_head)
    return nn.LayerNorm(dim_head, eps=1e-6)


def sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_bias: Tensor | None = None,
    scale: float | None = None,
    fp32: bool = False,
    dropout_p: float = 0.0,
) -> Tensor:
    """Scaled dot-product attention (the only backend).

    ``attn_bias`` is an attention mask broadcastable to ``(B, H, N, N)`` —
    either an additive float bias (ALiBi) or a boolean keep-mask (True = attend).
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
    # Inside an enclosing autocast region SDPA re-casts fp32 inputs to the autocast dtype, which made
    # `fp32` a silent no-op (Searchlight bf16 / fp32 twins were bit-identical, 2026-11-05): run it with
    # autocast off.
    with torch.autocast(device_type=q.device.type, enabled=False) if fp32 else nullcontext():
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=scale, dropout_p=dropout_p)
    return out.to(orig_dtype)


_FLEX_COMPILED = None


def flex_sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_mask: BlockMask,
    attn_bias: Tensor | None = None,
    scale: float | None = None,
    fp32: bool = False,
) -> Tensor:
    """flex_attention with a precomputed :class:`BlockMask`.

    Used for the directed (noise-isolation) stream mask: a dense SDPA
    ``attn_mask`` would drop attention off the flash backend, while a BlockMask
    keeps block-sparse flash-class kernels on H100/B200. An optional additive
    bias (ALiBi, ``(1,H,N,N)``) is applied via ``score_mod``. No dropout.
    """
    orig_dtype = q.dtype
    if fp32:
        q, k, v = q.float(), k.float(), v.float()
    score_mod = None
    if attn_bias is not None:
        bias = attn_bias.to(dtype=q.dtype, device=q.device)
        if bias.ndim == 3:
            bias = bias.unsqueeze(0)

        def score_mod(score, b, h, q_idx, kv_idx):  # noqa: ANN001
            return score + bias[0, h, q_idx, kv_idx]

    if torch.compiler.is_compiling() or not q.is_cuda:
        fn = flex_attention  # outer compile traces the HOP; eager CPU for tests
    else:
        global _FLEX_COMPILED
        if _FLEX_COMPILED is None:
            _FLEX_COMPILED = torch.compile(flex_attention, dynamic=False)
        fn = _FLEX_COMPILED
    # As in `sdpa`: the upcast only takes effect with the enclosing autocast off.
    with torch.autocast(device_type=q.device.type, enabled=False) if fp32 else nullcontext():
        out = cast(Tensor, fn(q, k, v, score_mod=score_mod, block_mask=block_mask, scale=scale))
    return out.to(orig_dtype)


@dataclass
class PermutedBlockMask:
    """A flex :class:`BlockMask` defined over a PERMUTED packed token order.

    Inference-only (searchlight domain attention): ``perm`` reorders the packed
    ``[stream0 | stream1 | ...]`` tokens into spatially compact groups so that
    128-token blocks can be skipped; ``inverse`` restores the packed order. The
    permutation is applied to q/k/v after RoPE, so positions are unaffected.
    """

    block_mask: BlockMask
    perm: Tensor
    inverse: Tensor


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward (JiT-style ``2/3`` hidden-dim rule)."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(int(dim * mlp_ratio) * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden, bias=True)
        self.w3 = nn.Linear(hidden, dim, bias=True)
        self.drop = MemberDropout()

    def forward(self, x: Tensor, dropout_context: MemberContext | None = None) -> Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(x1) * x2, dropout_context))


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


def make_ffn(dim: int, use_swiglu: bool, mlp_ratio: float) -> SwiGLUFFN | MLP:
    return SwiGLUFFN(dim, mlp_ratio) if use_swiglu else MLP(dim, mlp_ratio)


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
    multiplier ``[R_t, R_h, R_w]`` used by physical ALiBi / RoPE.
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

    ``static`` marks a temporally time-invariant stream (a 2D / ``conv_type=='2d'``
    patchify, always ``T==1``). Static streams are made temporally neutral in the
    physical-ALiBi bias: their tokens carry zero temporal distance to all others.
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


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------


def _topological_sort(nodes: dict[str, dict], input_names: set[str]) -> list[str]:
    """Kahn's algorithm; raises on cycles or missing references."""
    in_degree = {name: 0 for name in nodes}
    dependents: dict[str, list[str]] = {name: [] for name in nodes}

    for name, cfg in nodes.items():
        for inp in cfg.get("inputs", []):
            if not inp:
                continue
            if inp in nodes:
                in_degree[name] += 1
                dependents[inp].append(name)
            elif inp not in input_names:
                raise ValueError(
                    f"Node '{name}' references unknown input '{inp}'. "
                    f"Available inputs: {input_names}, nodes: {set(nodes)}"
                )

    queue: deque[str] = deque(n for n, d in in_degree.items() if d == 0)
    order: list[str] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for dep in dependents[node]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(order) != len(nodes):
        raise ValueError(f"Cycle detected in graph involving: {set(nodes) - set(order)}")
    return order


def _legacy_conv_decoder(
    channels: Sequence[int],
    hidden: int,
    skip: Sequence[str] | None,
    skip_mode: str,
    head: str,
    **covariate: Any,
) -> dict[str, Any]:
    """The ``conv_decoder`` mapping equivalent to the pre-consolidation ``conv_decode_*`` /
    ``covariate_*`` model keys, so saved run configs rebuild the same decoder (same module path,
    same checkpoint keys)."""
    cd: dict[str, Any] = {
        "channels": [int(c) for c in channels],
        "hidden": int(hidden),
        "skip_inputs": [str(n) for n in (skip or [])],
        "skip_mode": str(skip_mode),
        "head": str(head),
    }
    if head == "covariate":
        cd.update(covariate)
    return cd


def _fuse_terrain_aef_nodes(input_configs, nodes, streams, outputs, bottleneck_dim):
    """Replace two static streams with one raw-channel patchifying Conv2d."""
    if bottleneck_dim is not None:
        raise ValueError("fuse_terrain_aef requires bottleneck_dim=None for a single Conv2d")
    surface_nodes = []
    for input_name in ("terrain", "aef"):
        if input_name not in input_configs or input_configs[input_name].spatial_size[0] != 1:
            raise ValueError(f"fuse_terrain_aef requires an enabled static {input_name!r} input (T=1)")
        matches = [
            name
            for name, cfg in nodes.items()
            if cfg["type"] == "patchify" and list(cfg.get("inputs", [])) == [input_name]
        ]
        if len(matches) != 1 or streams.count(matches[0]) != 1:
            raise ValueError(f"fuse_terrain_aef requires one dedicated {input_name!r} patchify stream")
        name = matches[0]
        if nodes[name].get("conv_type", "3d") != "2d":
            raise ValueError("fuse_terrain_aef requires conv_type='2d' for both surfaces")
        if any(name in cfg.get("inputs", []) for cfg in nodes.values()):
            raise ValueError("fuse_terrain_aef requires surface patchifiers without downstream graph nodes")
        surface_nodes.append(name)
    terrain_node, aef_node = surface_nodes
    terrain_cfg, aef_cfg = nodes[terrain_node], nodes[aef_node]
    if terrain_cfg["dim"] != aef_cfg["dim"] or list(terrain_cfg["patch"]) != list(aef_cfg["patch"]):
        raise ValueError("fuse_terrain_aef requires matching surface embedding dimensions and patches")
    if any(streams[int(out["stream_idx"])] in surface_nodes for out in outputs):
        raise ValueError("fuse_terrain_aef only supports conditioning surfaces, not output streams")
    fused_nodes = {name: dict(cfg) for name, cfg in nodes.items() if name != aef_node}
    fused_nodes[terrain_node]["inputs"] = ["terrain", "aef"]
    fused_streams = [name for name in streams if name != aef_node]
    fused_outputs = [{**out, "stream_idx": fused_streams.index(streams[int(out["stream_idx"])])} for out in outputs]
    # _build_patchify validates equal input grids/resolutions and sums raw channels;
    # encode_tokens concatenates these inputs before calling that single Conv2d.
    return fused_nodes, fused_streams, fused_outputs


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

    assert ref_spatial is not None and ref_resolution is not None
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

    # A 2D patchify is a spatial-only stream -> temporally neutral in ALiBi.
    info = StreamInfo(
        dim,
        grid_shape,
        list(patch),
        list(ref_resolution),  # type: ignore[arg-type]
        list(ref_spatial),  # type: ignore[arg-type]
        static=(conv_type == "2d"),
    )
    return module, info


def _build_mlp(name, cfg, node_infos) -> tuple[nn.Module, StreamInfo]:
    """Linear that fuses several streams (concatenated along embedding dim)."""
    inp_names = cfg["inputs"]
    dim = cfg["dim"]

    total_dim = 0
    ref_info = None
    for inp_name in inp_names:
        info = node_infos[inp_name]
        total_dim += info.dim
        if ref_info is None:
            ref_info = info
        elif info.num_tokens != ref_info.num_tokens:
            raise ValueError(f"MLP '{name}': input '{inp_name}' has {info.num_tokens} tokens != {ref_info.num_tokens}")
    assert ref_info is not None, f"MLP '{name}': no inputs"

    module = nn.Linear(total_dim, dim)
    assert ref_info is not None
    # Fused inputs share a token grid (equal num_tokens), so they share staticness.
    out_info = StreamInfo(
        dim,
        ref_info.grid_shape,
        list(ref_info.patch),
        list(ref_info.resolution),
        list(ref_info.spatial_size),
        static=ref_info.static,
    )
    return module, out_info


# ---------------------------------------------------------------------------
# Joint attention (joint_space_time): N streams, independent dims, one SDPA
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
        qk_norm: bool = False,
        use_rmsnorm: bool = False,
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
        self.qk_norm = qk_norm

        dim_inner = self.dim_head * heads
        self.to_qkv = ModuleList([nn.Linear(d, dim_inner * 3, bias=qkv_bias) for d in dim_inputs])
        self.to_out = ModuleList([nn.Linear(dim_inner, d, bias=False) for d in dim_inputs])

        if qk_norm:
            self.q_norms = ModuleList([make_qk_norm(self.dim_head, use_rmsnorm) for _ in dim_inputs])
            self.k_norms = ModuleList([make_qk_norm(self.dim_head, use_rmsnorm) for _ in dim_inputs])

    def _build_attn_mask(
        self,
        attn_bias: Tensor | None,
        masks: tuple[Tensor | None, ...] | None,
        split_sizes: list[int],
        B: int,
        device,
        dtype,
        directed: Tensor | None = None,
    ) -> Tensor | None:
        """Combine an optional ALiBi bias with optional per-stream key masks.

        ``masks`` is one ``(B, N_m)`` boolean keep-mask per stream (True = attend),
        or ``None`` entries for unmasked streams. Returns an additive mask of
        shape ``(B, 1, 1, N_total)`` (added to any ``attn_bias``), or the bias /
        ``None`` when no masks are given. ``directed`` is an optional
        ``(1, 1, N, N)`` boolean keep-mask (the dense noise-isolation fallback;
        the flex path bypasses this entirely).
        """
        if directed is not None:
            add = torch.zeros(1, 1, *directed.shape[-2:], dtype=dtype, device=device)
            add = add.masked_fill(~directed.to(device), float("-inf"))
            attn_bias = add if attn_bias is None else attn_bias + add
        if masks is None:
            return attn_bias
        keep_parts = [
            torch.ones(B, n, dtype=torch.bool, device=device) if m is None else m.to(device=device, dtype=torch.bool)
            for m, n in zip(masks, split_sizes)
        ]
        keep = torch.cat(keep_parts, dim=1)  # (B, N_total)
        additive = torch.zeros(B, 1, 1, keep.shape[1], dtype=dtype, device=device)
        additive = additive.masked_fill(~keep[:, None, None, :], float("-inf"))
        return additive if attn_bias is None else attn_bias + additive

    def forward(
        self,
        inputs: tuple[Tensor, ...],
        attn_bias: Tensor | None = None,
        masks: tuple[Tensor | None, ...] | None = None,
        rope_freqs: tuple[Tensor, Tensor] | None = None,
        directed: Tensor | BlockMask | PermutedBlockMask | None = None,
    ) -> tuple[Tensor, ...]:
        assert len(inputs) == self.num_inputs
        assert not (attn_bias is not None and rope_freqs is not None), (
            "ALiBi (attn_bias) and RoPE (rope_freqs) cannot be used simultaneously"
        )

        all_q, all_k, all_v, split_sizes = [], [], [], []
        for i, (x, to_qkv) in enumerate(zip(inputs, self.to_qkv)):
            q, k, v = to_qkv(x).chunk(3, dim=-1)
            q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
            k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
            v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
            if self.qk_norm:
                q = self.q_norms[i](q)
                k = self.k_norms[i](k)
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

        if isinstance(directed, PermutedBlockMask):
            assert masks is None and attn_bias is None, "searchlight masks take no token masks or additive bias"
            perm, inverse = directed.perm.to(q.device), directed.inverse.to(q.device)
            q, k, v = q[:, :, perm], k[:, :, perm], v[:, :, perm]
            out = flex_sdpa(q, k, v, directed.block_mask, scale=self.scale, fp32=self.attn_fp32)[:, :, inverse]
        elif isinstance(directed, BlockMask):
            # Noise-isolation via flex_attention: keeps flash-class block-sparse
            # kernels (a dense SDPA attn_mask would fall to mem-efficient).
            assert masks is None, "per-batch token_masks are not supported on the flex path"
            out = flex_sdpa(q, k, v, directed, attn_bias=attn_bias, scale=self.scale, fp32=self.attn_fp32)
        else:
            attn_mask = self._build_attn_mask(
                attn_bias, masks, split_sizes, q.shape[0], q.device, q.dtype, directed=directed
            )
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
# Divided space-time attention: independent temporal attn + joint spatial attn
# ---------------------------------------------------------------------------


class SpaceTimeJointAttention(nn.Module):
    """Temporal attention (independent per stream) then joint spatial attention.

    Requires equal temporal depth T across streams (T is folded into the batch
    during spatial attention). The spatial stage reuses :class:`JointAttention`.
    """

    def __init__(
        self,
        dim_inputs: tuple[int, ...],
        heads: int,
        qk_norm: bool = False,
        use_rmsnorm: bool = False,
        attn_fp32: bool = False,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        time_residual: bool = False,
    ):
        super().__init__()
        assert dim_inputs[0] % heads == 0, f"Primary stream dim {dim_inputs[0]} must be divisible by heads={heads}"
        self.heads = heads
        self.dim_head = dim_inputs[0] // heads
        self.scale = self.dim_head**-0.5
        self.attn_fp32 = attn_fp32
        self.attn_drop = attn_drop
        self.time_residual = time_residual

        dim_inner = self.dim_head * heads
        self.temporal_to_qkv = ModuleList([nn.Linear(d, dim_inner * 3, bias=qkv_bias) for d in dim_inputs])
        self.temporal_to_out = ModuleList([nn.Linear(dim_inner, d, bias=False) for d in dim_inputs])
        self.spatial_attn = JointAttention(dim_inputs, heads, qk_norm, use_rmsnorm, attn_fp32, qkv_bias, attn_drop)

    def forward(
        self,
        inputs: tuple[Tensor, ...],
        modality_dims: tuple[tuple[int, int, int], ...],
        attn_bias: Tensor | None = None,
        rope_freqs: tuple[Tensor, Tensor] | None = None,
        temporal_rope_freqs: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, ...]:
        B = inputs[0].shape[0]
        t_dims = [d[0] for d in modality_dims]
        if len(set(t_dims)) > 1:
            raise ValueError(
                f"divided_space_time requires equal temporal depth T across streams. "
                f"Got T values: {t_dims}. Use equal-T streams or attention_type="
                f"'joint_space_time'."
            )

        # --- temporal attention (per modality, independent) ---
        temporal_outputs = []
        for x, to_qkv, to_out, (t, h, w) in zip(inputs, self.temporal_to_qkv, self.temporal_to_out, modality_dims):
            s = h * w
            q, k, v = to_qkv(x).chunk(3, dim=-1)
            q = rearrange(q, "b (t s) (h d) -> (b s) h t d", b=B, t=t, s=s, h=self.heads)
            k = rearrange(k, "b (t s) (h d) -> (b s) h t d", b=B, t=t, s=s, h=self.heads)
            v = rearrange(v, "b (t s) (h d) -> (b s) h t d", b=B, t=t, s=s, h=self.heads)
            if temporal_rope_freqs is not None:
                cos, sin = temporal_rope_freqs
                cos, sin = cos.to(q.dtype), sin.to(q.dtype)
                q = q * cos + rotate_half(q) * sin
                k = k * cos + rotate_half(k) * sin
            dropout_p = self.attn_drop if self.training else 0.0
            out = sdpa(q, k, v, scale=self.scale, fp32=self.attn_fp32, dropout_p=dropout_p)
            out = rearrange(out, "(b s) h t d -> b (t s) (h d)", b=B, s=s, h=self.heads, t=t)
            out = to_out(out)
            temporal_outputs.append(x + out if self.time_residual else out)

        # --- joint spatial attention (T folded into batch) ---
        spatial_inputs = []
        for x, (t, h, w) in zip(temporal_outputs, modality_dims):
            s = h * w
            spatial_inputs.append(rearrange(x, "b (t s) d -> (b t) s d", t=t, s=s).contiguous())

        outs_spatial = self.spatial_attn(tuple(spatial_inputs), attn_bias=attn_bias, rope_freqs=rope_freqs)

        final = []
        for x, (t, h, w) in zip(outs_spatial, modality_dims):
            final.append(rearrange(x, "(b t) s d -> b (t s) d", b=B, t=t))
        return tuple(final)


# ---------------------------------------------------------------------------
# Coordinate / frame-embedding helpers (shared by joint and cross paths)
# ---------------------------------------------------------------------------


def stream_coords_3d(stream_infos, physical: bool, t_anchor="centre") -> list[Tensor]:
    """Per-stream ``(N_m, 3)`` ``[t, y, x]`` voxel-center coords, center-aligned
    to stream 0 in space and anchored on ``t_anchor`` in time (:func:`anchor_index`;
    ``centre`` = the historical centre alignment). ``physical=False`` uses unit resolution
    (token indices).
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
    EarthDiT and all FGNEarthDiT ensemble modes."""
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


class EarthDiTBlock(nn.Module):
    VALID_ATTENTION_TYPES = ("joint_space_time", "divided_space_time")

    def __init__(
        self,
        dim_modalities: tuple[int, ...],
        dim_cond: int,
        heads: int,
        attention_type: str = "joint_space_time",
        qk_norm: bool = False,
        use_rmsnorm: bool = False,
        use_swiglu: bool = False,
        attn_fp32: bool = False,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        assert attention_type in self.VALID_ATTENTION_TYPES, (
            f"attention_type must be one of {self.VALID_ATTENTION_TYPES}"
        )
        self.num_modalities = len(dim_modalities)
        self.attention_type = attention_type

        self.ada_mods = ModuleList([AdaLNModulation(d, dim_cond) for d in dim_modalities])
        self.attn_norms = ModuleList([make_norm(d, use_rmsnorm) for d in dim_modalities])
        self.ff_norms = ModuleList([make_norm(d, use_rmsnorm) for d in dim_modalities])

        attn_cls = SpaceTimeJointAttention if attention_type == "divided_space_time" else JointAttention
        self.attn = attn_cls(dim_modalities, heads, qk_norm, use_rmsnorm, attn_fp32, qkv_bias, attn_drop)

        self.ffns = ModuleList([make_ffn(d, use_swiglu, mlp_ratio) for d in dim_modalities])
        # Thin EarthDiT variants may attach a pointwise module here. Keeping the
        # hook null adds no parameters or state-dict keys to ordinary EarthDiT.
        self.spatial_modulation: nn.Module | None = None
        self.extra_spatial_modulations: nn.ModuleDict | None = None
        self.global_modulations: nn.ModuleDict | None = None

    def forward(
        self,
        tokens: list[Tensor],
        cond: Tensor | list[Tensor],
        attn_bias: Tensor | None = None,
        modality_dims: tuple[tuple[int, int, int], ...] | None = None,
        rope_freqs: tuple[Tensor, Tensor] | None = None,
        temporal_rope_freqs: tuple[Tensor, Tensor] | None = None,
        modality_masks: tuple[Tensor | None, ...] | None = None,
        directed: Tensor | BlockMask | PermutedBlockMask | None = None,
        spatial_condition: Tensor | None = None,
        global_conditions: dict[int, Tensor] | None = None,
        dropout_context: MemberContext | None = None,
    ) -> list[Tensor]:
        # Calculate modulation parameters. `cond` is one shared (B, D) vector, or
        # one per stream (noise isolation: clean streams get the t-neutral cond).
        conds = cond if isinstance(cond, (list, tuple)) else [cond] * self.num_modalities
        mods = [m(c) for m, c in zip(self.ada_mods, conds)]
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
            # The extra fine streams reuse the exact same condition tensor;
            # only their per-block AdaLN heads are independently learned.
            if self.extra_spatial_modulations is not None:
                for key, head in self.extra_spatial_modulations.items():
                    idx = int(key)
                    if tokens[idx].shape != tokens[0].shape:
                        raise ValueError("Shared FGN conditioning requires identical fine-stream token shapes")
                    deltas = head(spatial_condition)
                    mods[idx] = tuple(
                        _token_parameter(base) + _token_parameter(delta) for base, delta in zip(mods[idx], deltas)
                    )
        if global_conditions is not None:
            if self.global_modulations is None:
                raise RuntimeError("FGN global conditions require stream modulation modules")
            # Global deltas broadcast across each stream's own token grid, before
            # QKV projection/RoPE. The FGN variant owns all added parameters.
            for idx, condition in global_conditions.items():
                if condition.shape != (tokens[idx].shape[0], tokens[idx].shape[-1]):
                    raise ValueError("FGN global condition must match stream batch and feature dimensions")
                deltas = self.global_modulations[str(idx)](condition)
                mods[idx] = tuple(base + delta for base, delta in zip(mods[idx], deltas))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = zip(*mods)

        normed = [modulate(norm(t), sh, sc) for norm, t, sh, sc in zip(self.attn_norms, tokens, shift_msa, scale_msa)]

        if self.attention_type == "divided_space_time":
            if modality_masks is not None:
                raise ValueError("Token masks are not supported with divided_space_time attention")
            if directed is not None:
                raise ValueError("noise_isolation is not supported with divided_space_time attention")
            attn_outs = self.attn(
                tuple(normed),
                modality_dims=modality_dims,
                attn_bias=attn_bias,
                rope_freqs=rope_freqs,
                temporal_rope_freqs=temporal_rope_freqs,
            )
        else:
            attn_outs = self.attn(
                tuple(normed),
                attn_bias=attn_bias,
                masks=modality_masks,
                rope_freqs=rope_freqs,
                directed=directed,
            )
        # Gate + Residual
        tokens = [t + _token_parameter(g) * a for t, g, a in zip(tokens, gate_msa, attn_outs)]
        # Pre-FF norm + modulate
        ff_normed = [modulate(norm(t), sh, sc) for norm, t, sh, sc in zip(self.ff_norms, tokens, shift_mlp, scale_mlp)]
        # FF norm + modulate
        ff_outs = [ff(x, dropout_context) for ff, x in zip(self.ffns, ff_normed)]
        # Gate + Residual
        tokens = [t + _token_parameter(g) * f for t, g, f in zip(tokens, gate_mlp, ff_outs)]
        return tokens


# ---------------------------------------------------------------------------
# Cross-attention building blocks
# ---------------------------------------------------------------------------


class CrossAdaLN(nn.Module):
    """Conditioning -> 9 modulation params (shift/scale/gate for SA, CA, FFN)."""

    def __init__(self, dim: int, dim_cond: int):
        super().__init__()
        self.linear = nn.Linear(dim_cond, 9 * dim, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, cond: Tensor) -> tuple[Tensor, ...]:
        if cond.dim() == 1:
            cond = cond.unsqueeze(0)
        return self.linear(F.silu(cond)).chunk(9, dim=-1)


class CrossAttention(nn.Module):
    """Noise queries attend to concatenated conditioning keys/values.

    Q comes from the noise stream (``dim_q``); K/V come from each conditioning
    stream (its own ``dim``) projected to the shared inner dim and concatenated
    along the token axis. ``dim_head`` is derived from the noise dim and heads.
    """

    def __init__(
        self,
        dim_q: int,
        dim_kv_inputs: tuple[int, ...],
        heads: int,
        qk_norm: bool = False,
        use_rmsnorm: bool = False,
        attn_fp32: bool = False,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        assert dim_q % heads == 0, f"Noise dim {dim_q} must be divisible by heads={heads}"
        self.heads = heads
        self.dim_head = dim_q // heads
        self.scale = self.dim_head**-0.5
        self.attn_fp32 = attn_fp32
        self.attn_drop = attn_drop
        self.qk_norm = qk_norm

        inner = self.dim_head * heads
        self.to_q = nn.Linear(dim_q, inner, bias=qkv_bias)
        self.to_kv = ModuleList([nn.Linear(d, 2 * inner, bias=qkv_bias) for d in dim_kv_inputs])
        self.to_out = nn.Linear(inner, dim_q, bias=False)

        if qk_norm:
            self.q_norm = make_qk_norm(self.dim_head, use_rmsnorm)
            self.k_norms = ModuleList([make_qk_norm(self.dim_head, use_rmsnorm) for _ in dim_kv_inputs])

    def forward(
        self,
        x_q: Tensor,
        kv_inputs: tuple[Tensor, ...],
        attn_bias: Tensor | None = None,
        q_rope: tuple[Tensor, Tensor] | None = None,
        kv_rope: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        q = rearrange(self.to_q(x_q), "b n (h d) -> b h n d", h=self.heads)
        if self.qk_norm:
            q = self.q_norm(q)
        if q_rope is not None:
            cos, sin = q_rope
            cos, sin = cos.to(q.dtype), sin.to(q.dtype)
            q = q * cos + rotate_half(q) * sin

        ks, vs = [], []
        for i, (cond, to_kv) in enumerate(zip(kv_inputs, self.to_kv)):
            k, v = to_kv(cond).chunk(2, dim=-1)
            k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
            v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
            if self.qk_norm:
                k = self.k_norms[i](k)
            ks.append(k)
            vs.append(v)
        k = torch.cat(ks, dim=2)
        v = torch.cat(vs, dim=2)

        if kv_rope is not None:
            cos, sin = kv_rope
            cos, sin = cos.to(k.dtype), sin.to(k.dtype)
            k = k * cos + rotate_half(k) * sin

        dropout_p = self.attn_drop if self.training else 0.0
        out = sdpa(
            q,
            k,
            v,
            attn_bias=attn_bias,
            scale=self.scale,
            fp32=self.attn_fp32,
            dropout_p=dropout_p,
        )
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class EarthDiTCrossBlock(nn.Module):
    """self-attn(noise) -> cross-attn(noise -> cond) -> FFN, all on the noise stream.

    ``attention_type`` selects the **noise self-attention** only (joint over all
    T*H*W noise tokens, or divided space-time); the cross-attention to
    conditioning is always full and is unaffected.
    """

    def __init__(
        self,
        dim_noise: int,
        dim_cond_list: tuple[int, ...],
        dim_cond: int,
        heads: int,
        attention_type: str = "joint_space_time",
        qk_norm: bool = False,
        use_rmsnorm: bool = False,
        use_swiglu: bool = False,
        attn_fp32: bool = False,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.has_cross = len(dim_cond_list) > 0
        self.attention_type = attention_type
        self.ada = CrossAdaLN(dim_noise, dim_cond)

        self.norm_sa = make_norm(dim_noise, use_rmsnorm)
        self_attn_cls = SpaceTimeJointAttention if attention_type == "divided_space_time" else JointAttention
        self.self_attn = self_attn_cls((dim_noise,), heads, qk_norm, use_rmsnorm, attn_fp32, qkv_bias, attn_drop)
        if self.has_cross:
            self.norm_ca = make_norm(dim_noise, use_rmsnorm)
            self.cross_attn = CrossAttention(
                dim_noise,
                dim_cond_list,
                heads,
                qk_norm,
                use_rmsnorm,
                attn_fp32,
                qkv_bias,
                attn_drop,
            )
        self.norm_ff = make_norm(dim_noise, use_rmsnorm)
        self.ffn = make_ffn(dim_noise, use_swiglu, mlp_ratio)

    def forward(
        self,
        noise: Tensor,
        cond_list: tuple[Tensor, ...],
        cond: Tensor,
        self_attn_bias: Tensor | None = None,
        self_rope: tuple[Tensor, Tensor] | None = None,
        self_temporal_rope: tuple[Tensor, Tensor] | None = None,
        noise_dims: tuple[int, int, int] | None = None,
        cross_attn_bias: Tensor | None = None,
        cross_q_rope: tuple[Tensor, Tensor] | None = None,
        cross_kv_rope: tuple[Tensor, Tensor] | None = None,
        dropout_context: MemberContext | None = None,
    ) -> Tensor:
        sh_sa, sc_sa, g_sa, sh_ca, sc_ca, g_ca, sh_ff, sc_ff, g_ff = self.ada(cond)

        # --- noise self-attention (joint or divided space-time) ---
        h = modulate(self.norm_sa(noise), sh_sa, sc_sa)
        if self.attention_type == "divided_space_time":
            sa = self.self_attn(
                (h,),
                modality_dims=(noise_dims,),
                attn_bias=self_attn_bias,
                rope_freqs=self_rope,
                temporal_rope_freqs=self_temporal_rope,
            )[0]
        else:
            sa = self.self_attn((h,), attn_bias=self_attn_bias, rope_freqs=self_rope)[0]
        noise = noise + g_sa.unsqueeze(1) * sa

        # --- cross-attention to conditioning (always full) ---
        if self.has_cross:
            h = modulate(self.norm_ca(noise), sh_ca, sc_ca)
            ca = self.cross_attn(
                h,
                cond_list,
                attn_bias=cross_attn_bias,
                q_rope=cross_q_rope,
                kv_rope=cross_kv_rope,
            )
            noise = noise + g_ca.unsqueeze(1) * ca

        h = modulate(self.norm_ff(noise), sh_ff, sc_ff)
        noise = noise + g_ff.unsqueeze(1) * self.ffn(h, dropout_context)
        return noise


# ---------------------------------------------------------------------------
# EarthDiT (single class; branches on conditionals_attention)
# ---------------------------------------------------------------------------


def fetch_kernels(length_px: float, bins: int, cross_px: float, device, dtype) -> Tensor:
    """``(bins, 1, K, K)`` one-sided UPWIND kernels, bin ``b`` = wind blowing toward angle ``2*pi*b/bins`` measured from
    +col (east, +u) toward +row (north, +v: the stores are south-first, wiki/data/terrain.md). Weight of a source pixel
    at offset (dy, dx) from the target: ``exp(-s/length_px)`` along the wind for upwind distance ``s >= 0``, zero
    downwind, times a Gaussian of width ``cross_px`` across the wind; each kernel sums to 1."""
    r = max(1, math.ceil(4.0 * length_px))
    off = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    dy, dx = torch.meshgrid(off, off, indexing="ij")
    ang = torch.arange(bins, device=device, dtype=torch.float32) * (2.0 * math.pi / bins)
    wy, wx = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    s = -(dy[None] * wy + dx[None] * wx)  # along-wind distance of the source pixel UPWIND of the target
    c = dy[None] * wx - dx[None] * wy  # cross-wind offset
    k = torch.exp(-s / length_px) * torch.exp(-0.5 * (c / cross_px) ** 2) * (s >= 0)
    return (k / k.sum((-1, -2), keepdim=True)).unsqueeze(1).to(dtype)


def upwind_fetch_filter(x: Tensor, uv: Tensor, length_px: float, bins: int = 8, cross_px: float = 1.0) -> Tensor:
    """Fetch (internal-boundary-layer) footprint of a surface field: every pixel of ``x`` ``(B, C, T, H, W)`` becomes the
    exponential average of the pixels UPWIND of it (e-folding ``length_px`` along the wind, Gaussian ``cross_px``
    across), the wind taken per pixel from ``uv`` ``(B, 2, T', h, w)`` = (u east, v north) at any resolution over the
    same extent (bilinear to H x W, time-averaged; direction only, so z-scored isotropic wind components are fine).
    Pixels where ``|uv| < 1e-3`` (calm) take the all-direction mean. Directions are quantised to ``bins``.
    Physics: a roughness / land-cover change reaches the 10 m wind only through a boundary layer that grows with
    fetch, so the wind sees a one-sided upwind average of the surface, never the pixel-sharp map."""
    b, c, t, h, w = x.shape
    uvm = F.interpolate(uv.float().mean(2), size=(h, w), mode="bilinear", align_corners=False)  # (B, 2, H, W)
    ang = torch.atan2(uvm[:, 1], uvm[:, 0])
    idx = torch.round(ang / (2.0 * math.pi / bins)).long() % bins  # (B, H, W)
    calm = uvm.norm(dim=1) < 1e-3
    k = fetch_kernels(length_px, bins, cross_px, x.device, x.dtype)
    r = k.shape[-1] // 2
    xp = F.pad(x.reshape(b * c * t, 1, h, w), (r, r, r, r), mode="replicate")
    outs = F.conv2d(xp, k).reshape(b, c * t, bins, h, w)  # every direction for every pixel
    sel = outs.gather(2, idx[:, None, None].expand(b, c * t, 1, h, w))[:, :, 0]
    out = torch.where(calm[:, None], outs.mean(2), sel)
    return out.reshape(b, c, t, h, w)


def _block_keep_mask(B: int, H: int, W: int, p: float, sizes: Sequence[int], device) -> Tensor:
    """``(B, H, W)`` bool keep-mask for embblkmaskenc (block masking): per sample one block size from ``sizes`` (uniform), the grid of
    aligned ``s x s`` blocks (ceil-padded, then cropped), and exactly ``round(p * n_blocks)`` of them masked (uniform
    without replacement), so the masked pixel fraction is ``p`` for every block size."""
    keep = torch.ones(B, H, W, dtype=torch.bool, device=device)
    choice = torch.randint(len(sizes), (B,), device=device)
    for i, s in enumerate(sizes):
        idx = (choice == i).nonzero().flatten()
        if idx.numel() == 0:
            continue
        nh, nw = -(-H // s), -(-W // s)
        n = nh * nw
        k = int(round(p * n))
        if k <= 0:
            continue
        scores = torch.rand(idx.numel(), n, device=device)
        if k >= n:
            blk = torch.zeros(idx.numel(), n, dtype=torch.bool, device=device)
        else:
            kth = scores.kthvalue(k, dim=1).values  # the k lowest scores are the masked blocks
            blk = scores > kth[:, None]
        blk = blk.view(-1, nh, nw).repeat_interleave(s, 1).repeat_interleave(s, 2)[:, :H, :W]
        keep[idx] = blk
    return keep


def _decoder_keep_mask(keys: Tensor, H: int, W: int, p: float, sizes: Sequence[int]) -> Tensor:
    """``(R, H, W)`` bool keep-mask for the decoder's per-member input mask, from one int64 key per row (stateless
    counter hash, as :class:`MemberDropout`): per row one block size from ``sizes`` (hash of the key), the grid of
    aligned ``s x s`` blocks (ceil-padded, then cropped), each block masked with probability ``p``. The same function
    serves training (random keys) and indexed evaluation (keys from the sample/member seeds), so both see one mask
    distribution and evaluation masks do not depend on batch layout, rank count or member chunking."""
    thr = int(p * 2**32)
    choice = _mix32(keys ^ 0x5BD1E995) % len(sizes)
    keep = torch.ones(keys.shape[0], H, W, dtype=torch.bool, device=keys.device)
    for i, s in enumerate(sizes):
        nh, nw = -(-H // s), -(-W // s)
        counter = torch.arange(nh * nw, device=keys.device, dtype=torch.int64).view(1, nh, nw)
        blk = _mix32(counter ^ keys.view(-1, 1, 1)) >= thr
        blk = blk.repeat_interleave(s, 1).repeat_interleave(s, 2)[:, :H, :W]
        keep = torch.where((choice == i).view(-1, 1, 1), blk, keep)
    return keep


# conv_decoder keys the covariate head reads (EarthDiT._covariate_decoder) plus the two the conv head shares that it ignores
# (skip_mode, zero_init_output); `head`, `skip_inputs` and `channels` are consumed before. Anything else is refused, so a
# typo or a campaign-branch option cannot silently train the plain decoder.
_COVARIATE_DECODER_KEYS = frozenset(
    {
        "hidden",
        "k",
        "coarse",
        "smooth_px",
        "prior_fp32",
        "static_bands",
        "output_groups",
        "group_mode",
        "prior_gain",
        "psi_prior_bands",
        "psi_k",
        "psi_band_sigmas",
        "psi_use_static",
        "psi_atrous_octaves",
        "phi_fine_off",
        "token_context",
        "token_proj",
        "phi_split",
        "head_init_std",
        "terms",
        "skip_mode",
        "zero_init_output",
    }
)


class EarthDiT(nn.Module):
    """Multi-stream 3D DiT with selectable conditioning attention.

    ``conditionals_attention``:
      - ``"joint"`` (default): MMDiT-style joint attention over all streams
        (per-modality AdaLN-zero blocks).
      - ``"cross"``: a single noise stream through the backbone with one
        cross-attention to read-only conditioning per block.

    The graph/patch-embed front-end, conditioning embedders, sincos/frame
    additions, and the final-norm + unpatchify back-end are shared; only block
    construction, positional-embedding init, and the backbone loop branch.
    """

    VALID_POS_EMBED_TYPES = (
        "alibi_phys",
        "alibi",
        "sincos",
        "rope_3d",
        "rope_2d1d",
        "rope_phys_3d",
        "rope_phys2d_1d",
    )
    VALID_CONDITIONALS_ATTENTION = ("joint", "cross")

    # noise-isolation state (typing only — set in __init__ when enabled;
    # _noisy_tokens/_directed_dense are non-persistent buffers)
    _noisy_tokens: Tensor
    _directed_dense: Tensor
    _flex_masks: dict[torch.device, BlockMask]
    _ROPE_TYPES = ("rope_3d", "rope_2d1d", "rope_phys_3d", "rope_phys2d_1d")
    _INDEX_ROPE_TYPES = ("rope_3d", "rope_2d1d")
    _PHYS_ROPE_TYPES = ("rope_phys_3d", "rope_phys2d_1d")
    VALID_ROPE_CALIBRATION = ("fixed", "banded")

    def __init__(
        self,
        inputs: dict[str, InputConfig | dict],
        nodes: dict[str, dict],
        streams: list[str],
        outputs: list[dict],
        conditionals_attention: str = "joint",
        pos_embed_type: str = "alibi_phys",
        alibi_norm: str | float = "primary",
        alibi_time_to_space: float = 180.0,
        rope_norm: str | float = "primary",
        rope_calibration: str = "fixed",
        rope_theta: float = 10000.0,
        rope_dims_tyx: tuple[int, int, int] | list[int] | None = None,
        rope_temporal_anchor: str | int = "centre",
        rope_static_temporal: str = "centre",
        rope_time_to_space: float | None = None,
        adaln_embedder: nn.Module | None = None,
        frame_embedder: nn.Module | None = None,
        num_blocks: int = 8,
        num_heads: int = 8,
        attention_type: str = "joint_space_time",
        qk_norm: bool = False,
        use_rmsnorm: bool = False,
        use_swiglu: bool = False,
        attn_fp32: bool = False,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        mlp_ratio: float = 4.0,
        bottleneck_dim: int | None = None,
        zero_init_output: bool = True,
        noise_isolation: bool = False,
        pixel_decoder: Mapping[str, Any] | None = None,
        conv_decoder: Mapping[str, Any] | None = None,
        fuse_terrain_aef: bool = False,
        qk_norm_type: str | None = None,
        dropout: Mapping[str, Any] | None = None,
        # Pre-consolidation decoder keys (saved run configs, 2026-09): translated into conv_decoder.
        conv_decode_channels: Sequence[int] | None = None,
        conv_decode_hidden: int = 64,
        conv_decode_skip: Sequence[str] | None = None,
        conv_decode_skip_mode: str = "concat",
        conv_decode_head: str = "conv",
        covariate_k: int = 8,
        covariate_coarse: str = "token",
        covariate_smooth_px: float = 4.0,
        covariate_prior_gain: bool = True,
        covariate_prior_fp32: bool = False,
        input_fetch: Mapping[str, Mapping[str, Any]] | None = None,
        input_dropout: Mapping[str, float] | None = None,
        input_pixel_mask: Mapping[str, float] | None = None,
        input_pixel_mask_block: Mapping[str, Sequence[int]] | None = None,
        decoder_pixel_mask: Mapping[str, float] | None = None,
        decoder_pixel_mask_block: Mapping[str, Sequence[int]] | None = None,
        decoder_pixel_mask_fill_px: int = 9,
        decoder_noise: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if conv_decode_channels:
            if conv_decoder is not None:
                raise ValueError("set either conv_decoder or the legacy conv_decode_* keys, not both")
            conv_decoder = _legacy_conv_decoder(
                conv_decode_channels, conv_decode_hidden, conv_decode_skip, conv_decode_skip_mode, conv_decode_head,
                k=covariate_k, coarse=covariate_coarse, smooth_px=covariate_smooth_px,
                prior_gain=covariate_prior_gain, prior_fp32=covariate_prior_fp32,
            )  # fmt: skip
        # JiT/DiT FinalLayer "-Zero": zero-init the unpatchify heads so the model
        # output is exactly 0 at init (the optimal constant v-predictor for centered
        # targets). False -> heads keep their default init (non-zero init output);
        # the block/final adaLN modulations stay zero-init either way.
        self.zero_init_output = bool(zero_init_output)
        if qk_norm_type not in (None, "layer", "rms"):
            raise ValueError("qk_norm_type must be null, 'layer', or 'rms'")
        if qk_norm_type is not None and not qk_norm:
            raise ValueError("qk_norm_type requires qk_norm=true")
        assert conditionals_attention in self.VALID_CONDITIONALS_ATTENTION, (
            f"Invalid conditionals_attention '{conditionals_attention}'. Must be one "
            f"of {self.VALID_CONDITIONALS_ATTENTION}"
        )
        assert pos_embed_type in self.VALID_POS_EMBED_TYPES, (
            f"Invalid pos_embed_type '{pos_embed_type}'. Must be one of {self.VALID_POS_EMBED_TYPES}"
        )
        if adaln_embedder is None:
            adaln_embedder = AdaLNEmbedder(embedder_list=[TimestepEmbedder(64)])

        self.conditionals_attention = conditionals_attention
        self.bottleneck_dim = bottleneck_dim

        # -- normalise InputConfigs --
        self.input_configs: dict[str, InputConfig] = {}
        for name, cfg in inputs.items():
            self.input_configs[name] = cfg if isinstance(cfg, InputConfig) else InputConfig(**cfg)
        # input_fetch (2026-10-22, embedding imprint): {input: {length_px, wind, uv: [iu, iv], bins, cross_px}} replaces a
        # static input by its UPWIND fetch average (upwind_fetch_filter) before BOTH the backbone patchify and the decoder
        # skip, train and eval; the wind direction comes from input `wind` channels `uv` (the z-scored HRRR u10/v10).
        self.input_fetch: dict[str, dict[str, Any]] = {}
        for name, spec in dict(input_fetch or {}).items():
            spec = dict(spec)
            wind = str(spec.get("wind", "hrrr"))
            if name not in self.input_configs or wind not in self.input_configs:
                raise ValueError(f"input_fetch[{name!r}] / wind {wind!r}: not model inputs {list(self.input_configs)}")
            uv = tuple(int(i) for i in spec.get("uv", (2, 3)))
            if len(uv) != 2 or any(not 0 <= i < int(self.input_configs[wind].channels) for i in uv):
                raise ValueError(f"input_fetch[{name!r}].uv={uv} must index two channels of {wind!r}")
            if float(spec.get("length_px", 0)) <= 0:
                raise ValueError(f"input_fetch[{name!r}].length_px must be > 0")
            self.input_fetch[name] = {
                "length_px": float(spec["length_px"]),
                "wind": wind,
                "uv": uv,
                "bins": int(spec.get("bins", 8)),
                "cross_px": float(spec.get("cross_px", 1.0)),
            }
        # input_dropout (2026-10-27, ported from Yawen's 7a88133): {input: p}, TRAINING ONLY. The raw input is zeroed for a
        # random p of the samples (all channels, frames and pixels) BEFORE both the backbone patchify and the decoder skip,
        # so encoder and decoder see the same absent input (the embedding's zero = its NoData vector). Consistent
        # missingness: the gain heads can tell the input is gone, so nothing is shrunk; the model learns the input-free
        # path. The decoder-only twins (conv_decoder.skip_dropout / skip_pixel_mask / fine_drop) are the ones that shrink.
        self.input_dropout = {str(k): float(v) for k, v in dict(input_dropout or {}).items()}
        # input_pixel_mask (same commit): a random p of each sample's PIXELS zeroed (all channels and frames of a pixel
        # together) before both the patchify and the decoder skip: inside every token cell part of the input is missing.
        self.input_pixel_mask = {str(k): float(v) for k, v in dict(input_pixel_mask or {}).items()}
        for knob, d in (("input_dropout", self.input_dropout), ("input_pixel_mask", self.input_pixel_mask)):
            bad_p = [f"{k}={v}" for k, v in d.items() if not 0.0 <= v < 1.0]
            if bad_p:
                raise ValueError(f"{knob} rates must be in [0, 1), got {bad_p}")
            bad_in = [k for k in d if k not in self.input_configs]
            if bad_in:
                raise ValueError(f"{knob} names {bad_in}, not model inputs {list(self.input_configs)}")
        if next(iter(self.input_configs), None) in self.input_dropout:
            raise ValueError("input_dropout cannot drop the primary (xt) input: only static / conditioning inputs")
        # input_pixel_mask_block = embblkmaskenc (2026-10-28): {input: [2, 4, 8]} turns that input's pixel mask (embmaskenc)
        # into BLOCK masking. Per
        # sample one block size is drawn from the list and exactly round(p * n_blocks) aligned blocks are zeroed, so the
        # masked pixel fraction stays p whatever the block size. Rationale: an i.i.d. pixel scatter at p 0.5 leaves the
        # 200-400 m band recoverable from the surviving neighbours (the decoder's a-trous bands inpaint it; every 0.5
        # pixel mask stopped at half the copy imprint), whereas 2 / 4 / 8 px holes = 200 / 400 / 800 m remove the
        # embedding at the imprint's own scale. Same p knob (input_pixel_mask), same consistent encoder + decoder view.
        self.input_pixel_mask_block = {
            str(k): [int(s) for s in v] for k, v in dict(input_pixel_mask_block or {}).items()
        }
        bad_blk = [
            k
            for k, v in self.input_pixel_mask_block.items()
            if k not in self.input_pixel_mask or not v or any(s < 1 for s in v)
        ]
        if bad_blk:
            raise ValueError(
                f"input_pixel_mask_block: keys must also have an input_pixel_mask p and list block sizes >= 1 px, got {bad_blk}"
            )

        self.node_defs = dict(nodes)
        self.stream_names = list(streams)
        self.output_defs = list(outputs)
        self.fuse_terrain_aef = bool(fuse_terrain_aef)
        if self.fuse_terrain_aef:
            self.node_defs, self.stream_names, self.output_defs = _fuse_terrain_aef_nodes(
                self.input_configs, self.node_defs, self.stream_names, self.output_defs, self.bottleneck_dim
            )
        self.pos_embed_type = pos_embed_type
        self.alibi_norm = alibi_norm
        self.alibi_time_to_space = float(alibi_time_to_space)
        # -- scale-aware RoPE config --
        assert rope_calibration in self.VALID_ROPE_CALIBRATION, (
            f"Invalid rope_calibration '{rope_calibration}'. Must be one of {self.VALID_ROPE_CALIBRATION}"
        )
        self.rope_norm = rope_norm
        self.rope_calibration = rope_calibration
        self.rope_theta = float(rope_theta)
        self.rope_dims_tyx = tuple(rope_dims_tyx) if rope_dims_tyx is not None else None
        # Temporal placement of the streams (3D RoPE modes; wiki/pos_embed.md §5):
        #  rope_temporal_anchor — which frame of a multi-frame stream sits on the primary's frame:
        #    centre (historical) | last | first | <int>. A single-frame product at
        #    forecast_corrector.ref_frame=last wants `last`.
        #  rope_static_temporal — static (conv 2d) tokens: centre = pinned to the anchor frame
        #    (historical) | none = temporally NEUTRAL (their d_t q/k sub-block is zeroed).
        anchor_index(rope_temporal_anchor, 1)  # validates the spelling
        self.rope_temporal_anchor = rope_temporal_anchor
        if str(rope_static_temporal) not in ("centre", "center", "none"):
            raise ValueError(f"rope_static_temporal must be centre|none, got {rope_static_temporal!r}")
        self.rope_static_temporal = str(rope_static_temporal)
        self.rope_time_to_space = None if rope_time_to_space is None else float(rope_time_to_space)
        self._uses_rope = pos_embed_type in self._ROPE_TYPES
        self._rope_index = pos_embed_type in self._INDEX_ROPE_TYPES
        self._rope_phys = pos_embed_type in self._PHYS_ROPE_TYPES
        self._rope_force_3d = pos_embed_type in ("rope_3d", "rope_phys_3d")
        if self._rope_force_3d and attention_type != "joint_space_time":
            raise ValueError(f"{pos_embed_type} requires attention_type='joint_space_time'")
        # rope_2d1d is divided-ONLY: under joint attention its token-index 2D+1D
        # rotation collapses to (almost exactly) rope_3d, so the joint pairing is
        # deliberately excluded. rope_phys2d_1d works with EITHER attention type —
        # divided: factorized per-stage rotations; joint: one packed rotation with
        # phys 2D spatial bands + an ordinary token-index temporal ladder.
        if pos_embed_type == "rope_2d1d" and attention_type != "divided_space_time":
            raise ValueError(
                "rope_2d1d requires attention_type='divided_space_time' "
                "(its joint-attention form collapses to rope_3d — use that instead)"
            )
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.attention_type = attention_type
        self.adaln_embed_dim = cast(int, adaln_embedder.dim)

        # -- build graph (shared; bottleneck applies to every patchify) --
        self.node_order = _topological_sort(self.node_defs, set(self.input_configs))
        self.node_modules = nn.ModuleDict()
        self.node_infos: dict[str, StreamInfo] = {}
        self._node_types: dict[str, str] = {}
        self._node_input_names: dict[str, list[str]] = {}
        for node_name in self.node_order:
            cfg = self.node_defs[node_name]
            ntype = cfg["type"]
            self._node_types[node_name] = ntype
            self._node_input_names[node_name] = cfg.get("inputs", [])
            if ntype == "patchify":
                module, info = _build_patchify(node_name, cfg, self.input_configs, self.bottleneck_dim)
            elif ntype == "mlp":
                module, info = _build_mlp(node_name, cfg, self.node_infos)
            else:
                raise ValueError(f"Unknown node type '{ntype}' for node '{node_name}'")
            self.node_modules[node_name] = module
            self.node_infos[node_name] = info

        for sname in self.stream_names:
            if sname not in self.node_infos:
                raise ValueError(f"Stream '{sname}' not found. Available: {list(self.node_infos)}")
        self.stream_infos = [self.node_infos[s] for s in self.stream_names]

        # Fast-fail: joint conditionals + divided attention factorizes time across ALL
        # streams, which requires equal temporal token depth. A static (T=1) stream
        # (e.g. AEF) can never satisfy it — catch at build time, not at the first
        # forward on a GPU box (SpaceTimeJointAttention re-checks per call).
        if conditionals_attention == "joint" and attention_type == "divided_space_time":
            t_dims = [s.grid_shape[0] for s in self.stream_infos]
            if len(set(t_dims)) > 1:
                raise ValueError(
                    f"conditionals_attention='joint' with attention_type='divided_space_time' "
                    f"requires equal temporal token depth across streams, got {t_dims} "
                    f"(streams {self.stream_names}). Use attention_type='joint_space_time' "
                    f"(e.g. pe=rope_phys2d_1d model.attention_type=joint_space_time) or "
                    f"conditionals_attention='cross'."
                )

        dit_dims = tuple(s.dim for s in self.stream_infos)
        assert dit_dims[0] % num_heads == 0, (
            f"Primary stream dim {dit_dims[0]} must be divisible by num_heads={num_heads}"
        )
        self._dim_head = dit_dims[0] // num_heads

        # -- cross: identify noise (stream 0) vs read-only conditioning --
        if conditionals_attention == "cross":
            assert len(self.output_defs) == 1, "conditionals_attention='cross' supports a single (noise) output stream"
            assert self.output_defs[0]["stream_idx"] == 0, (
                "conditionals_attention='cross' requires the noise/output stream to be streams[0]"
            )
            self.noise_idx = 0
            self.cond_indices = list(range(1, len(self.stream_infos)))
            self._dim_cond_list = tuple(self.stream_infos[i].dim for i in self.cond_indices)

        # -- positional embeddings (branch inside) --
        self._init_pos_embed()

        self.adaln_embedder = adaln_embedder
        self.frame_embedder = frame_embedder

        # -- transformer blocks (branch) --
        if conditionals_attention == "cross":
            self.blocks = ModuleList(
                [
                    EarthDiTCrossBlock(
                        dit_dims[0],
                        self._dim_cond_list,
                        self.adaln_embed_dim,
                        num_heads,
                        attention_type,
                        qk_norm,
                        use_rmsnorm,
                        use_swiglu,
                        attn_fp32,
                        qkv_bias,
                        attn_drop,
                        mlp_ratio,
                    )
                    for _ in range(num_blocks)
                ]
            )
        else:
            self.blocks = ModuleList(
                [
                    EarthDiTBlock(
                        dit_dims,
                        self.adaln_embed_dim,
                        num_heads,
                        attention_type,
                        qk_norm,
                        use_rmsnorm,
                        use_swiglu,
                        attn_fp32,
                        qkv_bias,
                        attn_drop,
                        mlp_ratio,
                    )
                    for _ in range(num_blocks)
                ]
            )

        # Explicit Q/K norm selection is independent of block normalization.
        # None retains historical use_rmsnorm behavior and checkpoint keys.
        if qk_norm_type is not None:
            for attention in self.blocks.modules():
                if isinstance(attention, JointAttention):
                    attention.q_norms = ModuleList(
                        [make_qk_norm(attention.dim_head, qk_norm_type == "rms") for _ in attention.q_norms]
                    )
                    attention.k_norms = ModuleList(
                        [make_qk_norm(attention.dim_head, qk_norm_type == "rms") for _ in attention.k_norms]
                    )
                elif isinstance(attention, CrossAttention):
                    attention.q_norm = make_qk_norm(attention.dim_head, qk_norm_type == "rms")
                    attention.k_norms = ModuleList(
                        [make_qk_norm(attention.dim_head, qk_norm_type == "rms") for _ in attention.k_norms]
                    )

        # -- final norms + unpatchify heads (shared over output_defs) --
        # JiT-style FinalLayer: the final norm is adaLN-modulated (shift/scale from
        # cond, zero-init) and the unpatchify head is zero-init when
        # zero_init_output=True (default; see _initialize_weights), so the model
        # output is EXACTLY zero at init.
        self.final_norms = ModuleList()
        self.final_modulations = ModuleList()
        self.unpatchify_modules = ModuleList()
        self._output_stream_indices: list[int] = []
        for out_cfg in self.output_defs:
            sidx = out_cfg["stream_idx"]
            out_ch = out_cfg["out_channels"]
            conv_type = out_cfg.get("conv_type", "3d")
            sinfo = self.stream_infos[sidx]
            self._output_stream_indices.append(sidx)
            self.final_norms.append(RMSNorm(sinfo.dim))
            self.final_modulations.append(FinalLayerModulation(sinfo.dim, self.adaln_embed_dim))
            if conv_type == "2d":
                self.unpatchify_modules.append(
                    nn.ConvTranspose2d(
                        sinfo.dim,
                        out_ch,
                        kernel_size=sinfo.patch[1:],
                        stride=sinfo.patch[1:],
                    )
                )
            else:
                self.unpatchify_modules.append(
                    nn.ConvTranspose3d(sinfo.dim, out_ch, kernel_size=sinfo.patch, stride=sinfo.patch)
                )
        self.output_channels = self.output_defs[0]["out_channels"]

        # -- clean outputs + directed noise isolation --------------------------
        # A `clean: true` output def hangs a deterministic head off a NON-noised
        # stream (e.g. the forecast conditioner's mean head). Clean streams must
        # then be provably independent of the noise stream: a directed attention
        # mask (clean queries never see noisy keys) + a t-neutral cond vector for
        # clean streams/heads. flex_attention BlockMask on CUDA, dense SDPA mask
        # on CPU (reference/fallback path).
        self._clean_out_flags = [bool(od.get("clean", False)) for od in self.output_defs]
        n_clean = sum(self._clean_out_flags)
        self.noise_isolation = bool(noise_isolation)
        # Inference-only joint-attention mask (searchlight domain inference): a dense keep
        # mask (1,1,N,N) or a PermutedBlockMask. Not a parameter/buffer; None = unchanged.
        self.attention_override: Tensor | PermutedBlockMask | None = None
        if n_clean:
            assert not self._clean_out_flags[0], "the primary output (streams[0]) must be a noise output"
            assert all(self._clean_out_flags[-n_clean:]), "clean outputs must trail the noise outputs"
            assert self.noise_isolation, "clean outputs require noise_isolation=True"
        if self.noise_isolation:
            assert conditionals_attention == "joint", "noise_isolation requires conditionals_attention='joint'"
            assert attention_type == "joint_space_time", "noise_isolation requires attention_type='joint_space_time'"
            assert attn_drop == 0.0, "noise_isolation uses flex_attention, which has no attention dropout"
            noisy_sidx = {od["stream_idx"] for od, c in zip(self.output_defs, self._clean_out_flags) if not c}
            self._noisy_stream_idx = frozenset(noisy_sidx)
            flags = torch.cat(
                [
                    torch.full((s.num_tokens,), i in self._noisy_stream_idx, dtype=torch.bool)
                    for i, s in enumerate(self.stream_infos)
                ]
            )
            self.register_buffer("_noisy_tokens", flags, persistent=False)
            # Dense keep-mask fallback: allowed = noisy query OR clean key.
            keep = flags[:, None] | ~flags[None, :]
            self.register_buffer("_directed_dense", keep[None, None], persistent=False)
            self._flex_masks = {}

        self._initialize_weights()

        # -- optional PixelDiT decoder for the primary output (STRATA-style pixel
        # de-aliasing head, vernier/models/pixel_decoder.py). It reads the raw xt input
        # at pixel resolution plus the primary stream's final tokens and REPLACES the
        # ConvTranspose unpatchify of output 0. Built after the xavier pass so its
        # zero-init (identity residual, zero output) survives.
        if pixel_decoder is not None and conv_decoder is not None:
            raise ValueError("Choose one decoder: unpatchify, conv, or pixeldit")
        # decoder_noise (2026-10-29, the per-member decoder noise field; prob-finals ledger appendix rec 1):
        # {channels: C, ctx: [token sources]}. The simple decoder gains a 4th route "noise" next to its skip inputs: per
        # row of the decoder batch (= per ensemble member) C iid N(0, 1) channels on the output grid, one field per
        # window (shared by its frames), fed RAW (no basis) through the decoder's à-trous split with each band at unit
        # variance, and per-band, per-channel, per-variable gain maps from the tokens (`ctx`, default the c head's
        # sources). The gains are zero-init, so step 0 reproduces the checkpoint exactly, and fair CRPS sets where, at
        # which scale and how much. Training draws from the torch RNG; indexed evaluation hashes the MemberContext seeds
        # (own salt, independent of z and the decoder masks), so val is reproducible per sample and member.
        # `conv_decoder.fine_off.noise = N` drops its N finest octaves.
        dn = dict(decoder_noise or {})
        unknown_dn = sorted(set(dn) - {"channels", "ctx"})
        if unknown_dn:
            raise ValueError(f"decoder_noise takes channels and ctx, got {unknown_dn}")
        self.decoder_noise_channels = int(dn.get("channels", 0) or 0)
        if self.decoder_noise_channels < 0:
            raise ValueError(f"decoder_noise.channels must be >= 0, got {self.decoder_noise_channels}")
        self.decoder_noise_ctx = [str(x) for x in (dn.get("ctx") or [])]
        if self.decoder_noise_channels and (
            conv_decoder is None or str(dict(conv_decoder).get("head", "conv")) != "simple"
        ):
            raise ValueError("decoder_noise needs conv_decoder.head=simple")
        if self.decoder_noise_channels and "noise" in self.input_configs:
            raise ValueError("decoder_noise adds a decoder route named 'noise'; a model input already has that name")
        self._decoder_noise_salt = int.from_bytes(hashlib.blake2b(b"decoder_noise", digest_size=4).digest(), "little")
        self.conv_decoders = nn.ModuleList()
        self.conv_skip_inputs: tuple[str, ...] = ()
        # conv_decoder.channels: a SUBSET of the primary output's channels drawn by the conv
        # decoder (e.g. [4] = the ECOSTRESS skin_t channel); the unpatchify stays trainable and
        # draws the rest. None (or every channel) = all channels of every output stream.
        self.conv_decode_channels: list[int] | None = None
        if conv_decoder is not None:
            cd = dict(conv_decoder)
            self.conv_skip_inputs = tuple(cd.pop("skip_inputs", None) or ())
            channels = cd.pop("channels", None)
            if len(set(self.conv_skip_inputs)) != len(self.conv_skip_inputs):
                raise ValueError("conv_decoder.skip_inputs must be distinct")
            # Any enabled model input may be a skip: static fields (terrain / AEF / rough) and
            # the primary xt itself (the physics mean in the regression recipes — the xt skip
            # closed the conv decoder's wind gap to the per-patch head, 2026-09-25). Dynamic
            # skips take the nearest frame per token frame.
            missing = [name for name in self.conv_skip_inputs if name not in self.input_configs]
            if missing:
                raise ValueError(
                    f"Conv decoder skips {missing} are not enabled model inputs {list(self.input_configs)}"
                )
            skip_ch = sum(self.input_configs[name].channels for name in self.conv_skip_inputs)
            head = str(cd.pop("head", "conv"))
            if head not in ("conv", "covariate", "simple"):
                raise ValueError(f"conv_decoder.head must be conv|covariate|simple, got {head!r}")
            cd.setdefault("zero_init_output", self.zero_init_output)
            n0 = int(self.output_defs[0]["out_channels"])
            if channels is not None:
                channels = [int(c) for c in channels]
                if len(set(channels)) != len(channels) or not all(0 <= c < n0 for c in channels):
                    raise ValueError(f"conv_decoder.channels {channels} must be distinct indices < {n0}")
                if sorted(channels) != list(range(n0)):
                    self.conv_decode_channels = channels
            subset = self.conv_decode_channels
            if subset and len(self.output_defs) > 1:
                raise ValueError("conv_decoder.channels (a channel subset) supports a single output stream")
            for out, sidx, unpatch in zip(self.output_defs, self._output_stream_indices, self.unpatchify_modules):
                info = self.stream_infos[sidx]
                if info.patch[0] != 1 or info.patch[1] != info.patch[2]:
                    raise ValueError("Conv decoder requires temporal patch 1 and equal spatial patches")
                n_out = len(subset) if subset else out["out_channels"]
                if head == "covariate":
                    self.conv_decoders.append(self._covariate_decoder(info.dim, n_out, int(info.patch[-1]), cd))
                elif head == "simple":
                    self.conv_decoders.append(self._simple_decoder(info.dim, n_out, int(info.patch[-1]), cd))
                else:
                    self.conv_decoders.append(
                        ConvTokenDecoder(info.dim, n_out, int(info.patch[-1]), skip_ch=skip_ch, **cd)
                    )
                if not subset:
                    # Retain checkpoint keys, but do not optimize the bypassed head.
                    unpatch.requires_grad_(False)
        # decoder_pixel_mask (2026-10-28, independent decoder masking): {skip input: p}. That input's DECODER skip stops
        # inheriting the encoder's input_dropout / input_pixel_mask view (it reads the unmasked input) and gets its own
        # mask instead: one draw per row of the decoder batch, i.e. per ensemble member, in training AND evaluation (it is
        # a source of member spread, not a train-only regulariser). decoder_pixel_mask_block = block sizes in output px
        # (one size per row, uniform; default [1] = per pixel); each block is masked with probability p. Masked pixels take
        # the input's local mean (a decoder_pixel_mask_fill_px box blur, odd; 0 = zero fill), so a hole removes the
        # input's fine detail there rather than inventing a zero-valued surface and a sharp edge. Indexed evaluation draws
        # the masks from the MemberContext seeds (reproducible per sample and member); no parameters, so checkpoints load
        # unchanged. wiki: appendix of the 2026-10-28 prob-finals ledger.
        self.decoder_pixel_mask = {str(k): float(v) for k, v in dict(decoder_pixel_mask or {}).items()}
        self.decoder_pixel_mask_block = {
            str(k): [int(x) for x in v] for k, v in dict(decoder_pixel_mask_block or {}).items()
        }
        self.decoder_pixel_mask_fill_px = int(decoder_pixel_mask_fill_px)
        bad_dec = [
            k for k, v in self.decoder_pixel_mask.items() if k not in self.conv_skip_inputs or not 0.0 <= v < 1.0
        ]
        bad_dec += [
            k
            for k, v in self.decoder_pixel_mask_block.items()
            if k not in self.decoder_pixel_mask or not v or any(x < 1 for x in v)
        ]
        if bad_dec:
            raise ValueError(
                f"decoder_pixel_mask(_block): keys must be conv_decoder.skip_inputs {list(self.conv_skip_inputs)} with "
                f"0 <= p < 1 (block sizes >= 1 px, only for masked inputs), got {bad_dec}"
            )
        if self.decoder_pixel_mask_fill_px < 0 or (
            self.decoder_pixel_mask_fill_px > 0 and self.decoder_pixel_mask_fill_px % 2 == 0
        ):
            raise ValueError(f"decoder_pixel_mask_fill_px must be 0 or odd, got {self.decoder_pixel_mask_fill_px}")
        self._decoder_mask_salt = {
            k: int.from_bytes(hashlib.blake2b(f"decoder_pixel_mask:{k}".encode(), digest_size=4).digest(), "little")
            for k in self.decoder_pixel_mask
        }
        self.pixel_decoder: PixelDiTDecoder | None = None
        self.pixel_decoder_use_final_modulation = False
        if pixel_decoder:
            pd = dict(pixel_decoder)
            self.pixel_decoder_use_final_modulation = bool(pd.pop("use_final_modulation", False))
            sinfo0 = self.stream_infos[0]
            pd.setdefault("backbone_patch", int(sinfo0.patch[-1]))
            pd.setdefault("zero_init_output", self.zero_init_output)
            self.pixel_decoder = PixelDiTDecoder(
                in_channels=self.input_configs[self.noise_stream_names[0]].channels,
                out_channels=self.output_channels,
                cond_dim=sinfo0.dim,
                **pd,
            )
            self.pixel_decoder.reset_zero_init()

        self.configure_dropout(dropout)

    def configure_dropout(self, config: Mapping[str, Any] | None, *, tail_start: int = 0) -> None:
        """Attach parameter-free FFN masks without changing existing weight keys."""
        self.dropout_config = DropoutConfig.parse(config)
        self.dropout_start = tail_start if self.dropout_config.blocks == "tail" else 0
        for block in self.blocks:
            ffns = block.ffns if isinstance(block, EarthDiTBlock) else [cast(EarthDiTCrossBlock, block).ffn]
            for ffn in ffns:
                cast(SwiGLUFFN | MLP, ffn).drop = MemberDropout().train(self.training)
        if self.dropout_config.p == 0:
            return
        if self.dropout_start == len(self.blocks):
            raise ValueError("dropout.blocks=tail selects no backbone blocks; choose blocks=all")
        indices = []
        for name in self.dropout_config.streams:
            if name not in (*self.noise_stream_names, "terrain", "aef", "hrrr"):
                raise ValueError("dropout.streams supports fine target inputs, terrain, aef and optional hrrr")
            matches = [i for i, node in enumerate(self.stream_names) if self._node_input_names[node] == [name]]
            if len(matches) != 1:
                raise ValueError(f"Dropout input {name!r} needs one enabled dedicated stream")
            if self.conditionals_attention == "cross" and matches[0] != 0:
                raise ValueError("Cross-attention conditioning streams have no FFN to apply dropout")
            indices.append((name, matches[0]))
        for block_idx, block in enumerate(self.blocks):
            for name, stream_idx in indices:
                ffn = (
                    cast(SwiGLUFFN | MLP, block.ffns[stream_idx])
                    if isinstance(block, EarthDiTBlock)
                    else cast(EarthDiTCrossBlock, block).ffn
                )
                cfg = self.dropout_config if block_idx >= self.dropout_start else DropoutConfig()
                ffn.drop = MemberDropout(cfg, site=f"block:{block_idx}:input:{name}:ffn").train(self.training)

    def dropout_policy(self, context: MemberContext | None = None) -> str:
        if self.dropout_config.p == 0:
            return "off"
        return (
            context.policy
            if context is not None and context.policy is not None
            else (self.dropout_config.train if self.training else self.dropout_config.eval)
        )

    @property
    def noise_stream_names(self) -> list[str]:
        """Input names of the noise/target streams, one per NON-clean output (in
        ``output_defs`` order). The first is the primary (streams[0]), fed
        positionally as ``xt``; the rest are noised x1s passed as keyword data
        inputs (e.g. ``xt_terrain=``). ``clean: true`` outputs (deterministic
        heads on conditioning streams) are excluded — their streams stay
        conditioning inputs."""
        return [
            self._node_input_names[self.stream_names[od["stream_idx"]]][0]
            for od in self.output_defs
            if not od.get("clean", False)
        ]

    @property
    def n_noise_outputs(self) -> int:
        """Number of leading (non-clean) outputs in the forward's result list."""
        return len(self.output_defs) - sum(self._clean_out_flags)

    def _directed_block_mask(self, device: torch.device) -> BlockMask:
        bm = self._flex_masks.get(device)
        if bm is None:
            noisy = self._noisy_tokens.to(device)

            def mask_mod(b, h, q_idx, kv_idx):  # noqa: ANN001
                return noisy[q_idx] | ~noisy[kv_idx]

            n = noisy.numel()
            bm = create_block_mask(mask_mod, None, None, n, n, device=str(device))
            self._flex_masks[device] = bm
            self._log_directed_backend(f"flex_attention BlockMask on {device} (N={n}, sparsity {bm.sparsity():.1f}%)")
        return bm

    def _log_directed_backend(self, msg: str) -> None:
        """One-time, rank-0 console line naming the ACTIVE noise-isolation attention
        backend (flex vs the dense-SDPA fallback) — the explicit 'is flex in use?'
        signal. Skipped inside torch.compile tracing (no graph break; the eager
        warm-up / eval forward prints instead)."""
        if torch.compiler.is_compiling() or getattr(self, "_directed_logged", False):
            return
        self._directed_logged = True
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[earthdit] noise_isolation attention: {msg}", flush=True)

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
        for node_name, module in self.node_modules.items():
            if self._node_types[node_name] != "patchify":
                continue
            for conv in (mm for mm in module.modules() if isinstance(mm, (nn.Conv2d, nn.Conv3d))):
                w = conv.weight.data
                nn.init.xavier_uniform_(w.view(w.shape[0], -1))
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
        # Re-assert adaLN-Zero: every modulation projection -> 0; output heads -> 0
        # unless zero_init_output=False (heads then keep their default init).
        for m in self.modules():
            if isinstance(m, (AdaLNModulation, CrossAdaLN, FinalLayerModulation)):
                nn.init.zeros_(m.linear.weight)
                nn.init.zeros_(m.linear.bias)
        if self.zero_init_output:
            for module in self.unpatchify_modules:
                head = cast(nn.ConvTranspose2d | nn.ConvTranspose3d, module)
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

    def _spatial_yx(self, coords_3d: list[Tensor]) -> Tensor:
        return spatial_yx(self.stream_infos, coords_3d)

    def _rope_dims_tyx(self) -> tuple[int, int, int]:
        dims_tyx = self.rope_dims_tyx if self.rope_dims_tyx is not None else default_rope_dims_tyx(self._dim_head)
        assert sum(dims_tyx) == self._dim_head, f"rope_dims_tyx {dims_tyx} must sum to dim_head {self._dim_head}"
        return cast(tuple[int, int, int], tuple(dims_tyx))

    def _token_t_center(self) -> float:
        """The primary stream's anchor frame in the token-index frame — where static tokens are pinned."""
        return float(anchor_index(self.rope_temporal_anchor, int(self.stream_infos[0].grid_shape[0])))

    def _alibi_scales(self, physical: bool) -> tuple[float, float]:
        """``(coord_scale, time_to_space)`` for the ALiBi bias (see ``alibi_norm`` /
        ``alibi_time_to_space`` config docs).

        ``coord_scale`` is one global divisor that recalibrates the per-head slopes
        without changing relative geometry; ``alibi_norm`` selects it: ``"primary"``
        (the xt stream's spatial token extent → xt recovers index-ALiBi),
        ``"max"`` (the coarsest stream's extent, THOR-style saturation guard), or a
        literal float. ``time_to_space`` converts a 1-hr temporal gap into spatial
        units (advection coupling) and is taken verbatim from ``alibi_time_to_space``.
        """

        def sp_extent(s) -> float:
            r = s.resolution if physical else (1, 1, 1)
            return float(min(s.patch[1] * r[1], s.patch[2] * r[2]))  # spatial token spacing

        if self.alibi_norm == "primary":
            coord_scale = sp_extent(self.stream_infos[0])
        elif self.alibi_norm == "max":
            coord_scale = max(sp_extent(s) for s in self.stream_infos)
        else:
            coord_scale = float(self.alibi_norm)
        return coord_scale, self.alibi_time_to_space

    def _rope_phys_cfg(self) -> dict:
        """Calibration params shared by every scale-aware RoPE buffer (the RoPE analog
        of ``_alibi_scales``). ``coord_scale`` (``rope_norm``) is the reference token
        stride for ``mode="fixed"``; ``lam_min``/``lam_max`` bound the wavelength ladder
        for ``mode="banded"``. ``time_to_space`` couples the temporal axis into spatial
        units (reused from ALiBi); ``t_center`` is where static streams are pinned.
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
        lam_min = 2.0 * finest  # Nyquist of the finest stream
        lam_max = 2.0 * max_extent  # lowest freq turns <= half a cycle across the field
        if self.rope_calibration == "banded":
            assert lam_max >= max_extent, (
                f"banded RoPE lam_max={lam_max} < max field extent={max_extent}: low-frequency wraparound"
            )
        time_to_space = self.alibi_time_to_space if self.rope_time_to_space is None else self.rope_time_to_space
        dims_tyx = self.rope_dims_tyx if self.rope_dims_tyx is not None else default_rope_dims_tyx(self._dim_head)
        assert sum(dims_tyx) == self._dim_head, f"rope_dims_tyx {dims_tyx} must sum to dim_head {self._dim_head}"
        primary = self.stream_infos[0]
        t_center = (
            primary.patch[0]
            * primary.resolution[0]
            * anchor_index(self.rope_temporal_anchor, int(primary.grid_shape[0]))
        )
        return {
            "mode": self.rope_calibration,
            "theta": self.rope_theta,
            "coord_scale": float(coord_scale),
            "lam_min": float(lam_min),
            "lam_max": float(lam_max),
            "time_to_space": float(time_to_space),
            "dims_tyx": tuple(dims_tyx),
            "freq_hi": float(2.0 * math.pi / lam_min),
            "t_center": float(t_center),
        }

    def _rope_band_kwargs(self, cfg: dict) -> dict:
        """The subset of ``cfg`` consumed by the ``compute_rope_cos_sin_*_phys`` helpers."""
        return {
            "mode": cfg["mode"],
            "theta": cfg["theta"],
            "coord_scale": cfg["coord_scale"],
            "lam_min": cfg["lam_min"],
            "lam_max": cfg["lam_max"],
        }

    def _stream_static_flags(self, coords_3d: list[Tensor]) -> Tensor:
        """Packed ``(N_total,)`` bool flag, True for tokens of a static (T=1) stream."""
        return torch.cat(
            [torch.full((c.shape[0],), s.static, dtype=torch.bool) for c, s in zip(coords_3d, self.stream_infos)]
        )

    def _divided_temporal_index_cos_sin(self):
        """Ordinary 1D temporal RoPE over post-pooling temporal token indices."""
        primary = self.stream_infos[0]
        n_t = primary.grid_shape[0]
        return compute_rope_cos_sin_1d(torch.arange(n_t).float(), self._dim_head, theta=self.rope_theta)

    def _phys_temporal_kwargs(self, token_t: Tensor) -> dict:
        """Temporal-axis kwargs for ``compute_rope_cos_sin_3d_phys`` (joint attention).

        ``rope_phys_3d`` couples time into the spatial metric (``temporal_mode="phys"``
        via ``time_to_space``). ``rope_phys2d_1d`` instead rotates the temporal head-dims
        with an ordinary fixed-``theta`` ladder over post-pooling temporal TOKEN indices
        (``token_t``, in the shared center-aligned index frame) — decoupled from the
        spatial calibration, matching its divided-attention temporal stage.
        """
        if self.pos_embed_type == "rope_phys2d_1d":
            return {
                "temporal_mode": "regular",
                "regular_time_positions": token_t,
                "regular_t_center": self._token_t_center(),
            }
        return {"temporal_mode": "phys"}

    def _divided_temporal_phys_cos_sin(self, cfg: dict, bk: dict):
        """Scale-aware 1D temporal RoPE over pooled-token time in physical units."""
        primary = self.stream_infos[0]
        n_t = primary.grid_shape[0]
        t_res = primary.patch[0] * primary.resolution[0]
        t_pos = (torch.arange(n_t).float() + 0.5) * t_res * cfg["time_to_space"]
        return compute_rope_cos_sin_1d_phys(t_pos, self._dim_head, **bk)

    def _register_sincos(self):
        self._sincos_names: list[str] = []
        for i, sinfo in enumerate(self.stream_infos):
            t, h, w = sinfo.grid_shape
            embed = torch.from_numpy(get_3d_sincos_pos_embed(sinfo.dim, t, h, w)).float().unsqueeze(0)
            self.register_buffer(f"pos_embed_{i}", embed, persistent=False)
            self._sincos_names.append(f"pos_embed_{i}")

    def _init_pos_embed(self):
        if self.conditionals_attention == "cross":
            self._init_pos_embed_cross()
        else:
            self._init_pos_embed_joint()

    def _init_pos_embed_joint(self):
        self.register_buffer("attn_bias", None, persistent=False)
        if self.pos_embed_type in ("alibi_phys", "alibi"):
            physical = self.pos_embed_type == "alibi_phys"
            coord_scale, time_to_space = self._alibi_scales(physical)
            self.alibi = Alibi(self.num_heads, physical=physical, coord_scale=coord_scale, time_to_space=time_to_space)
            coords_3d = self._stream_coords_3d(physical)
            if self.attention_type == "divided_space_time":
                packed = self._spatial_yx(coords_3d)
                bias = self.alibi.get_physical_alibi_bias(packed, packed)
            else:
                packed = torch.cat(coords_3d, dim=0)
                is_static = torch.cat(
                    [
                        torch.full((c.shape[0],), s.static, dtype=torch.bool)
                        for c, s in zip(coords_3d, self.stream_infos)
                    ]
                )
                bias = self.alibi.get_physical_alibi_bias_static_aware(packed, packed, is_static, is_static)
            self.register_buffer("attn_bias", bias, persistent=False)
        elif self.pos_embed_type == "sincos":
            self._register_sincos()
        elif self._rope_index:
            self._precompute_rope_index_freqs()
        elif self._rope_phys:
            self._precompute_rope_phys_freqs()

    def _precompute_rope_index_freqs(self):
        """RoPE over post-pooling token indices.

        ``rope_3d`` uses one true 3D token-index rotation. ``rope_2d1d`` uses
        separate 2D spatial token-index RoPE plus ordinary 1D temporal token-index RoPE.
        """
        dim_head = self._dim_head
        coords_3d = self._stream_token_coords_3d()
        if self.attention_type == "divided_space_time":
            sp_cos, sp_sin = compute_rope_cos_sin_2d(self._spatial_yx(coords_3d), dim_head, theta=self.rope_theta)
            self.register_buffer("spatial_rope_cos", sp_cos, persistent=False)
            self.register_buffer("spatial_rope_sin", sp_sin, persistent=False)
            t_cos, t_sin = self._divided_temporal_index_cos_sin()
            self.register_buffer("temporal_rope_cos", t_cos, persistent=False)
            self.register_buffer("temporal_rope_sin", t_sin, persistent=False)
            return

        packed = torch.cat(coords_3d, dim=0)
        static = self._stream_static_flags(coords_3d)
        cos, sin = compute_rope_cos_sin_3d_phys(
            packed,
            dim_head,
            self._rope_dims_tyx(),
            mode="fixed",
            theta=self.rope_theta,
            coord_scale=1.0,
            time_to_space=1.0,
            static_mask=static,
            static_temporal=self.rope_static_temporal,
            t_center=self._token_t_center(),
            temporal_mode="phys",
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _precompute_rope_phys_freqs(self):
        """Scale-aware RoPE buffers.

        ``rope_phys_3d`` uses one 3D physical rotation, with time converted to spatial
        units by ``rope_time_to_space`` / ``alibi_time_to_space``. ``rope_phys2d_1d``
        uses scale-aware 2D spatial RoPE plus ordinary 1D temporal token-index RoPE.
        """
        dim_head = self._dim_head
        cfg = self._rope_phys_cfg()
        bk = self._rope_band_kwargs(cfg)
        coords_3d = self._stream_coords_3d(physical=True)
        divided = self.attention_type == "divided_space_time"

        if divided:
            sp_cos, sp_sin = compute_rope_cos_sin_2d_phys(self._spatial_yx(coords_3d), dim_head, **bk)
            self.register_buffer("spatial_rope_cos", sp_cos, persistent=False)
            self.register_buffer("spatial_rope_sin", sp_sin, persistent=False)
            t_cos, t_sin = self._divided_temporal_index_cos_sin()
            self.register_buffer("temporal_rope_cos", t_cos, persistent=False)
            self.register_buffer("temporal_rope_sin", t_sin, persistent=False)
        else:
            cos, sin = self._joint_rope_phys_cos_sin(coords_3d)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def _joint_rope_phys_cos_sin(self, coords_3d: list[Tensor]) -> tuple[Tensor, Tensor]:
        """Packed joint-attention cos/sin for per-stream physical ``[t, y, x]`` token coords."""
        cfg = self._rope_phys_cfg()
        packed = torch.cat(coords_3d, dim=0)
        static = self._stream_static_flags(coords_3d)
        token_t = torch.cat([c[:, 0] for c in self._stream_token_coords_3d()])
        return compute_rope_cos_sin_3d_phys(
            packed,
            self._dim_head,
            cfg["dims_tyx"],
            time_to_space=cfg["time_to_space"],
            static_mask=static,
            static_temporal=self.rope_static_temporal,
            t_center=cfg["t_center"],
            **self._phys_temporal_kwargs(token_t),
            **self._rope_band_kwargs(cfg),
        )

    def set_rope_spatial_coords(self, yx: list[Tensor]) -> None:
        """Replace each stream's spatial token coords (joint ``rope_phys2d_1d`` only).

        Training centre-aligns streams, exact for its concentric crops. A large inference
        domain (searchlight) passes the REAL token-centre positions instead, ``(N_s, 2)``
        ``(y, x)`` per stream in the same physical units as ``resolution`` (fine pixels). The
        rotation is relative, so only offsets between tokens matter; time coords are unchanged.
        """
        if self.pos_embed_type != "rope_phys2d_1d" or self.attention_type != "joint_space_time":
            raise ValueError("set_rope_spatial_coords supports joint rope_phys2d_1d only")
        coords = self._stream_coords_3d(physical=True)
        if len(yx) != len(coords) or any(c.shape[0] != p.shape[0] for c, p in zip(coords, yx)):
            raise ValueError("one (N_s, 2) coordinate tensor per stream is required")
        coords = [torch.cat([c[:, :1], p.to(c.dtype)], dim=1) for c, p in zip(coords, yx)]
        cos, sin = self._joint_rope_phys_cos_sin(coords)
        device = self.rope_cos.device
        self.rope_cos, self.rope_sin = cos.to(device), sin.to(device)

    def _init_pos_embed_cross(self):
        # self-attn buffers cover the noise stream only; cross-attn buffers cover
        # noise->cond and are independent of attention_type. With
        # ``divided_space_time`` the noise self-attn is factorized, so it uses a
        # spatial-only bias / spatial + temporal rope, while the cross-attn still
        # uses the full noise (T*H*W) queries.
        self.register_buffer("self_attn_bias", None, persistent=False)
        self.register_buffer("cross_attn_bias", None, persistent=False)
        divided = self.attention_type == "divided_space_time"
        if self.pos_embed_type in ("alibi_phys", "alibi"):
            physical = self.pos_embed_type == "alibi_phys"
            coord_scale, time_to_space = self._alibi_scales(physical)
            self.alibi = Alibi(self.num_heads, physical=physical, coord_scale=coord_scale, time_to_space=time_to_space)
            coords = stream_coords_3d(self.stream_infos, physical)
            noise_coords = coords[0]
            noise_static = torch.full((noise_coords.shape[0],), self.stream_infos[0].static, dtype=torch.bool)
            if divided:
                _, n_h, n_w = self.stream_infos[0].grid_shape
                noise_sp = noise_coords[: n_h * n_w, 1:]  # first-frame (y, x)
                self.register_buffer(
                    "self_attn_bias",
                    self.alibi.get_physical_alibi_bias(noise_sp, noise_sp),
                    persistent=False,
                )
            else:
                self.register_buffer(
                    "self_attn_bias",
                    self.alibi.get_physical_alibi_bias_static_aware(
                        noise_coords, noise_coords, noise_static, noise_static
                    ),
                    persistent=False,
                )
            if self.cond_indices:
                cond_coords = torch.cat([coords[i] for i in self.cond_indices], dim=0)
                cond_static = torch.cat(
                    [
                        torch.full(
                            (coords[i].shape[0],),
                            self.stream_infos[i].static,
                            dtype=torch.bool,
                        )
                        for i in self.cond_indices
                    ]
                )
                self.register_buffer(
                    "cross_attn_bias",
                    self.alibi.get_physical_alibi_bias_static_aware(
                        noise_coords, cond_coords, noise_static, cond_static
                    ),
                    persistent=False,
                )
        elif self.pos_embed_type == "sincos":
            self._register_sincos()
        elif self._rope_index:
            coords = self._stream_token_coords_3d()
            dim_head = self._dim_head
            noise_static = torch.full((coords[0].shape[0],), self.stream_infos[0].static, dtype=torch.bool)
            if divided:
                # Cross-attn is full but only spatially rotated; noise self-attn is 2D+1D.
                n_cos, n_sin = compute_rope_cos_sin_2d(coords[0][:, 1:], dim_head, theta=self.rope_theta)
                self.register_buffer("noise_rope_cos", n_cos, persistent=False)
                self.register_buffer("noise_rope_sin", n_sin, persistent=False)
                _, n_h, n_w = self.stream_infos[0].grid_shape
                sp_cos, sp_sin = compute_rope_cos_sin_2d(coords[0][: n_h * n_w, 1:], dim_head, theta=self.rope_theta)
                self.register_buffer("noise_spatial_rope_cos", sp_cos, persistent=False)
                self.register_buffer("noise_spatial_rope_sin", sp_sin, persistent=False)
                t_cos, t_sin = self._divided_temporal_index_cos_sin()
                self.register_buffer("noise_temporal_rope_cos", t_cos, persistent=False)
                self.register_buffer("noise_temporal_rope_sin", t_sin, persistent=False)
                if self.cond_indices:
                    cond_yx = torch.cat([coords[i][:, 1:] for i in self.cond_indices], dim=0)
                    c_cos, c_sin = compute_rope_cos_sin_2d(cond_yx, dim_head, theta=self.rope_theta)
                    self.register_buffer("cond_rope_cos", c_cos, persistent=False)
                    self.register_buffer("cond_rope_sin", c_sin, persistent=False)
            else:
                dims = self._rope_dims_tyx()
                n_cos, n_sin = compute_rope_cos_sin_3d_phys(
                    coords[0],
                    dim_head,
                    dims,
                    mode="fixed",
                    theta=self.rope_theta,
                    coord_scale=1.0,
                    time_to_space=1.0,
                    static_mask=noise_static,
                    static_temporal=self.rope_static_temporal,
                    t_center=self._token_t_center(),
                    temporal_mode="phys",
                )
                self.register_buffer("noise_rope_cos", n_cos, persistent=False)
                self.register_buffer("noise_rope_sin", n_sin, persistent=False)
                if self.cond_indices:
                    cond_coords = torch.cat([coords[i] for i in self.cond_indices], dim=0)
                    cond_static = torch.cat(
                        [
                            torch.full((coords[i].shape[0],), self.stream_infos[i].static, dtype=torch.bool)
                            for i in self.cond_indices
                        ]
                    )
                    c_cos, c_sin = compute_rope_cos_sin_3d_phys(
                        cond_coords,
                        dim_head,
                        dims,
                        mode="fixed",
                        theta=self.rope_theta,
                        coord_scale=1.0,
                        time_to_space=1.0,
                        static_mask=cond_static,
                        static_temporal=self.rope_static_temporal,
                        t_center=self._token_t_center(),
                        temporal_mode="phys",
                    )
                    self.register_buffer("cond_rope_cos", c_cos, persistent=False)
                    self.register_buffer("cond_rope_sin", c_sin, persistent=False)
        elif self._rope_phys:
            cfg = self._rope_phys_cfg()
            bk = self._rope_band_kwargs(cfg)
            dim_head = self._dim_head
            coords = stream_coords_3d(self.stream_infos, physical=True)
            noise_static = torch.full((coords[0].shape[0],), self.stream_infos[0].static, dtype=torch.bool)

            def _cond_coords_static():
                cond_coords = torch.cat([coords[i] for i in self.cond_indices], dim=0)
                cond_static = torch.cat(
                    [
                        torch.full((coords[i].shape[0],), self.stream_infos[i].static, dtype=torch.bool)
                        for i in self.cond_indices
                    ]
                )
                return cond_coords, cond_static

            if divided:
                # cross-attn queries are the full noise tokens (2D spatial); noise self-attn factorised
                n_cos, n_sin = compute_rope_cos_sin_2d_phys(coords[0][:, 1:], dim_head, **bk)
                self.register_buffer("noise_rope_cos", n_cos, persistent=False)
                self.register_buffer("noise_rope_sin", n_sin, persistent=False)
                _, n_h, n_w = self.stream_infos[0].grid_shape
                sp_cos, sp_sin = compute_rope_cos_sin_2d_phys(coords[0][: n_h * n_w, 1:], dim_head, **bk)
                self.register_buffer("noise_spatial_rope_cos", sp_cos, persistent=False)
                self.register_buffer("noise_spatial_rope_sin", sp_sin, persistent=False)
                t_cos, t_sin = self._divided_temporal_index_cos_sin()
                self.register_buffer("noise_temporal_rope_cos", t_cos, persistent=False)
                self.register_buffer("noise_temporal_rope_sin", t_sin, persistent=False)
                if self.cond_indices:
                    cond_yx = torch.cat([coords[i][:, 1:] for i in self.cond_indices], dim=0)
                    c_cos, c_sin = compute_rope_cos_sin_2d_phys(cond_yx, dim_head, **bk)
                    self.register_buffer("cond_rope_cos", c_cos, persistent=False)
                    self.register_buffer("cond_rope_sin", c_sin, persistent=False)
            else:
                # joint_space_time: one packed 3D rotation for noise self/cross-q and
                # cond cross-kv. Temporal axis: phys (rope_phys_3d) or ordinary
                # token-index ladder (rope_phys2d_1d) via _phys_temporal_kwargs.
                token_coords = self._stream_token_coords_3d()
                n_cos, n_sin = compute_rope_cos_sin_3d_phys(
                    coords[0],
                    dim_head,
                    cfg["dims_tyx"],
                    time_to_space=cfg["time_to_space"],
                    static_mask=noise_static,
                    static_temporal=self.rope_static_temporal,
                    t_center=cfg["t_center"],
                    **self._phys_temporal_kwargs(token_coords[0][:, 0]),
                    **bk,
                )
                self.register_buffer("noise_rope_cos", n_cos, persistent=False)
                self.register_buffer("noise_rope_sin", n_sin, persistent=False)
                if self.cond_indices:
                    cond_coords, cond_static = _cond_coords_static()
                    cond_token_t = torch.cat([token_coords[i][:, 0] for i in self.cond_indices])
                    c_cos, c_sin = compute_rope_cos_sin_3d_phys(
                        cond_coords,
                        dim_head,
                        cfg["dims_tyx"],
                        time_to_space=cfg["time_to_space"],
                        static_mask=cond_static,
                        static_temporal=self.rope_static_temporal,
                        t_center=cfg["t_center"],
                        **self._phys_temporal_kwargs(cond_token_t),
                        **bk,
                    )
                    self.register_buffer("cond_rope_cos", c_cos, persistent=False)
                    self.register_buffer("cond_rope_sin", c_sin, persistent=False)

    # ------------------------------------------------------------------
    # Backbone loops
    # ------------------------------------------------------------------

    def _run_joint(
        self,
        stream_tokens,
        cond,
        modality_dims,
        token_masks,
        spatial_condition=None,
        global_conditions=None,
        start_block=0,
        end_block=None,
        dropout_context=None,
    ):
        attn_bias = self.attn_bias
        rope_freqs = temporal_rope_freqs = None
        if attn_bias is None and self._uses_rope:
            if self.attention_type == "divided_space_time":
                rope_freqs = (self.spatial_rope_cos, self.spatial_rope_sin)
                temporal_rope_freqs = (self.temporal_rope_cos, self.temporal_rope_sin)
            else:
                rope_freqs = (self.rope_cos, self.rope_sin)
        directed: Tensor | BlockMask | PermutedBlockMask | None = None
        if self.noise_isolation:
            dev = stream_tokens[0].device
            if dev.type == "cuda":
                directed = self._directed_block_mask(dev)
            else:
                directed = self._directed_dense
                self._log_directed_backend(f"dense SDPA mask on {dev} (flex_attention path is CUDA-only)")
        if self.attention_override is not None:
            if self.noise_isolation or self.attention_type != "joint_space_time" or token_masks is not None:
                raise ValueError("attention_override requires joint_space_time without noise_isolation/token masks")
            directed = self.attention_override
        for block in self.blocks[start_block:end_block]:
            stream_tokens = block(
                stream_tokens,
                cond,
                attn_bias=attn_bias,
                modality_dims=modality_dims,
                rope_freqs=rope_freqs,
                temporal_rope_freqs=temporal_rope_freqs,
                modality_masks=token_masks,
                directed=directed,
                spatial_condition=spatial_condition,
                global_conditions=global_conditions,
                dropout_context=dropout_context,
            )
        return stream_tokens

    def _run_cross(self, stream_tokens, cond, start_block=0, end_block=None, dropout_context=None):
        noise_tokens = stream_tokens[0]
        cond_list = tuple(stream_tokens[i] for i in self.cond_indices)
        divided = self.attention_type == "divided_space_time"
        noise_dims = self.stream_infos[0].grid_shape if divided else None

        self_bias = self.self_attn_bias
        cross_bias = self.cross_attn_bias
        self_rope = self_temporal_rope = cross_q_rope = cross_kv_rope = None
        if self._uses_rope:
            full_noise_rope = (self.noise_rope_cos, self.noise_rope_sin)
            cross_q_rope = full_noise_rope  # cross-attn queries are full noise tokens
            if self.cond_indices:
                cross_kv_rope = (self.cond_rope_cos, self.cond_rope_sin)
            if divided:
                self_rope = (self.noise_spatial_rope_cos, self.noise_spatial_rope_sin)
                self_temporal_rope = (
                    self.noise_temporal_rope_cos,
                    self.noise_temporal_rope_sin,
                )
            else:
                self_rope = full_noise_rope

        for block in self.blocks[start_block:end_block]:
            noise_tokens = block(
                noise_tokens,
                cond_list,
                cond,
                self_attn_bias=self_bias,
                self_rope=self_rope,
                self_temporal_rope=self_temporal_rope,
                noise_dims=noise_dims,
                cross_attn_bias=cross_bias,
                cross_q_rope=cross_q_rope,
                cross_kv_rope=cross_kv_rope,
                dropout_context=dropout_context,
            )
        return noise_tokens

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _input_dropout(self, all_data: dict[str, Tensor]) -> dict[str, Tensor]:
        """``model.input_dropout`` / ``input_pixel_mask``: in training, zero each named input for a random p of the
        samples (whole sample) / a random p of each sample's pixels (all channels and frames of a pixel)."""
        if not self.training:
            return all_data
        for name, p in self.input_dropout.items():
            if p > 0:
                x = all_data[name]
                keep = (torch.rand(x.shape[0], device=x.device) >= p).to(x.dtype)
                all_data[name] = x * keep.view(-1, *([1] * (x.dim() - 1)))
        for name, p in self.input_pixel_mask.items():
            if p > 0:
                x = all_data[name]
                sizes = self.input_pixel_mask_block.get(name)
                if sizes:
                    keep = _block_keep_mask(x.shape[0], int(x.shape[-2]), int(x.shape[-1]), p, sizes, x.device).to(
                        x.dtype
                    )
                else:
                    keep = (torch.rand(x.shape[0], *x.shape[-2:], device=x.device) >= p).to(x.dtype)
                all_data[name] = x * keep.view(x.shape[0], *([1] * (x.dim() - 3)), *x.shape[-2:])
        return all_data

    def encode_tokens(
        self,
        xt: Tensor,
        t: Tensor,
        metadata: dict[str, Any] | None = None,
        token_masks: tuple[Tensor | None, ...] | None = None,
        **data_inputs: Tensor,
    ) -> EarthDiTState:
        """Patchify inputs and add all absolute/frame positional information."""
        all_data = {next(iter(self.input_configs)): xt, **data_inputs}
        for inp_name in self.input_configs:
            if inp_name not in all_data:
                raise ValueError(f"Input '{inp_name}' is configured but was not provided. Got keys: {set(all_data)}")
        for inp_name, fs in self.input_fetch.items():
            uv = all_data[fs["wind"]][:, list(fs["uv"])]
            all_data[inp_name] = upwind_fetch_filter(
                all_data[inp_name], uv, fs["length_px"], fs["bins"], fs["cross_px"]
            )
        unmasked = dict(
            all_data
        )  # decoder_pixel_mask inputs reach the decoder unmasked (they get their own mask there)
        all_data = self._input_dropout(all_data)

        B = xt.shape[0]
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(B)

        adaln_meta: dict[str, Any] = {"timestep": t}
        if metadata is not None:
            adaln_meta.update(metadata)
        cond = self.adaln_embedder(adaln_meta)
        # Noise isolation: clean streams (and clean heads) are modulated by a
        # t-NEUTRAL cond — same embedder, timestep pinned to 0 — so the FM
        # timestep can never leak into the deterministic output through AdaLN.
        cond_neutral: Tensor | None = None
        block_cond: Tensor | list[Tensor] = cond
        if self.noise_isolation:
            cond_neutral = self.adaln_embedder({**adaln_meta, "timestep": torch.zeros_like(t)})
            block_cond = [cond if i in self._noisy_stream_idx else cond_neutral for i in range(len(self.stream_infos))]

        # -- run graph --
        node_outputs: dict[str, Tensor] = {}
        for node_name in self.node_order:
            ntype = self._node_types[node_name]
            inp_names = self._node_input_names[node_name]
            module = self.node_modules[node_name]
            if ntype == "patchify":
                conv_type = self.node_defs[node_name].get("conv_type", "3d")
                # A single input is used as is: `cat` would copy it (a 1500 km Searchlight AEF is 54 GiB).
                x = (
                    all_data[inp_names[0]]
                    if len(inp_names) == 1
                    else torch.cat([all_data[n] for n in inp_names], dim=1)
                )
                if conv_type == "2d":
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
            elif ntype == "mlp":
                x = torch.cat([node_outputs[n] for n in inp_names], dim=-1)
                node_outputs[node_name] = module(x)

        stream_tokens = [node_outputs[s] for s in self.stream_names]

        # -- sincos pos embed --
        if self.pos_embed_type == "sincos":
            stream_tokens = [
                tok + getattr(self, name).to(device=tok.device, dtype=tok.dtype)
                for tok, name in zip(stream_tokens, self._sincos_names)
            ]

        # -- frame embeddings --
        if self.frame_embedder is not None:
            # the window = the widest stream's T (xt may be single-frame: a one-shot forecast run)
            num_frames = max(int(s.grid_shape[0]) for s in self.stream_infos)
            frame_indices = torch.arange(num_frames, device=xt.device).unsqueeze(0).repeat(B, 1)
            frame_meta: dict[str, Any] = {"frame": frame_indices}
            if metadata is not None:
                frame_meta.update(metadata)
            stream_tokens = add_frame_embeddings_multiframe(
                stream_tokens, self.stream_infos, self.frame_embedder(frame_meta), getattr(self, "stream_names", None)
            )

        return EarthDiTState(
            node_outputs=node_outputs,
            stream_tokens=stream_tokens,
            cond=cond,
            block_cond=block_cond,
            cond_neutral=cond_neutral,
            token_masks=token_masks,
            batch_size=B,
            primary_input=xt,
            decoder_skips={
                name: (unmasked if name in self.decoder_pixel_mask else all_data)[name]
                for name in self.conv_skip_inputs
            }
            or None,
        )

    def run_backbone(self, state: EarthDiTState, *, start_block: int = 0, end_block: int | None = None) -> list[Tensor]:
        """Run a contiguous block range; the default executes the whole backbone.

        Bounds are zero-based, with an exclusive end. No embedding or final head
        is applied here, so a variant can branch between two ranges without
        repeating positional embeddings or detaching the shared prefix.
        """
        end_block = len(self.blocks) if end_block is None else end_block
        if not 0 <= start_block <= end_block <= len(self.blocks):
            raise ValueError(f"invalid backbone block range [{start_block}, {end_block})")
        if self.conditionals_attention == "cross":
            if state.token_masks is not None:
                raise NotImplementedError("token_masks is only supported with conditionals_attention='joint'")
            return [self._run_cross(state.stream_tokens, state.cond, start_block, end_block, state.dropout_context)]
        modality_dims = tuple(s.grid_shape for s in self.stream_infos)
        return self._run_joint(
            state.stream_tokens,
            state.block_cond,
            modality_dims,
            state.token_masks,
            spatial_condition=state.spatial_condition,
            global_conditions=state.global_conditions,
            start_block=start_block,
            end_block=end_block,
            dropout_context=state.dropout_context,
        )

    def _pixel_decoder_tokens(self, tokens: Tensor, cond: Tensor) -> Tensor:
        # TODO: Temporary, conditional on the b82e749c final-conditioning
        # PixelDiT experiment. Remove this opt-in hook if the experiment fails.
        if self.pixel_decoder_use_final_modulation:
            shift, scale = self.final_modulations[0](cond)
            return modulate(self.final_norms[0](tokens), shift, scale)
        return tokens

    def _covariate_decoder(self, dim: int, n_out: int, patch: int, cd: Mapping[str, Any]) -> CovariateDecoder:
        """``conv_decoder.head: covariate``: the skip's ``xt`` channels feed the prior-gain term, every
        other skip input is a static covariate (channel positions follow ``skip_inputs`` order)."""
        unknown = sorted(set(cd) - _COVARIATE_DECODER_KEYS)
        if unknown:
            raise ValueError(
                f"conv_decoder (head=covariate): unknown key(s) {unknown}. The covariate head reads only "
                f"{sorted(_COVARIATE_DECODER_KEYS)}. The probabilistic decoder's context routing, skip masks and "
                "band dropout require head=simple."
            )
        if not bool(cd.get("zero_init_output", True)) and float(cd.get("head_init_std", 0.0) or 0.0) == 0.0:
            # FGN sets model.zero_init_output=false so members differ at init; the covariate head's C / A / B heads
            # start at zero regardless (head_init_std=0), so from scratch every member is identical at step 0 and the
            # noise parameters get no gradient. Warm-start from a trained checkpoint or set head_init_std > 0.
            warnings.warn(
                "zero_init_output=false has no effect on the covariate decoder: its heads start at zero unless "
                "conv_decoder.head_init_std > 0 (or the weights are warm-started)",
                stacklevel=2,
            )
        static_idx: list[int] = []
        prior_idx: list[int] = []
        phi_groups: list[list[int]] = []
        phi_names: list[str] = []
        pos = 0
        for name in self.conv_skip_inputs:
            ch = int(self.input_configs[name].channels)
            if name != "xt":  # one phi group per static skip input (its positions within the static channels)
                phi_groups.append(list(range(len(static_idx), len(static_idx) + ch)))
                phi_names.append(str(name))
            (prior_idx if name == "xt" else static_idx).extend(range(pos, pos + ch))
            pos += ch
        # phi_split (S2): one phi basis per static skip input (e.g. terrain, embedding), each with its own A maps
        phi_split = bool(cd.get("phi_split", False))
        use_gain = bool(cd.get("prior_gain", True))
        use_psi = bool(cd.get("psi_prior_bands", False))
        # the prior channels feed G (prior_gain) and/or psi (psi_prior_bands)
        use_prior = (use_gain or use_psi) and len(prior_idx) == n_out
        return CovariateDecoder(
            dim,
            n_out,
            patch,
            static_idx,
            prior_idx if use_prior else None,
            hidden=int(cd.get("hidden", 64)),
            k=int(cd.get("k", 8)),
            coarse=str(cd.get("coarse", "token")),
            smooth_px=float(cd.get("smooth_px", 4.0)),
            prior_fp32=bool(cd.get("prior_fp32", False)),
            static_bands=cd.get("static_bands", 1),
            output_groups=cd.get("output_groups"),
            group_mode=str(cd.get("group_mode", "shared")),
            use_gain=use_gain,
            psi_prior_bands=use_psi,
            psi_k=int(cd.get("psi_k", 8)),
            # [] = feed psi the raw prior (no Gaussian-difference decomposition); the ladder below is the default
            psi_band_sigmas=tuple(cd.get("psi_band_sigmas", (0.75, 1.5, 3.0, 6.0)) or ()),
            # psi on the static split's à-trous bank (J detail octaves) instead of the Gaussian ladder; psi_use_static=false
            # drops the static channels from psi's input (wiki/imprint.md)
            psi_atrous_octaves=cd.get("psi_atrous_octaves"),
            phi_fine_off=int(cd.get("phi_fine_off", 0)),
            psi_use_static=bool(cd.get("psi_use_static", True)),
            token_context=bool(cd.get("token_context", True)),
            token_proj=bool(cd.get("token_proj", True)),
            phi_groups=phi_groups if phi_split else None,
            phi_group_names=phi_names if phi_split else None,
            head_init_std=float(cd.get("head_init_std", 0.0)),
            terms=tuple(cd.get("terms") or ("c", "aphi", "gpf", "bpsi")),
        )

    # conv_decoder keys that belong to the covariate (or conv) head only; a `head: simple` arm layered on a covhead
    # recipe inherits them, so they are ignored there rather than refused (any OTHER unknown key is refused).
    _COVARIATE_ONLY_KEYS = frozenset(
        {"coarse", "prior_gain", "prior_fp32", "static_bands", "output_groups", "group_mode", "psi_prior_bands",
         "psi_k", "psi_band_sigmas", "psi_atrous_octaves", "phi_fine_off", "zero_init_output",
         "skip_mode", "psi_use_static", "token_context", "token_proj", "phi_split", "head_init_std", "terms"}
    )  # fmt: skip

    def _simple_decoder(self, dim: int, n_out: int, patch: int, cd: Mapping[str, Any]) -> SimpleCovariateDecoder:
        """``conv_decoder.head: simple``: every skip input (terrain, aef, xt, ...) is one covariate with its own
        per-pixel basis, à-trous bands and smooth token-driven coefficients (vernier/models/simple_decoder.py)."""
        inputs: dict[str, list[int]] = {}
        pos = 0
        for name in self.conv_skip_inputs:
            ch = int(self.input_configs[name].channels)
            inputs[name] = list(range(pos, pos + ch))
            pos += ch
        if self.decoder_noise_channels:  # the noise field rides at the end of the skip (see _decoder_skip)
            inputs["noise"] = list(range(pos, pos + self.decoder_noise_channels))
        known = {
            "hidden",
            "k",
            "bands",
            "smooth_px",
            "phi_hidden",
            "fine_off",
            "ctx",
            "film",
            "upsample",
            "upsample_hidden",
            "skip_dropout",
            "skip_pixel_mask",
            "skip_pixel_mask_fill",
            "fine_drop",
            "fine_drop_p",
        }
        unknown = sorted(set(cd) - known - self._COVARIATE_ONLY_KEYS)
        if unknown:
            raise ValueError(f"conv_decoder.head=simple does not take {unknown}; its keys are {sorted(known)}")
        # ctx: token sources per coefficient head. A non-"xt" source is the final backbone tokens of the stream
        # patchified from that input (terrain / aef), which must share the output stream's token grid.
        ctx = {str(r): [str(x) for x in v] for r, v in dict(cd.get("ctx") or {}).items()}
        if self.decoder_noise_channels:
            ctx["noise"] = self.decoder_noise_ctx or ctx.get("c") or ["xt"]
        stream_of_input = {
            ins[0]: i
            for i, node in enumerate(self.stream_names)
            for ins in [self._node_input_names[node]]
            if len(ins) == 1
        }
        out_info = self.stream_infos[self._output_stream_indices[0]]
        ctx_dims: dict[str, int] = {}
        for srcs in ctx.values():
            for name in srcs:
                if name == "xt":
                    continue
                if name not in stream_of_input:
                    raise ValueError(
                        f"conv_decoder.ctx source {name!r} is not a token stream ({sorted(stream_of_input)})"
                    )
                info = self.stream_infos[stream_of_input[name]]
                og, cg = tuple(out_info.grid_shape[1:]), tuple(info.grid_shape[1:])
                if any(o < c or o % c for o, c in zip(og, cg)):  # a coarser ctx grid is resized onto the output grid
                    raise ValueError(
                        f"conv_decoder.ctx source {name!r} has token grid {info.grid_shape}, the output stream {out_info.grid_shape}: "
                        "a ctx stream's token grid must divide the output stream's (it is bilinearly resized onto it)"
                    )
                ctx_dims[name] = int(info.dim)
        self._decoder_ctx_streams = {name: stream_of_input[name] for name in ctx_dims}
        kcfg = cd.get("k", 8)
        return SimpleCovariateDecoder(
            dim,
            n_out,
            patch,
            inputs,
            hidden=int(cd.get("hidden", 64)),
            k={str(n): int(v) for n, v in dict(kcfg).items()} if isinstance(kcfg, Mapping) else int(kcfg),
            bands=cd.get("bands", 5),
            smooth_px=float(cd.get("smooth_px", 4.0)),
            phi_hidden=int(cd.get("phi_hidden", 64)),
            fine_off=dict(cd.get("fine_off") or {}),
            ctx=ctx,
            ctx_dims=ctx_dims,
            film=bool(cd.get("film", False)),
            upsample=str(cd.get("upsample", "bicubic")),
            upsample_hidden=int(cd.get("upsample_hidden", 32)),
            skip_dropout={str(n): float(v) for n, v in dict(cd.get("skip_dropout") or {}).items()},
            fine_drop={str(n): int(v) for n, v in dict(cd.get("fine_drop") or {}).items()},
            fine_drop_p=float(cd.get("fine_drop_p", 0.5)),
            skip_pixel_mask={str(n): float(v) for n, v in dict(cd.get("skip_pixel_mask") or {}).items()},
            skip_pixel_mask_fill=str(cd.get("skip_pixel_mask_fill", "zero")),
            raw_inputs=("noise",) if self.decoder_noise_channels else (),
        )

    def _decoder_skip(self, state: EarthDiTState, grid_hw: tuple[int, int], patch) -> Tensor | None:
        """The conv decoder's skip: every ``conv_decoder.skip_inputs`` tensor resized to the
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
            if self.decoder_pixel_mask.get(name, 0.0) > 0:
                p = self._decoder_pixel_mask(name, p, state.dropout_context)
            parts.append(p)
        if self.decoder_noise_channels:
            parts.append(self._decoder_noise(parts[0], hw, state.dropout_context))
        t_max = max(int(p.shape[2]) for p in parts)
        parts = [align_frames(p, t_max) for p in parts]
        return torch.cat(parts, dim=1)

    def _decoder_noise(self, like: Tensor, hw: tuple[int, int], context: MemberContext | None) -> Tensor:
        """The per-row (= per member) iid N(0, 1) noise field ``(R, C, 1, H, W)`` on the output grid, one per window
        (``align_frames`` broadcasts it over the frames). Rows keyed by the MemberContext seeds (indexed evaluation,
        or seeded training) hash a stateless counter (Box-Muller on two 32-bit uniforms per element), so a member's
        field depends only on its seed, not on batch layout, rank count or member chunking; otherwise torch RNG."""
        R, C = int(like.shape[0]), self.decoder_noise_channels
        H, W = hw
        ctx = context if context is not None and context.members * context.batch == R else None
        if ctx is None or ctx.seeds is None:
            z = torch.randn(R, C, 1, H, W, device=like.device, dtype=torch.float32)
        else:
            keys = _mix32(ctx.seeds.reshape(-1, 1).to(like.device) ^ self._decoder_noise_salt)
            counter = torch.arange(C * H * W, device=like.device, dtype=torch.int64).view(1, -1)
            u1 = (_mix32((2 * counter) ^ keys).double() + 0.5) / 2**32
            u2 = (_mix32((2 * counter + 1) ^ keys).double() + 0.5) / 2**32
            z = (torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)).float().view(R, C, 1, H, W)
        return z.to(like.dtype)

    def _decoder_pixel_mask(self, name: str, x: Tensor, context: MemberContext | None) -> Tensor:
        """Mask one decoder skip ``(R, C, T, H, W)`` at output resolution, one draw per row (= per member when the
        rows are member-major K*B). See ``decoder_pixel_mask`` in ``__init__``."""
        R, H, W = x.shape[0], int(x.shape[-2]), int(x.shape[-1])
        ctx = context if context is not None and context.members * context.batch == R else None
        if ctx is not None and ctx.seeds is not None:
            keys = _mix32(ctx.seeds.reshape(-1).to(x.device) ^ self._decoder_mask_salt[name])
        else:
            keys = torch.randint(0, 2**32, (R,), device=x.device, dtype=torch.int64)
        sizes = self.decoder_pixel_mask_block.get(name) or [1]
        keep = _decoder_keep_mask(keys, H, W, self.decoder_pixel_mask[name], sizes)[:, None, None]
        k = self.decoder_pixel_mask_fill_px
        if k == 0:
            return x * keep.to(x.dtype)
        # The member rows are copies of one skip: blur the B distinct rows once and broadcast over members.
        K = ctx.members if ctx is not None else 1
        base = x[: R // K]
        fill = F.avg_pool2d(base.flatten(1, 2), k, stride=1, padding=k // 2, count_include_pad=False).view_as(base)
        out = torch.where(keep.view(K, R // K, 1, 1, H, W), x.reshape(K, R // K, *x.shape[1:]), fill.unsqueeze(0))
        return out.reshape_as(x)

    def decode_tokens(self, final_tokens: list[Tensor], state: EarthDiTState) -> Tensor | list[Tensor]:
        """Decode tokens; conv shares final RMSNorm/metadata AdaLN with unpatchify."""
        results: list[Tensor] = []
        for out_idx, (sidx, norm, final_mod, unpatch) in enumerate(
            zip(self._output_stream_indices, self.final_norms, self.final_modulations, self.unpatchify_modules)
        ):
            if out_idx == 0 and self.pixel_decoder is not None:
                if state.primary_input is None:
                    raise RuntimeError("pixel decoder needs the raw primary input on the state")
                results.append(
                    self.pixel_decoder(
                        state.primary_input,
                        self._pixel_decoder_tokens(final_tokens[sidx], state.cond),
                        self.stream_infos[sidx].grid_shape,
                    )
                )
                continue
            head_cond = (
                state.cond_neutral
                if (state.cond_neutral is not None and self._clean_out_flags[out_idx])
                else state.cond
            )
            shift, scale = final_mod(head_cond)
            tok = modulate(norm(final_tokens[sidx]), shift, scale)
            sinfo = self.stream_infos[sidx]
            n_t, n_h, n_w = sinfo.grid_shape
            x = tok.transpose(1, 2).reshape(state.batch_size, sinfo.dim, n_t, n_h, n_w)
            conv_out = None
            if self.conv_decoders:
                dec = self.conv_decoders[out_idx]
                skip = self._decoder_skip(state, (n_h, n_w), sinfo.patch)
                ctx_streams = getattr(self, "_decoder_ctx_streams", None)
                if ctx_streams:  # the simple head's extra token sources: the raw final tokens of those streams
                    ctx = {}
                    for name, s in ctx_streams.items():
                        ct, ch, cw = self.stream_infos[s].grid_shape
                        cd_ = self.stream_infos[s].dim
                        c = final_tokens[s].transpose(1, 2).reshape(state.batch_size, cd_, ct, ch, cw)
                        # a coarser ctx stream (e.g. xt at patch 4, terrain/aef at 8): resize onto the output token grid
                        if (ch, cw) != (n_h, n_w):
                            c = F.interpolate(
                                c.reshape(state.batch_size, cd_ * ct, ch, cw),
                                size=(n_h, n_w),
                                mode="bilinear",
                                align_corners=False,
                            ).reshape(state.batch_size, cd_, ct, n_h, n_w)
                        ctx[name] = c
                    conv_out = dec(x, skip, ctx)
                else:
                    conv_out = dec(x, skip)
                if self.conv_decode_channels is None:
                    results.append(conv_out)
                    continue
            conv_type = self.output_defs[out_idx].get("conv_type", "3d")
            if conv_type == "2d":
                x = unpatch(x.squeeze(2)).unsqueeze(2)
            else:
                x = unpatch(x)
            if conv_out is not None:  # channel subset: the conv decoder overwrites its channels
                x = x.clone()
                x[:, self.conv_decode_channels] = conv_out.to(x.dtype)
            results.append(x)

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
        """Run the standard EarthDiT encode/backbone/decode path."""
        state = self.encode_tokens(xt, t, metadata, token_masks, **data_inputs)
        state = replace(state, dropout_context=dropout_context)
        return self.decode_tokens(self.run_backbone(state), state)
