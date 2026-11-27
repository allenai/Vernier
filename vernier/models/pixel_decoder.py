"""PixelDiT decoder — a pixel-resolution de-aliasing head for EarthDiT outputs.

A frugal port of the pixel stage of NVIDIA STRATA (Hu et al., arXiv:2606.31248;
``physicsnemo.experimental.models.strata`` — ``StrataPixel3DBlock`` /
``Natten3DSelfAttention`` / ``FinalLayer3D``, Apache-2.0). What is kept:

* a **pixel patch embed** of the primary input field at (near-)pixel resolution
  (small patch ``p``, its own small ``embed_dim``);
* ``depth`` transformer blocks with **pixel-wise AdaLN** whose shift/scale/gate
  are a learned function of the BACKBONE tokens (``adaln_mode='bilinear_dw'``:
  bilinear-upsample the backbone tokens to the pixel grid → identity-initialised
  depthwise 5×5 smoothing → RMSNorm → GELU → zero-init projection; or
  ``'pixel_proj'``: project each backbone token to the modulation of every pixel
  in its patch);
* **local neighbourhood attention** over the (H, W) pixel grid with an odd
  ``attn_kernel`` (NATTEN ``na2d`` when installed; otherwise a block-sparse
  flex_attention mask on CUDA; otherwise a dense boolean SDPA mask — the CPU /
  test path);
* an fp32 final norm + linear head, un-patchified back to pixels.

What is dropped relative to STRATA: the 3D (depth-axis) machinery, stereographic
RoPE, gated attention, vmap depthwise convs. Optional non-reentrant activation
checkpointing recomputes every pixel block, including its AdaLN conditioning.
Time is folded into the batch (attention is per frame). Large conditioning upsample
and smoothing batches are chunked to respect CUDA's 32-bit indexing limits.

The decoder replaces EarthDiT's ``ConvTranspose`` un-patchify for one output: it
reads the raw input field of that stream at pixel resolution plus the stream's
final backbone tokens, and returns the output field. Zero-init projections make
it an identity residual mapping at start; with ``zero_init_output=True`` the
final linear is zeroed too, so the model output is exactly 0 at init (the
EarthDiT contract).
"""

from __future__ import annotations

from typing import Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint

try:  # NATTEN is an optional CUDA-only dependency (https://whl.natten.org).
    from natten.functional import na2d as _na2d  # type: ignore

    HAS_NATTEN = True
except Exception:  # pragma: no cover - import guard
    _na2d = None
    HAS_NATTEN = False


# Eager flex_attention (outside any compiled graph — the uncompiled model the in-process
# validator scores) falls back to the MATH reference, which materializes the full (N, N) score
# matrix: 89.7 GiB at 144 px (N = 20736) and an OOM on B200. The compiled op runs the
# block-sparse kernel; inside a compiled region the plain op is traced as usual.
_flex_attention_compiled = torch.compile(flex_attention, dynamic=False)

AdaLNMode = Literal["bilinear_dw", "pixel_proj"]
NABackend = Literal["auto", "natten", "flex", "dense"]

_REPLICATION_PAD_MAX_ELEMENTS = 2**31 - 1
_BILINEAR_MAX_ELEMENTS = 2**31 - 2  # NHWC CUDA output must be strictly below INT_MAX.


# ---------------------------------------------------------------------------
# neighbourhood attention over an (H, W) grid
# ---------------------------------------------------------------------------


class NeighborhoodAttention2D(nn.Module):
    """Multi-head self-attention where each pixel attends to its ``k×k`` neighbourhood.

    ``attn_kernel`` must be odd; ``-1`` selects full attention. Backends:
    ``natten`` (fused kernels, when importable), ``flex`` (block-sparse mask,
    CUDA), ``dense`` (boolean SDPA mask — memory O(N²), tests/CPU only).
    ``auto`` picks the first available in that order on CUDA and ``dense`` on CPU.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        attn_kernel: int = 9,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        backend: NABackend = "auto",
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        if attn_kernel != -1 and (attn_kernel < 1 or attn_kernel % 2 == 0):
            raise ValueError(f"attn_kernel must be odd and positive, or -1 for full attention; got {attn_kernel}")
        if backend not in ("auto", "natten", "flex", "dense"):
            raise ValueError(f"unknown neighbourhood-attention backend {backend!r}")
        if backend == "natten" and not HAS_NATTEN:
            raise ImportError("backend='natten' requested but natten is not installed")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.attn_kernel = int(attn_kernel)
        self.backend = backend
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self._dense_masks: dict[tuple, Tensor] = {}
        self._flex_masks: dict[tuple, BlockMask] = {}

    # -- backend selection ---------------------------------------------------
    def _pick(self, device: torch.device) -> str:
        if self.attn_kernel == -1:
            return "full"
        if self.backend != "auto":
            return self.backend
        if device.type == "cuda":
            return "natten" if HAS_NATTEN else "flex"
        return "dense"

    def _dense_mask(self, h: int, w: int, device: torch.device) -> Tensor:
        key = (h, w, self.attn_kernel, str(device))
        m = self._dense_masks.get(key)
        if m is None:
            r = self.attn_kernel // 2
            yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            m = ((yy[:, None] - yy[None, :]).abs() <= r) & ((xx[:, None] - xx[None, :]).abs() <= r)
            self._dense_masks[key] = m[None, None]  # (1, 1, N, N) keep-mask
            m = self._dense_masks[key]
        return m

    def _flex_mask(self, h: int, w: int, device: torch.device) -> BlockMask:
        key = (h, w, self.attn_kernel, str(device))
        bm = self._flex_masks.get(key)
        if bm is None:
            r = self.attn_kernel // 2

            def mask_mod(b, hh, q_idx, kv_idx):  # noqa: ANN001
                qy, qx = q_idx // w, q_idx % w
                ky, kx = kv_idx // w, kv_idx % w
                return ((qy - ky).abs() <= r) & ((qx - kx).abs() <= r)

            n = h * w
            bm = create_block_mask(mask_mod, None, None, n, n, device=str(device))
            self._flex_masks[key] = bm
        return bm

    # -- forward -------------------------------------------------------------
    def forward(self, x: Tensor, hw: tuple[int, int]) -> Tensor:
        """``x``: ``(B, H*W, C)`` pixel tokens → ``(B, H*W, C)``."""
        B, N, C = x.shape
        h, w = hw
        if N != h * w:
            raise ValueError(f"token count {N} != H*W = {h}*{w}")
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # (B, heads, N, d)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        mode = self._pick(x.device)
        if mode == "full":
            out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        elif mode == "natten":
            qn, kn, vn = (rearrange(t, "b hd (h w) d -> b h w hd d", h=h, w=w) for t in (q, k, v))
            out = _na2d(qn, kn, vn, kernel_size=self.attn_kernel)  # type: ignore[misc]
            out = rearrange(out, "b h w hd d -> b hd (h w) d")
        elif mode == "flex":
            bm = self._flex_mask(h, w, x.device)
            fa = flex_attention if torch.compiler.is_compiling() else _flex_attention_compiled
            out = cast(Tensor, fa(q, k, v, block_mask=bm, scale=self.scale))
        else:  # dense boolean mask (tests / CPU)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=self._dense_mask(h, w, x.device), scale=self.scale)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


# ---------------------------------------------------------------------------
# pixel block with pixel-wise AdaLN from backbone tokens
# ---------------------------------------------------------------------------


class PixelDiTBlock(nn.Module):
    """One pixel-pathway block: NA attention + MLP, both under pixel-wise AdaLN.

    The six modulation tensors vary per pixel and come from the backbone tokens
    (``cond``), never from a diffusion timestep — a regression conditioning.
    Decoder-only FGN optionally adds global or surface-conditioned noise deltas to these six
    tensors. Zero-init projections make the block an identity residual mapping
    at start; FGN instead uses small nonzero weights for initial member spread.
    """

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        num_heads: int,
        *,
        pixels_per_patch: int,
        attn_kernel: int = 9,
        mlp_ratio: float = 4.0,
        qk_norm: bool = False,
        adaln_mode: AdaLNMode = "bilinear_dw",
        na_backend: NABackend = "auto",
    ) -> None:
        super().__init__()
        if adaln_mode not in ("bilinear_dw", "pixel_proj"):
            raise ValueError(f"adaln_mode must be 'bilinear_dw' or 'pixel_proj'; got {adaln_mode!r}")
        self.adaln_mode = adaln_mode
        # FGN installs a shared per-block noise head for pert=pix or pert=both.
        self.noise_modulation: nn.Module | None = None
        self.attn = NeighborhoodAttention2D(dim, num_heads, attn_kernel, qk_norm=qk_norm, backend=na_backend)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.adaln_proj: nn.Module
        if adaln_mode == "bilinear_dw":
            # identity-initialised depthwise 5×5 smoothing of the upsampled backbone tokens
            self.adaln_dw = nn.Conv2d(cond_dim, cond_dim, 5, padding=2, groups=cond_dim, padding_mode="replicate")
            self._identity_dw(self.adaln_dw)
            self.adaln_norm = nn.RMSNorm(cond_dim, elementwise_affine=False)
            self.adaln_proj = nn.Linear(cond_dim, 6 * dim)
        else:
            self.pixels_per_patch = pixels_per_patch
            self.adaln_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, pixels_per_patch * 6 * dim))
        self.reset_adaln_zero()

    @staticmethod
    def _identity_dw(conv: nn.Conv2d) -> None:
        """Identity-initialise the depthwise smoothing conv (centre tap 1, zero bias)."""
        nn.init.zeros_(conv.weight)
        conv.weight.data[:, 0, 2, 2] = 1.0
        if conv.bias is not None:
            nn.init.zeros_(conv.bias)

    def adaln_linear(self) -> nn.Linear:
        proj = self.adaln_proj
        return cast(nn.Linear, proj[-1] if isinstance(proj, nn.Sequential) else proj)

    def reset_adaln_zero(self) -> None:
        lin = self.adaln_linear()
        nn.init.zeros_(lin.weight)
        nn.init.zeros_(lin.bias)

    @staticmethod
    def upsample_cond(cond: Tensor, cond_hw: tuple[int, int], pixel_hw: tuple[int, int]) -> Tensor:
        """Backbone tokens ``(B, h*w, C)`` → bilinear ``(B, C, H, W)`` (shared by all blocks)."""
        h, w = cond_hw
        x = rearrange(cond, "b (h w) c -> b c h w", h=h, w=w)
        # Eager CUDA's NHWC bilinear kernel cannot index an output >= INT_MAX.
        output_sample_elements = x.shape[1] * pixel_hw[0] * pixel_hw[1]
        batch_limit = max(1, _BILINEAR_MAX_ELEMENTS // output_sample_elements)
        if x.shape[0] <= batch_limit:
            return F.interpolate(x, size=pixel_hw, mode="bilinear", align_corners=False)
        return torch.cat(
            [
                F.interpolate(chunk, size=pixel_hw, mode="bilinear", align_corners=False)
                for chunk in x.split(batch_limit, dim=0)
            ],
            dim=0,
        )

    def _smooth_cond(self, cond_up: Tensor) -> Tensor:
        # CUDA replication_pad2d_backward indexes the padded tensor with int32.
        # The fixed 5x5 convolution adds two pixels to each side. Split only
        # along batch: members retain independent activations and shared weights.
        _, channels, height, width = cond_up.shape
        padded_sample_elements = channels * (height + 4) * (width + 4)
        batch_limit = max(1, _REPLICATION_PAD_MAX_ELEMENTS // padded_sample_elements)
        if cond_up.shape[0] <= batch_limit:
            return self.adaln_dw(cond_up)
        return torch.cat([self.adaln_dw(chunk) for chunk in cond_up.split(batch_limit, dim=0)], dim=0)

    def _params_bilinear_dw(self, cond_up: Tensor) -> tuple[Tensor, ...]:
        s = self._smooth_cond(cond_up)  # (B, C, H, W)
        s = self.adaln_norm(s.permute(0, 2, 3, 1))  # channel-last RMSNorm → (B, H, W, C)
        s = F.gelu(s.flatten(1, 2))  # (B, H*W, C)
        return self.adaln_proj(s).chunk(6, dim=-1)

    def _params_pixel_proj(
        self, cond: Tensor, cond_hw: tuple[int, int], pixel_hw: tuple[int, int]
    ) -> tuple[Tensor, ...]:
        h, w = cond_hw
        H, W = pixel_hw
        ph, pw = H // h, W // w
        raw = self.adaln_proj(cond)  # (B, h*w, ph*pw*6*dim)
        raw = rearrange(raw, "b (h w) (ph pw m) -> b (h ph) (w pw) m", h=h, w=w, ph=ph, pw=pw)
        return raw.flatten(1, 2).chunk(6, dim=-1)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        cond_hw: tuple[int, int],
        pixel_hw: tuple[int, int],
        cond_up: Tensor | None = None,
        noise_condition: Tensor | None = None,
        noise_surface: Tensor | None = None,
    ) -> Tensor:
        if self.adaln_mode == "bilinear_dw":
            if cond_up is None:
                cond_up = self.upsample_cond(cond, cond_hw, pixel_hw)
            sh1, sc1, g1, sh2, sc2, g2 = self._params_bilinear_dw(cond_up)
        else:
            sh1, sc1, g1, sh2, sc2, g2 = self._params_pixel_proj(cond, cond_hw, pixel_hw)
        if noise_condition is not None:
            if self.noise_modulation is None:
                raise ValueError("pixel noise conditioning requires an FGN noise modulation head")
            # Conditioning has B rows for pert=pix and K*B for pert=both.
            # Static noise surfaces always stay at B until this product.
            batch = cond.shape[0]
            members = x.shape[0] // batch
            base_params = (sh1, sc1, g1, sh2, sc2, g2)
            if noise_surface is not None:
                # Shared static surface: (B*T, pixels, E); latent: (K*B*T, E).
                # Form the spatial product INSIDE the checkpoint so its K axis
                # and all six projected fields are recomputed during backward.
                surface_batch = noise_surface.shape[0]
                surface_members = noise_condition.shape[0] // surface_batch
                noise_condition = (
                    noise_surface.unsqueeze(0)
                    * noise_condition.unflatten(0, (surface_members, surface_batch)).unsqueeze(2)
                ).flatten(0, 1)
            noise_params = self.noise_modulation(noise_condition)
            sh1, sc1, g1, sh2, sc2, g2 = (
                base.unsqueeze(0) + noise.reshape(members, batch, -1, x.shape[-1])
                for base, noise in zip(base_params, noise_params, strict=True)
            )
            x = x.unflatten(0, (members, batch))
            attn_input = (self.norm1(x) * (1 + sc1) + sh1).flatten(0, 1)
            x = x + g1 * self.attn(attn_input, pixel_hw).unflatten(0, (members, batch))
            x = x + g2 * self.mlp(self.norm2(x) * (1 + sc2) + sh2)
            return x.flatten(0, 1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + sc1) + sh1, pixel_hw)
        x = x + g2 * self.mlp(self.norm2(x) * (1 + sc2) + sh2)
        return x


def _checkpoint_pixel_block(
    block: PixelDiTBlock,
    x: Tensor,
    tokens: Tensor,
    token_hw: tuple[int, int],
    pixel_hw: tuple[int, int],
    cond_up: Tensor | None,
    noise_condition: Tensor | None,
    noise_surface: Tensor | None,
) -> Tensor:
    return checkpoint(
        block, x, tokens, token_hw, pixel_hw, cond_up, noise_condition, noise_surface, use_reentrant=False
    )


# Lazy compilation: one checkpoint per AOTAutograd graph. An outer compiled
# decoder can otherwise hoist multiple blocks' modulation recomputations into
# the same backward, keeping their multi-GiB buffers live at once. This applies
# to deterministic backbone conditioning as well as decoder noise.
_compiled_checkpoint_pixel_block = torch.compile(_checkpoint_pixel_block, fullgraph=True)


@torch.compiler.disable
def _compiled_checkpoint_blocks(
    blocks: nn.ModuleList,
    x: Tensor,
    tokens: Tensor,
    token_hw: tuple[int, int],
    pixel_hw: tuple[int, int],
    cond_up: Tensor | None,
    noise_condition: Tensor | None,
    noise_surface: Tensor | None,
) -> Tensor:
    # Keep only the orchestration eager. Each explicit compiled call still
    # fuses the block and checkpoints its conditioning, but backward scratch
    # cannot overlap across independently compiled blocks.
    for mod in blocks:
        block = cast(PixelDiTBlock, mod)
        # Geometry caches are Python mutations, so fill them outside the
        # checkpoint's full graph. NATTEN needs neither mask.
        backend = block.attn._pick(x.device)
        if backend == "dense":
            block.attn._dense_mask(*pixel_hw, x.device)
        elif backend == "flex":
            block.attn._flex_mask(*pixel_hw, x.device)
        x = _compiled_checkpoint_pixel_block(
            block, x, tokens, token_hw, pixel_hw, cond_up, noise_condition, noise_surface
        )
    return x


# ---------------------------------------------------------------------------
# the decoder
# ---------------------------------------------------------------------------


class PixelDiTDecoder(nn.Module):
    """Pixel-resolution decoder conditioned on backbone tokens.

    ``forward(x, tokens, token_grid)``:

    * ``x`` — the stream's raw input field ``(B, C_in, T, H, W)`` (pixel resolution);
    * ``tokens`` — that stream's final backbone tokens ``(B, T*h*w, cond_dim)``;
    * ``token_grid`` — the backbone token grid ``(T, h, w)``;

    returns ``(B, C_out, T, H, W)``. Time is folded into the batch. ``patch`` is
    the pixel-stage patch (1 = true pixels; 2 halves the token count). The
    backbone grid must divide the pixel grid (``pixel_proj``) — for
    ``bilinear_dw`` any grid pair works. ``activation_checkpointing=True``
    checkpoints all pixel blocks during gradient-enabled training, including
    their conditioning, attention and MLP. The shared bilinear upsample stays
    outside the checkpoints. Evaluation and no-grad forwards bypass checkpointing.
    ``checkpoint_separate_blocks=True`` gives each checkpoint its own compiled
    backward region to limit scratch lifetimes (outer fullgraph capture is then
    unsupported). Spatial decoder noise always uses these boundaries.

    Decoder-only FGN supplies ``num_members=K`` and global ``noise_condition``
    of shape ``(K*B, embed_dim)``. The raw embedding and deterministic backbone
    conditioning stay at B; pixel activations expand to K*B and the return
    shape becomes ``(K*B, C_out, T, H, W)``. All members share all decoder weights.
    Optional ``noise_surface`` has shape ``(B, h*w, embed_dim)``. It is lifted
    once to the pixel grid and repeated across time, then multiplied by each
    member's global condition inside the checkpointed blocks (spatial AdaLN).

    Combined FGN sets ``member_conditioning=True``: ``tokens`` already has K*B
    rows, so deterministic conditioning is member-specific. Raw input embedding
    and static surface upsampling still run at B; there is no second K expansion
    of the backbone tokens. Output order is (K,B,C,T,H,W) flattened over K,B.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        *,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int | None = None,
        patch: int = 1,
        attn_kernel: int = 9,
        mlp_ratio: float = 4.0,
        qk_norm: bool = False,
        adaln_mode: AdaLNMode = "bilinear_dw",
        na_backend: NABackend = "auto",
        backbone_patch: int | None = None,
        zero_init_output: bool = True,
        activation_checkpointing: bool = False,
        checkpoint_separate_blocks: bool = False,
    ) -> None:
        super().__init__()
        if patch < 1:
            raise ValueError("patch must be >= 1")
        num_heads = num_heads or max(1, embed_dim // 64)
        self.patch = int(patch)
        self.out_channels = int(out_channels)
        self.embed_dim = int(embed_dim)
        self.adaln_mode = adaln_mode
        self.activation_checkpointing = bool(activation_checkpointing)
        # Opt in for backbone/global-noise runs: preserve their historical
        # fullgraph support unless separate AOT backward lifetimes are needed.
        # Spatial decoder noise already requires these compilation boundaries.
        self.checkpoint_separate_blocks = bool(checkpoint_separate_blocks)
        # pixels (of the pixel-stage grid) per backbone patch — pixel_proj only;
        # unknown until forward unless backbone_patch is given.
        ppp = (backbone_patch // patch) ** 2 if backbone_patch else 1
        if adaln_mode == "pixel_proj" and backbone_patch is None:
            raise ValueError("adaln_mode='pixel_proj' needs backbone_patch (the primary stream's spatial patch)")
        self.embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch, stride=patch)
        self.blocks = nn.ModuleList(
            [
                PixelDiTBlock(
                    embed_dim,
                    cond_dim,
                    num_heads,
                    pixels_per_patch=ppp,
                    attn_kernel=attn_kernel,
                    mlp_ratio=mlp_ratio,
                    qk_norm=qk_norm,
                    adaln_mode=adaln_mode,
                    na_backend=na_backend,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(embed_dim, out_channels * patch * patch)
        self.zero_init_output = bool(zero_init_output)
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        """Re-assert the start state after a blanket init pass (EarthDiT xavier).

        ``zero_init_output=True`` (EarthDiT default): identity residual blocks AND a zero
        head → output exactly 0. ``False`` (the FGN contract — members must differ at
        step 0): the head keeps its default init and the pixel-wise AdaLN projections
        get the same small nonzero init as :class:`~vernier.models.fgn.FGNAdaLNModulation`,
        so the member-dependent backbone tokens reach the pixels immediately."""
        for mod in self.blocks:
            blk = cast(PixelDiTBlock, mod)
            blk.reset_adaln_zero()
            if blk.adaln_mode == "bilinear_dw":
                blk._identity_dw(cast(nn.Conv2d, blk.adaln_dw))
            if not self.zero_init_output:
                nn.init.normal_(blk.adaln_linear().weight, std=1e-3)
        if self.zero_init_output:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(
        self,
        x: Tensor,
        tokens: Tensor,
        token_grid: tuple[int, int, int],
        *,
        num_members: int = 1,
        member_conditioning: bool = False,
        noise_condition: Tensor | None = None,
        noise_surface: Tensor | None = None,
    ) -> Tensor:
        B, C, T, H, W = x.shape
        if num_members < 1:
            raise ValueError("num_members must be positive")
        if noise_condition is None and num_members != 1:
            raise ValueError("multiple pixel members require noise_condition")
        if member_conditioning and noise_condition is None:
            raise ValueError("member_conditioning requires noise_condition")
        expected_token_batch = num_members * B if member_conditioning else B
        if tokens.shape[0] != expected_token_batch:
            raise ValueError(f"pixel conditioning tokens must have batch {expected_token_batch}, got {tokens.shape[0]}")
        if noise_condition is not None:
            if noise_condition.shape != (num_members * B, self.embed_dim):
                raise ValueError(f"pixel noise_condition must have shape {(num_members * B, self.embed_dim)}")
            # Member-major (K,B,T) order, matching the repeated pixel features.
            noise_condition = noise_condition.repeat_interleave(T, dim=0)
        t_tok, h, w = token_grid
        if noise_surface is not None:
            if noise_condition is None:
                raise ValueError("pixel noise_surface requires noise_condition")
            if noise_surface.shape != (B, h * w, self.embed_dim):
                raise ValueError(f"pixel noise_surface must have shape {(B, h * w, self.embed_dim)}")
        if t_tok != T:
            raise ValueError(f"PixelDiTDecoder: token grid T={t_tok} != input T={T} (temporal pooling unsupported)")
        if H % self.patch or W % self.patch:
            raise ValueError(f"pixel grid {(H, W)} must be divisible by the pixel patch {self.patch}")
        Hp, Wp = H // self.patch, W // self.patch
        xf = rearrange(x, "b c t h w -> (b t) c h w")
        tok = rearrange(tokens, "b (t h w) c -> (b t) (h w) c", t=T, h=h, w=w)
        px = self.embed(xf).flatten(2).transpose(1, 2)  # (BT, Hp*Wp, E)
        if num_members != 1:
            px = px.repeat(num_members, 1, 1)
        cond_up = None
        if self.adaln_mode == "bilinear_dw":
            cond_up = PixelDiTBlock.upsample_cond(tok, (h, w), (Hp, Wp))
        if noise_surface is not None:
            # Upsample only B static fields, then repeat in (B,T) order; no K
            # materialization until the checkpointed member-dependent product.
            noise_surface = PixelDiTBlock.upsample_cond(noise_surface, (h, w), (Hp, Wp))
            noise_surface = noise_surface.flatten(2).transpose(1, 2).repeat_interleave(T, dim=0)
        checkpoint_blocks = self.activation_checkpointing and self.training and torch.is_grad_enabled()
        separate_blocks = self.checkpoint_separate_blocks or noise_surface is not None
        if checkpoint_blocks and separate_blocks and torch.compiler.is_compiling():
            px = _compiled_checkpoint_blocks(
                self.blocks, px, tok, (h, w), (Hp, Wp), cond_up, noise_condition, noise_surface
            )
        else:
            for blk in self.blocks:
                # Pass the block itself (no loop closure) and grad-bearing
                # conditioning explicitly so recomputation reaches the backbone.
                if checkpoint_blocks:
                    # Dense/Flex caches mutate Python state. Populate them before
                    # entering the checkpoint, including full-graph global noise.
                    attention = cast(PixelDiTBlock, blk).attn
                    backend = attention._pick(px.device)
                    if backend == "dense":
                        attention._dense_mask(Hp, Wp, px.device)
                    elif backend == "flex":
                        attention._flex_mask(Hp, Wp, px.device)
                    px = checkpoint(
                        blk, px, tok, (h, w), (Hp, Wp), cond_up, noise_condition, noise_surface, use_reentrant=False
                    )
                else:
                    px = blk(
                        px,
                        tok,
                        (h, w),
                        (Hp, Wp),
                        cond_up=cond_up,
                        noise_condition=noise_condition,
                        noise_surface=noise_surface,
                    )
        with torch.autocast(device_type=px.device.type, enabled=False):  # fp32 head (STRATA FinalLayer)
            out = self.head(self.final_norm(px.float()))
        out = rearrange(
            out,
            "(b t) (hp wp) (c ph pw) -> b c t (hp ph) (wp pw)",
            b=num_members * B,
            t=T,
            hp=Hp,
            wp=Wp,
            ph=self.patch,
            pw=self.patch,
        )
        return out.to(x.dtype)
