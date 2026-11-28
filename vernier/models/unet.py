"""Minimal Song-style UNet backbone for Spatio-Spectral Pyramid Flow (v2).

Architecture (standard DDPM/Song-UNet idioms, condensed):
- Sinusoidal time embedding  + learned stage embedding  = conditioning vector
- ResBlocks use AdaGN (scale+shift from the conditioning vector)
- Self-attention at the innermost resolution only (encoder + decoder)
- 4 channel levels (1, 2, 2, 4) with 3 downsamples between them

Resolution-agnostic: any input H=W with H % 8 == 0 works. With `channel_mult =
(1, 2, 2, 4)` and `num_res_blocks = 2` we have 3 downsamples → innermost is H/8.

Forward signature: `model(x, t, k_idx, cond_aug_sigma=None)` returns a velocity
prediction tensor of the same shape as `x`. `t` is in [0, 1]; `k_idx` is a
long-typed stage index.
"""

from __future__ import annotations

import math
from typing import Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from vernier.data.transforms import _upsample_hw
from vernier.models.embed import AdaLNEmbedder

# ---------------------------------------------------------------------------
# Embeddings


class SinusoidalEmbedding(nn.Module):
    """Standard sinusoidal positional encoding, used for t and for cond_aug_sigma."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, "embedding dim must be even"
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,) float
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
        args = x[:, None].float() * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1).to(x.dtype)


# ---------------------------------------------------------------------------
# Blocks


def _num_groups(channels: int) -> int:
    """Largest group count <= 32 that divides ``channels`` exactly."""
    return next(g for g in range(min(32, channels), 0, -1) if channels % g == 0)


class AdaGN(nn.Module):
    """Group norm + affine scale/shift projected from a conditioning vector."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(_num_groups(channels), channels, eps=1e-6, affine=False)
        self.proj = nn.Linear(cond_dim, 2 * channels)
        # Zero-init so the block is identity at init (AdaGN(x, cond) = norm(x)).
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        x = self.norm(x)
        return x * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = AdaGN(in_ch, cond_dim)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = AdaGN(out_ch, cond_dim)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x, cond)))
        h = self.drop(h)
        h = self.conv2(F.silu(self.norm2(h, cond)))
        return h + self.skip(x)


class SelfAttention2D(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        if channels % num_heads != 0:
            # Fall back to 1 head rather than failing for odd channel counts.
            num_heads = 1
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(_num_groups(channels), channels, eps=1e-6)
        self.qkv = nn.Conv2d(channels, 3 * channels, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        # Zero-init the output proj so the block is identity at init.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)  # type: ignore[arg-type]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv.unbind(dim=1)  # each (B, nh, d, HW)
        q = q.transpose(-2, -1)  # (B, nh, HW, d)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).reshape(B, C, H, W)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


# ---------------------------------------------------------------------------
# Top-level SongUNet


class SongUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        K: int = 3,
        model_channels: int = 96,
        channel_mult: tuple[int, ...] = (1, 2, 2, 4),
        num_res_blocks: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
        cond_aug_input: bool = False,
        formulation: str = "v2_decoupled",
        cond_dim: int | None = None,
        external_cond: bool = False,
        decoder: bool = True,
        padding_mode: str = "zeros",
    ):
        """
        ``formulation`` controls the conditioning pathway:
          "v2_decoupled" — standard: sinusoidal(t) + learned stage embedding(k_idx).
          "A_coupled"    — global time only: sinusoidal(t_global), no stage embedding.
                           Expects in_channels=6 (x_latent || mu_inh); the mu_inh
                           channels of conv_in are zero-initialized so the network
                           is behaviorally identical to v2 at initialization.

        ``external_cond=True`` builds NO conditioning embedders at all (so DDP with
        find_unused_parameters=False stays happy); the caller passes a precomputed
        ``cond`` vector of width ``cond_dim`` to ``forward``.

        ``padding_mode`` is the border padding of every 3x3 conv (conv_in, the ResBlocks, the stride-2
        Downsample, the Upsample conv, conv_out). ``"zeros"`` (the default, as in EDM/CorrDiff's SongUNet)
        pads the tile border with zeros at all four resolution levels, which leaves square rings within
        ~1-2 cells of the coarsest level (8-16 px at /8) of the border wherever the inputs are flat (open
        water); ``"reflect"`` / ``"replicate"`` pad with the field itself, so a flat input stays flat up to the
        border. It changes no parameter: checkpoints load under either mode.
        """
        super().__init__()
        if padding_mode not in ("zeros", "reflect", "replicate"):
            raise ValueError(f"padding_mode must be 'zeros', 'reflect' or 'replicate', got {padding_mode!r}")
        self.padding_mode = padding_mode
        if formulation not in ("v2_decoupled", "A_coupled", "A_global_t"):
            raise ValueError(
                f"Unknown formulation '{formulation}'. Expected 'v2_decoupled', 'A_coupled', or 'A_global_t'."
            )
        self.K = K
        self.formulation = formulation
        self.cond_aug_input = cond_aug_input
        self.external_cond = external_cond
        n_levels = len(channel_mult)
        cond_dim = cond_dim or model_channels * 4

        # Conditioning: sinusoidal(t) [+ embedding(k) for v2_decoupled] [+ sinusoidal(sigma)]
        if not external_cond:
            self.time_embed = nn.Sequential(
                SinusoidalEmbedding(model_channels),
                nn.Linear(model_channels, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
            if formulation == "v2_decoupled":
                self.stage_embed = nn.Embedding(K, cond_dim)
                nn.init.normal_(self.stage_embed.weight, std=0.02)
            # A_coupled: no stage_embed — global time encodes stage identity via partition.
            if cond_aug_input:
                self.cond_aug_embed = nn.Sequential(
                    SinusoidalEmbedding(model_channels),
                    nn.Linear(model_channels, cond_dim),
                    nn.SiLU(),
                    nn.Linear(cond_dim, cond_dim),
                )

        # Encoder
        self.conv_in = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)
        if formulation == "A_coupled":
            # Zero-init the mu_inh half of the input channels (channels 3..5) so
            # that at initialization this network is identical to a 3-channel v2
            # network — gradients will activate the mu_inh path during training.
            nn.init.zeros_(self.conv_in.weight[:, 3:, :, :])
        self.down_blocks = nn.ModuleList()
        self.down_attns = nn.ModuleList()
        ch = model_channels
        skip_channels = [ch]
        for level, mult in enumerate(channel_mult):
            is_innermost = level == n_levels - 1
            out_ch = model_channels * mult
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResBlock(ch, out_ch, cond_dim, dropout))
                ch = out_ch
                self.down_attns.append(SelfAttention2D(ch, num_heads) if is_innermost else nn.Identity())
                skip_channels.append(ch)
            if not is_innermost:
                self.down_blocks.append(Downsample(ch))
                self.down_attns.append(nn.Identity())
                skip_channels.append(ch)

        # Middle
        self.mid_block1 = ResBlock(ch, ch, cond_dim, dropout)
        self.mid_attn = SelfAttention2D(ch, num_heads)
        self.mid_block2 = ResBlock(ch, ch, cond_dim, dropout)

        self.bottleneck_channels = ch
        self.decoder = bool(decoder)
        if not self.decoder:  # encoder-only body (phase-1 cell head): no up blocks, no output conv
            self.up_blocks = nn.ModuleList()
            self.up_attns = nn.ModuleList()
            self._set_padding_mode()
            return
        # Decoder — mirrors encoder; each level gets num_res_blocks+1 ResBlocks.
        # The +1 consumes the Downsample skip pushed at the *end* of the previous
        # encoder level (the innermost level also gets +1 to consume the Down
        # from the second-innermost level; Level 0 uses its +1 for the conv_in skip).
        self.up_blocks = nn.ModuleList()
        self.up_attns = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            is_innermost = level == n_levels - 1
            out_ch = model_channels * mult
            n_blocks = num_res_blocks + 1
            for _ in range(n_blocks):
                skip_ch = skip_channels.pop()
                self.up_blocks.append(ResBlock(ch + skip_ch, out_ch, cond_dim, dropout))
                ch = out_ch
                self.up_attns.append(SelfAttention2D(ch, num_heads) if is_innermost else nn.Identity())
            if level > 0:
                self.up_blocks.append(Upsample(ch))
                self.up_attns.append(nn.Identity())

        # Output — zero-init so the velocity starts at 0.
        self.norm_out = nn.GroupNorm(_num_groups(ch), ch, eps=1e-6)
        self.conv_out = nn.Conv2d(ch, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)  # type: ignore[arg-type]

        assert not skip_channels, f"skip list should be empty after decoder, got {skip_channels}"
        self._set_padding_mode()

    def _set_padding_mode(self) -> None:
        # nn.Conv2d computes its F.pad amounts at construction for every mode, so switching the mode on the
        # built convs is exactly what passing padding_mode to each constructor would do
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and any(int(p) > 0 for p in m.padding):
                m.padding_mode = cast(Literal["zeros", "reflect", "replicate"], self.padding_mode)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor | None = None,
        k_idx: torch.Tensor | None = None,
        cond_aug_sigma: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x      : (B, C, H, W) network input.  C=3 for v2_decoupled (without
                     cond_mu), C=6 when mu_inh or x_cond is concatenated.
            t      : (B,) time scalar.  Local tau_k ∈ [0,1] for v2_decoupled;
                     global t_global ∈ [0,1] for A_coupled.
            k_idx  : (B,) long stage index.  Required for v2_decoupled; ignored
                     (may be None) for A_coupled.
            cond_aug_sigma : optional (B,) conditioning-augmentation amplitude.
            cond   : (B, cond_dim) precomputed conditioning vector; required (and
                     the only conditioning input used) when ``external_cond=True``.
        """
        if self.external_cond:
            if cond is None:
                raise ValueError("external_cond=True requires a precomputed `cond` vector.")
        else:
            if t is None:
                raise ValueError("t is required unless external_cond=True.")
            t = t.float()
            cond = self.time_embed(t)
            if self.formulation == "v2_decoupled":
                if k_idx is None:
                    raise ValueError("k_idx is required for formulation='v2_decoupled'.")
                cond = cond + self.stage_embed(k_idx)
            # A_coupled: cond already contains all stage information via t_global.
            if self.cond_aug_input:
                if cond_aug_sigma is None:
                    cond_aug_sigma = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
                cond = cond + self.cond_aug_embed(cond_aug_sigma)

        if not self.decoder:
            raise RuntimeError("SongUNet(decoder=False) has no decoder: call encode()")
        h, skips = self._encode(x, cond)

        # Decoder
        for block, attn in zip(self.up_blocks, self.up_attns):
            if isinstance(block, ResBlock):
                h = torch.cat([h, skips.pop()], dim=1)
                h = block(h, cond)
                h = attn(h)
            else:  # Upsample
                h = block(h)

        assert not skips, "decoder should consume every skip"
        h = F.silu(self.norm_out(h))
        return self.conv_out(h)

    def _encode(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.conv_in(x)
        skips = [h]
        for block, attn in zip(self.down_blocks, self.down_attns):
            if isinstance(block, ResBlock):
                h = block(h, cond)
                h = attn(h)
            else:  # Downsample
                h = block(h)
            skips.append(h)
        h = self.mid_block1(h, cond)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond)
        return h, skips

    def encode(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Bottleneck features ``(B, bottleneck_channels, H/2^(L-1), W/2^(L-1))`` — the encoder
        and middle blocks only, skips discarded (the encoder-only phase-1 body)."""
        return self._encode(x, cond)[0]


# ---------------------------------------------------------------------------
# Flow-matching pipeline adapter


class SongUNetFM(nn.Module):
    """MSEncoder-interface adapter around a 2D :class:`SongUNet`.

    Exposes the attributes the training pipeline reads from a model
    (``input_configs``, ``node_defs``, ``output_channels``, ``adaln_embedder``)
    and the MSEncoder forward signature ``(xt, t, metadata=None, **data_inputs)``.

    Every input stream ``(B, C, T, h, w)`` is folded to ``(B, C*T, h, w)``,
    spatially resized to the primary ``xt`` grid when it differs (HRRR 9x9 ->
    256x256; ``mode='nearest'`` matches the ResidualTransform baseline), and
    channel-concatenated in ``input_configs`` order. The UNet predicts
    ``output_channels * T`` channels, unfolded back to
    ``(B, output_channels, T, H, W)``. No temporal PE is needed: each frame owns
    a fixed channel slot of ``conv_in``, so channel order encodes the frame.
    Conditioning is AdaGN from ``adaln_embedder({timestep, **metadata})``.
    """

    def __init__(
        self,
        inputs: dict,
        output_channels: int,
        adaln_embedder: AdaLNEmbedder,
        model_channels: int = 96,
        channel_mult: tuple[int, ...] = (1, 2, 2, 4),
        num_res_blocks: int = 2,
        num_heads: int = 8,
        dropout: float = 0.0,
        cond_upsample_mode: str = "nearest",
        head: str = "fine",
        cells_stream: str = "hrrr",
        px_per_cell: int = 30,
        exclude_inputs: tuple[str, ...] | list[str] = (),
        padding_mode: str = "zeros",
    ):
        super().__init__()
        from vernier.models.ms_encoder import InputConfig

        if head not in ("fine", "cells"):
            raise ValueError(f"SongUNetFM head must be 'fine' or 'cells', got {head!r}")
        self.head = head

        self.input_configs: dict[str, InputConfig] = {
            name: cfg if isinstance(cfg, InputConfig) else InputConfig(**cfg) for name, cfg in inputs.items()
        }
        # Pseudo patchify nodes in the `model_patches` schema: build_stream_crop /
        # validate_crop_geometry read these to round and check per-stream crops.
        # The UNet consumes raw pixels (patch 1 keeps e.g. the HRRR 9px round-up
        # identical to MSEncoder's); the primary stream declares the encoder's
        # total downsample factor so a target_res_px the UNet can't divide fails
        # at crop validation instead of mid-forward.
        downsample = 2 ** (len(tuple(channel_mult)) - 1)
        primary = next(iter(self.input_configs))
        self.node_defs: dict = {
            name: {
                "type": "patchify",
                "inputs": [name],
                # head="cells" resizes the input to a multiple of the downsample itself
                "patch": [1, downsample, downsample] if (name == primary and head == "fine") else [1, 1, 1],
            }
            for name in self.input_configs
        }
        self.downsample = downsample
        self.output_channels = output_channels
        self.adaln_embedder = adaln_embedder
        self.cond_upsample_mode = cond_upsample_mode

        xt_cfg = next(iter(self.input_configs.values()))
        _, self.T, self.H, self.W = xt_cfg.size
        # exclude_inputs: streams the loader still ships (and train-side consumers such as the
        # physics prior still read from cond_streams) but the UNet does not concatenate, e.g. the
        # coarse `hrrr` patch when its exact 100 m lift arrives as the runtime `bg` stream.
        self.exclude_inputs = tuple(str(n) for n in exclude_inputs)
        bad = [n for n in self.exclude_inputs if n not in self.input_configs or n == primary]
        if bad:
            raise ValueError(f"unet.exclude_inputs {bad}: not a non-primary input ({list(self.input_configs)})")
        self.used_inputs = [n for n in self.input_configs if n not in self.exclude_inputs]
        in_channels = sum(self.input_configs[n].size[0] * self.input_configs[n].size[1] for n in self.used_inputs)
        self.unet = SongUNet(
            in_channels=in_channels,
            out_channels=output_channels * self.T,
            model_channels=model_channels,
            channel_mult=tuple(channel_mult),
            num_res_blocks=num_res_blocks,
            num_heads=num_heads,
            dropout=dropout,
            cond_dim=adaln_embedder.dim,
            external_cond=True,
            formulation="A_global_t",
            decoder=head == "fine",
            padding_mode=padding_mode,
        )
        # head="cells": the correction is read off the BOTTLENECK, not the decoder. The fine input is
        # padded by its equal margins to whole HRRR cells (144 px inside 5 cells → 150 px), resized so
        # each cell is 4·downsample px (5 cells → 160 px, 8 cells → 256 px), encoded to a
        # (4·cells)² bottleneck, and a stride-4 conv (zero-init) emits one value per cell. No
        # upsampling blocks, no unsupervised 100 m field, an exact cell grid.
        if head == "cells":
            if cells_stream not in self.input_configs:
                raise ValueError(f"head='cells' needs the coarse stream {cells_stream!r} among the inputs")
            self.cells = int(self.input_configs[cells_stream].size[-1])
            self.px_per_cell = int(px_per_cell)
            self.cell_head = nn.Conv2d(self.unet.bottleneck_channels, output_channels * self.T, kernel_size=4, stride=4)
            nn.init.zeros_(self.cell_head.weight)
            nn.init.zeros_(self.cell_head.bias)  # type: ignore[arg-type]

    def forward(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        metadata: dict | None = None,
        **data_inputs: torch.Tensor,
    ) -> torch.Tensor:
        all_data = {next(iter(self.input_configs)): xt, **data_inputs}
        for name in self.input_configs:
            if name not in all_data:
                raise ValueError(f"Input '{name}' is configured but was not provided. Got keys: {set(all_data)}")

        B = xt.shape[0]
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(B)
        adaln_meta: dict = {"timestep": t}
        if metadata is not None:
            adaln_meta.update(metadata)
        cond = self.adaln_embedder(adaln_meta)

        planes = []
        for name in self.used_inputs:
            x = all_data[name]
            b, c, tt, h, w = x.shape
            x = x.reshape(b, c * tt, h, w)
            if (h, w) != (self.H, self.W):
                x = _upsample_hw(x, (self.H, self.W), self.cond_upsample_mode)
            planes.append(x.to(xt.dtype))
        x_in = torch.cat(planes, dim=1)
        if self.head == "cells":
            margin2 = self.cells * self.px_per_cell - self.H
            if margin2 < 0 or margin2 % 2:
                raise ValueError(
                    f"fine grid {self.H} px does not sit centred in {self.cells} cells of {self.px_per_cell} px"
                )
            m = margin2 // 2
            if m:
                x_in = F.pad(x_in, (m, m, m, m), mode="replicate")
            side = self.cells * 4 * self.downsample
            x_in = F.interpolate(x_in, size=(side, side), mode="bilinear", align_corners=False)
            feats = self.unet.encode(x_in, cond)
            cells_out = self.cell_head(feats)
            return cells_out.view(B, self.output_channels, self.T, self.cells, self.cells)
        out = self.unet(x_in, cond=cond)
        return out.view(B, self.output_channels, self.T, self.H, self.W)
