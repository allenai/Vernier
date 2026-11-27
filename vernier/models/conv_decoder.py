"""Convolutional token decoder (``conv_decoder.head: conv``), shared by deterministic and ensemble models.

``zero_init_output=False`` gives a nonzero output initialization, so initial ensemble members can differ.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def align_frames(x: Tensor, t: int) -> Tensor:
    """Put a (B, C, T_s, H, W) tensor on a ``t``-frame grid: T_s == t passes through, T_s == 1
    (static) broadcasts over the frames, any other T_s takes the nearest frame per target frame."""
    ts = int(x.shape[2])
    if ts == t:
        return x
    if ts == 1:
        return x.expand(-1, -1, t, -1, -1)
    idx = torch.linspace(0, ts - 1, t, device=x.device).round().long()
    return x.index_select(2, idx)


class ConvTokenDecoder(nn.Module):
    """Shallow convolutional decoder for a set of output channels.

    The standard unpatchify is a kernel==stride transposed conv: each 8x8 output block is a
    linear map of ONE token and adjacent blocks share nothing, so a channel graded at 100 m
    is drawn with an 800 m stamp. This head reads the final tokens ``(B, dim, T, nH, nW)`` and
    mixes neighbouring tokens: a 1x1 projection, one down/up level on the token grid (nH/2,
    residual add) for wider context, then log2(patch) stages of [bilinear x2 -> 3x3 conv ->
    GELU], and a zero-initialised 1x1 output conv so the channel starts at exactly zero like
    the standard head. With ``skip_ch > 0`` a full-resolution skip of raw input fields joins
    the upsampled features just before the output conv (``skip_mode`` concat or FiLM). Frames
    are folded into the batch (2-D spatial only). ``patch`` must be a power of two and equal
    in H and W."""

    def __init__(
        self,
        dim: int,
        out_ch: int,
        patch: int,
        hidden: int = 64,
        skip_ch: int = 0,
        skip_mode: str = "concat",
        zero_init_output: bool = True,
    ) -> None:
        super().__init__()
        n_up = int(round(math.log2(patch)))
        assert 2**n_up == patch and patch >= 2, f"ConvTokenDecoder needs a power-of-two patch, got {patch}"
        self.patch = int(patch)
        self.proj = nn.Conv2d(dim, hidden, 1)
        self.down = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
        self.up_ctx = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
        self.ups = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()) for _ in range(n_up)]
        )
        # Full-resolution skip: raw conditioning fields (terrain / AEF / rough ...) re-enter at
        # output resolution after the token upsampling, since the patch embedding compresses
        # their sub-patch layout away. skip_ch == 0 -> token-only decoder.
        self.skip_ch = int(skip_ch)
        assert skip_mode in ("concat", "film"), f"skip_mode must be 'concat' or 'film', got {skip_mode!r}"
        # last eval-forward RMS of the FiLM terms (0-d tensors; film mode only)
        self.film_stats: dict[str, torch.Tensor] = {}
        self.skip_mode = str(skip_mode)
        if self.skip_ch > 0:
            self.skip_proj = nn.Sequential(nn.Conv2d(self.skip_ch, hidden, 1), nn.GELU())
            if self.skip_mode == "concat":
                # concat + conv join: a 3x3 conv over [token features, projected skip]
                self.fuse = nn.Sequential(nn.Conv2d(2 * hidden, hidden, 3, padding=1), nn.GELU())
            else:
                # FiLM / SPADE-style join: the skip predicts a per-pixel scale and shift,
                # x' = (1 + tanh(g(s))) * x + b(s). Both heads are zero-initialised (identical to
                # the token-only decoder at step 0); tanh bounds the gain to (0, 2).
                self.film_gamma = nn.Conv2d(hidden, hidden, 1)
                self.film_beta = nn.Conv2d(hidden, hidden, 1)
                for m in (self.film_gamma, self.film_beta):
                    nn.init.zeros_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        self.out = nn.Conv2d(hidden, out_ch, 1)
        if zero_init_output:
            nn.init.zeros_(self.out.weight)
            if self.out.bias is not None:
                nn.init.zeros_(self.out.bias)

    def _skip_2d(self, skip: Tensor | None, b: int, t: int, size: tuple[int, int], dtype: torch.dtype) -> Tensor:
        """Fold the (B, C, T_s, H_s, W_s) skip onto the frame-folded 2-D batch at output size."""
        assert skip is not None, "ConvTokenDecoder built with skip_ch > 0 needs the skip tensor"
        bs, cs, _, hs, ws = skip.shape
        assert bs == b and cs == self.skip_ch, f"skip {tuple(skip.shape)} vs batch {b} x {self.skip_ch} ch"
        skip = align_frames(skip, t)
        s = skip.permute(0, 2, 1, 3, 4).reshape(b * t, cs, hs, ws).to(dtype)
        if (hs, ws) != size:
            s = F.interpolate(s, size=size, mode="bilinear", align_corners=False)
        return s

    def forward(self, tokens: Tensor, skip: Tensor | None = None) -> Tensor:
        b, d, t, h, w = tokens.shape
        x = self.proj(tokens.permute(0, 2, 1, 3, 4).reshape(b * t, d, h, w))
        # one down/up level on the token grid (context beyond the immediate neighbours)
        y = F.avg_pool2d(x, 2, ceil_mode=True)
        y = self.up_ctx(self.down(y))
        x = x + F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        for up in self.ups:
            x = up(F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False))
        if self.skip_ch > 0:
            s = self.skip_proj(self._skip_2d(skip, b, t, (h * self.patch, w * self.patch), x.dtype))
            if self.skip_mode == "concat":
                x = self.fuse(torch.cat([x, s], dim=1))
            else:
                g = torch.tanh(self.film_gamma(s))
                beta = self.film_beta(s)
                if not self.training:
                    # Diagnostic for validation only (val/decoder/film/*): how much of the skip
                    # acts by rescaling vs adding; skipped in train mode. Kept as 0-d tensors: a
                    # python float() here is a graph break dynamo guards on, recompiling every
                    # step under torch.compile. The trainer float()s them outside the compiled region.
                    with torch.no_grad():
                        gx_rms = (g * x).float().pow(2).mean().sqrt().detach()
                        b_rms = beta.float().pow(2).mean().sqrt().detach()
                        self.film_stats = {
                            "x_rms": x.float().pow(2).mean().sqrt().detach(),
                            "gamma_x_rms": gx_rms,
                            "beta_rms": b_rms,
                            "beta_frac": b_rms / (b_rms + gx_rms + 1e-12),
                        }
                x = (1.0 + g) * x + beta
        out = self.out(x)  # (b*t, out_ch, h*patch, w*patch)
        return out.reshape(b, t, -1, h * self.patch, w * self.patch).permute(0, 2, 1, 3, 4)
