"""Simple covariate decoder (``conv_decoder.head: simple``): one mechanism, one input at a time.

``Δ_v(p) = C_v(p) + Σ_i Σ_b Σ_k A_ivbk(p) · band_b(f_i(x_i))_k(p)``

for every skip input ``i`` (terrain, the surface embedding, the prior ``xt``): a per-pixel basis ``f_i`` of that
input ALONE (``k[i]`` tanh features), the same à-trous split of the features into ``bands`` scales (finest octave
first, last = the coarse residual) and, per band, smooth coefficients ``A_i`` from the tokens (bicubic + Gaussian
blur, as the coarse correction ``C``). Nothing mixes two inputs below token scale; the only interaction is smooth
gain × sharp feature. ``fine_off[name] = N`` zeroes the N finest octaves of that input's term. The heads are
zero-initialised (the decoder starts at exactly the prior).

``film`` (2026-10-23): the tokens also shape each basis — adaLN-zero inside the per-pixel MLP. Per route a 1x1 head on
that route's context gives ``2k`` smooth maps (scale ``γ``, shift ``β``, upsampled like the gains) applied to the
basis PRE-activations: ``f_i = tanh((1 + tanh γ_i) · z_i + β_i)``, ``z_i`` = the basis MLP without its final tanh.
The flow then moves each feature's soft threshold (β) and sharpness (γ) per location, and the per-band gains ``A``
stay the gate. Before the nonlinearity is the only placement that adds anything: after the tanh, γ would duplicate
``A`` and β would duplicate ``C``. Sharp content still comes only from the input itself (the maps are smooth), the
routes stay separate, and the heads are zero-initialised, so ``film`` on reproduces ``film`` off exactly (a
checkpoint without the ``head_film`` keys loads and predicts unchanged).

``raw_inputs`` (2026-10-29, the per-member decoder noise field): routes with NO basis. Their channels are the
features themselves (``k`` = their channel count; no FiLM), and each à-trous band is rescaled to unit variance for
unit white noise (``raw_band_scale``, exact from the split's impulse response), so a route fed iid N(0, 1) channels
gives one unit-variance noise layer per scale and its zero-init gains read directly as per-band amplitudes.

``smooth_px`` is the Gaussian blur (output px) applied after the bicubic upsampling of every token-driven map (C, A
and the FiLM maps); ``0`` = bicubic only, the sharpest the 800 m token grid allows.

``upsample`` (2026-10-26) is how the token-driven maps C and A reach the pixels. ``bicubic`` (default): token-resolution
1x1 heads, bicubic upsampling, optional blur; a map can vary inside a token cell only as its neighbours dictate.
``pixel-shuffle`` / ``conv-upsample`` replace that path: a token->pixel module turns each head's context into an
output-resolution feature map (``upsample_hidden`` channels) and zero-initialised 1x1 heads at output resolution read C
and every route's band gains from it, so the tokens shape the maps below token scale. pixel-shuffle: 3x3 conv (a
token's pattern sees its neighbours) + 1x1 to ``upsample_hidden * patch^2`` + PixelShuffle = every token emits its own
patch x patch pattern (the most expressive; piecewise per cell). conv-upsample: 1x1 to ``upsample_hidden``, then
log2(patch) stages of [bilinear x2, 3x3 conv, GELU] (resize before conv: no checkerboard; smooth, mixes neighbouring
tokens at every scale). No blur on these (``smooth_px`` must be 0: their 3x3 convs do the mixing); the FiLM maps stay
bicubic. The sharp per-pixel bases and the route separation are untouched: the maps come from the tokens alone.

``ctx`` (2026-10-22) chooses the TOKEN SOURCES of each coefficient head: ``{"terrain": ["xt", "terrain"], "aef":
["xt", "aef"], "c": ["xt"]}`` builds the terrain route's gains from the output stream's tokens concatenated with the
terrain stream's final backbone tokens (same token grid), etc. Default: every head from ``["xt"]`` alone (the
original behaviour and checkpoint keys). ``ctx_dims`` gives the width of each non-xt token stream.

Same call contract as :class:`vernier.models.covariate_decoder.CovariateDecoder` (``forward(tokens, skip[, ctx])``,
``patch``, ``film_stats``, ``components``, ``output_heads``, ``static_idx``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from vernier.metrics import atrous_bands

from .conv_decoder import align_frames
from .covariate_decoder import _blur2d, _gaussian_kernel1d


def _context_block(in_dim: int, hidden: int) -> nn.ModuleDict:
    return nn.ModuleDict(
        {
            "proj": nn.Conv2d(in_dim, hidden, 1),
            "down": nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()),
            "up_ctx": nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()),
        }
    )


class _Upsampler(nn.Module):
    """Token context ``(B, hidden, h, w)`` -> output-resolution features ``(B, u_hidden, h*patch, w*patch)`` for the
    output-resolution C / gain heads (``upsample`` = ``pixel-shuffle`` | ``conv-upsample``; see the module docstring)."""

    def __init__(self, hidden: int, u_hidden: int, patch: int, mode: str) -> None:
        super().__init__()
        if mode == "pixel-shuffle":
            self.net = nn.Sequential(
                nn.Conv2d(hidden, hidden, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(hidden, u_hidden * patch * patch, 1),
                nn.PixelShuffle(patch),
            )
        else:
            n = patch.bit_length() - 1
            if 2**n != patch:
                raise ValueError(f"conv-upsample needs a power-of-two patch, got {patch}")
            layers: list[nn.Module] = [nn.Conv2d(hidden, u_hidden, 1)]
            for _ in range(n):
                layers += [
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(u_hidden, u_hidden, 3, padding=1),
                    nn.GELU(),
                ]
            self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


UPSAMPLE_MODES = ("bicubic", "pixel-shuffle", "conv-upsample")


class SimpleCovariateDecoder(nn.Module):
    static_idx: Tensor
    k_smooth: Tensor
    raw_band_scale: Tensor

    def __init__(
        self,
        dim: int,
        out_ch: int,
        patch: int,
        inputs: Mapping[str, Sequence[int]],
        hidden: int = 128,
        k: int | Mapping[str, int] = 8,
        bands: int = 5,
        smooth_px: float = 4.0,
        phi_hidden: int = 64,
        fine_off: Mapping[str, int] | None = None,
        ctx: Mapping[str, Sequence[str]] | None = None,
        ctx_dims: Mapping[str, int] | None = None,
        film: bool = False,
        upsample: str = "bicubic",
        upsample_hidden: int = 32,
        skip_dropout: Mapping[str, float] | None = None,
        fine_drop: Mapping[str, int] | None = None,
        fine_drop_p: float = 0.5,
        skip_pixel_mask: Mapping[str, float] | None = None,
        skip_pixel_mask_fill: str = "zero",
        raw_inputs: Sequence[str] = (),
    ) -> None:
        super().__init__()
        if upsample not in UPSAMPLE_MODES:
            raise ValueError(f"upsample must be one of {UPSAMPLE_MODES}, got {upsample!r}")
        if not inputs or any(len(idx) == 0 for idx in inputs.values()):
            raise ValueError("SimpleCovariateDecoder needs at least one skip input with channels")
        if isinstance(bands, bool) or not isinstance(bands, int) or not 1 <= bands <= 6:
            raise ValueError("bands must be an integer from 1 to 6 (detail octaves + the coarse residual)")
        self.patch, self.out_ch, self.bands = int(patch), int(out_ch), bands
        self.names = tuple(inputs)
        self.raw = tuple(str(n) for n in raw_inputs)
        if any(n not in self.names for n in self.raw):
            raise ValueError(f"raw_inputs {self.raw} must be skip inputs {self.names}")
        # features per route: one int for all, or {route: int}; a raw route's features are its channels
        kmap = dict(k) if isinstance(k, Mapping) else {n: k for n in self.names if n not in self.raw}
        bad_k = set(kmap) - (set(self.names) - set(self.raw))
        if bad_k or any(isinstance(v, bool) or int(v) < 1 for v in kmap.values()):
            raise ValueError(f"k must be a positive int or a mapping over the (non-raw) skip inputs {self.names}")
        self.k = {n: len(inputs[n]) if n in self.raw else int(kmap.get(n, 8)) for n in self.names}
        self.fine_off = {str(n): int(v) for n, v in (fine_off or {}).items()}
        bad = [n for n in self.fine_off if n not in self.names]
        if bad or any(not 0 <= v < bands for v in self.fine_off.values()):
            raise ValueError(f"fine_off keys must be skip inputs {self.names} with values in [0, {bands})")
        for name, idx in inputs.items():
            self.register_buffer(f"idx_{name}", torch.as_tensor(list(idx), dtype=torch.long), persistent=False)
        # every non-prior input, for the internals dump (vernier.train.decoder_internals)
        self.register_buffer(
            "static_idx",
            torch.as_tensor(
                [i for n, idx in inputs.items() if n != "xt" and n not in self.raw for i in idx]
                or list(inputs[self.names[0]])
            ),
            persistent=False,
        )
        # token sources per coefficient head ("c" + one per route); "xt" = the output stream's tokens
        heads = (*self.names, "c")
        srcs = {str(r): tuple(dict.fromkeys(str(s) for s in v)) for r, v in (ctx or {}).items()}
        self.ctx_dims = {"xt": int(dim), **{str(n): int(d) for n, d in (ctx_dims or {}).items()}}
        bad_r = [r for r in srcs if r not in heads]
        bad_s = [s for v in srcs.values() for s in v if s not in self.ctx_dims]
        if bad_r or bad_s or any(not v for v in srcs.values()):
            raise ValueError(f"ctx: heads must be in {heads} with non-empty sources from {list(self.ctx_dims)}")
        self.sources: dict[str, tuple[str, ...]] = {r: srcs.get(r, ("xt",)) for r in heads}
        self.required_ctx = sorted({s for v in self.sources.values() for s in v} - {"xt"})
        # fine_drop: {input: N} + fine_drop_p (2026-10-27): the stochastic fine-off. TRAINING ONLY: for a random fine_drop_p
        # of the samples (one draw per sample, shared by its frames) the N finest à-trous octaves of that input's term are
        # zeroed AFTER the basis, before the gains sum them; the tokens never see it, so the gain heads cannot gate it and
        # the expected loss puts a ridge penalty only on those fine-band gains (fine_off = N is the p -> 1 limit).
        self.fine_drop = {str(n): int(v) for n, v in (fine_drop or {}).items()}
        self.fine_drop_p = float(fine_drop_p)
        bad = [n for n in self.fine_drop if n not in self.names]
        if bad or any(not 0 <= v < bands for v in self.fine_drop.values()) or not 0.0 <= self.fine_drop_p < 1.0:
            raise ValueError(
                f"fine_drop keys must be skip inputs {self.names} with values in [0, {bands}) and 0 <= fine_drop_p < 1"
            )
        # skip_dropout: {input: p}. TRAINING ONLY (ported from Yawen's CovariateDecoder.skip_dropout, ea54826): with probability
        # p per sample (all frames together) that input's decoder-skip channels are zeroed before its basis reads them, so the
        # head learns to run without it and cannot lean on it alone. Zero is the embedding's own NoData vector (OlmoEarth /
        # AEF are unit vectors, not z-scored), so a dropped tile looks like a tile with no embedding. No rescaling of the kept
        # samples. The encoder still sees the input; eval is untouched.
        self.skip_drop = {str(n): float(v) for n, v in (skip_dropout or {}).items()}
        bad = [n for n in self.skip_drop if n not in self.names or n == "xt"]
        if bad or any(not 0.0 <= v < 1.0 for v in self.skip_drop.values()):
            raise ValueError(f"skip_dropout keys must be static skip inputs of {self.names} (not xt) with 0 <= p < 1")
        # skip_pixel_mask: {input: p}. TRAINING ONLY (ported from Yawen's CovariateDecoder.skip_pixel_mask, 26d882f): each
        # output pixel of that input's channels is masked with probability p (one draw per sample, shared by its frames), so
        # inside every token cell part of the covariate is missing. fill "zero" (default) writes the NoData vector (the
        # embedding-free path); "token_mean" the mean of the UNMASKED pixels of its own patch x patch token cell (a fully
        # masked cell falls back to zero). The encoder still sees the input and eval is untouched.
        if skip_pixel_mask_fill not in {"token_mean", "zero"}:
            raise ValueError(f"skip_pixel_mask_fill must be 'token_mean' or 'zero', got {skip_pixel_mask_fill!r}")
        self.skip_mask_fill = str(skip_pixel_mask_fill)
        self.skip_mask = {str(n): float(v) for n, v in (skip_pixel_mask or {}).items()}
        bad = [n for n in self.skip_mask if n not in self.names or n == "xt"]
        if bad or any(not 0.0 <= v < 1.0 for v in self.skip_mask.values()):
            raise ValueError(
                f"skip_pixel_mask keys must be static skip inputs of {self.names} (not xt) with 0 <= p < 1"
            )
        # the ("xt",) context keeps the original module names so earlier checkpoints load unchanged
        self.proj = nn.Conv2d(dim, hidden, 1)
        self.down = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
        self.up_ctx = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
        self.ctx_blocks = nn.ModuleDict(
            {
                "+".join(v): _context_block(sum(self.ctx_dims[s] for s in v), hidden)
                for v in sorted(set(self.sources.values()))
                if v != ("xt",)
            }
        )
        self.basis = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Conv2d(len(idx), phi_hidden, 1), nn.GELU(), nn.Conv2d(phi_hidden, self.k[name], 1), nn.Tanh()
                )
                for name, idx in inputs.items()
                if name not in self.raw
            }
        )
        # 1 / std of each à-trous band of unit white noise (finest first, last = the coarse residual): the band's
        # impulse response energy, computed once in float64 on a grid wide enough that the reflect padding never
        # reaches it. Not persistent (a function of `bands` alone), so checkpoints carry no extra key.
        J = bands - 1
        n_imp = 8 * 2**J + 1
        imp = torch.zeros(1, 1, n_imp, n_imp, dtype=torch.float64)
        imp[..., n_imp // 2, n_imp // 2] = 1.0
        std = torch.stack([b_.pow(2).sum().sqrt() for b_ in atrous_bands(imp, J)])
        self.register_buffer("raw_band_scale", (1.0 / std).float(), persistent=False)
        # the C and gain heads: token resolution + bicubic (head_c / head_a), or a learned token->pixel map per head
        # read by output-resolution heads (sub_c / sub_a); only the chosen path is built
        self.upsample = str(upsample)
        self.head_c: nn.Conv2d | None = None
        self.head_a = nn.ModuleDict()
        self.upsampler = nn.ModuleDict()
        self.sub_c: nn.Conv2d | None = None
        self.sub_a = nn.ModuleDict()
        if self.upsample == "bicubic":
            self.head_c = nn.Conv2d(hidden, out_ch, 1)
            self.head_a = nn.ModuleDict({n: nn.Conv2d(hidden, bands * out_ch * self.k[n], 1) for n in self.names})
        else:
            u = int(upsample_hidden)
            self.upsampler = nn.ModuleDict({h: _Upsampler(hidden, u, self.patch, self.upsample) for h in heads})
            self.sub_c = nn.Conv2d(u, out_ch, 1)
            self.sub_a = nn.ModuleDict(
                {n: nn.ModuleList([nn.Conv2d(u, out_ch * self.k[n], 1) for _ in range(bands)]) for n in self.names}
            )
        # FiLM of each basis' pre-activations from that route's context: [scale γ, shift β], k each (zero-init)
        self.film = bool(film)
        self.film_names = tuple(n for n in self.names if n not in self.raw)  # a raw route has no basis to FiLM
        self.head_film = nn.ModuleDict(
            {n: nn.Conv2d(hidden, 2 * self.k[n], 1) for n in self.film_names} if self.film else {}
        )
        if float(smooth_px) < 0:
            raise ValueError(f"smooth_px must be >= 0 (0 = no blur of the token-driven maps), got {smooth_px}")
        if self.upsample != "bicubic" and float(smooth_px) > 0:  # owner, 2026-10-26: no blur on the learned variants;
            raise ValueError(
                f"upsample={self.upsample} takes smooth_px=0 (its 3x3 convs do the mixing), got {smooth_px}"
            )
        for m in self.output_heads():
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        self.register_buffer("k_smooth", _gaussian_kernel1d(smooth_px), persistent=False)
        self.film_stats: dict[str, Tensor] = {}  # eval diagnostics, logged as val/decoder/film/*

    def output_heads(self) -> list[nn.Conv2d]:
        """The zero-initialised output layers: C and every input's band gains (token-resolution or output-resolution
        heads, by ``upsample``) and (``film``) every input's FiLM head."""
        film = [cast(nn.Conv2d, self.head_film[n]) for n in self.film_names] if self.film else []
        if self.head_c is not None:
            return [self.head_c, *(cast(nn.Conv2d, self.head_a[n]) for n in self.names), *film]
        return [
            cast(nn.Conv2d, self.sub_c),
            *(cast(nn.Conv2d, m) for n in self.names for m in cast(nn.ModuleList, self.sub_a[n])),
            *film,
        ]

    def _up(self, x: Tensor, size: tuple[int, ...]) -> Tensor:
        y = F.interpolate(x, size=size, mode="bicubic", align_corners=False)
        return _blur2d(y, self.k_smooth) if self.k_smooth.numel() > 1 else y

    def _film_basis(self, name: str, x: Tensor, gb: Tensor, size: tuple[int, ...]) -> tuple[Tensor, Tensor, Tensor]:
        """``tanh((1 + tanh γ) · z + β)`` with ``z`` = the basis MLP up to (not including) its tanh, and ``γ, β`` the
        token-resolution FiLM maps ``gb`` upsampled like the gains; fp32, autocast off (as the plain basis)."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            seq = cast(nn.Sequential, self.basis[name])
            z = seq[2](seq[1](seq[0](x.float())))
            scale, shift = self._up(gb.float(), size).chunk(2, 1)
            scale = torch.tanh(scale)
            return seq[3]((1.0 + scale) * z + shift), scale, shift

    def _band_term(self, src: Tensor, band: Tensor, k: int, head: nn.Module | None) -> Tensor:
        """``src`` = this band's token-resolution coefficients (bicubic: upsampled here) or the route's output-resolution
        feature map read by ``head`` (a learned ``upsample``)."""
        a = self._up(src, tuple(band.shape[-2:])) if head is None else head(src)
        a = a.unflatten(1, (self.out_ch, k))
        return (a * band.to(a.dtype).unsqueeze(1)).sum(2)

    def _context(self, srcs: tuple[str, ...], toks: dict[str, Tensor], cache: dict) -> Tensor:
        if srcs in cache:
            return cache[srcs]
        x = torch.cat([toks[s] for s in srcs], dim=1) if len(srcs) > 1 else toks[srcs[0]]
        proj: nn.Module
        down: nn.Module
        up: nn.Module
        if srcs == ("xt",):
            proj, down, up = self.proj, self.down, self.up_ctx
        else:
            blk = cast(nn.ModuleDict, self.ctx_blocks["+".join(srcs)])
            proj, down, up = blk["proj"], blk["down"], blk["up_ctx"]
        x = proj(x)
        y = up(down(F.avg_pool2d(x, 2, ceil_mode=True)))
        cache[srcs] = x + F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return cache[srcs]

    def _drop_skip(self, sk: Tensor, b: int, t: int) -> Tensor:
        """Zero each ``skip_dropout`` input's channels for a random p of the samples (the same draw for all T frames)."""
        for name, p in self.skip_drop.items():
            if p <= 0.0:
                continue
            idx = getattr(self, f"idx_{name}")
            keep = (torch.rand(b, device=sk.device) >= p).to(sk.dtype).repeat_interleave(t).view(b * t, 1, 1, 1)
            sk = sk.index_copy(1, idx, sk.index_select(1, idx) * keep)
        return sk

    def _mask_skip(self, sk: Tensor, b: int, t: int) -> Tensor:
        """Mask a random p of the pixels of each ``skip_pixel_mask`` input (one draw per sample, shared by its frames)
        and fill them with zero or their token cell's unmasked mean (``skip_pixel_mask_fill``)."""
        P = self.patch
        for name, p in self.skip_mask.items():
            if p <= 0.0:
                continue
            idx = getattr(self, f"idx_{name}")
            x = sk.index_select(1, idx)
            keep = (torch.rand(b, 1, *x.shape[-2:], device=x.device) >= p).to(x.dtype).repeat_interleave(t, dim=0)
            fill = torch.zeros_like(x)
            if self.skip_mask_fill == "token_mean":
                s_ = F.avg_pool2d(x * keep, P) * (P * P)
                n_ = F.avg_pool2d(keep, P) * (P * P)
                fill = F.interpolate(s_ / n_.clamp_min(1.0), scale_factor=P, mode="nearest")
            sk = sk.index_copy(1, idx, x * keep + fill * (1.0 - keep))
        return sk

    def components(self, tokens: Tensor, skip: Tensor, ctx: Mapping[str, Tensor] | None = None) -> dict[str, Tensor]:
        """The terms at output resolution, each ``(B*T, ·, H, W)``: ``c``, per input ``<name>`` (its full term),
        ``<name>_band_<b>`` (finest first) and ``<name>_basis`` (its features), and ``aphi`` = the sum of all
        input terms (so the covhead internals tooling reads this decoder unchanged). ``ctx`` carries the final
        tokens of the other streams named in ``ctx`` sources, each ``(B, D, T', h, w)`` on the token grid."""
        b, d, t, h, w = tokens.shape
        size = (h * self.patch, w * self.patch)
        if min(size) <= 2 ** (self.bands - 1):
            raise ValueError("bands needs a larger spatial grid for reflect padding")
        missing = [s for s in self.required_ctx if s not in (ctx or {})]
        if missing:
            raise ValueError(f"SimpleCovariateDecoder: ctx tokens {missing} were not passed")
        toks = {"xt": tokens.permute(0, 2, 1, 3, 4).reshape(b * t, d, h, w)}
        for s in self.required_ctx:
            c_ = align_frames(cast(Mapping[str, Tensor], ctx)[s], t)
            toks[s] = c_.permute(0, 2, 1, 3, 4).reshape(b * t, c_.shape[1], h, w).to(tokens.dtype)
        cache: dict = {}
        sk = align_frames(skip, t).permute(0, 2, 1, 3, 4).reshape(b * t, skip.shape[1], *skip.shape[-2:])
        if tuple(sk.shape[-2:]) != size:
            sk = F.interpolate(sk, size=size, mode="bilinear", align_corners=False)
        if self.training and self.skip_drop:
            sk = self._drop_skip(sk, b, t)
        if self.training and self.skip_mask:
            sk = self._mask_skip(sk, b, t)
        ctx_c = self._context(self.sources["c"], toks, cache)
        if self.head_c is not None:
            c = self._up(self.head_c(ctx_c), size)
        else:
            c = cast(nn.Conv2d, self.sub_c)(self.upsampler["c"](ctx_c))
        out: dict[str, Tensor] = {"c": c}
        total: Tensor | None = None
        for name in self.names:
            # The basis and its band split in fp32 with autocast off: a bf16-rounded feature field would put its
            # rounding noise into exactly the finest octave the gains scale.
            ctx_i = self._context(self.sources[name], toks, cache)
            x_i = sk.index_select(1, getattr(self, f"idx_{name}"))
            if name in self.raw:
                feat = x_i.float()  # the raw channels are the features (no basis, no FiLM)
            elif self.film:
                gb = self.head_film[name](ctx_i)
                if self.training and torch.is_grad_enabled():
                    # recompute the full-resolution hidden / FiLM maps in backward: only x_i and gb are kept
                    feat = checkpoint(
                        lambda x_, g_, n_=name: self._film_basis(n_, x_, g_, size)[0], x_i, gb, use_reentrant=False
                    )
                else:
                    feat, scale, shift = self._film_basis(name, x_i, gb, size)
                    out[f"{name}_film_scale"], out[f"{name}_film_shift"] = scale, shift
            else:
                with torch.autocast(device_type=tokens.device.type, enabled=False):
                    feat = self.basis[name](x_i.float())
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                bands = atrous_bands(feat, self.bands - 1)
                if name in self.raw:  # unit variance per band for unit white noise
                    bands = [b_ * self.raw_band_scale[i] for i, b_ in enumerate(bands)]
            out[f"{name}_basis"] = feat
            if self.head_c is not None:  # bicubic: per-band token-resolution coefficients
                srcs = self.head_a[name](ctx_i).chunk(self.bands, 1)
                hs: list[nn.Module | None] = [None] * self.bands
            else:  # learned: one output-resolution feature map per route, one head per band
                srcs = (self.upsampler[name](ctx_i),) * self.bands
                hs = list(cast(nn.ModuleList, self.sub_a[name]))
            term: Tensor | None = None
            n_drop, keep = self.fine_drop.get(name, 0), None
            if (
                self.training and n_drop and self.fine_drop_p > 0
            ):  # stochastic fine-off: one draw per sample, shared by its frames
                keep = (
                    (torch.rand(b, device=tokens.device) >= self.fine_drop_p).repeat_interleave(t).view(b * t, 1, 1, 1)
                )
            for i, (src, band) in enumerate(zip(srcs, bands, strict=True)):
                if i < self.fine_off.get(name, 0):
                    continue
                if self.training and torch.is_grad_enabled():
                    # Keep the token-resolution coefficients / the route's feature map, not V*K full-resolution maps, per band.
                    tb = checkpoint(self._band_term, src, band, self.k[name], hs[i], use_reentrant=False)
                else:
                    tb = self._band_term(src, band, self.k[name], hs[i])
                if keep is not None and i < n_drop:
                    tb = tb * keep.to(tb.dtype)
                out[f"{name}_band_{i}"] = tb
                term = tb if term is None else term + tb
            if term is None:
                term = torch.zeros_like(out["c"])
            out[name] = term
            total = term if total is None else total + term
        out["aphi"] = cast(Tensor, total)
        return out

    def forward(self, tokens: Tensor, skip: Tensor | None = None, ctx: Mapping[str, Tensor] | None = None) -> Tensor:
        assert skip is not None, "SimpleCovariateDecoder needs the skip tensor"
        b, _d, t, h, w = tokens.shape
        comp = self.components(tokens, skip, ctx)
        out = comp["c"] + comp["aphi"]
        if not self.training:
            with torch.no_grad():
                keys = ["c", "aphi", *self.names, *(f"{n}_band_{i}" for n in self.names for i in range(self.bands))]
                keys += [f"{n}_film_{w}" for n in self.film_names for w in ("scale", "shift")] if self.film else []
                self.film_stats = {
                    f"{key}_rms": comp[key].float().pow(2).mean().sqrt().detach() for key in keys if key in comp
                }
        return out.reshape(b, t, -1, h * self.patch, w * self.patch).permute(0, 2, 1, 3, 4)
