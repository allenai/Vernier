"""Covariate decoder head (``conv_decoder.head: covariate``): sub-token detail only from the static
100 m fields and a smooth gain on the prior's own fine band — no learned fine-scale convolution.

Same call contract as :class:`vernier.models.conv_decoder.ConvTokenDecoder` (``forward(tokens, skip)``,
``patch``, ``film_stats``), plus ``output_heads()`` for the trained output layers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from vernier.metrics import atrous_bands

from .conv_decoder import align_frames


def _gaussian_kernel1d(sigma: float) -> Tensor:
    if sigma <= 0:  # no blur: the identity kernel (smooth_px: 0 keeps only the bicubic token->pixel upsampling)
        return torch.ones(1, dtype=torch.float32)
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur2d(x: Tensor, k1: Tensor) -> Tensor:
    """Separable Gaussian blur of (N, C, H, W) with reflect padding (no edge darkening)."""
    r = k1.numel() // 2
    c = x.shape[1]
    kx = k1.to(x.dtype).view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k1.to(x.dtype).view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kx, groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), ky, groups=c)


class CovariateDecoder(nn.Module):
    """Decoder whose fine-scale output can only follow the static 100 m fields.

    ``Δ_v(p) = C_v(p) + Σ_k A_vk(p) · φ_k(s(p)) [+ G_v(p) · prior_fine_v(p)]``

    ``C`` (coarse correction), ``A`` (K coefficient maps per channel) and ``G`` (gain on the
    prior's own fine band) come from the tokens at token resolution and reach the output only
    through bicubic upsampling + a Gaussian blur
    (``smooth_px``): no learned fine-scale convolution, so the decoder cannot draw blobs or a
    patch grid. ``φ`` is a per-pixel MLP of the static skip channels (terrain + embedding), so
    sub-coarse structure exists only where the land surface varies. ``prior_fine`` is the
    prior's band below ~``prior_sigma_px`` (the ``xt`` skip channels minus their blur), so the
    network can turn the prior's texture up or down smoothly but never invent new texture.
    With ``static_bands>1``, split φ into that many a-trous bands (finest first,
    last = coarse residual) and learn an independent smooth A for each. Filtering
    is fixed; only the coefficients and pointwise basis are learned. The default
    one-band path preserves existing checkpoints and arithmetic.
    With output_groups, group_mode="shared" keeps a common static basis/context;
    "split" gives each group its own static basis; "multi" also separates token
    projection and coarse context. Every mode retains group-specific residual
    features and C/A/G heads, and shares only fixed filters across static bases.
    With ``psi_prior_bands`` (shared head only) a second term ``Σ_j B_vj ψ_j(prior bands, static)``
    (``psi_use_static=False``: ``ψ_j(prior bands)`` only, no static conditioning)
    carries the prior's texture by scale; pair it with ``use_gain=False`` to drop ``G``. The prior is
    split into ``len(psi_band_sigmas) + 1`` Gaussian-difference bands (finest first, last = the
    residual blur); ``psi_band_sigmas=()`` feeds ψ the raw prior with no decomposition.
    ``psi_atrous_octaves=J`` (2026-10-22) replaces the Gaussian-difference ladder by the SAME à-trous bank the static
    split uses (J detail octaves, finest first, + the coarse residual; ``psi_band_sigmas`` is then ignored), and
    ``psi_use_static=False`` drops the static channels from ψ's input, so ψ is a pure function of the prior's bands and the
    only per-pixel route for the static input is φ (wiki/imprint.md).
    The output heads are zero-initialised (``head_init_std=0``, the default): the decoder starts at exactly zero (= the
    prior); ``head_init_std>0`` starts their weights at N(0, std) instead (no-prior runs).
    Same call signature and ``patch`` attribute as :class:`ConvTokenDecoder`."""

    static_idx: Tensor
    prior_idx: Tensor
    k_smooth: Tensor
    k_prior: Tensor
    group_inverse: Tensor

    def __init__(
        self,
        dim: int,
        out_ch: int,
        patch: int,
        static_idx: Sequence[int],
        prior_idx: Sequence[int] | None = None,
        hidden: int = 128,
        k: int = 8,
        coarse: str = "token",
        smooth_px: float = 4.0,
        prior_sigma_px: float = 3.0,
        phi_hidden: int = 64,
        prior_fp32: bool = False,
        static_bands: int = 1,
        output_groups: Sequence[Sequence[int]] | None = None,
        group_mode: str = "shared",
        use_gain: bool = True,
        psi_prior_bands: bool = False,
        psi_k: int = 8,
        psi_band_sigmas: Sequence[float] = (0.75, 1.5, 3.0, 6.0),
        psi_atrous_octaves: int | None = None,
        phi_fine_off: int = 0,
        psi_use_static: bool = True,
        token_context: bool = True,
        token_proj: bool = True,
        phi_groups: Sequence[Sequence[int]] | None = None,
        phi_group_names: Sequence[str] | None = None,
        head_init_std: float = 0.0,
        terms: Sequence[str] = ("c", "aphi", "gpf", "bpsi"),
    ) -> None:
        super().__init__()
        # token_context=False drops the pooled 3x3 neighbourhood branch: the token features are the 1x1 projection.
        self.token_context = bool(token_context)
        if not self.token_context and group_mode != "shared":
            raise ValueError("token_context=False needs group_mode='shared'")
        # token_proj=False: the C / A / B heads read the backbone tokens directly (no 1x1 dim -> hidden projection).
        # Without the context branch the projection and the 1x1 heads compose into ONE linear map, so dropping it
        # removes weights without changing what the decoder can represent. Needs token_context=False.
        self.token_proj = bool(token_proj)
        # terms (2026-10-30): which decoder terms are summed into the output. ("c",) = the smooth coarse correction alone
        # (the C head on the token grid, bicubic-upsampled) = "linear + bicubic": no sub-token detail besides the
        # prior's own, so neither a patch grid nor any embedding imprint. The other terms are still computed (their
        # heads get no gradient and stay at their init) so checkpoints and diagnostics keep their layout.
        self.terms = tuple(str(x) for x in terms)
        if not self.terms or "c" not in self.terms or not set(self.terms) <= {"c", "aphi", "gpf", "bpsi"}:
            raise ValueError(f"terms must include 'c' and be a subset of c / aphi / gpf / bpsi, got {list(terms)}")
        if not self.token_proj and (self.token_context or group_mode != "shared"):
            raise ValueError("token_proj=False needs token_context=False and group_mode='shared'")
        # phi_groups: split phi into one pointwise basis PER group of static channels (positions within the static
        # skip channels, e.g. terrain / embedding), each with its own k features and its own A coefficients, so
        # Δ = C + Σ_g A_g·φ_g(static_g) [+ B·ψ]. The terms are logged per group (aphi_<name>_rms; static_bands=1 only).
        # Shared head, static_bands=1. None = one basis on all static channels (default).
        self.phi_groups: tuple[tuple[int, ...], ...] = tuple(tuple(int(i) for i in g) for g in (phi_groups or ()))
        if self.phi_groups:
            flat_g = [i for g in self.phi_groups for i in g]
            if group_mode != "shared":
                raise ValueError("phi_groups needs group_mode='shared'")
            if any(not g for g in self.phi_groups) or sorted(flat_g) != list(range(len(static_idx))):
                raise ValueError("phi_groups must partition the static channel positions 0..len(static_idx)-1")
        names = list(phi_group_names or [f"g{i}" for i in range(len(self.phi_groups))])
        if self.phi_groups and len(names) != len(self.phi_groups):
            raise ValueError("phi_group_names must name every phi group")
        self.phi_group_names = tuple(str(n) for n in names) if self.phi_groups else ()
        if isinstance(static_bands, bool) or not isinstance(static_bands, int) or not 1 <= static_bands <= 6:
            raise ValueError("static_bands must be an integer from 1 to 6 (including the coarse residual)")
        if self.phi_groups and static_bands != 1:
            raise ValueError("phi_groups needs static_bands=1")
        self.static_bands = static_bands
        groups = tuple(tuple(g) for g in output_groups) if output_groups is not None else ()
        flat = [i for g in groups for i in g]
        if output_groups is not None and (
            not groups
            or any(not g for g in groups)
            or any(isinstance(i, bool) or not isinstance(i, int) for i in flat)
            or sorted(flat) != list(range(out_ch))
        ):
            raise ValueError("output_groups must partition every output channel exactly once")
        if group_mode not in {"shared", "split", "multi"} or (group_mode != "shared" and not groups):
            raise ValueError("group_mode must be shared, split or multi; split/multi require output_groups")
        self.group_mode = group_mode
        self.output_groups = groups
        self.register_buffer(
            "group_inverse",
            torch.tensor([flat.index(i) for i in range(out_ch)] if groups else [], dtype=torch.long),
            persistent=False,
        )
        assert coarse == "token", f"coarse must be 'token', got {coarse!r}"
        # prior_fp32: take the prior from the UNCAST skip and form prior_fine / the à-trous bands in
        # fp32 with autocast off. Under bf16 training autocast the prior was rounded before the
        # high-pass, which lands as noise in exactly the fine band the gain scales (val runs fp32).
        self.prior_fp32 = bool(prior_fp32)
        assert len(static_idx) > 0, "CovariateDecoder needs static skip channels"
        self.patch, self.out_ch, self.k, self.coarse = int(patch), int(out_ch), int(k), coarse
        self.k_group = int(k)  # features per phi basis; self.k = the total over the phi groups
        if self.phi_groups:
            self.k = int(k) * len(self.phi_groups)
        self.register_buffer("static_idx", torch.as_tensor(list(static_idx), dtype=torch.long), persistent=False)
        has_prior = prior_idx is not None and len(prior_idx) > 0
        if has_prior:
            assert prior_idx is not None and len(prior_idx) == out_ch, "prior channels must match the output channels"
            self.register_buffer("prior_idx", torch.as_tensor(list(prior_idx), dtype=torch.long), persistent=False)
        # use_gain=False keeps the prior channels for psi but drops the G · prior_fine term.
        self.prior_gain = has_prior and bool(use_gain)
        # psi_prior_bands (the two-term design): phi stays on the static fields and a SEPARATE
        # psi(prior bands, static) with its own token-driven coefficients B carries the prior's texture:
        # Δ += Σ_j B_vj ψ_j. The prior is split into len(psi_band_sigmas)+1 Gaussian-difference bands per
        # variable (default sigma 0.75/1.5/3/6 px + the coarse residual; an empty ladder = the raw prior,
        # no decomposition), normalised by a non-affine BatchNorm; B starts at zero.
        self.psi_prior_bands = bool(psi_prior_bands)
        self.psi_use_static = bool(psi_use_static)
        sigmas = tuple(float(sg) for sg in psi_band_sigmas)
        if any(sg <= 0 for sg in sigmas) or list(sigmas) != sorted(sigmas) or len(set(sigmas)) != len(sigmas):
            raise ValueError("psi_band_sigmas must be strictly increasing positive blur sigmas (px); () = no bands")
        if self.psi_prior_bands and (not has_prior or group_mode == "multi"):
            raise ValueError(
                "psi_prior_bands needs the xt prior skip channels and a shared context (group_mode shared or split)"
            )
        self.skip_ch = int(max(list(static_idx) + list(prior_idx or [])) + 1)
        self.proj = nn.Conv2d(dim, hidden, 1) if group_mode != "multi" and self.token_proj else None
        if not self.token_proj:
            hidden = dim  # the heads read the tokens directly
        ctx = group_mode != "multi" and self.token_context
        self.down = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()) if ctx else None
        self.up_ctx = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()) if ctx else None
        self.head_c = nn.Conv2d(hidden, out_ch, 1) if not groups else None
        # Band-major layout: each scale predicts its own (variable, basis) coefficients.
        self.head_a = nn.Conv2d(hidden, static_bands * out_ch * self.k, 1) if not groups else None
        self.head_g = nn.Conv2d(hidden, out_ch, 1) if self.prior_gain and not groups else None
        self.psi_k = int(psi_k)
        self.head_b = nn.Conv2d(hidden, out_ch * self.psi_k, 1) if self.psi_prior_bands else None
        # Group-specific nonlinear features at token resolution. In multi mode,
        # each group also projects and processes the backbone tokens independently.
        self.group_heads = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        **(
                            {
                                "proj": nn.Conv2d(dim, hidden, 1),
                                "down": nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()),
                                "up_ctx": nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()),
                            }
                            if group_mode == "multi"
                            else {}
                        ),
                        "features": nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()),
                        "c": nn.Conv2d(hidden, len(g), 1),
                        "a": nn.Conv2d(hidden, static_bands * len(g) * self.k, 1),
                        **({"g": nn.Conv2d(hidden, len(g), 1)} if self.prior_gain else {}),
                    }
                )
                for g in groups
            ]
        )
        # head_init_std > 0: the C / A / B / G head WEIGHTS start at N(0, std) instead of 0 (biases stay 0). Needed
        # when the decoder's tokens are spatially constant at init -- a no-prior run, where xt == 0 is the output
        # stream's only input: zero heads then pass the backbone exactly zero gradient and, with token_proj=False,
        # the heads only ever grow along the constant token, which the final norm projects out, so the backbone
        # never trains (S1 no-prior v1025 sat at ws skill .03). A tiny std breaks that symmetry; 0 = exact zero start.
        if float(head_init_std) < 0.0:
            raise ValueError(f"head_init_std must be >= 0, got {head_init_std}")
        for m in self.output_heads():
            if float(head_init_std) > 0.0:
                nn.init.normal_(m.weight, 0.0, float(head_init_std))
            else:
                nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        def static_basis() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(len(static_idx), phi_hidden, 1), nn.GELU(), nn.Conv2d(phi_hidden, self.k, 1), nn.Tanh()
            )

        def group_basis(n_in: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(n_in, phi_hidden, 1), nn.GELU(), nn.Conv2d(phi_hidden, self.k_group, 1), nn.Tanh()
            )

        self.phi = static_basis() if group_mode == "shared" and not self.phi_groups else None
        self.phi_split = nn.ModuleList([group_basis(len(g)) for g in self.phi_groups])
        for i, g in enumerate(self.phi_groups):
            self.register_buffer(f"phi_idx{i}", torch.as_tensor(g, dtype=torch.long), persistent=False)
        self.group_phi = nn.ModuleList([static_basis() for _ in groups] if group_mode != "shared" else [])
        if float(smooth_px) < 0:
            raise ValueError(f"smooth_px must be >= 0 (0 = no blur of the coefficient maps), got {smooth_px}")
        self.register_buffer("k_smooth", _gaussian_kernel1d(smooth_px), persistent=False)
        self.register_buffer("k_prior", _gaussian_kernel1d(prior_sigma_px), persistent=False)
        self.psi_atrous = None if psi_atrous_octaves is None else int(psi_atrous_octaves)
        if self.psi_atrous is not None and (isinstance(psi_atrous_octaves, bool) or not 1 <= self.psi_atrous <= 5):
            raise ValueError(
                "psi_atrous_octaves must be an integer from 1 to 5 (detail octaves; + the coarse residual)"
            )
        # phi_fine_off=N (2026-10-22, reviewers' 'A_fine-off' arm): the N finest à-trous octaves of φ get A ≡ 0, i.e. the
        # additive static route is cut below that scale while the coarser octaves keep their own gains (static_bands > N).
        self.phi_fine_off = int(phi_fine_off)
        if isinstance(phi_fine_off, bool) or not 0 <= self.phi_fine_off < self.static_bands:
            raise ValueError("phi_fine_off must be an integer in [0, static_bands)")
        self.band_sigmas: tuple[float, ...] = sigmas if self.psi_prior_bands and self.psi_atrous is None else ()
        for i, sg in enumerate(self.band_sigmas):
            self.register_buffer(f"k_band{i}", _gaussian_kernel1d(sg), persistent=False)
        if self.psi_prior_bands:
            n_levels = (self.psi_atrous if self.psi_atrous is not None else len(self.band_sigmas)) + 1
            n_bands = n_levels * out_ch
            self.band_norm = nn.BatchNorm2d(n_bands, affine=False)
            # psi_use_static=False: psi is a pointwise MLP of the prior bands ALONE (no static conditioning)
            self.psi = nn.Sequential(
                nn.Conv2d((len(static_idx) if self.psi_use_static else 0) + n_bands, phi_hidden, 1),
                nn.GELU(),
                nn.Conv2d(phi_hidden, self.psi_k, 1),
                nn.Tanh(),
            )
        self.film_stats: dict[str, torch.Tensor] = {}  # eval diagnostics, logged as val/decoder/film/*

    def output_heads(self) -> list[nn.Conv2d]:
        """The zero-initialised output layers (the ``out`` of a ConvTokenDecoder)."""
        if self.output_groups:
            heads = [cast(nn.ModuleDict, head) for head in self.group_heads]
            return [cast(nn.Conv2d, head[key]) for head in heads for key in ("c", "a", "g") if key in head]
        return [h for h in (self.head_c, self.head_a, self.head_g, self.head_b) if h is not None]

    def _coefficient_maps(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        if not self.output_groups:
            assert self.head_c is not None and self.head_a is not None
            return self.head_c(x), self.head_a(x), self.head_g(x) if self.head_g is not None else None
        cs, coefficients, gs = [], [], []
        for group, module in zip(self.output_groups, self.group_heads, strict=True):
            head = cast(nn.ModuleDict, module)
            context = self._context(x, head["proj"], head["down"], head["up_ctx"]) if self.group_mode == "multi" else x
            features = context + head["features"](context)
            cs.append(head["c"](features))
            coefficients.append(head["a"](features).unflatten(1, (self.static_bands, len(group), self.k)))
            if self.prior_gain:
                gs.append(head["g"](features))
        # Restore the declared variable order, including band-major A channels.
        c = torch.cat(cs, 1).index_select(1, self.group_inverse)
        a = torch.cat(coefficients, 2).index_select(2, self.group_inverse).flatten(1, 3)
        g = torch.cat(gs, 1).index_select(1, self.group_inverse) if gs else None
        return c, a, g

    def _up(self, x: Tensor, size: tuple[int, ...]) -> Tensor:
        x = F.interpolate(x, size=size, mode="bicubic", align_corners=False)
        return _blur2d(x, self.k_smooth)

    def _prior32(self, skip: Tensor, b: int, t: int, size: tuple[int, int]) -> Tensor:
        """The prior channels of the skip, ``(B*T, C, H, W)``, in fp32 (call with autocast off)."""
        sk = align_frames(skip, t).permute(0, 2, 1, 3, 4).reshape(b * t, skip.shape[1], *skip.shape[-2:])
        sk = sk.index_select(1, self.prior_idx).float()
        if tuple(sk.shape[-2:]) != size:
            sk = F.interpolate(sk, size=size, mode="bilinear", align_corners=False)
        return sk

    def _bands(self, pr: Tensor) -> Tensor:
        """``(BT, C, H, W)`` fp32 prior -> ``(BT, (n+1)C, H, W)`` band-major Gaussian-difference bands for
        ``n = len(band_sigmas)`` (finest detail first, the last blur level as the residual); with no sigmas
        the prior passes through untouched."""
        if self.psi_atrous is not None:  # the static split's bank: J detail octaves (finest first) + coarse residual
            if min(pr.shape[-2:]) <= 2**self.psi_atrous:
                raise ValueError("psi_atrous_octaves needs a larger spatial grid for reflect padding")
            return torch.cat(atrous_bands(pr, self.psi_atrous), dim=1)
        levels = [pr] + [_blur2d(pr, getattr(self, f"k_band{i}").float()) for i in range(len(self.band_sigmas))]
        return torch.cat([levels[i] - levels[i + 1] for i in range(len(levels) - 1)] + [levels[-1]], dim=1)

    @staticmethod
    def _context(x: Tensor, proj: nn.Module, down: nn.Module, up_ctx: nn.Module) -> Tensor:
        x = proj(x)
        y = up_ctx(down(F.avg_pool2d(x, 2, ceil_mode=True)))
        return x + F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def _band_term(self, coefficients: Tensor, band: Tensor) -> tuple[Tensor, Tensor]:
        a = self._up(coefficients, tuple(band.shape[-2:])).unflatten(1, (self.out_ch, self.k))
        if self.group_mode == "shared":
            term = (a * band.to(a.dtype).unsqueeze(1)).sum(2)
        else:
            # Each group contracts only its own K surface features. Preserve output order.
            terms = [
                (a[:, group] * basis.to(a.dtype).unsqueeze(1)).sum(2)
                for group, basis in zip(self.output_groups, band.split(self.k, dim=1), strict=True)
            ]
            term = torch.cat(terms, dim=1).index_select(1, self.group_inverse)
        return term, a.square().mean(2)

    def components(self, tokens: Tensor, skip: Tensor) -> dict[str, Tensor]:
        """The decoder's terms at 100 m, each ``(B*T, ·, H, W)``: ``c``, ``aphi`` (= Σ_k A_k φ_k; with phi_groups also
        ``aphi_<group>`` per static input, with static_bands > 1 ``aphi_band_<i>`` per band), the smooth maps ``g`` and
        ``a_rms`` (RMS over k of A_k), ``phi`` (K land-surface features), ``prior_fine`` and ``gpf`` (= g · prior_fine;
        absent without the prior-gain term), and with psi_prior_bands ``psi`` and ``bpsi`` (= Σ_j B_j ψ_j)."""
        b, d, t, h, w = tokens.shape
        size = (h * self.patch, w * self.patch)
        x = tokens.permute(0, 2, 1, 3, 4).reshape(b * t, d, h, w)
        if self.group_mode != "multi" and self.proj is not None:
            if self.token_context:
                assert self.down is not None and self.up_ctx is not None
                x = self._context(x, self.proj, self.down, self.up_ctx)
            else:
                x = self.proj(x)
        sk = align_frames(skip, t).permute(0, 2, 1, 3, 4).reshape(b * t, skip.shape[1], *skip.shape[-2:]).to(x.dtype)
        if tuple(sk.shape[-2:]) != size:
            sk = F.interpolate(sk, size=size, mode="bilinear", align_corners=False)
        static = sk.index_select(1, self.static_idx)
        # Independent pointwise bases; filters remain fixed and identical for each group.
        if self.phi_groups:
            phi = torch.cat(
                [basis(static.index_select(1, getattr(self, f"phi_idx{i}"))) for i, basis in enumerate(self.phi_split)],
                dim=1,
            )
        else:
            phi = (
                self.phi(static)
                if self.phi is not None
                else torch.cat([basis(static) for basis in self.group_phi], dim=1)
            )
        c, coefficients, g = self._coefficient_maps(x)
        out = {"c": self._up(c, size), "phi": phi}
        if self.static_bands == 1 and self.group_mode != "shared":
            term, power = self._band_term(coefficients, phi)
            out.update(aphi=term, a_rms=power.sqrt())
        elif self.static_bands == 1:
            # Preserve the original arithmetic and checkpoint keys for old recipes.
            a = self._up(coefficients, size).view(b * t, self.out_ch, self.k, *size)
            prod = a * phi.unsqueeze(1)
            out.update(aphi=prod.sum(2), a_rms=a.pow(2).mean(2).sqrt())
            for name, part in zip(self.phi_group_names, prod.split(self.k_group, dim=2), strict=False):
                out[f"aphi_{name}"] = part.sum(2)  # the per-group term (phi_groups only)
        else:
            if min(size) <= 2 ** (self.static_bands - 1):
                raise ValueError("static_bands needs a larger spatial grid for reflect padding")
            # Avoid bf16 cancellation in the detail differences. The filter is shared
            # with the spectral metrics; ordering is finest detail -> coarse residual.
            with torch.autocast(device_type=phi.device.type, enabled=False):
                bands = atrous_bands(phi.float(), self.static_bands - 1)
            terms, powers = [], []
            for i, (coeff, band) in enumerate(zip(coefficients.chunk(self.static_bands, 1), bands, strict=True)):
                if i < self.phi_fine_off:  # finest octaves first: their additive term is switched off
                    coeff = torch.zeros_like(coeff)
                if self.training and torch.is_grad_enabled():
                    # Retain coarse coefficients, not L full-resolution V*K maps.
                    term, power = checkpoint(self._band_term, coeff, band, use_reentrant=False)
                else:
                    term, power = self._band_term(coeff, band)
                terms.append(term)
                powers.append(power)
                out[f"aphi_band_{i}"] = term
            out.update(aphi=cast(Tensor, sum(terms)), a_rms=(cast(Tensor, sum(powers)) / self.static_bands).sqrt())
        if g is not None:
            out["g"] = self._up(g, size)
            if self.prior_fp32:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    pr = self._prior32(skip, b, t, size)
                    out["prior_fine"] = pr - _blur2d(pr, self.k_prior.float())
                out["gpf"] = out["g"].float() * out["prior_fine"]
            else:
                pr = sk.index_select(1, self.prior_idx)
                out["prior_fine"] = pr - _blur2d(pr, self.k_prior)
                out["gpf"] = out["g"] * out["prior_fine"]
        if self.psi_prior_bands:
            assert self.head_b is not None
            with torch.autocast(device_type=x.device.type, enabled=False):
                pb = self.band_norm(self._bands(self._prior32(skip, b, t, size)))
            psi = self.psi(
                torch.cat([static, pb.to(static.dtype)], dim=1) if self.psi_use_static else pb.to(static.dtype)
            )
            bmap = self._up(self.head_b(x), size)
            bmap = bmap.view(b * t, self.out_ch, self.psi_k, *size)
            out["bpsi"] = (bmap * psi.unsqueeze(1)).sum(2)
            out["psi"] = psi
        return out

    def forward(self, tokens: Tensor, skip: Tensor | None = None) -> Tensor:
        assert skip is not None, "CovariateDecoder needs the skip tensor"
        b, _d, t, h, w = tokens.shape
        size = (h * self.patch, w * self.patch)
        comp = self.components(tokens, skip)
        out = comp["c"] + comp["aphi"] if "aphi" in self.terms else comp["c"]
        if "gpf" in comp and "gpf" in self.terms:
            out = out + comp["gpf"]
        if "bpsi" in comp and "bpsi" in self.terms:
            out = out + comp["bpsi"]
        if not self.training:
            with torch.no_grad():
                st = {"c_rms": comp["c"], "aphi_rms": comp["aphi"]}
                st.update({f"{key}_rms": value for key, value in comp.items() if key.startswith("aphi_band_")})
                st.update({f"aphi_{n}_rms": comp[f"aphi_{n}"] for n in self.phi_group_names})
                if "gpf" in comp:
                    st["gprior_rms"] = comp["gpf"]
                if "bpsi" in comp:
                    st["bpsi_rms"] = comp["bpsi"]
                self.film_stats = {kk: vv.float().pow(2).mean().sqrt().detach() for kk, vv in st.items()}
        return out.reshape(b, t, -1, *size).permute(0, 2, 1, 3, 4)
