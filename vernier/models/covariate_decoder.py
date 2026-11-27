"""Covariate decoder head (``conv_decoder.head: covariate``): sub-token detail only from the static
100 m fields and the prior — no learned fine-scale convolution.

Same call contract as :class:`vernier.models.conv_decoder.ConvTokenDecoder` (``forward(tokens, skip)``,
``patch``, ``film_stats``), plus ``output_heads()`` for the trained output layers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .conv_decoder import align_frames


class CovariateDecoder(nn.Module):
    """Decoder whose fine-scale output can only follow the static 100 m fields and the prior.

    ``Δ_v(p) = C_v(p) + Σ_g Σ_k A_vgk(p) · φ_gk(s_g(p)) + Σ_j B_vj(p) · ψ_j(prior(p))``

    ``C`` (coarse correction), ``A`` (``k`` coefficient maps per output channel and static group) and
    ``B`` (``psi_k`` maps per output channel) are 1x1 convolutions of the backbone tokens and reach
    the output only through bicubic upsampling: there is no learned fine-scale convolution, so the
    coefficient maps are smooth interpolants of the token grid. ``φ_g`` is a per-pixel MLP of one group of static skip
    channels (one group per static skip input, e.g. terrain and embedding), so sub-token structure
    exists only where the land surface varies. ``ψ`` is a per-pixel MLP of the prior channels
    (normalised by a non-affine BatchNorm), so the network can re-weight the prior's own texture
    but never invent new texture.

    ``terms`` selects the terms summed into the output: ``("c",)`` is the smooth coarse correction
    alone (linear head + bicubic upsampling). The other terms are still computed, so the state
    dict and the diagnostics keep their layout.
    The output heads are zero-initialised (``head_init_std=0``): the decoder starts at exactly zero
    (= the prior). ``head_init_std>0`` starts their WEIGHTS at N(0, std) instead (biases stay 0). That
    is needed when the tokens are spatially constant at init (a run without a prior, where the
    output stream's only input is zero): zero heads would then pass the backbone no gradient.
    """

    static_idx: Tensor
    prior_idx: Tensor

    def __init__(
        self,
        dim: int,
        out_ch: int,
        patch: int,
        static_groups: Mapping[str, Sequence[int]],
        prior_idx: Sequence[int],
        k: int = 8,
        psi_k: int = 8,
        phi_hidden: int = 64,
        head_init_std: float = 0.0,
        terms: Sequence[str] = ("c", "aphi", "bpsi"),
    ) -> None:
        super().__init__()
        self.terms = tuple(str(x) for x in terms)
        if "c" not in self.terms or not set(self.terms) <= {"c", "aphi", "bpsi"}:
            raise ValueError(f"terms must include 'c' and be a subset of c / aphi / bpsi, got {list(terms)}")
        # static_groups: {name: positions of that static input's channels in the skip}; one φ basis each.
        groups = {str(name): [int(i) for i in idx] for name, idx in static_groups.items()}
        if not groups or any(not idx for idx in groups.values()):
            raise ValueError("CovariateDecoder needs at least one non-empty group of static skip channels")
        if len(prior_idx) != out_ch:
            raise ValueError("the prior skip channels must match the output channels")
        self.phi_group_names = tuple(groups)
        self.patch, self.out_ch = int(patch), int(out_ch)
        self.k_group = int(k)  # features per φ basis
        self.k = int(k) * len(groups)  # total over the static groups
        self.psi_k = int(psi_k)
        static_idx = [i for idx in groups.values() for i in idx]
        self.register_buffer("static_idx", torch.as_tensor(static_idx, dtype=torch.long), persistent=False)
        self.register_buffer("prior_idx", torch.as_tensor(list(prior_idx), dtype=torch.long), persistent=False)
        self.skip_ch = int(max(static_idx + list(prior_idx)) + 1)
        self.head_c = nn.Conv2d(dim, out_ch, 1)
        self.head_a = nn.Conv2d(dim, out_ch * self.k, 1)
        self.head_b = nn.Conv2d(dim, out_ch * self.psi_k, 1)
        if float(head_init_std) < 0.0:
            raise ValueError(f"head_init_std must be >= 0, got {head_init_std}")
        for m in self.output_heads():
            if float(head_init_std) > 0.0:
                nn.init.normal_(m.weight, 0.0, float(head_init_std))
            else:
                nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        def basis(n_in: int, n_out: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(n_in, phi_hidden, 1), nn.GELU(), nn.Conv2d(phi_hidden, n_out, 1), nn.Tanh())

        self.phi_split = nn.ModuleList([basis(len(idx), self.k_group) for idx in groups.values()])
        for i, idx in enumerate(groups.values()):
            self.register_buffer(f"phi_idx{i}", torch.as_tensor(idx, dtype=torch.long), persistent=False)
        self.band_norm = nn.BatchNorm2d(out_ch, affine=False)
        self.psi = basis(out_ch, self.psi_k)
        self.film_stats: dict[str, torch.Tensor] = {}  # eval diagnostics, logged as val/decoder/film/*

    def output_heads(self) -> list[nn.Conv2d]:
        """The zero-initialised output layers (the ``out`` of a ConvTokenDecoder)."""
        return [self.head_c, self.head_a, self.head_b]

    @staticmethod
    def _up(x: Tensor, size: tuple[int, ...]) -> Tensor:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False)

    def _prior32(self, skip: Tensor, b: int, t: int, size: tuple[int, int]) -> Tensor:
        """The prior channels of the skip, ``(B*T, C, H, W)``, in fp32 (call with autocast off)."""
        sk = align_frames(skip, t).permute(0, 2, 1, 3, 4).reshape(b * t, skip.shape[1], *skip.shape[-2:])
        sk = sk.index_select(1, self.prior_idx).float()
        if tuple(sk.shape[-2:]) != size:
            sk = F.interpolate(sk, size=size, mode="bilinear", align_corners=False)
        return sk

    def components(self, tokens: Tensor, skip: Tensor) -> dict[str, Tensor]:
        """The decoder's terms at output resolution, each ``(B*T, ·, H, W)``: ``c``, ``aphi``
        (= Σ_g Σ_k A_gk φ_gk) and ``aphi_<group>`` per static input, ``a_rms`` (RMS over k of A_k),
        ``phi`` (the land-surface features), ``psi`` and ``bpsi`` (= Σ_j B_j ψ_j)."""
        b, d, t, h, w = tokens.shape
        size = (h * self.patch, w * self.patch)
        x = tokens.permute(0, 2, 1, 3, 4).reshape(b * t, d, h, w)
        sk = align_frames(skip, t).permute(0, 2, 1, 3, 4).reshape(b * t, skip.shape[1], *skip.shape[-2:]).to(x.dtype)
        if tuple(sk.shape[-2:]) != size:
            sk = F.interpolate(sk, size=size, mode="bilinear", align_corners=False)
        phi = torch.cat(
            [basis(sk.index_select(1, getattr(self, f"phi_idx{i}"))) for i, basis in enumerate(self.phi_split)],
            dim=1,
        )
        out = {"c": self._up(self.head_c(x), size), "phi": phi}
        a = self._up(self.head_a(x), size).view(b * t, self.out_ch, self.k, *size)
        prod = a * phi.unsqueeze(1)
        out.update(aphi=prod.sum(2), a_rms=a.pow(2).mean(2).sqrt())
        for name, part in zip(self.phi_group_names, prod.split(self.k_group, dim=2), strict=True):
            out[f"aphi_{name}"] = part.sum(2)
        # The prior is taken from the uncast skip and normalised in fp32 with autocast off.
        with torch.autocast(device_type=x.device.type, enabled=False):
            prior = self.band_norm(self._prior32(skip, b, t, size))
        psi = self.psi(prior.to(sk.dtype))
        bmap = self._up(self.head_b(x), size).view(b * t, self.out_ch, self.psi_k, *size)
        out["bpsi"] = (bmap * psi.unsqueeze(1)).sum(2)
        out["psi"] = psi
        return out

    def forward(self, tokens: Tensor, skip: Tensor | None = None) -> Tensor:
        assert skip is not None, "CovariateDecoder needs the skip tensor"
        b, _d, t, h, w = tokens.shape
        size = (h * self.patch, w * self.patch)
        comp = self.components(tokens, skip)
        out = comp["c"] + comp["aphi"] if "aphi" in self.terms else comp["c"]
        if "bpsi" in self.terms:
            out = out + comp["bpsi"]
        if not self.training:
            with torch.no_grad():
                st = {"c_rms": comp["c"], "aphi_rms": comp["aphi"]}
                st.update({f"aphi_{n}_rms": comp[f"aphi_{n}"] for n in self.phi_group_names})
                st["bpsi_rms"] = comp["bpsi"]
                self.film_stats = {kk: vv.float().pow(2).mean().sqrt().detach() for kk, vv in st.items()}
        return out.reshape(b, t, -1, *size).permute(0, 2, 1, 3, 4)
