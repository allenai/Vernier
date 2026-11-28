"""Conditioning embedders for MSEncoder (all in one module).

Two composition wrappers turn a metadata dict into conditioning tensors:

- :class:`AdaLNEmbedder` — sample-level conditioning ``(B, D_cond)`` fed to the
  DiT's AdaLN (timestep, time of day, lead hour, solar, ...).
- :class:`FrameEmbedder` — per-frame conditioning ``(B, T, D)`` added to tokens
  along the time axis.

Each wrapper dispatches metadata-dict keys to its component embedders via their
``.keys`` attribute and concatenates + projects the results. The module also holds the
rotary position-embedding helpers and the token-coordinate generators MSEncoder uses.
"""

from __future__ import annotations

import math
import re
from typing import cast

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

# ---------------------------------------------------------------------------
# Composition wrappers
# ---------------------------------------------------------------------------


class AdaLNEmbedder(nn.Module):
    """Combine sample-level embedders into one ``(B, D)`` conditioning vector."""

    def __init__(self, embedder_list: list[nn.Module], dim: int | None = None) -> None:
        super().__init__()
        self.embed_proj: nn.Module
        self.dim: int
        self.embedder_list = nn.ModuleList(embedder_list)

        if len(embedder_list) > 1:
            assert dim is not None, "Must specify output dim if using multiple embedders"
            self.embed_proj = nn.Linear(sum(cast(int, e.dim) for e in embedder_list), dim)
            self.dim = dim
        else:
            self.embed_proj = nn.Identity()
            self.dim = cast(int, embedder_list[0].dim)
        self.init_weights()

    def init_weights(self):
        if isinstance(self.embed_proj, nn.Linear):
            nn.init.normal_(self.embed_proj.weight, std=0.02)
            nn.init.zeros_(self.embed_proj.bias)

    def forward(self, metadata_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        embeddings = []
        for embedder in self.embedder_list:
            embed_keys = cast(str | list[str], embedder.keys)
            if isinstance(embed_keys, str):
                embed_keys = [embed_keys]
            try:
                embed_inputs = [
                    metadata_dict[k].squeeze(-1) if metadata_dict[k].ndim > 1 else metadata_dict[k] for k in embed_keys
                ]
            except KeyError as e:
                raise KeyError(
                    f"Missing metadata key: {e}. Ensure metadata_dict contains all "
                    f"required keys for the embedders: {embed_keys}"
                )
            embeddings.append(embedder(*embed_inputs))
        return self.embed_proj(torch.cat(embeddings, dim=-1))


class FrameEmbedder(nn.Module):
    """Combine per-frame embedders into one ``(B, T, D)`` sequence added to tokens."""

    def __init__(self, embedder_list: list[nn.Module], dim: int | None = None) -> None:
        super().__init__()
        self.embed_proj: nn.Module
        self.dim: int
        self.embedder_list = nn.ModuleList(embedder_list)
        if len(embedder_list) > 1:
            assert dim is not None, "Must specify output dim if using multiple frame embedders"
            self.embed_proj = nn.Linear(sum(cast(int, e.dim) for e in embedder_list), dim)
            self.dim = dim
        else:
            self.embed_proj = nn.Identity()
            self.dim = cast(int, embedder_list[0].dim)

    @staticmethod
    def _ensure_sequence_dim(emb: torch.Tensor) -> torch.Tensor:
        if emb.ndim == 3:
            return emb
        raise ValueError("Frame embedders must return shape (B, T, D)")

    @staticmethod
    def _align_time_dim(embeddings: list[torch.Tensor]) -> list[torch.Tensor]:
        target_t = embeddings[0].shape[1]
        for emb in embeddings:
            if emb.shape[1] != target_t:
                raise ValueError("All frame embeddings must have matching time dim T")
        return embeddings

    def forward(self, metadata_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        embeddings = []
        for embedder in self.embedder_list:
            embed_keys = cast(str | list[str], embedder.keys)
            if isinstance(embed_keys, str):
                embed_keys = [embed_keys]
            embed_inputs = [metadata_dict[k] for k in embed_keys]
            embeddings.append(self._ensure_sequence_dim(embedder(*embed_inputs)))
        embeddings = self._align_time_dim(embeddings)
        return self.embed_proj(torch.cat(embeddings, dim=-1))


# ---------------------------------------------------------------------------
# Sinusoidal scalar -> vector base embedder
# ---------------------------------------------------------------------------


class SinusoidalEmbedder(nn.Module):
    """Scalar-to-vector embedding: multi-frequency sin/cos features + 2-layer MLP.

    ``cyclic=False`` uses geometric frequency spacing (GLIDE-style; good for
    unbounded scalars like diffusion timesteps). ``cyclic=True`` uses integer
    harmonics of ``2π/max_period`` (good for cyclic quantities like day-of-year).
    """

    def __init__(
        self,
        dim: int,
        frequency_embedding_size: int | None = None,
        max_period: float = 10000.0,
        cyclic: bool = False,
        input_range: tuple[float, float] | None = None,
        keys: str = "value",
    ):
        super().__init__()
        self.dim = dim
        self.frequency_embedding_size = frequency_embedding_size or dim
        self.max_period = max_period
        self.cyclic = cyclic
        self.input_range = input_range
        self.keys = keys
        self.mlp = nn.Sequential(
            nn.Linear(self.frequency_embedding_size, dim, bias=True),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=True),
        )
        self.init_weights()

    def init_weights(self):
        for index in (0, 2):
            layer = cast(nn.Linear, self.mlp[index])
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def _normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_range is None:
            return x
        x_min, x_max = self.input_range
        return ((x - x_min) / (x_max - x_min + 1e-8)) * self.max_period

    @staticmethod
    def sinusoidal_encoding(
        t: torch.Tensor, dim: int, max_period: float = 10000.0, cyclic: bool = False
    ) -> torch.Tensor:
        half = dim // 2
        if cyclic:
            harmonics = torch.arange(1, half + 1, dtype=torch.float32, device=t.device)
            args = 2 * math.pi * t[:, None].float() * harmonics[None] / max_period
        else:  # geometric (GLIDE-style)
            freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(
                device=t.device
            )
            args = t[:, None].float() * freqs[None]

        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.reshape(-1)
        x_norm = self._normalize_input(x_flat)
        x_freq = self.sinusoidal_encoding(x_norm, self.frequency_embedding_size, self.max_period, self.cyclic)
        x_emb = self.mlp(x_freq)
        return x_emb.reshape(*x.shape, self.dim)


# ---------------------------------------------------------------------------
# Time embedders
# ---------------------------------------------------------------------------


class TimestepEmbedder(SinusoidalEmbedder):
    """Diffusion timestep embedding (geometric spacing, GLIDE-style)."""

    def __init__(
        self,
        dim: int,
        frequency_embedding_size: int | None = None,
        keys: str = "timestep",
    ):
        super().__init__(
            dim=dim,
            frequency_embedding_size=frequency_embedding_size,
            max_period=10000.0,
            cyclic=False,
            keys=keys,
        )


class DayOfYearEmbedder(SinusoidalEmbedder):
    """Day-of-year as a cyclic quantity (integer harmonics)."""

    def __init__(
        self,
        dim: int = 64,
        max_days: float = 365.0,
        frequency_embedding_size: int | None = None,
        keys: str = "doy",
    ):
        super().__init__(
            dim=dim,
            frequency_embedding_size=frequency_embedding_size,
            max_period=max_days,
            cyclic=True,
            keys=keys,
        )


class TimeOfDayEmbedder(SinusoidalEmbedder):
    """Time-of-day as a cyclic quantity (integer harmonics)."""

    def __init__(
        self,
        dim: int = 64,
        max_hours: float = 24.0,
        frequency_embedding_size: int | None = None,
        keys: str = "hour",
    ):
        super().__init__(
            dim=dim,
            frequency_embedding_size=frequency_embedding_size,
            max_period=max_hours,
            cyclic=True,
            keys=keys,
        )


class LeadHourEmbedder(SinusoidalEmbedder):
    """Forecast lead time (hours) as an unbounded, NON-cyclic scalar (geometric
    spacing, like the diffusion timestep). ``input_range=(0, max_lead_hours)``
    maps the expected lead span into the sinusoid's useful band before encoding.
    Consumes the per-sample ``lead_hour`` metadata stamped by ForecastZarrDataset
    (the trajectory-window START lead)."""

    def __init__(
        self,
        dim: int = 64,
        max_lead_hours: float = 48.0,
        frequency_embedding_size: int | None = None,
        keys: str = "lead_hour",
    ):
        super().__init__(
            dim=dim,
            frequency_embedding_size=frequency_embedding_size,
            max_period=10000.0,
            cyclic=False,
            input_range=(0.0, float(max_lead_hours)),
            keys=keys,
        )


# ---------------------------------------------------------------------------
# Solar insolation embedder
# ---------------------------------------------------------------------------

SOLAR_CONSTANT = 1361.0
MAX_dQ = 0.017586  # empirical global max |dQ/dt| at +90N, day 77
SOLSTICE_DOY = 172.0  # NH summer solstice


def compute_delta(doys):
    theta_d = 2 * torch.pi * (doys + 10.0) / 365.0
    return (-23.44 * torch.cos(theta_d)) * (torch.pi / 180.0)


def compute_Q(phi, doys):
    """Daily-mean top-of-atmosphere insolation (normalised)."""
    delta = compute_delta(doys)
    tan_phi_delta = torch.clamp(-torch.tan(phi) * torch.tan(delta), -1.0, 1.0)
    omega_s = torch.arccos(tan_phi_delta)
    theta_per = 2 * torch.pi * (doys - 3.0) / 365.0
    dr_correction = (1 + 0.0167 * torch.cos(theta_per)) ** 2
    term1 = omega_s * torch.sin(phi) * torch.sin(delta)
    term2 = torch.cos(phi) * torch.cos(delta) * torch.sin(omega_s)
    return (1.0 / torch.pi) * SOLAR_CONSTANT * dr_correction * (term1 + term2) / 550.0


def get_calendar_phase(phi, doys):
    hemisphere_sign = torch.sign(phi)
    hemisphere_sign = torch.where(phi == 0, torch.ones_like(phi), hemisphere_sign)
    return 2 * torch.pi * (doys - SOLSTICE_DOY) / 365.0 * hemisphere_sign


def compute_solar_embed(lats, doys):
    """Return ``(N, 3)`` = [intensity, trend (dQ/dt), calendar phase]."""
    lats = lats.to(dtype=torch.float32)
    doys = doys.to(dtype=torch.float32)
    phi = lats * (torch.pi / 180.0)

    doys_stacked = torch.stack([doys - 1, doys, doys + 1], dim=0)
    phi_stacked = phi.unsqueeze(0).expand(3, -1)
    Q_stacked = compute_Q(phi_stacked, doys_stacked)
    E_intensity = Q_stacked[1]

    dQ = (Q_stacked[2] - Q_stacked[0]) / (2.0 * MAX_dQ)
    dQ *= torch.sin(phi - compute_delta(doys))

    phase = get_calendar_phase(phi, doys)
    return torch.stack([E_intensity, dQ, phase], dim=1)


class SolarInsolationEmbedder(nn.Module):
    """Embed solar intensity / trend / calendar-phase derived from (lat, doy).

    Total output width is ``dim * len(output_keys)`` (reported via ``.dim``).
    """

    COMPONENT_CONFIGS: dict[str, dict] = {
        "intensity": dict(cyclic=False, input_range=(0.0, 1.0)),
        "trend": dict(cyclic=False, input_range=(-1.0, 1.0)),
        "phase": dict(cyclic=True, input_range=(0.0, 2 * math.pi)),
    }
    COMPONENT_ORDER = ("intensity", "trend", "phase")

    def __init__(
        self,
        dim: int = 64,
        keys: tuple[str, ...] = ("lat", "doy"),
        output_keys: tuple[str, ...] = ("intensity", "trend", "phase"),
    ) -> None:
        super().__init__()
        self.keys = keys
        self.output_keys = output_keys
        self.dim = dim * len(output_keys)
        self.embedders = nn.ModuleDict(
            {key: SinusoidalEmbedder(dim=dim, keys=key, **self.COMPONENT_CONFIGS[key]) for key in output_keys}
        )

    def forward(self, lats: torch.Tensor, doys: torch.Tensor) -> torch.Tensor:
        components = compute_solar_embed(lats, doys).unbind(-1)
        component_map = dict(zip(self.COMPONENT_ORDER, components))
        return torch.cat(
            [self.embedders[key](component_map[key]) for key in self.output_keys],
            dim=-1,
        )


# ---------------------------------------------------------------------------
# Rotary position embeddings (RoPE)
# ---------------------------------------------------------------------------
# MSEncoder rotates every attention head with two sub-blocks: an ordinary 1-D RoPE over the temporal
# token index (:func:`compute_rope_cos_sin_1d`) and a scale-aware 2-D RoPE over the physical token
# centres (:func:`compute_rope_cos_sin_2d_phys`).
#
# RoPE encodes RELATIVE position (relative phase = inv_freq * (p_q - p_k)), so feeding *shared physical
# coords* into a *shared spectrum* is cross-stream consistent: the same physical separation yields the
# same relative rotation for any stream, regardless of its grid resolution. The spatial helper adds
# **scale calibration** of the wavelength ladder to the physical field. Two calibration modes:
#   - "fixed":  textbook theta ladder, with coords divided by a reference token-stride
#               (``coord_scale``) so the fixed band lands in the useful range.
#   - "banded": a geometric WAVELENGTH ladder spanning [lam_min, lam_max] physical units
#               (lam_min ~ 2*finest token spacing = Nyquist; lam_max ~ 2*max field extent,
#               so the lowest freq turns <= half a cycle across the field -> no wraparound).
# There is deliberately NO per-token Nyquist anti-aliasing mask: masking q/k per token breaks RoPE's
# relative-position guarantee for cross-resolution (fine<->coarse) pairs.


def rotate_half(x: Tensor) -> Tensor:
    """Rotate the last dim in interleaved (d, 2) pairs: (x1, x2) -> (-x2, x1)."""
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


def compute_rope_cos_sin_1d(positions: Tensor, dim_head: int, theta: float = 10000.0) -> tuple[Tensor, Tensor]:
    """1D RoPE cos/sin from ``(N,)`` positions (used for the temporal axis).

    Returns ``(1, 1, N, dim_head)`` tensors broadcastable over ``(B, H, N, D)``.
    """
    half = dim_head // 2
    freqs = 1.0 / (theta ** (torch.arange(0, dim_head, 2, device=positions.device)[:half].float() / dim_head))
    emb = torch.outer(positions, freqs)
    emb = emb.repeat_interleave(2, dim=-1)
    return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)


def _rope_inv_freq(
    n_pairs: int,
    *,
    mode: str = "fixed",
    theta: float = 10000.0,
    coord_scale: float = 1.0,
    lam_min: float = 2.0,
    lam_max: float | None = None,
    device=None,
) -> Tensor:
    """``(n_pairs,)`` inverse frequencies (units of 1 / physical-coord) for one axis.

    ``mode="fixed"``: ``inv_freq_i = theta**(-i/n_pairs) / coord_scale`` — the textbook
    ladder, with a reference stride rescaling the band. ``mode="banded"``: ``inv_freq_i = 2*pi / lam_i``
    on a geometric wavelength ladder ``lam_i = lam_min * (lam_max/lam_min)**(i/(n_pairs-1))``.
    """
    i = torch.arange(n_pairs, device=device, dtype=torch.float32)
    if mode == "banded":
        if lam_max is None:
            raise ValueError("banded RoPE calibration requires lam_max")
        if n_pairs == 1:
            lam = torch.full((1,), float(lam_min), device=device, dtype=torch.float32)
        else:
            lam = float(lam_min) * (float(lam_max) / float(lam_min)) ** (i / (n_pairs - 1))
        return (2.0 * math.pi) / lam
    if mode != "fixed":
        raise ValueError(f"Unknown RoPE calibration mode '{mode}' (expected 'fixed' or 'banded')")
    return (1.0 / (theta ** (i / n_pairs))) / float(coord_scale)


def _rope_cos_sin_from_phase(phase: Tensor) -> tuple[Tensor, Tensor]:
    """``(..., n_pairs)`` phase angles -> interleaved ``(..., 2*n_pairs)`` cos/sin
    matching :func:`rotate_half`'s ``(d, 2)`` pairing."""
    emb = phase.repeat_interleave(2, dim=-1)
    return emb.cos(), emb.sin()


def default_rope_dims_tyx(dim_head: int) -> tuple[int, int, int]:
    """Per-axis head-dim split ``(d_t, d_y, d_x)`` of the joint rotation, ~3:3:2 (y:x:t)
    à la CogVideoX (small allocation to time, which has few tokens here). Each entry is
    even and they sum to ``dim_head``."""
    d_y = (int(dim_head * 3 / 8) // 2) * 2
    d_x = d_y
    d_t = dim_head - d_y - d_x
    if d_t <= 0 or d_t % 2 != 0:
        raise ValueError(f"Cannot split dim_head={dim_head} into even (d_t,d_y,d_x); got ({d_t},{d_y},{d_x})")
    return (d_t, d_y, d_x)


def compute_rope_cos_sin_2d_phys(
    coords_yx: Tensor,
    dim_head: int,
    *,
    mode: str = "fixed",
    theta: float = 10000.0,
    coord_scale: float = 1.0,
    lam_min: float = 2.0,
    lam_max: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Scale-aware 2D spatial RoPE from ``(N, 2)`` physical ``(y, x)`` coords.

    Returns ``(1, 1, N, dim_head)`` cos/sin. Half the head dim encodes ``y``, half ``x``.
    """
    n = dim_head // 4  # frequency pairs per spatial axis
    invf = _rope_inv_freq(
        n, mode=mode, theta=theta, coord_scale=coord_scale, lam_min=lam_min, lam_max=lam_max, device=coords_yx.device
    )
    pos_y, pos_x = coords_yx[:, 0].float(), coords_yx[:, 1].float()
    phase = torch.cat([torch.outer(pos_y, invf), torch.outer(pos_x, invf)], dim=-1)  # (N, dim_head//2)
    cos, sin = _rope_cos_sin_from_phase(phase)
    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# Token coordinates
# ---------------------------------------------------------------------------


def thw(img_size, patch_size):
    """Number of tokens per axis: ``img_size / patch_size``."""
    return [s / p for s, p in zip(img_size, patch_size)]


def res(patch_size, resolution):
    """Physical extent of one token per axis: ``patch_size * resolution``."""
    return [P * R for P, R in zip(patch_size, resolution)]


def generate_coords_thw(thw, res, start_offset=(0, 0, 0), center_aligned=(False, True, True)):
    """``(t*h*w, 3)`` voxel-center coordinates for a t×h×w grid.

    ``thw``: (t, h, w) token counts. ``res``: (t, h, w) physical extent per token.
    ``start_offset``: (y, x, t) offsets. Coordinates sit at voxel centers when
    ``center_aligned`` is set for that axis.
    """
    t_dim, h_dim, w_dim = thw
    t_res, h_res, w_res = res

    offset_x, offset_y, offset_t = start_offset

    t = (torch.arange(t_dim) + (0.5 if center_aligned[0] else 0)) * t_res + offset_t
    y = (torch.arange(h_dim) + (0.5 if center_aligned[1] else 0)) * h_res + offset_y
    x = (torch.arange(w_dim) + (0.5 if center_aligned[2] else 0)) * w_res + offset_x

    grid_t, grid_y, grid_x = torch.meshgrid(t, y, x, indexing="ij")
    return torch.stack([grid_t.flatten(), grid_y.flatten(), grid_x.flatten()], dim=1)


def anchor_index(mode, n: int) -> float:
    """Temporal ANCHOR of an ``n``-frame token grid: the frame index the streams are aligned on.
    ``centre`` = ``(n-1)/2`` (fractional for even n); ``last`` /
    ``first`` = the window's longest / shortest lead; an int picks a frame (negative from the end).
    Every choice is 0 for a single-frame grid."""
    if isinstance(mode, bool):
        raise TypeError("temporal anchor must be centre|last|first|<int>")
    if isinstance(mode, int):
        return float(mode % n if mode < 0 else min(mode, n - 1))
    m = str(mode).strip().lower()
    if m in ("centre", "center"):
        return (n - 1) / 2.0
    if m == "last":
        return float(n - 1)
    if m == "first":
        return 0.0
    if re.fullmatch(r"-?\d+", m):
        return anchor_index(int(m), n)
    raise ValueError(f"temporal anchor must be centre|last|first|<int>, got {mode!r}")


def generate_coords_center_aligned_thw(thw_, res_, ref_thw, ref_res, t_anchor="centre"):
    """Like :func:`generate_coords_thw`, but center this grid on a reference grid.

    Used for secondary streams (e.g. low-res conditioning) so their physical
    centers coincide with the primary stream's center. ``t_anchor`` picks WHICH frame of a
    multi-frame grid sits at the reference grid's anchor frame (:func:`anchor_index`):
    ``centre`` aligns the two windows' centres, ``last``/``first``/``<int>``
    put that frame of the window on the primary's own anchor frame — the reference frame a
    single-frame product (forecast_corrector.ref_frame) actually describes.
    """
    t, h, w = thw_
    t_res, h_res, w_res = res_
    ref_t, ref_h, ref_w = ref_thw
    ref_t_res, ref_h_res, ref_w_res = ref_res

    offset_x = (ref_w * ref_w_res - w * w_res) / 2
    offset_y = (ref_h * ref_h_res - h * h_res) / 2
    if str(t_anchor).strip().lower() in ("centre", "center"):
        offset_t = (ref_t * ref_t_res - t * t_res) / 2
    else:
        offset_t = anchor_index(t_anchor, int(ref_t)) * ref_t_res - anchor_index(t_anchor, int(t)) * t_res

    return generate_coords_thw(thw_, res_, start_offset=(offset_x, offset_y, offset_t))
