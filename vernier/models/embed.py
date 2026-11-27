"""Conditioning embedders for EarthDiT (all in one module).

Two composition wrappers turn a metadata dict into conditioning tensors:

- :class:`AdaLNEmbedder` — sample-level conditioning ``(B, D_cond)`` fed to the
  DiT's AdaLN (diffusion timestep, lat/lon, solar, ...).
- :class:`FrameEmbedder` — per-frame conditioning ``(B, T, D)`` added to tokens
  along the time axis.

Each wrapper dispatches metadata-dict keys to its component embedders via their
``.keys`` attribute and concatenates + projects the results.
"""

from __future__ import annotations

import math
import re
from typing import cast

import numpy as np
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
# Lat/Lon embedder
# ---------------------------------------------------------------------------


class LatLonEmbedder(nn.Module):
    """Embed (lat, lon) by projecting onto the unit sphere then through an MLP.

    The Cartesian projection removes the date-line discontinuity and pole
    singularity that plague raw degree inputs.
    """

    def __init__(self, dim: int, keys) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.dim = dim
        self.keys = keys

    def forward(self, lats: torch.Tensor, lons: torch.Tensor):
        phi = lats * (math.pi / 180.0)
        lam = lons * (math.pi / 180.0)
        x = torch.cos(phi) * torch.cos(lam)
        y = torch.cos(phi) * torch.sin(lam)
        z = torch.sin(phi)
        return self.mlp(torch.stack([x, y, z], dim=-1))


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


"""Positional embeddings for EarthDiT (collapsed into a single module).

Three families, selected by ``pos_embed_type`` on :class:`~earth_dit.earthdit.earthdit.EarthDiT`:

- ``alibi_phys`` / ``alibi`` — additive attention bias from pairwise physical
  (or token-index) distances, via :class:`Alibi`.
- RoPE modes — rotary position embeddings; freqs precomputed by
  :func:`compute_rope_cos_sin_2d`, :func:`compute_rope_cos_sin_1d`, and the
  scale-aware ``*_phys`` helpers.
- ``sincos`` — fixed 3D sinusoidal table added to tokens, via
  :func:`get_3d_sincos_pos_embed`.
"""

# ---------------------------------------------------------------------------
# RoPE helpers
# ---------------------------------------------------------------------------


def rotate_half(x: Tensor) -> Tensor:
    """Rotate the last dim in interleaved (d, 2) pairs: (x1, x2) -> (-x2, x1)."""
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


def compute_rope_cos_sin_2d(coords_yx: Tensor, dim_head: int, theta: float = 10000.0) -> tuple[Tensor, Tensor]:
    """2D spatial RoPE cos/sin from ``(N, 2)`` ``(y, x)`` coordinates.

    Returns ``(1, 1, N, dim_head)`` tensors broadcastable over ``(B, H, N, D)``.
    Half the head dim encodes ``y``, the other half ``x``.
    """
    base_freqs = 1.0 / (
        theta ** (torch.arange(0, dim_head, 2, device=coords_yx.device)[: dim_head // 4].float() / (dim_head // 2))
    )
    pos_y, pos_x = coords_yx[:, 0], coords_yx[:, 1]
    freqs_y = torch.outer(pos_y, base_freqs)
    freqs_x = torch.outer(pos_x, base_freqs)
    emb = torch.cat([freqs_y, freqs_x], dim=-1)
    emb = emb.repeat_interleave(2, dim=-1)
    return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)


def compute_rope_cos_sin_1d(positions: Tensor, dim_head: int, theta: float = 10000.0) -> tuple[Tensor, Tensor]:
    """1D RoPE cos/sin from ``(N,)`` positions (used for the temporal axis).

    Returns ``(1, 1, N, dim_head)`` tensors broadcastable over ``(B, H, N, D)``.
    """
    half = dim_head // 2
    freqs = 1.0 / (theta ** (torch.arange(0, dim_head, 2, device=positions.device)[:half].float() / dim_head))
    emb = torch.outer(positions, freqs)
    emb = emb.repeat_interleave(2, dim=-1)
    return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# Scale-aware ("physical") RoPE — the RoPE analog of Phys-ALiBi
# ---------------------------------------------------------------------------
# The plain RoPE helpers above feed physical coords into a hardcoded theta=10000.
# Because RoPE encodes RELATIVE position (relative phase = inv_freq * (p_q - p_k)),
# feeding *shared physical coords* into a *shared spectrum* is already cross-stream
# consistent: the same physical separation yields the same relative rotation for any
# stream, regardless of grid resolution (the MuViT / CRPA "one attention, one scale"
# property). What these "_phys" helpers add is **scale calibration** of the wavelength
# ladder to the physical field — the RoPE analog of Phys-ALiBi's ``coord_scale`` (which
# calibrates the per-head slope ladder). Two calibration modes:
#   - "fixed":  textbook theta ladder, with coords divided by a reference token-stride
#               (``coord_scale``) so the fixed band lands in the useful range. Conservative;
#               reduces exactly to the plain helpers when coord_scale==1.
#   - "banded": a geometric WAVELENGTH ladder spanning [lam_min, lam_max] physical units
#               (lam_min ~ 2*finest token spacing = Nyquist; lam_max ~ 2*max field extent,
#               so the lowest freq turns <= half a cycle across the field -> no wraparound).
# NB: there is deliberately NO per-token Nyquist anti-aliasing mask — masking q/k per
# token breaks RoPE's relative-position guarantee for cross-resolution (fine<->coarse)
# pairs and fights qk-norm. See the plan/design notes.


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

    ``mode="fixed"``: ``inv_freq_i = theta**(-i/n_pairs) / coord_scale`` — matches the
    plain helpers (which use ``coord_scale=1``) but lets a reference stride rescale the
    band. ``mode="banded"``: ``inv_freq_i = 2*pi / lam_i`` on a geometric wavelength
    ladder ``lam_i = lam_min * (lam_max/lam_min)**(i/(n_pairs-1))``.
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
    """Per-axis head-dim split ``(d_t, d_y, d_x)`` for joint 3D RoPE, ~3:3:2 (y:x:t)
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

    Returns ``(1, 1, N, dim_head)`` cos/sin. Half the head dim encodes ``y``, half
    ``x``. With ``mode="fixed", coord_scale=1`` this equals :func:`compute_rope_cos_sin_2d`.
    """
    n = dim_head // 4  # frequency pairs per spatial axis
    invf = _rope_inv_freq(
        n, mode=mode, theta=theta, coord_scale=coord_scale, lam_min=lam_min, lam_max=lam_max, device=coords_yx.device
    )
    pos_y, pos_x = coords_yx[:, 0].float(), coords_yx[:, 1].float()
    phase = torch.cat([torch.outer(pos_y, invf), torch.outer(pos_x, invf)], dim=-1)  # (N, dim_head//2)
    cos, sin = _rope_cos_sin_from_phase(phase)
    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


def compute_rope_cos_sin_1d_phys(
    positions: Tensor,
    dim_head: int,
    *,
    mode: str = "fixed",
    theta: float = 10000.0,
    coord_scale: float = 1.0,
    lam_min: float = 2.0,
    lam_max: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Scale-aware 1D RoPE (temporal axis) from ``(N,)`` physical positions."""
    n = dim_head // 2
    invf = _rope_inv_freq(
        n, mode=mode, theta=theta, coord_scale=coord_scale, lam_min=lam_min, lam_max=lam_max, device=positions.device
    )
    phase = torch.outer(positions.float(), invf)  # (N, dim_head//2)
    cos, sin = _rope_cos_sin_from_phase(phase)
    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


def compute_rope_cos_sin_3d_phys(
    coords_tyx: Tensor,
    dim_head: int,
    dims_tyx: tuple[int, int, int],
    *,
    mode: str = "fixed",
    theta: float = 10000.0,
    coord_scale: float = 1.0,
    lam_min: float = 2.0,
    lam_max: float | None = None,
    time_to_space: float = 1.0,
    static_mask: Tensor | None = None,
    t_center: float = 0.0,
    temporal_mode: str = "phys",
    regular_time_positions: Tensor | None = None,
    regular_t_center: float | None = None,
    static_temporal: str = "centre",
) -> tuple[Tensor, Tensor]:
    """True joint 3D RoPE from ``(N, 3)`` physical ``[t, y, x]`` coords.

    Head dim is split per axis by ``dims_tyx=(d_t, d_y, d_x)`` (each even, sum
    ``dim_head``). The two SPATIAL axes always use the scale-aware band. The TEMPORAL
    sub-block follows ``temporal_mode``:
      * ``"phys"`` (default): scale-aware — the time coord is scaled by ``time_to_space``
        into spatial units (advection coupling, reusing the Phys-ALiBi convention) and
        shares the spatial band, so space and time live in one metric.
      * ``"regular"``: plain RoPE on the time axis — a fixed-``theta`` ladder applied to
        post-pooling temporal token indices (when ``regular_time_positions`` is supplied),
        decoupled from the spatial scale (no ``time_to_space``, no ``coord_scale``, no
        banding). Use this for 2D-phys space + ordinary 1D time.
      * ``"none"``: no temporal phase (identity on the ``d_t`` dims) — temporally neutral.
    Static (T=1) tokens flagged in ``static_mask`` are pinned to ``t_center`` (a
    coordinate choice that keeps full RoPE relativity), so a static field sits at the
    temporal centre rather than encoding a spurious frame index. Returns
    ``(1, 1, N, dim_head)`` cos/sin.
    """
    d_t, d_y, d_x = dims_tyx
    assert d_t + d_y + d_x == dim_head, f"dims_tyx {dims_tyx} must sum to dim_head {dim_head}"
    assert d_t % 2 == 0 and d_y % 2 == 0 and d_x % 2 == 0, f"dims_tyx {dims_tyx} entries must be even"
    dev = coords_tyx.device
    t = coords_tyx[:, 0].float().clone()
    if temporal_mode == "regular" and regular_time_positions is not None:
        t = regular_time_positions.to(dev).float().clone()
    if static_mask is not None and temporal_mode != "none":
        center = t_center if temporal_mode != "regular" or regular_t_center is None else regular_t_center
        t = torch.where(static_mask.to(dev), torch.full_like(t, float(center)), t)
    pos_y, pos_x = coords_tyx[:, 1].float(), coords_tyx[:, 2].float()

    def inv_freq(pairs: int) -> Tensor:
        return _rope_inv_freq(
            pairs, mode=mode, theta=theta, coord_scale=coord_scale, lam_min=lam_min, lam_max=lam_max, device=dev
        )

    invf_y = inv_freq(d_y // 2)
    invf_x = inv_freq(d_x // 2)
    if temporal_mode == "none":
        phase_t = torch.zeros(t.shape[0], d_t // 2, device=dev)
    elif temporal_mode == "regular":
        invf_t = _rope_inv_freq(d_t // 2, mode="fixed", theta=theta, coord_scale=1.0, device=dev)
        phase_t = torch.outer(t, invf_t)  # plain RoPE on physical time, decoupled from space
    elif temporal_mode == "phys":
        invf_t = inv_freq(d_t // 2)
        phase_t = torch.outer(t * float(time_to_space), invf_t)
    else:
        raise ValueError(f"Unknown temporal_mode '{temporal_mode}' (expected phys|regular|none)")
    phase = torch.cat([phase_t, torch.outer(pos_y, invf_y), torch.outer(pos_x, invf_x)], dim=-1)
    cos, sin = _rope_cos_sin_from_phase(phase)
    if static_temporal == "none" and static_mask is not None and temporal_mode != "none":
        # temporally NEUTRAL static tokens: zero cos AND sin on the d_t sub-block so the rotated
        # q and k of a static token are 0 there — no temporal term in any dot product they enter
        # (RoPE cannot zero a PAIRWISE distance the way ALiBi does; a zero phase is still a position)
        sm = static_mask.to(dev)
        cos = cos.clone()
        sin = sin.clone()
        cos[sm, :d_t] = 0.0
        sin[sm, :d_t] = 0.0
    elif static_temporal not in ("centre", "center", "none"):
        raise ValueError(f"static_temporal must be centre|none, got {static_temporal!r}")
    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# ALiBi — physical / index-based pairwise-distance bias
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
    ``centre`` = ``(n-1)/2`` (the historical centre alignment, fractional for even n); ``last`` /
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
    ``centre`` is the historical centre alignment (bit-for-bit), ``last``/``first``/``<int>``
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


def get_slopes(n: int) -> list[float]:
    """ALiBi per-head slopes (Press et al.), supporting non-power-of-2 ``n``."""

    def get_slopes_power_of_2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * ratio**i for i in range(n)]

    if math.log2(n).is_integer():
        return get_slopes_power_of_2(n)
    closest_power_of_2 = 2 ** math.floor(math.log2(n))
    return (
        get_slopes_power_of_2(closest_power_of_2) + get_slopes(2 * closest_power_of_2)[0::2][: n - closest_power_of_2]
    )


class Alibi:
    """Dense ALiBi bias from pairwise distances between token coordinates.

    With ``physical=True`` (``alibi_phys``) token coordinates use each stream's
    physical resolution; with ``physical=False`` (plain ``alibi``) they use unit
    resolution, i.e. raw token indices.

    ``coord_scale`` is a single global divisor applied to every distance before the
    per-head slopes. It does not change relative geometry (so cross-stream physics
    is preserved) — it only sets the absolute scale the slopes see, so the Press
    schedule spans local→global across the field rather than saturating. ``coord``s
    divided by the primary stream's token extent recover textbook index-ALiBi on
    the primary grid. ``time_to_space`` multiplies the temporal axis to convert a
    temporal gap into spatial units (advection coupling). Both are set by EarthDiT
    from ``alibi_norm`` / ``alibi_advection_ms``.
    """

    def __init__(self, num_heads: int, physical: bool = True, coord_scale: float = 1.0, time_to_space: float = 1.0):
        self.num_heads = num_heads
        self.physical = physical
        self.coord_scale = float(coord_scale)
        self.time_to_space = float(time_to_space)
        self.slopes = torch.tensor(get_slopes(num_heads), dtype=torch.float32).view(num_heads, 1, 1)
        self._primary_thw = None
        self._primary_res = None

    def _res_for(self, patch_size, resolution):
        return res(patch_size, resolution) if self.physical else res(patch_size, (1, 1, 1))

    def get_physical_alibi_bias(self, q_coords: Tensor, k_coords: Tensor) -> Tensor:
        """``(1, H, N_q, N_k)`` bias = ``-slope * ||q - k||_2 / coord_scale``."""
        dists = torch.cdist(q_coords, k_coords, p=2) / self.coord_scale
        slopes = self.slopes.to(dists.device)
        return dists.unsqueeze(0).unsqueeze(0) * slopes * -1

    def get_physical_alibi_bias_static_aware(
        self, q_coords: Tensor, k_coords: Tensor, q_static: Tensor, k_static: Tensor
    ) -> Tensor:
        """``(1, H, N_q, N_k)`` ALiBi bias from 3D coords ``[t, y, x]``, temporally
        neutral for static streams.

        Spatial distance ``sqrt(dy^2 + dx^2)`` always contributes; the temporal
        distance ``|dt|`` (scaled by ``time_to_space`` into spatial units) is zeroed
        for any pair where either token belongs to a static (time-invariant) stream,
        so static tokens are equidistant in time from every frame. The combined
        distance is divided by ``coord_scale``. Works for both square self-attention
        (pass the same coords/flags twice) and rectangular cross-attention
        (q = noise, k = cond). With no static tokens this equals the plain L2 bias.
        """
        q = q_coords.float()
        k = k_coords.float()
        spatial = torch.cdist(q[:, 1:], k[:, 1:], p=2)  # sqrt(dy^2+dx^2)
        temporal = torch.cdist(q[:, :1], k[:, :1], p=2) * self.time_to_space  # |dt| -> spatial units
        static_pair = q_static[:, None] | k_static[None, :]
        temporal = temporal.masked_fill(static_pair, 0.0)
        dists = torch.sqrt(spatial.pow(2) + temporal.pow(2)) / self.coord_scale
        slopes = self.slopes.to(dists.device)
        return dists.unsqueeze(0).unsqueeze(0) * slopes * -1

    def generate_primary_coords(self, img_size, patch_size, resolution) -> Tensor:
        self._primary_thw = thw(img_size, patch_size)
        self._primary_res = self._res_for(patch_size, resolution)
        return generate_coords_thw(self._primary_thw, self._primary_res)

    def generate_secondary_coords(self, img_size, patch_size, resolution) -> Tensor:
        secondary_thw = thw(img_size, patch_size)
        secondary_res = self._res_for(patch_size, resolution)
        return generate_coords_center_aligned_thw(secondary_thw, secondary_res, self._primary_thw, self._primary_res)


# ---------------------------------------------------------------------------
# Sinusoidal (sincos) position embeddings
# ---------------------------------------------------------------------------
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos) -> np.ndarray:
    """``(M, embed_dim)`` 1D sin/cos embedding for positions ``pos`` (size M)."""
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega

    pos = np.asarray(pos).reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_3d_sincos_pos_embed(embed_dim: int, grid_t: int, grid_h: int, grid_w: int) -> np.ndarray:
    """``(grid_t*grid_h*grid_w, embed_dim)`` 3D sincos table.

    Fewer dims allocated to time, the rest split across (h, w); each kept even.
    """
    assert embed_dim % 2 == 0, "embed_dim must be even for 3D sincos"

    t_dim = max(2, (embed_dim // 8) // 2 * 2)
    remaining = embed_dim - t_dim
    h_dim = (remaining // 2) // 2 * 2
    w_dim = remaining - h_dim
    if h_dim < 2:
        h_dim = 2
        w_dim = embed_dim - t_dim - h_dim
    if w_dim % 2 != 0:
        w_dim -= 1
        h_dim += 1
        if h_dim % 2 != 0:
            h_dim -= 1
            w_dim += 1
    assert t_dim % 2 == 0 and h_dim % 2 == 0 and w_dim % 2 == 0
    assert t_dim + h_dim + w_dim == embed_dim

    grid_t_vals = np.arange(grid_t, dtype=np.float32)
    grid_h_vals = np.arange(grid_h, dtype=np.float32)
    grid_w_vals = np.arange(grid_w, dtype=np.float32)

    grids = np.meshgrid(grid_t_vals, grid_h_vals, grid_w_vals, indexing="ij")
    grid = np.stack(grids, axis=0).reshape([3, 1, grid_t, grid_h, grid_w])

    emb_t = get_1d_sincos_pos_embed_from_grid(t_dim, grid[0])
    emb_h = get_1d_sincos_pos_embed_from_grid(h_dim, grid[1])
    emb_w = get_1d_sincos_pos_embed_from_grid(w_dim, grid[2])
    return np.concatenate([emb_t, emb_h, emb_w], axis=1)
