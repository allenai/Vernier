"""Bicubic noise lattices on globally anchored spatial grids.

Level L has L cells across the reference training footprint, independently of
the requested domain size. Level 1 is the existing global FGN latent, handled
by FGNEarthDiT. The spatial lattices extend beyond crop edges rather than
clamping/interpolating each tile independently.

Only the static bicubic pyramid remains: the atrous kind and weather-adaptive
mixing were removed (owner 2026-11-19). Saved configs still carry their key
names, so the static values parse and the removed values fail loudly.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .member_dropout import _mix32

_REMOVED = "was removed (owner 2026-11-19); only the static bicubic pyramid remains"


@dataclass(frozen=True)
class PyramidConfig:
    enabled: bool = False
    levels: tuple[int, ...] = (1, 2, 4, 8, 16)
    reference_grid: tuple[int, int] = (18, 18)

    @classmethod
    def parse(cls, value: Mapping[str, Any] | None) -> PyramidConfig:
        cfg = dict(value or {})
        # Saved cfg.yaml files record these keys. Only their static values remain valid;
        # a run trained with a removed variant fails here instead of silently changing.
        kind = cfg.pop("kind", "bicubic")
        if kind == "atrous":
            raise ValueError(f"fgn.pyramid.kind=atrous {_REMOVED}")
        if kind != "bicubic":
            raise ValueError(f"fgn.pyramid.kind must be bicubic, got {kind!r}")
        mixing = cfg.pop("mixing", "static")
        if mixing == "weather_adaptive":
            raise ValueError(f"fgn.pyramid.mixing=weather_adaptive {_REMOVED}")
        if mixing != "static":
            raise ValueError(f"fgn.pyramid.mixing must be static, got {mixing!r}")
        # Atrous-only settings never affected the bicubic pyramid.
        cfg.pop("atrous_octaves", None)
        cfg.pop("atrous_include_coarse", None)
        # Historical tanh checkpoints sometimes recorded this redundant option.
        # Never reinterpret a trained softplus/linear checkpoint as bounded tanh.
        if cfg.pop("gain_activation", "bounded_tanh") != "bounded_tanh":
            raise ValueError(
                "Only bounded_tanh pyramid gains are supported; use the original source for legacy activations"
            )
        if unknown := set(cfg) - {"enabled", "levels", "reference_grid"}:
            raise ValueError(f"Unknown fgn.pyramid settings: {sorted(unknown)}")
        for name in ("levels", "reference_grid"):
            if name in cfg:
                if isinstance(cfg[name], (str, int, float, bool)) or cfg[name] is None:
                    raise ValueError(f"fgn.pyramid.{name} must be a list of positive integers")
                cfg[name] = tuple(cfg[name])
        result = cls(**cfg)
        if not isinstance(result.enabled, bool):
            raise ValueError("fgn.pyramid.enabled must be a boolean")
        for name in ("levels", "reference_grid"):
            vals = getattr(result, name)
            if not vals or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in vals):
                raise ValueError(f"fgn.pyramid.{name} must contain positive integers")
        if any(a >= b for a, b in zip(result.levels, result.levels[1:])):
            raise ValueError("fgn.pyramid.levels must be strictly increasing")
        if len(result.reference_grid) != 2:
            raise ValueError("fgn.pyramid.reference_grid must be [height, width] in tokens")
        return result

    @property
    def spatial_levels(self) -> tuple[int, ...]:
        return tuple(level for level in self.levels if level != 1)

    @property
    def field_count(self) -> int:
        return len(self.spatial_levels)

    @property
    def global_enabled(self) -> bool:
        return not self.enabled or 1 in self.levels

    def validate_mode(self, fgn: Mapping[str, Any], noise_enabled: bool) -> None:
        if self.enabled and (
            not noise_enabled
            or fgn.get("mode", "spatial") not in ("spatial", "fgn")
            or fgn.get("pert", "backbone") != "backbone"
        ):
            raise ValueError("fgn.pyramid requires noise_enabled=true, mode=spatial|fgn and pert=backbone")
        if not self.global_enabled and fgn.get("global_adaln_inputs"):
            raise ValueError("fgn.pyramid without global noise requires empty global_adaln_inputs")


@dataclass(frozen=True)
class PyramidContext:
    """Per-member/sample seeds and integer token origins on a shared lattice.

    Origins are (B,2), in (y,x) order; None means the reference crop at (0,0).
    Domain inference must supply globally registered origins and reuse sample
    identity for the same forecast/time across all overlapping requests.
    """

    seeds: Tensor  # (K,B), int64
    origins: Tensor | None = None

    def member_block(self, start: int, count: int) -> PyramidContext:
        if count < 1 or start < 0 or start + count > self.seeds.shape[0]:
            raise ValueError("pyramid member block is outside the supplied members")
        return replace(self, seeds=self.seeds[start : start + count])


def indexed_pyramid_context(indices, seed: int, members: int, device, *, member_offset: int = 0, origins=None):
    """Small seed tensors, independent of the global RNG, K, batch order and rank."""
    if members < 1 or member_offset < 0:
        raise ValueError("members must be positive and member_offset nonnegative")
    ids = torch.as_tensor(indices).cpu().reshape(-1).tolist()

    def key(sample, member):
        data = f"fgn-pyramid:{int(seed)}:{int(sample)}:{member}".encode()
        return int.from_bytes(hashlib.blake2b(data, digest_size=4).digest(), "little")

    seeds = [[key(i, m + member_offset) for i in ids] for m in range(members)]
    return PyramidContext(
        torch.tensor(seeds, dtype=torch.int64, device=device),
        None if origins is None else torch.as_tensor(origins, device=device),
    )


def model_pyramid_context(model, indices, seed: int, members: int, device) -> PyramidContext | None:
    """Training/evaluation adapter: legacy and deterministic models consume no RNG."""
    if indices is None or getattr(model, "noise_pyramid", None) is None or getattr(model, "fgn_deterministic", False):
        return None
    return indexed_pyramid_context(indices, seed, members, device)


def _cubic_weights(frac: Tensor) -> tuple[Tensor, ...]:
    # Keys cubic convolution, alpha=-0.75, as in PyTorch bicubic interpolation.
    def near(x):
        return ((1.25 * x - 2.25) * x) * x + 1

    def far(x):
        return ((-0.75 * x + 3.75) * x - 6) * x + 3

    return far(frac + 1), near(frac), near(1 - frac), far(2 - frac)


def _axis(origin: Tensor, size: int, level: int, reference: int):
    # Integer arithmetic keeps the interpolation phase identical in overlaps,
    # even for negative origins and domains of different sizes. Pixel centres
    # follow align_corners=False: (token + 0.5) * level/reference - 0.5.
    num = (2 * (origin[:, None] + torch.arange(size, device=origin.device)) + 1) * level - reference
    base = torch.div(num, 2 * reference, rounding_mode="floor")
    frac = (num % (2 * reference)).float() / (2 * reference)
    first = base[:, 0] - 1
    extent = math.ceil((size - 1) * level / reference) + 4
    lattice = first[:, None] + torch.arange(extent, device=origin.device)
    return lattice, base - first[:, None], _cubic_weights(frac)


def bicubic_noise_level(context: PyramidContext, level: int, rank: int, shape: tuple[int, int], reference_grid):
    """Return (K,B,rank,H,W), with no level/sample/channel variance normalization.

    Gaussian lattice values use a keyed counter hash followed by Box-Muller.
    Hash coordinates separately (not a flattened image index) so neither crop
    width nor batch layout affects the noise. Coarse cells are generated with
    the full four-tap interpolation support, including outside the crop.
    """
    seeds = context.seeds
    if seeds.ndim != 2 or seeds.dtype != torch.int64:
        raise ValueError("pyramid seeds must have shape (K,B) and dtype int64")
    k, b = seeds.shape
    origins = context.origins
    if origins is None:
        origins = torch.zeros(b, 2, device=seeds.device, dtype=torch.int64)
    if origins.shape != (b, 2) or origins.dtype != torch.int64:
        raise ValueError("pyramid origins must have shape (B,2) and dtype int64")
    origins = origins.to(seeds.device)
    h, w = shape
    ys, yi, wy = _axis(origins[:, 0], h, level, reference_grid[0])
    xs, xi, wx = _axis(origins[:, 1], w, level, reference_grid[1])
    channels = torch.arange(rank, device=seeds.device, dtype=torch.int64)
    keys = _mix32(seeds ^ _mix32(torch.tensor(level, device=seeds.device, dtype=torch.int64)))
    keys = _mix32(keys[:, :, None, None, None] ^ channels[None, None, :, None, None])
    keys = _mix32(keys ^ (ys[None, :, None, :, None] & 0xFFFFFFFF))
    keys = _mix32(keys ^ (xs[None, :, None, None, :] & 0xFFFFFFFF))
    u = (_mix32(keys ^ 0xA511E9B3).float() + 0.5) / 2**32
    v = (_mix32(keys ^ 0x63D83595).float() + 0.5) / 2**32
    white = torch.sqrt(-2 * torch.log(u)) * torch.cos(2 * math.pi * v)
    # Separable cubic interpolation; fixed reduction order also makes the
    # overlapping samples independent of the shape of the requested domain.
    rows = torch.zeros(k, b, rank, h, xs.shape[1], device=seeds.device)
    for j, weight in enumerate(wy):
        idx = (yi + j - 1)[None, :, None, :, None].expand_as(rows)
        rows = rows + white.gather(-2, idx) * weight[None, :, None, :, None]
    out = torch.zeros(k, b, rank, h, w, device=seeds.device)
    for j, weight in enumerate(wx):
        idx = (xi + j - 1)[None, :, None, None, :].expand_as(out)
        out = out + rows.gather(-1, idx) * weight[None, :, None, None, :]
    return out


class NoisePyramid(nn.Module):
    """Learn one pointwise combination of the interpolated spatial levels.

    The global (1x1) projection remains owned by FGNEarthDiT. Only this added
    projection starts at zero; creating it does not advance initialization RNG.
    """

    def __init__(self, config: PyramidConfig, rank: int, dim: int):
        super().__init__()
        self.config, self.rank = config, rank
        self.weight = nn.Parameter(torch.zeros(dim, rank * config.field_count))

    def sample(self, reference: Tensor, shape, members: int, context: PyramidContext | None, *, deterministic=False):
        """Return the raw low-rank fields, (K,B,H*W,levels*rank), before the projection."""
        b = reference.shape[0]
        if deterministic:
            noise = reference.new_zeros(members, b, shape[0] * shape[1], self.weight.shape[1])
        else:
            if context is None:
                context = PyramidContext(torch.randint(0, 2**32, (members, b), device=reference.device))
            if context.seeds.shape != (members, b):
                raise ValueError("pyramid seeds must match the requested (K,B) layout")
            context = replace(context, seeds=context.seeds.to(reference.device))
            with torch.autocast(device_type=reference.device.type, enabled=False):
                levels = [
                    bicubic_noise_level(context, level, self.rank, shape, self.config.reference_grid)
                    for level in self.config.spatial_levels
                ]
            noise = torch.cat(levels, dim=2).flatten(-2).transpose(-2, -1).to(reference.dtype)
        return noise

    def forward(self, reference: Tensor, shape, members: int, context: PyramidContext | None, *, deterministic=False):
        return F.linear(self.sample(reference, shape, members, context, deterministic=deterministic), self.weight)
