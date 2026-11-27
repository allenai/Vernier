"""Pluggable station → grid-cell assignment strategies.

`StationDataset` in dense mode calls an `ObservationOperator.assign(...)` to
turn N station coordinates into per-station (cell_iy, cell_ix, weights)
contributions, then scatters station values onto a `(V, T, ny, nx)`
raster. Nearest-grid-cell is the default; bilinear / area-weighted slot
in by implementing the same `assign` signature.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from pyproj import CRS

if TYPE_CHECKING:
    from .grid_lattice import Lattice


@dataclass(frozen=True)
class GridSpec:
    """Regular grid defined by an origin (left/bottom edge), step, and shape.

    Cell `(iy, ix)` covers `[origin_x + ix*dx, origin_x + (ix+1)*dx) ×
    [origin_y + iy*dy, origin_y + (iy+1)*dy)`. Coordinates are in `crs`
    units (metres for projected CRSes).
    """

    origin_x: float
    origin_y: float
    dx: float
    dy: float
    nx: int
    ny: int
    crs: CRS

    @classmethod
    def from_query(
        cls,
        x: slice,
        y: slice,
        res_m: float,
        crs: CRS,
    ) -> GridSpec:
        """Build a grid that tiles the bbox `[x.start, x.stop] × [y.start, y.stop]`
        at `res_m` resolution. Slice endpoints are taken as the bbox; the
        slice `step` is ignored (resolution comes from `res_m`)."""
        x0, x1 = float(min(x.start, x.stop)), float(max(x.start, x.stop))
        y0, y1 = float(min(y.start, y.stop)), float(max(y.start, y.stop))
        nx = max(1, int(np.ceil((x1 - x0) / res_m)))
        ny = max(1, int(np.ceil((y1 - y0) / res_m)))
        return cls(origin_x=x0, origin_y=y0, dx=float(res_m), dy=float(res_m), nx=nx, ny=ny, crs=crs)

    @classmethod
    def on_lattice(cls, x: slice, y: slice, lattice: Lattice, crs: CRS) -> GridSpec:
        """The grid tiling a LATTICE-SNAPPED bbox (:meth:`Lattice.snap_query`): origin on a lattice
        edge and a whole number of ``lattice.res`` cells, so every pixel centre is a lattice centre
        (``grid_registration: lattice``). The station → pixel assignment still uses each station's
        TRUE position (``NearestGridCellOperator``), so a station lands in the pixel that contains
        it. Raises :class:`GridRegistrationError` on an unsnapped bbox."""
        from .grid_lattice import GridRegistrationError

        res = float(lattice.res)
        bounds: dict[str, tuple[float, int]] = {}
        for axis, s in (("x", x), ("y", y)):
            lo, hi = float(min(s.start, s.stop)), float(max(s.start, s.stop))
            n = (hi - lo) / res
            off = float(lattice.edge_residual(lo, axis))
            if abs(off) > 1e-3 or abs(n - round(n)) > 1e-6 or round(n) < 1:
                raise GridRegistrationError(
                    f"GridSpec.on_lattice: {axis} bbox [{lo:.3f}, {hi:.3f}] is not lattice-aligned "
                    f"(edge offset {off:+.4f} m, {n:.6f} cells) — snap the query first"
                )
            bounds[axis] = (lo, int(round(n)))
        (x0, nx), (y0, ny) = bounds["x"], bounds["y"]
        return cls(origin_x=x0, origin_y=y0, dx=res, dy=res, nx=nx, ny=ny, crs=crs)

    def pixel_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """``(x, y)`` ascending pixel-centre coordinates (row 0 = south)."""
        xs = self.origin_x + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.dx
        ys = self.origin_y + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy
        return xs, ys


class ObservationOperator(abc.ABC):
    """Maps station coordinates (already in the grid's CRS) onto cells."""

    @abc.abstractmethod
    def assign(
        self,
        coords_proj: np.ndarray,
        grid: GridSpec,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(cell_iy, cell_ix, weights)`, each of shape `(N, K)`.

        K is the number of cells each station contributes to: 1 for
        nearest, 4 for bilinear, arbitrary for area-weighted. Weights
        must sum to 1 along axis=1. Stations whose coordinates fall
        outside the grid extent should be clipped to the boundary
        (caller has already filtered to the dataset's bbox).
        """


class NearestGridCellOperator(ObservationOperator):
    """Each station contributes to exactly one cell — the one its
    coordinates fall in (or the nearest boundary cell if it sits on
    the grid edge)."""

    def assign(
        self,
        coords_proj: np.ndarray,
        grid: GridSpec,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(coords_proj, dtype=np.float64).reshape(-1, 2)
        ix = np.floor((arr[:, 0] - grid.origin_x) / grid.dx).astype(np.int64)
        iy = np.floor((arr[:, 1] - grid.origin_y) / grid.dy).astype(np.int64)
        np.clip(ix, 0, grid.nx - 1, out=ix)
        np.clip(iy, 0, grid.ny - 1, out=iy)
        n = arr.shape[0]
        return iy.reshape(n, 1), ix.reshape(n, 1), np.ones((n, 1), dtype=np.float32)


def densify_stations(
    coords_proj: np.ndarray,
    values: torch.Tensor,
    mask: torch.Tensor,
    grid: GridSpec,
    operator: ObservationOperator,
    aggregation: str = "mean",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter ``(N, T, V)`` station values onto a ``(V, T, ny, nx)`` grid via
    ``operator``. Returns ``(data, out_mask)``; ``out_mask[v,t,iy,ix]`` is True
    iff at least one station with valid data contributed to that cell — this is
    the observation-operator mask the FM loss is supervised on.

    Shared by ``StationDataset._densify`` (real stations) and the dummy-stations
    loader, so both go through the identical operator + scatter path.
    """
    v = values.shape[-1]
    t = values.shape[1]
    iy, ix, w = operator.assign(coords_proj, grid)  # (N, K) each
    accum = np.zeros((v, t, grid.ny, grid.nx), dtype=np.float64)
    wsum = np.zeros((v, t, grid.ny, grid.nx), dtype=np.float64)
    vals_np = values.numpy()
    mask_np = mask.numpy()
    n_stations, K = iy.shape
    for kk in range(K):
        wk = w[:, kk].astype(np.float64)
        iyk = iy[:, kk]
        ixk = ix[:, kk]
        for si in range(n_stations):
            wi = wk[si]
            if wi <= 0:
                continue
            yi, xi = int(iyk[si]), int(ixk[si])
            contrib = vals_np[si].T  # (V, T)
            m = mask_np[si].T  # (V, T)
            accum[:, :, yi, xi] += np.where(m, contrib * wi, 0.0)
            wsum[:, :, yi, xi] += np.where(m, wi, 0.0)

    if aggregation == "mean":
        with np.errstate(invalid="ignore", divide="ignore"):
            data = np.where(wsum > 0, accum / wsum, 0.0)
    else:  # sum
        data = accum
    return torch.from_numpy(data.astype(np.float32)), torch.from_numpy(wsum > 0)


# =============================================================================
# Forward operators H applied to the MODEL PREDICTION (not the data): the loss is
# ``|| H(prediction) − observation ||`` in observation space. Each H is its own
# class, selected by a single config key (`obs_operator`). Distinct from the
# station ``ObservationOperator`` above (which densifies sparse obs onto the grid
# at data-load time): these map a DENSE high-res prediction (B, C, T, H, W) down
# to the observation grid (B, C, T, oh, ow) at LOSS time, and must be
# differentiable so the gradient flows back to the prediction.
# =============================================================================


class ForwardOperator(abc.ABC):
    """H: dense prediction ``(B, C, T, H, W)`` → observation grid
    ``(B, C, T, oh, ow)``. Differentiable (gradient flows to the prediction)."""

    @abc.abstractmethod
    def __call__(self, x: torch.Tensor, obs_hw: tuple[int, int]) -> torch.Tensor: ...


class IdentityOperator(ForwardOperator):
    """H = identity: the prediction is already on the observation grid
    (``out_px == obs_px``). Errors if the grids differ — pick a reducing operator."""

    def __call__(self, x: torch.Tensor, obs_hw: tuple[int, int]) -> torch.Tensor:
        if tuple(x.shape[-2:]) != tuple(obs_hw):
            raise ValueError(
                f"IdentityOperator: prediction grid {tuple(x.shape[-2:])} != observation grid {tuple(obs_hw)} "
                "— use a reducing operator (e.g. obs_operator=avgpool)."
            )
        return x


class AvgPoolOperator(ForwardOperator):
    """H = areal average pool (box low-pass + decimate): the physical 'coarse cell =
    areal mean' operator. Exact, conservative pooling when the prediction grid tiles
    the observation grid by an integer factor (``H % oh == 0``); else falls back to
    ``adaptive_avg_pool2d`` (unequal windows — pin ``out_px`` to a multiple of
    ``obs_px`` for an exact average). Linear ⇒ clean ``grad/k²`` backward."""

    def __call__(self, x: torch.Tensor, obs_hw: tuple[int, int]) -> torch.Tensor:
        b, c, t, h, w = x.shape
        oh, ow = int(obs_hw[0]), int(obs_hw[1])
        xf = x.reshape(b * c * t, 1, h, w)
        if h % oh == 0 and w % ow == 0:
            yf = F.avg_pool2d(xf, kernel_size=(h // oh, w // ow))
        else:
            yf = F.adaptive_avg_pool2d(xf, (oh, ow))
        return yf.reshape(b, c, t, oh, ow)


def random_mask_active(p_mask: float | None) -> bool:
    """Whether the random observation operator is active. Only ``0 < p_mask < 1``
    actually masks; ``p_mask >= 1`` is the disable sentinel ("ignore") and
    ``p_mask <= 0`` masks nothing — both leave the dense field intact."""
    return p_mask is not None and 0.0 < float(p_mask) < 1.0


def random_observation_mask(
    ref: torch.Tensor, p_mask: float, *, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Random per-pixel observation operator for a DENSE target: a binary keep
    mask the loss is supervised on. Each spatial cell is KEPT (observed) with
    probability ``1 - p_mask``, so ``p_mask`` is the average fraction of pixels
    MASKED OUT. The pattern is **channel-shared** (one ``(T,H,W)`` draw per
    sample) → shape ``(B, 1, T, H, W)``, broadcasting over ``ref`` 's channels.

    ``p_mask`` is expected in ``[0, 1)`` (gate with :func:`random_mask_active`,
    which treats ``>= 1`` as the disable sentinel). Returns ``float32`` 0/1 so it
    multiplies cleanly into the loss mask under autocast."""
    b, _c, t, h, w = ref.shape
    u = torch.rand((b, 1, t, h, w), device=ref.device, dtype=torch.float32, generator=generator)
    return (u >= float(p_mask)).to(torch.float32)


_FORWARD_OPERATORS: dict[str, type[ForwardOperator]] = {
    "identity": IdentityOperator,
    "avgpool": AvgPoolOperator,
}


def make_observation_operator(name: str) -> ForwardOperator:
    """Select the forward operator H by name — the single ``obs_operator`` config key."""
    try:
        return _FORWARD_OPERATORS[name]()
    except KeyError:
        raise ValueError(f"unknown obs_operator {name!r}; choose from {sorted(_FORWARD_OPERATORS)}") from None


__all__ = [
    "GridSpec",
    "ObservationOperator",
    "NearestGridCellOperator",
    "densify_stations",
    "ForwardOperator",
    "IdentityOperator",
    "AvgPoolOperator",
    "make_observation_operator",
    "random_mask_active",
    "random_observation_mask",
]
