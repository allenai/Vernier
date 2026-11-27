"""The canonical fine (100 m) lattice and the true HRRR cells (wiki/data/grid_registration.md).

Two grids, kept apart on purpose (option D of the PR #66 review, 2026-10-16):

* **HRRR 3 km cells** — cell ``(0, 0)`` is centred on the projection of the GRIB first grid
  point; its edges sit ``dx/2`` outside (``vernier/data/hrrr_grid.yaml`` ``extent.projected_m``,
  exact since 2026-10-14). HRRR is placed onto a sample by coordinates (``register_coarse``), so
  it never needs to nest in the fine lattice. The 3 km blocks of the derived stores
  (``z0_coarse``, ``lc_thermal_coarse``) are area-weighted means over these TRUE cells
  (:func:`hrrr_cell_mean`).
* **The fine lattice** — ``hrrr_grid.yaml`` ``fine_lattice``: edges at the PRE-2026-10-14 yaml
  corner (53.08 m west / 0.08 m north of the true HRRR corner) + ``100 * i``. Terrain, WindNinja
  and ECOSTRESS were all built on it, so anchoring here keeps the two most expensive stores
  (WindNinja 28 TB, ECOSTRESS 2 TB) bit-exact. Every fine store, the station target raster and
  each fine child's cut share its centres ``x_edge + 50 + 100 * i``. Its centres sit +46.92 /
  +0.08 m from the centres of the exact 100 m refinement of the HRRR grid (:meth:`Lattice.hrrr`).

Under ``grid_registration: lattice`` (a top-level run-config key; ABSENT = ``legacy`` so an
old run's saved cfg.yaml rescores unchanged) the loader:

* snaps each sample query so its bbox edges are lattice edges (:meth:`Lattice.snap_query`) —
  the target raster's pixel centres are then lattice centres, and every fine child's
  label ``.sel`` returns exactly the target's pixels (the slice bounds fall halfway
  between labels, so no inclusive-bound ambiguity);
* keeps the TRUE station positions for the station → pixel assignment, so each
  station lands in the pixel that contains it;
* checks every fine child's cut against the lattice (:func:`check_on_lattice`), after
  the child's per-store ``coord_offset_m`` label correction.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HRRR_GRID_YAML = Path(__file__).with_name("hrrr_grid.yaml")
HRRR_DX_M = 3000.0

GRID_REGISTRATION_MODES = ("legacy", "lattice")


class GridRegistrationError(RuntimeError):
    """A fine child's pixels are not the target raster's pixels. A configuration / store
    error, never a coverage miss: deliberately NOT an IndexError (the loader skips those)."""


@functools.lru_cache(maxsize=1)
def hrrr_grid_spec() -> dict:
    """``vernier/data/hrrr_grid.yaml`` (parsed once)."""
    import yaml

    with open(HRRR_GRID_YAML) as f:
        return yaml.safe_load(f)


def hrrr_corner() -> tuple[float, float]:
    """``(x, y)`` of the HRRR grid's SW cell EDGE (cell-0 centre − dx/2), LCC metres."""
    ext = hrrr_grid_spec()["extent"]["projected_m"]
    return float(ext["x_min"]), float(ext["y_min"])


def hrrr_cell0_centre() -> tuple[float, float]:
    """``(x, y)`` of HRRR cell ``(0, 0)``'s centre (the GRIB first grid point), LCC metres."""
    g = hrrr_grid_spec()
    x0, y0 = hrrr_corner()
    return x0 + float(g["resolution_m"]["dx"]) / 2.0, y0 + float(g["resolution_m"]["dy"]) / 2.0


def fine_lattice_edge() -> tuple[float, float]:
    """``(x, y)`` of a fine-lattice cell's SW corner (``hrrr_grid.yaml`` ``fine_lattice``), LCC metres."""
    fl = hrrr_grid_spec()["fine_lattice"]
    return float(fl["x_edge"]), float(fl["y_edge"])


def fine_lattice_res() -> float:
    return float(hrrr_grid_spec()["fine_lattice"]["res_m"])


def fine_extent() -> dict[str, float]:
    """The HRRR rectangle on the fine lattice: ``x_min``/``y_min`` = the fine-lattice corner, and the
    HRRR grid's ``nx * dx`` / ``ny * dy`` span. This is the pre-2026-10-14 ``extent.projected_m``,
    the grid every fine-store builder lays its pixels on."""
    g = hrrr_grid_spec()
    x0, y0 = fine_lattice_edge()
    return {
        "x_min": x0,
        "y_min": y0,
        "x_max": x0 + int(g["shape"]["nx"]) * float(g["resolution_m"]["dx"]),
        "y_max": y0 + int(g["shape"]["ny"]) * float(g["resolution_m"]["dy"]),
    }


def check_mode(mode: Any) -> str:
    m = str(mode).lower()
    if m not in GRID_REGISTRATION_MODES:
        raise ValueError(f"grid_registration must be one of {GRID_REGISTRATION_MODES}, got {mode!r}")
    return m


def cfg_grid_registration(cfg: Any) -> str:
    """The run's ``grid_registration`` from a (root) config; ABSENT → ``legacy``."""
    get = getattr(cfg, "get", None)
    return check_mode(get("grid_registration", "legacy") if get is not None else "legacy")


@dataclass(frozen=True)
class Lattice:
    """A square lattice of ``res``-metre cells; ``(x_edge, y_edge)`` is any cell's SW corner."""

    x_edge: float
    y_edge: float
    res: float

    @classmethod
    def fine(cls, res: float = 100.0) -> Lattice:
        """THE fine lattice (``hrrr_grid.yaml`` ``fine_lattice``): every fine store, the station raster and
        each fine child's cut sit on its centres under ``grid_registration: lattice``."""
        res = float(res)
        if abs(res - fine_lattice_res()) > 1e-9:
            raise ValueError(f"Lattice.fine: {res} m != the {fine_lattice_res():g} m fine lattice")
        x, y = fine_lattice_edge()
        return cls(x, y, res)

    @classmethod
    def hrrr(cls, res: float = 100.0) -> Lattice:
        """The exact ``res``-metre refinement of the HRRR grid (cell edges on the HRRR edges). Reference
        only: the fine stores are NOT on it (they sit on :meth:`fine`, +46.92 / +0.08 m off)."""
        res = float(res)
        ratio = HRRR_DX_M / res
        if res <= 0 or abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(f"Lattice.hrrr: {res} m does not refine the {HRRR_DX_M:.0f} m HRRR grid")
        x, y = hrrr_corner()
        return cls(x, y, res)

    def _edge(self, axis: str) -> float:
        return self.x_edge if axis == "x" else self.y_edge

    def centre_residual(self, v: Any, axis: str) -> np.ndarray:
        """Signed offset (m) of each coordinate in ``v`` from its nearest lattice CENTRE."""
        u = (np.asarray(v, dtype=np.float64) - self._edge(axis)) / self.res - 0.5
        return (u - np.round(u)) * self.res

    def edge_residual(self, v: Any, axis: str) -> np.ndarray:
        """Signed offset (m) of each coordinate in ``v`` from its nearest lattice EDGE."""
        u = (np.asarray(v, dtype=np.float64) - self._edge(axis)) / self.res
        return (u - np.round(u)) * self.res

    def centres_between(self, lo: float, hi: float, axis: str) -> np.ndarray:
        """Ascending lattice centres ``c`` with ``lo <= c <= hi``."""
        e = self._edge(axis)
        i0 = math.ceil((float(lo) - e) / self.res - 0.5 - 1e-9)
        i1 = math.floor((float(hi) - e) / self.res - 0.5 + 1e-9)
        return e + (np.arange(i0, i1 + 1, dtype=np.float64) + 0.5) * self.res

    def _snap_axis(self, s: slice, axis: str) -> slice:
        lo, hi = float(min(s.start, s.stop)), float(max(s.start, s.stop))
        n = (hi - lo) / self.res
        n_int = round(n)
        if abs(n - n_int) > 1e-6 or n_int < 1:
            raise ValueError(
                f"grid_registration=lattice: a query {hi - lo:.3f} m wide is not a whole number of "
                f"{self.res:g} m cells — half_width_m must be a multiple of {self.res / 2:g} m"
            )
        e = self._edge(axis)
        lo_s = e + round((lo - e) / self.res) * self.res  # nearest edge: the centre moves <= res/2
        return slice(lo_s, lo_s + n_int * self.res, s.step)

    def snap_query(self, query: tuple) -> tuple:
        """Move a ``(x, y, t)`` query (keeping its size) so both bbox edges are lattice edges:
        the target raster's pixel centres become lattice centres. The centre moves by at most
        ``res/2`` per axis (onto a lattice corner for an even pixel count, a centre for odd)."""
        x, y, t = query
        return (self._snap_axis(x, "x"), self._snap_axis(y, "y"), t)

    def expand_query(self, query: tuple, multiplier: float) -> tuple:
        """Matroshka expansion of an (already snapped) query about its centre, rounded UP to whole
        cells per side so the expanded bbox is still lattice-aligned and concentric."""
        x, y, t = query

        def _grow(s: slice) -> slice:
            lo, hi = float(min(s.start, s.stop)), float(max(s.start, s.stop))
            extra = (float(multiplier) - 1.0) * (hi - lo) / 2.0
            m = math.ceil(extra / self.res - 1e-9) * self.res
            return slice(lo - m, hi + m, s.step)

        return (_grow(x), _grow(y), t)


def check_on_lattice(
    xs: np.ndarray,
    ys: np.ndarray,
    x: slice,
    y: slice,
    lattice: Lattice,
    *,
    tol_m: float,
    name: str | None,
) -> None:
    """Verify a fine child's cut (label centres ``xs``/``ys``, after its ``coord_offset_m``) is
    exactly the lattice pixels of its query bbox ``x``/``y``, to ``tol_m``.

    Raises :class:`GridRegistrationError` when the labels are off the lattice (a store whose
    labels are not its pixel centres, or whose pixels sit on another lattice), and
    ``IndexError`` (the loader's coverage skip) when the store simply does not cover the bbox."""
    for axis, vals, s in (("x", xs, x), ("y", ys, y)):
        v = np.sort(np.asarray(vals, dtype=np.float64))
        if v.size:
            r = lattice.centre_residual(v, axis)
            if float(np.abs(r).max()) > tol_m:
                raise GridRegistrationError(
                    f"{name}: {axis} pixel centres sit {float(np.median(r)):+.2f} m off the {lattice.res:g} m "
                    f"fine lattice (tolerance {tol_m:g} m). Correct the store's labels with `coord_offset_m`, "
                    "or rebuild it on the lattice (wiki/data/grid_registration.md); "
                    "grid_registration=legacy restores the old unregistered loader."
                )
        want = lattice.centres_between(min(s.start, s.stop), max(s.start, s.stop), axis)
        if v.size != want.size:
            raise IndexError(f"{name}: store covers {v.size}/{want.size} {axis} pixels of the query (domain edge)")
        if want.size and float(np.abs(v - want).max()) > tol_m:
            raise GridRegistrationError(
                f"{name}: {axis} cut does not match the target raster's pixel centres "
                f"(max |d| {float(np.abs(v - want).max()):.2f} m > {tol_m:g} m)"
            )


# ----------------------------------------------------------------------------------------------
# Store builders: lattice guard + area-weighted means over the true HRRR cells
# ----------------------------------------------------------------------------------------------


def require_on_lattice(x: np.ndarray, y: np.ndarray, *, tol_m: float = 1.0, what: str = "grid") -> Lattice:
    """Raise unless the 1-D pixel-centre labels ``x``/``y`` (uniform spacing ``res``) are centres of
    the fine lattice (:meth:`Lattice.fine`) to ``tol_m``. Store builders call it on the grid they copy
    (the terrain store), so a derived store is never rebuilt onto an off-lattice grid."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    res = abs(float(x[1] - x[0]))
    if abs(abs(float(y[1] - y[0])) - res) > 1e-6:
        raise ValueError(f"{what}: non-square pixels ({x[1] - x[0]}, {y[1] - y[0]})")
    lat = Lattice.fine(res)
    for axis, v in (("x", x), ("y", y)):
        r = lat.centre_residual(v[[0, -1]], axis)
        if float(np.abs(r).max()) > tol_m:
            raise ValueError(
                f"{what}: {axis} pixel centres sit {float(r[0]):+.2f} m off the {res:g} m fine lattice "
                f"(tol {tol_m:g} m). Use a centre-labelled terrain store (glo30_terrain_100m_v1016.zarr; "
                "wiki/data/grid_registration.md)."
            )
    return lat


def hrrr_cell_index(coords: Any, axis: str) -> np.ndarray:
    """Index of the TRUE HRRR cell containing each coordinate (cell 0 = the SW cell; may be -1 / n
    just outside the HRRR rectangle)."""
    corner = hrrr_corner()[0 if axis == "x" else 1]
    return np.floor((np.asarray(coords, dtype=np.float64) - corner) / HRRR_DX_M).astype(np.int64)


def hrrr_cell_overlap(centres: Any, res: float, axis: str) -> tuple[np.ndarray, np.ndarray]:
    """For each fine pixel (centre ``c``, span ``[c - res/2, c + res/2)``): the first TRUE HRRR cell it
    overlaps ``i0`` and the fraction of its width inside it ``w0``; the rest (``1 - w0``, possibly 0)
    lies in cell ``i0 + 1``. On the fine lattice the HRRR x edges cut each 100 m pixel 53.08 m in
    (0.53 / 0.47), the y edges 0.08 m in."""
    res = float(res)
    if not 0 < res < HRRR_DX_M:
        raise ValueError(f"hrrr_cell_overlap: pixel {res} m must be finer than the {HRRR_DX_M:g} m cell")
    corner = hrrr_corner()[0 if axis == "x" else 1]
    u0 = (np.asarray(centres, dtype=np.float64) - res / 2.0 - corner) / HRRR_DX_M
    i0 = np.floor(u0 + 1e-12).astype(np.int64)
    w0 = np.clip((i0 + 1 - u0) * HRRR_DX_M / res, 0.0, 1.0)
    return i0, w0


def _cell_weights(centres: np.ndarray, res: float, axis: str):
    """Sparse ``(n_pixels, n_cells)`` overlap-fraction matrix + the index of its first cell."""
    from scipy import sparse

    i0, w0 = hrrr_cell_overlap(centres, res, axis)
    base = int(i0.min())
    n = int(i0.max()) + 2 - base
    rows = np.arange(i0.size)
    m = sparse.csr_matrix(
        (np.r_[w0, 1.0 - w0].astype(np.float32), (np.r_[rows, rows], np.r_[i0 - base, i0 + 1 - base])),
        shape=(i0.size, n),
    )
    return m, base


def hrrr_cell_mean(
    a: np.ndarray, y_centres: Any, x_centres: Any, *, res: float, valid: np.ndarray | None = None
) -> np.ndarray:
    """Area-weighted mean of the 2-D fine field ``a`` (rows = ``y_centres``, cols = ``x_centres``; either
    order) over every TRUE HRRR 3 km cell, broadcast back: each pixel gets the mean of the cell that
    contains its CENTRE. A pixel straddling a cell edge contributes to both cells by its overlap area.
    ``valid`` (default: finite ``a``) masks pixels out; a cell with no valid area is NaN.

    Exact for any grid placement, so the derived stores' 3 km blocks land on the HRRR cells even
    though the fine lattice does not nest in them (they sat 900 m off before 2026-10-14)."""
    y_centres = np.asarray(y_centres, dtype=np.float64)
    x_centres = np.asarray(x_centres, dtype=np.float64)
    if a.shape != (y_centres.size, x_centres.size):
        raise ValueError(f"hrrr_cell_mean: field {a.shape} vs coords ({y_centres.size}, {x_centres.size})")
    m = np.isfinite(a) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(a))
    wy, by = _cell_weights(y_centres, res, "y")
    wx, bx = _cell_weights(x_centres, res, "x")
    num = np.asarray(wy.T @ np.asarray((wx.T @ np.where(m, a, 0.0).astype(np.float32).T).T))
    den = np.asarray(wy.T @ np.asarray((wx.T @ m.astype(np.float32).T).T))
    with np.errstate(invalid="ignore", divide="ignore"):
        cells = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    iy = hrrr_cell_index(y_centres, "y") - by
    ix = hrrr_cell_index(x_centres, "x") - bx
    return cells[iy][:, ix].astype(np.float32)


def hrrr_cell_band(start: int, stop: int, y_centres: Any, res: float) -> tuple[int, int]:
    """Widen the row band ``[start, stop)`` of a grid with row centres ``y_centres`` to every row that
    overlaps an HRRR cell containing one of the band's row centres: a banded builder computes
    :func:`hrrr_cell_mean` on the widened rows and keeps ``[start, stop)``, so every cell it reads is
    complete (no band splits a cell)."""
    y = np.asarray(y_centres, dtype=np.float64)
    cells = np.unique(hrrr_cell_index(y[start:stop], "y"))
    i0, w0 = hrrr_cell_overlap(y, res, "y")
    i1 = np.where(w0 < 1.0, i0 + 1, i0)
    rows = np.flatnonzero(np.isin(i0, cells) | np.isin(i1, cells))
    return int(min(rows.min(), start)), int(max(rows.max() + 1, stop))


def hrrr_block_phase(centres: np.ndarray, block: int, axis: str, *, tol_m: float = 1.0) -> int:
    """Index (in ``[0, block)``) of the first fine cell whose block starts on an HRRR cell edge, for a
    1-D pixel-centre axis ``centres`` (ascending or descending; ``block * res`` must be 3 km) ON the
    exact HRRR refinement (:meth:`Lattice.hrrr`). The fine stores are not on it; their builders use
    :func:`hrrr_cell_mean` instead."""
    c = np.asarray(centres, dtype=np.float64)
    d = float(c[1] - c[0])
    if abs(abs(d) * int(block) - HRRR_DX_M) > 1e-6:
        raise ValueError(f"hrrr_block_phase: {block} x {abs(d):g} m blocks are not the {HRRR_DX_M:g} m HRRR cell")
    edge0 = float(c[0]) - d / 2.0  # the outer edge of cell 0 (south / west for an ascending axis)
    corner = hrrr_corner()[0 if axis == "x" else 1]
    k = (corner - edge0) / d
    if abs(k - round(k)) * abs(d) > tol_m:
        raise ValueError(
            f"hrrr_block_phase: {axis} cell edges sit {(k - round(k)) * abs(d):+.2f} m off the HRRR edges "
            f"(tol {tol_m:g} m) — the grid is not on the HRRR lattice"
        )
    return int(round(k)) % int(block)


def block_mean(a: np.ndarray, block: int, phase: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Mean over ``block x block`` cells of a 2-D array, broadcast back to the fine grid, with block
    boundaries at row/col ``phase + k*block`` (``(0, 0)`` = blocks start at the array origin, the
    pre-2026-10-14 builders). Partial blocks at either edge are edge-padded."""
    h, w = a.shape
    py0, px0 = (-int(phase[0])) % block, (-int(phase[1])) % block
    py1, px1 = (-(py0 + h)) % block, (-(px0 + w)) % block
    x = np.pad(a, ((py0, py1), (px0, px1)), mode="edge")
    hb, wb = x.shape[0] // block, x.shape[1] // block
    m = x.reshape(hb, block, wb, block).mean(axis=(1, 3))
    return np.repeat(np.repeat(m, block, 0), block, 1)[py0 : py0 + h, px0 : px0 + w]


def block_aligned_rows(start: int, stop: int, n: int, phase: int, block: int) -> tuple[int, int]:
    """Widen the row band ``[start, stop)`` of an ``n``-row grid to whole blocks (boundaries at
    ``phase + k*block``), clipped to ``[0, n)``: a banded builder computes each band's block means on
    the widened rows and writes back ``[start, stop)``, so no block is split between bands."""
    lo = start - ((start - phase) % block)
    hi = stop + ((phase - stop) % block)
    return max(lo, 0), min(hi, n)


__all__ = [
    "GRID_REGISTRATION_MODES",
    "HRRR_DX_M",
    "HRRR_GRID_YAML",
    "GridRegistrationError",
    "Lattice",
    "block_aligned_rows",
    "block_mean",
    "cfg_grid_registration",
    "check_mode",
    "check_on_lattice",
    "fine_extent",
    "fine_lattice_edge",
    "fine_lattice_res",
    "hrrr_block_phase",
    "hrrr_cell0_centre",
    "hrrr_cell_band",
    "hrrr_cell_index",
    "hrrr_cell_mean",
    "hrrr_cell_overlap",
    "hrrr_corner",
    "hrrr_grid_spec",
    "require_on_lattice",
]
