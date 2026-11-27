"""HRRR wind frame: grid-relative <-> earth-relative rotation (wiki/data/wind_frame.md).

HRRR ``u10``/``v10`` (and ``u80``/``v80``) are stored GRID-relative: the raw GRIB values
(``GRIB_uvRelativeToGrid: 1``), with ``u`` along the Lambert-conformal +x axis and ``v``
along +y. Station winds are EARTH-relative (``u`` eastward, ``v`` northward). Under
``hrrr_wind_frame: earth`` everything the model and the metrics see is earth-relative:
:class:`vernier.data.dataset.ZarrDataset` rotates the HRRR pairs at the read, and the physics
prior rotates back to the grid for its mass-consistent solve (which differentiates along
the grid axes) and returns earth-relative winds.

The local angle between grid north (+y) and true north on a Lambert conformal conic is

    a = n · (λ − LoV)        (λ − LoV wrapped to ±180°)

with the cone constant ``n = sin φ1`` for a tangent cone (``Latin1 == Latin2``, HRRR:
38.5° -> n ≈ 0.6225), else the secant formula. ``a`` equals pyproj's
``meridian_convergence`` (≈ −15.5° at San Francisco, ±22.7° at the HRRR domain edges).
The rotation (``c = cos a``, ``s = sin a``):

    grid -> earth:  u_e =  c·u_g + s·v_g      v_e = −s·u_g + c·v_g
    earth -> grid:  u_g =  c·u_e − s·v_e      v_g =  s·u_e + c·v_e   (the transpose)

The sign lives in ONE constant (:data:`_SIGN`) so it can be flipped in one place.

Every function here is pure array math and works on numpy arrays, xarray DataArrays
(broadcast by dimension name) and torch tensors (broadcast numpy-style; use
:func:`per_sample` to lift a per-sample ``(B,)`` angle over a ``(B, ...)`` field).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

# The ONE sign of the grid->earth rotation angle. +1 = a = n·(λ − LoV), the convention
# that matches pyproj's meridian_convergence and NCEP's (wgrib2 -new_grid_winds earth).
_SIGN = +1.0

# Component pairs that are grid-relative in HRRR stores and get rotated together.
WIND_PAIRS: tuple[tuple[str, str], ...] = (("u10", "v10"), ("u80", "v80"))
WIND_COMPONENTS: frozenset[str] = frozenset(c for pair in WIND_PAIRS for c in pair)
# Derived variables of a wind pair whose value does not depend on the frame.
FRAME_INVARIANT_DERIVED: frozenset[str] = frozenset({"wind_speed"})

# HRRR Lambert conformal constants (vernier/data/hrrr_grid.yaml; store attr grib_grid_attrs).
# The physics prior uses these for its per-sample angle; the loader checks every rotated
# store against them so the two can never disagree.
HRRR_LOV_DEG = -97.5
HRRR_LATIN1_DEG = 38.5
HRRR_LATIN2_DEG = 38.5

VALID_FRAMES = ("grid", "earth")


def check_frame(frame: Any) -> str:
    """Validate a ``hrrr_wind_frame`` / child ``wind_frame`` value."""
    f = str(frame).lower()
    if f not in VALID_FRAMES:
        raise ValueError(f"wind frame must be one of {VALID_FRAMES}, got {frame!r}")
    return f


def cfg_wind_frame(cfg: Any) -> str:
    """A run config's ``hrrr_wind_frame``. ABSENT -> ``"grid"``: an old run's saved cfg.yaml
    (``validate._load_cfg`` loads it without defaults) rescores in the frame it trained in;
    ``configs/train.yaml`` sets ``earth`` for new runs."""
    v = cfg.get("hrrr_wind_frame", None) if cfg is not None else None
    return check_frame(v if v is not None else "grid")


def cone_constant(latin1: float, latin2: float) -> float:
    """Lambert conformal cone constant ``n`` from the two standard parallels [deg]."""
    p1, p2 = math.radians(float(latin1)), math.radians(float(latin2))
    if abs(p1 - p2) < 1e-10:
        return math.sin(p1)
    return math.log(math.cos(p1) / math.cos(p2)) / math.log(
        math.tan(math.pi / 4 + p2 / 2) / math.tan(math.pi / 4 + p1 / 2)
    )


def wrap180(lon: Any) -> Any:
    """Longitude [deg] (or a longitude difference) wrapped to ``[-180, 180)``."""
    return (lon + 180.0) % 360.0 - 180.0


def grid_angle(lon: Any, lov: float, latin1: float, latin2: float) -> Any:
    """Per-pixel grid->earth rotation angle ``a`` in RADIANS, ``a = n·(λ − LoV)``.

    ``lon`` [deg] may be 0–360 or ±180 (only ``λ − LoV`` matters and it is wrapped to
    ±180), numpy / xarray / torch / float. ``lov`` likewise. Returns the same type."""
    n = cone_constant(latin1, latin2)
    return _SIGN * n * wrap180(lon - float(lov)) * (math.pi / 180.0)


def _cos_sin(a: Any) -> tuple[Any, Any]:
    if isinstance(a, float | int):
        return math.cos(a), math.sin(a)
    try:
        import torch

        if isinstance(a, torch.Tensor):
            return torch.cos(a), torch.sin(a)
    except ImportError:  # pragma: no cover - torch is a hard dependency of the package
        pass
    return np.cos(a), np.sin(a)


def rotate_grid_to_earth(u: Any, v: Any, cos_a: Any, sin_a: Any) -> tuple[Any, Any]:
    """Grid-relative ``(u, v)`` -> earth-relative. numpy / xarray / torch inputs."""
    return cos_a * u + sin_a * v, -sin_a * u + cos_a * v


def rotate_earth_to_grid(u: Any, v: Any, cos_a: Any, sin_a: Any) -> tuple[Any, Any]:
    """Earth-relative ``(u, v)`` -> grid-relative (the transpose of the above)."""
    return cos_a * u - sin_a * v, sin_a * u + cos_a * v


def per_sample(c: Any, ndim: int) -> Any:
    """Lift a per-sample angle term (shape ``(B,)``) to broadcast over a ``(B, ...)`` field
    of ``ndim`` dims; anything else (a scalar, an already-shaped tensor) passes through."""
    if getattr(c, "ndim", 0) == 1 and ndim > 1:
        return c.reshape(-1, *([1] * (ndim - 1)))
    return c


@dataclass(frozen=True)
class GridAngleParams:
    """The Lambert conformal constants the angle needs (degrees; ``lov`` in ±180)."""

    lov: float
    latin1: float
    latin2: float

    @property
    def n(self) -> float:
        return cone_constant(self.latin1, self.latin2)

    def matches(self, other: GridAngleParams, tol: float = 1e-6) -> bool:
        return (
            abs(wrap180(self.lov - other.lov)) < tol
            and abs(self.latin1 - other.latin1) < tol
            and abs(self.latin2 - other.latin2) < tol
        )


HRRR_ANGLE_PARAMS = GridAngleParams(HRRR_LOV_DEG, HRRR_LATIN1_DEG, HRRR_LATIN2_DEG)


EARTH_CERT_ATTRS = ("earth_done_fraction", "earth_certified_n_leading")
# Set by a writer that changed grid winds under the earth copies without knowing which slots (the GRIB converter).
# Only `hrrr_fullspan earth --init --reopen a:b|all` clears it; `finalize` will not certify while it is set.
EARTH_STALE_ATTR = "earth_stale"


def earth_copies_certified(attrs: Mapping[str, Any] | None, n_leading: int | None) -> bool:
    """True iff a store's stored ``u10_earth``/``v10_earth`` are certified complete for its CURRENT leading axis:
    ``hrrr_fullspan finalize`` wrote ``earth_done_fraction == 1`` and ``earth_certified_n_leading`` equal to the
    axis length, and no writer has latched ``EARTH_STALE_ATTR`` since. ``extend-axis``, ``link --t-range``, an
    ``earth --init`` that re-opens rows and the GRIB converter drop the stamp, and a longer axis invalidates it.
    Uncertified copies may hold unwritten (NaN) or stale chunks: rotate the grid winds instead."""
    if not attrs or attrs.get(EARTH_STALE_ATTR):
        return False
    try:
        frac = float(attrs["earth_done_fraction"])
        n = int(attrs["earth_certified_n_leading"])
    except (KeyError, TypeError, ValueError):
        return False
    return frac >= 1.0 and (n_leading is None or n == int(n_leading))


def angle_params_from_attrs(attrs: Mapping[str, Any] | None) -> GridAngleParams | None:
    """The angle constants from a store's ``grib_grid_attrs`` group attr (written by
    ``gridded_convert2zarr._write_static``), or ``None`` when the store does not declare
    grid-relative winds (``GRIB_uvRelativeToGrid != 1``) or lacks the Lambert keys."""
    if not attrs:
        return None
    gga = attrs.get("grib_grid_attrs", attrs)
    if not isinstance(gga, Mapping):
        return None
    try:
        rel = int(gga["GRIB_uvRelativeToGrid"])
        lov = float(gga["GRIB_LoVInDegrees"])
        latin1 = float(gga["GRIB_Latin1InDegrees"])
        latin2 = float(gga["GRIB_Latin2InDegrees"])
    except (KeyError, TypeError, ValueError):
        return None
    if rel != 1:
        return None
    return GridAngleParams(float(wrap180(lov)), latin1, latin2)


def store_rotation(ds: Any, x_dim: str, y_dim: str, params: GridAngleParams | None = None) -> tuple[Any, Any]:
    """``(cos a, sin a)`` as float32 ``(y_dim, x_dim)`` DataArrays over a store's FULL grid,
    carrying the store's index coordinates so they slice with the same ``.sel`` as the data.

    Reads the 2-D ``longitude`` coordinate (0–360 or ±180) and, unless ``params`` is given,
    the store's ``grib_grid_attrs``. Raises when either is missing."""
    import xarray as xr

    if params is None:
        params = angle_params_from_attrs(ds.attrs)
        if params is None:
            raise ValueError("store has no grid-relative grib_grid_attrs (GRIB_uvRelativeToGrid == 1)")
    lon_name = next((n for n in ("longitude", "lon") if n in ds.variables and ds[n].ndim == 2), None)
    if lon_name is None:
        raise ValueError("store has no 2-D `longitude` coordinate to compute the wind rotation angle from")
    lon = ds[lon_name]
    if set(lon.dims) != {x_dim, y_dim}:
        raise ValueError(f"`{lon_name}` dims {lon.dims} are not the store's spatial dims ({y_dim}, {x_dim})")
    lon = lon.transpose(y_dim, x_dim)
    a = grid_angle(np.asarray(lon.values, dtype=np.float64), params.lov, params.latin1, params.latin2)
    coords = {y_dim: ds[y_dim].values, x_dim: ds[x_dim].values}
    cos_a = xr.DataArray(np.cos(a).astype(np.float32), dims=(y_dim, x_dim), coords=coords)
    sin_a = xr.DataArray(np.sin(a).astype(np.float32), dims=(y_dim, x_dim), coords=coords)
    return cos_a, sin_a


def pairs_to_rotate(requested: Iterable[str], deps: Mapping[str, Iterable[str]] | None = None) -> list[tuple[str, str]]:
    """The wind pairs a read must rotate: those with a member (or a dependency of a
    requested derived variable) among ``requested``. ``deps`` maps a derived name to its
    raw dependencies (``vernier.data.derived.DERIVED_VARS``)."""
    need: set[str] = set()
    for v in requested:
        need.add(v)
        if deps is not None and v in deps:
            need.update(deps[v])
    return [p for p in WIND_PAIRS if need & set(p)]


def serves_frame_sensitive_wind(requested: Iterable[str], deps: Mapping[str, Iterable[str]] | None = None) -> bool:
    """True when ``requested`` (a child's variables) contains a wind component, or a derived
    variable of one whose value depends on the frame (``wind_direction``, not ``wind_speed``)."""
    for v in requested:
        if v in WIND_COMPONENTS:
            return True
        if v in FRAME_INVARIANT_DERIVED:
            continue
        if deps is not None and v in deps and WIND_COMPONENTS & set(deps[v]):
            return True
    return False


@dataclass(frozen=True)
class WindRotation:
    """Grid<->earth rotation for torch fields in the physics prior. ``cos``/``sin`` are
    either per-sample ``(B,)`` (lifted over the field's trailing dims) or already
    broadcastable to the field (e.g. per-pixel ``(B, 1, H, W)``)."""

    cos: Any
    sin: Any

    @classmethod
    def from_lon(cls, lon_deg: Any, params: GridAngleParams = HRRR_ANGLE_PARAMS) -> WindRotation:
        """Per-sample rotation from each sample's centre longitude (``batch["lon"]``)."""
        import torch

        a = grid_angle(torch.as_tensor(lon_deg).double(), params.lov, params.latin1, params.latin2)
        return cls(torch.cos(a).float(), torch.sin(a).float())

    def _cs(self, ref: Any) -> tuple[Any, Any]:
        c, s = per_sample(self.cos, ref.ndim), per_sample(self.sin, ref.ndim)
        if hasattr(c, "to") and hasattr(ref, "device"):
            c, s = c.to(device=ref.device), s.to(device=ref.device)
        return c, s

    def to_grid(self, u: Any, v: Any) -> tuple[Any, Any]:
        c, s = self._cs(u)
        return rotate_earth_to_grid(u, v, c, s)

    def to_earth(self, u: Any, v: Any) -> tuple[Any, Any]:
        c, s = self._cs(u)
        return rotate_grid_to_earth(u, v, c, s)


def max_centre_angle_error_deg(width_km: float, lat_deg: float, params: GridAngleParams = HRRR_ANGLE_PARAMS) -> float:
    """Worst-case |a(pixel) − a(centre)| [deg] across a square tile ``width_km`` wide at
    ``lat_deg`` — the error of the physics prior's per-sample (centre-longitude) angle.
    a varies only with longitude: ``n · (width/2) / (R cos φ)``. 144 px x 100 m at 50° N:
    ≈ 0.06°; the bound ≤ 0.25° holds for any tile up to ~55 km wide south of 50° N."""
    r_km = 6371.229
    dlon = math.degrees((0.5 * float(width_km)) / (r_km * math.cos(math.radians(float(lat_deg)))))
    return abs(params.n) * dlon


# ----------------------------------------------------------------------------------------------
# Terrain orientation frame (aspect / surface normals), checked against hrrr_wind_frame
# ----------------------------------------------------------------------------------------------

# Directional terrain variables and the frame they are in. ``aspect`` (process_glo_to_zarr) is the
# downslope azimuth CW from GRID north (computed on the LCC grid), so ``normal_e``/``normal_n``
# derived from it are grid-axis components. ``aspect_earth`` (scripts/add_earth_aspect.py) is CW
# from TRUE north, and ``normal_e_earth``/``normal_n_earth`` are its east/north components.
# ``normal_up``, ``slope`` and ``elevation`` are frame-free.
TERRAIN_FRAME_VARS: dict[str, str] = {
    "aspect": "grid",
    "normal_e": "grid",
    "normal_n": "grid",
    "aspect_earth": "earth",
    "normal_e_earth": "earth",
    "normal_n_earth": "earth",
}
_ASPECT_FOR_FRAME = {"grid": "aspect", "earth": "aspect_earth"}


def azimuth_grid_to_earth(az_deg: Any, a_rad: Any) -> Any:
    """Azimuth CW from GRID north -> CW from TRUE north: ``az_e = az_g + a`` (mod 360), with the
    same angle ``a`` as the wind rotation (a direction with grid components ``(sin az, cos az)``
    rotates by :func:`rotate_grid_to_earth` to ``(sin(az + a), cos(az + a))``). Negative values
    (the flat-cell sentinel ``-1``) and NaN pass through unchanged."""
    az = np.asarray(az_deg, dtype=np.float64)
    out = np.mod(az + np.degrees(np.asarray(a_rad, dtype=np.float64)), 360.0)
    return np.where(np.isfinite(az) & (az >= 0.0), out, az)


def check_terrain_frame(children: Mapping[str, Any], terrain_frame: Any, wind_frame: str) -> dict[str, Any]:
    """Refuse a terrain orientation frame that disagrees with the run's HRRR wind frame.

    ``terrain_frame`` is the run config's top-level key. ABSENT (None) = legacy: nothing is checked,
    so old runs' saved cfg.yaml (grid-frame normals, whatever their wind frame) rescore unchanged.
    When set, it must equal ``hrrr_wind_frame``; every child's directional terrain variable
    (:data:`TERRAIN_FRAME_VARS`) must be in that frame; and the store must TAG the aspect array it
    reads with that frame (``attrs["frame"]``; an untagged ``aspect`` counts as grid, an untagged
    ``aspect_earth`` is refused). Returns ``{"frame", "checked"}`` for the startup log."""
    if terrain_frame is None:
        return {"frame": None, "checked": []}
    tf = check_frame(terrain_frame)
    if tf != wind_frame:
        raise ValueError(
            f"terrain_frame={tf} but hrrr_wind_frame={wind_frame}: terrain orientation (aspect / surface "
            "normals) and the winds must share one frame (wiki/data/wind_frame.md)"
        )
    checked: list[str] = []
    for name, child in children.items():
        requested = list(getattr(child, "_all_vars", []) or [])
        directional = [v for v in requested if v in TERRAIN_FRAME_VARS]
        if not directional:
            continue
        wrong = [v for v in directional if TERRAIN_FRAME_VARS[v] != tf]
        if wrong:
            raise ValueError(
                f"terrain_frame={tf} but dataset child {name!r} reads {wrong} "
                f"({TERRAIN_FRAME_VARS[wrong[0]]}-frame). Use "
                + (
                    "normal_e_earth / normal_n_earth / aspect_earth"
                    if tf == "earth"
                    else "normal_e / normal_n / aspect"
                )
                + " (wiki/data/wind_frame.md)"
            )
        ds = getattr(child, "_dataset", None)
        dep = _ASPECT_FOR_FRAME[tf]
        if ds is not None:
            if dep not in getattr(ds, "data_vars", {}):
                raise ValueError(
                    f"dataset child {name!r}: terrain_frame={tf} needs `{dep}` in its store "
                    + ("(run scripts/add_earth_aspect.py on it)" if tf == "earth" else "")
                )
            tag = ds[dep].attrs.get("frame", "grid" if dep == "aspect" else None)
            if tag != tf:
                raise ValueError(f"dataset child {name!r}: store's `{dep}` is tagged frame={tag!r}, expected {tf!r}")
        checked.append(name)
    return {"frame": tf, "checked": checked}
