"""On-the-fly derived variables for the data pipeline.

A single registry of variables computed from raw store columns/arrays **at load
time** — never persisted, never mutating the read-only data. Add a derived name to
any dataset ``data_vars``/``variables`` list and the dataset fetches its raw
dependencies and applies the registry function. numpy-based so both the datasets
(which read ``.values`` arrays then wrap with ``array_to_tensor``) and the offline
stats scripts share one source of truth.

Two 10 m wind quantities derived from ``u10``/``v10``:

- ``wind_speed``     = ``sqrt(u10² + v10²)`` (m/s)
- ``wind_direction`` = meteorological "direction from", ``[0, 360)`` degrees:
  ``(270 - degrees(arctan2(v10, u10))) % 360`` (see ``wiki/data/observations.md``).

``wind_speed_tent`` / ``wind_direction_tent`` are the same two functions over the
tent-weighted station companions ``u10_tent`` / ``v10_tent`` (``madis-isd-v2``
hourly parquets; see ``TENT_COLS`` in ``vernier/data/build_stn_index.py``) — a tent
variant is just a registry entry with tent deps, nothing else changes.

Three terrain components — the **upward unit surface normal** ``(east, north, up)``
derived from ``slope``/``aspect`` (degrees):

- ``normal_e``  = ``sin(slope) · sin(aspect)``
- ``normal_n``  = ``sin(slope) · cos(aspect)``
- ``normal_up`` = ``cos(slope)``

This is the singularity-free encoding of the circular ``aspect`` field: aspect enters
only multiplied by ``sin(slope)``, so flat / undefined cells (``aspect`` sentinel
``-1`` or NaN) collapse smoothly to ``(0, 0, 1)`` instead of putting a spurious spike
on the direction circle. All three are bounded in ``[-1, 1]`` (``normal_up`` in
``(0, 1]``) and form a unit vector, so they need no normalization. ``aspect`` is the
**downslope** azimuth CW from north (as written by ``process_glo_to_zarr.py``), which
makes ``(normal_e, normal_n)`` equal to the horizontal part of the upward normal
``-∇z / |(-∇z, 1)|``. Deriving from ``slope``/``aspect`` (rather than re-taking the
elevation gradient) keeps this pointwise — resolution-free and immune to crop-edge
gradient error — and numerically equal to the persisted gradient-based normals.

Frame: the stored ``aspect`` is CW from GRID north (computed on the LCC grid), so ``normal_e``/
``normal_n`` are grid-axis. ``normal_e_earth``/``normal_n_earth`` use ``aspect_earth`` (CW from TRUE
north, scripts/add_earth_aspect.py) and are east/north components — the frame that matches
``hrrr_wind_frame: earth`` (``terrain_frame``, wiki/data/wind_frame.md).

Wind ops propagate NaN; the terrain normals map sentinel/NaN to ``(0, 0, 1)``. To add a
derived var, add one entry to :data:`DERIVED_VARS` — nothing else changes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class DerivedVar:
    """A variable computed from raw dependencies. ``fn`` is shape-preserving and
    NaN-propagating, invoked as ``fn(*[arrays[d] for d in deps])``."""

    deps: tuple[str, ...]
    fn: Callable[..., np.ndarray]
    # Optional differentiable counterpart for prediction-side supervision.
    # Data-only/circular quantities are not silently given Euclidean losses.
    torch_fn: Callable[..., torch.Tensor] | None = None


def prediction_derived_variables(variables: Sequence[str]) -> list[str]:
    """Scalar prediction diagnostics supported by the available physical channels."""
    return [
        name
        for name, entry in DERIVED_VARS.items()
        if entry.torch_fn is not None and name not in variables and set(entry.deps) <= set(variables)
    ]


def append_derived_fields(field, variables: Sequence[str], mask=None, *, dim: int = 0):
    """Append registered scalar fields in physical units, with joint dependency masks.

    Works on torch tensors and numpy arrays; never modifies model channel lists.
    Existing derived channels are kept, allowing callers to supply mean-of-derived
    ensemble fields rather than accidentally deriving from mean components.
    """
    import torch

    names = list(variables)
    is_torch = torch.is_tensor(field)
    additions: list[Any] = []
    masks: list[Any] = []
    expanded: Any = None
    out: Any
    out_mask: Any
    if mask is not None:
        expanded = mask.bool().expand_as(field) if is_torch else np.broadcast_to(np.asarray(mask, bool), field.shape)
    for name in prediction_derived_variables(names):
        entry = DERIVED_VARS[name]
        indices = [names.index(d) for d in entry.deps]
        deps = [field.select(dim, i) if is_torch else np.take(field, i, axis=dim) for i in indices]
        fn = entry.torch_fn if is_torch else entry.fn
        assert fn is not None
        value = fn(*deps)
        if expanded is not None:
            dm = [expanded.select(dim, i) if is_torch else np.take(expanded, i, axis=dim) for i in indices]
            joint = dm[0].clone() if is_torch else dm[0].copy()
            for m in dm[1:]:
                joint = joint & m
            for dep in deps:
                joint = joint & (torch.isfinite(dep) if is_torch else np.isfinite(dep))
            masks.append(joint)
        additions.append(value)
    new_names = names + prediction_derived_variables(names)
    if not additions:
        return field, expanded, new_names
    if is_torch:
        out = torch.cat((field, torch.stack(additions, dim=dim)), dim=dim)
        out_mask = None if expanded is None else torch.cat((expanded, torch.stack(masks, dim=dim)), dim=dim)
    else:
        out = np.concatenate((field, np.stack(additions, axis=dim)), axis=dim)
        out_mask = None if expanded is None else np.concatenate((expanded, np.stack(masks, axis=dim)), axis=dim)
    return out, out_mask, new_names


def _wind_speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.sqrt(u * u + v * v)


def _wind_speed_torch(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    import torch

    # vector_norm defines a finite zero subgradient for calm wind.
    return torch.linalg.vector_norm(torch.stack((u, v)), dim=0)


def _wind_direction(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    # Meteorological "direction from", [0, 360) degrees (wiki/data/observations.md).
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0


# Aspect sentinel written by process_glo_to_zarr.py for flat (slope ~ 0) cells.
_ASPECT_FLAT_SENTINEL = -1.0


def _surface_normal(slope_deg: np.ndarray, aspect_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upward unit surface normal ``(east, north, up)`` from slope/aspect (degrees).

    ``aspect_deg`` is the downslope azimuth CW from north. Flat / undefined cells
    (sentinel ``-1`` or non-finite) map to ``(0, 0, 1)`` — ``sin(slope)`` already
    annihilates the (meaningless) aspect there, this just makes it exact.
    """
    s = np.deg2rad(slope_deg.astype(np.float64, copy=False))
    a = np.deg2rad(aspect_deg.astype(np.float64, copy=False))
    sin_s = np.sin(s)
    e = sin_s * np.sin(a)
    n = sin_s * np.cos(a)
    up = np.cos(s)
    flat = ~np.isfinite(aspect_deg) | (aspect_deg < 0) | ~np.isfinite(slope_deg)
    e = np.where(flat, 0.0, e)
    n = np.where(flat, 0.0, n)
    up = np.where(flat, 1.0, up)
    return e, n, up


def _normal_e(slope_deg: np.ndarray, aspect_deg: np.ndarray) -> np.ndarray:
    return _surface_normal(slope_deg, aspect_deg)[0]


def _normal_n(slope_deg: np.ndarray, aspect_deg: np.ndarray) -> np.ndarray:
    return _surface_normal(slope_deg, aspect_deg)[1]


def _normal_up(slope_deg: np.ndarray, aspect_deg: np.ndarray) -> np.ndarray:
    return _surface_normal(slope_deg, aspect_deg)[2]


# --- model-visible roughness (the `rough` conditioning stream, phys_* masters) ---
# The physics reads RAW z0/d/z0_coarse in metres off the un-normalized `roughness` child.
# The MODEL wants the same information on the scale the log-profile physics actually lives
# on, and bounded enough to need no stats entry — so all three are log lengths. Deriving
# them (rather than shipping the raw vars twice) also keeps the raw names free for the
# physics child reading the SAME store: _check_disjoint_source_vars is name-level, so a
# derived overlap is allowed where a literal repeat is rejected.


def _log_z0(z0: np.ndarray) -> np.ndarray:
    # ~[-9.2, 0] for z0 in [1e-4, 1] m. The clamp guards water/ice zeros.
    return np.log(np.clip(z0, 1e-4, None))


def _log_z0_coarse(z0_coarse: np.ndarray) -> np.ndarray:
    return np.log(np.clip(z0_coarse, 1e-4, None))


def _log1p_d(d: np.ndarray) -> np.ndarray:
    # log(1 + displacement height [m]) — ~[0, 3.5] up to tall canopy, same log family.
    return np.log1p(np.clip(d, 0.0, None))


DERIVED_VARS: dict[str, DerivedVar] = {
    "wind_speed": DerivedVar(("u10", "v10"), _wind_speed, _wind_speed_torch),
    "wind_direction": DerivedVar(("u10", "v10"), _wind_direction),
    "wind_speed_tent": DerivedVar(("u10_tent", "v10_tent"), _wind_speed, _wind_speed_torch),
    "wind_direction_tent": DerivedVar(("u10_tent", "v10_tent"), _wind_direction),
    "normal_e": DerivedVar(("slope", "aspect"), _normal_e),
    "normal_n": DerivedVar(("slope", "aspect"), _normal_n),
    "normal_up": DerivedVar(("slope", "aspect"), _normal_up),
    # EARTH-axis components (east / north of TRUE north) from the store's `aspect_earth`
    # (scripts/add_earth_aspect.py). `normal_e`/`normal_n` above are GRID-axis (the stored `aspect` is
    # CW from grid north). Under terrain_frame: earth the loader refuses the grid pair.
    "normal_e_earth": DerivedVar(("slope", "aspect_earth"), _normal_e),
    "normal_n_earth": DerivedVar(("slope", "aspect_earth"), _normal_n),
    "log_z0": DerivedVar(("z0",), _log_z0),
    "log_z0_coarse": DerivedVar(("z0_coarse",), _log_z0_coarse),
    "log1p_d": DerivedVar(("d",), _log1p_d),
}


def is_derived(name: str) -> bool:
    """True iff ``name`` is computed on the fly (in :data:`DERIVED_VARS`)."""
    return name in DERIVED_VARS


def deps_of(name: str) -> tuple[str, ...]:
    """Raw store dependencies of ``name`` — its ``deps`` if derived, else ``(name,)``."""
    return DERIVED_VARS[name].deps if name in DERIVED_VARS else (name,)


def expand_raw(names: Sequence[str]) -> list[str]:
    """Ordered-unique raw store variables needed to produce ``names`` (each derived
    name replaced by its deps, raw names kept; first-seen order preserved). For a list
    with no derived vars this returns ``list(names)`` unchanged."""
    out: list[str] = []
    for n in names:
        for d in deps_of(n):
            if d not in out:
                out.append(d)
    return out


def compute_derived(name: str, arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Apply derived ``name``'s registry fn over the dep arrays in ``arrays``
    (which must contain every entry of ``DERIVED_VARS[name].deps``)."""
    dv = DERIVED_VARS[name]
    return dv.fn(*[arrays[d] for d in dv.deps])


__all__ = ["DerivedVar", "DERIVED_VARS", "is_derived", "deps_of", "expand_raw", "compute_derived"]
