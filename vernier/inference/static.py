"""The static inputs of a domain: the stores of the data release, their coverage, and the embedding year.

The data release keeps terrain and embedding under ``<store>/static/``, but only the chunks that some training or
test sample touches. A chunk that is not stored reads as fill values, so a domain is checked chunk by chunk before
anything is read.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd


def release_static(release) -> dict[str, str]:
    """``{data child: store}`` of the static inputs kept in a data release."""
    root = Path(str(release)).expanduser()
    return {"terrain": str(root / "static" / "terrain.zarr"), "aef": str(root / "static" / "oe64.zarr")}


def embedding_year(child, when) -> int | None:
    """The embedding year the loader reads for a sample at time ``when``: the child's own rule (the previous year
    up to ``month_threshold``, clamped to the years in the store, or ``fixed_year``). None for a child without a
    ``year`` axis."""
    if not hasattr(child, "_target_year"):
        return None
    when = pd.Timestamp(when)
    return int(child._target_year((slice(0, 1), slice(0, 1), slice(when, when + pd.Timedelta(nanoseconds=1)))))


def _index_range(axis, window: slice) -> tuple[int, int]:
    """First and last index of the store cells whose centre lies in ``window`` (in store order)."""
    hit = np.flatnonzero((axis >= window.start) & (axis <= window.stop))
    if not hit.size:
        raise ValueError("no cell of the store lies in the requested window")
    return int(hit[0]), int(hit[-1])


def missing_chunks(child, xs: slice, ys: slice, year: int | None = None) -> dict:
    """Chunks of ``child``'s store that the window ``xs`` x ``ys`` (projected metres) touches and that are not
    stored. Returns ``{"needed", "missing", "bounds"}``: chunk counts over the child's variables and the projected
    box ``(x0, x1, y0, y1)`` around the missing chunks (None when nothing is missing)."""
    import zarr

    from vernier.data.derived import expand_raw

    root = zarr.open_group(str(child.path), mode="r")
    x_axis = np.asarray(child._dataset[child.x_dim].values, dtype=float)
    y_axis = np.asarray(child._dataset[child.y_dim].values, dtype=float)
    span = {child.x_dim: _index_range(x_axis, xs), child.y_dim: _index_range(y_axis, ys)}
    needed = missing = 0
    lost: dict[str, list[int]] = {child.x_dim: [], child.y_dim: []}
    for name in expand_raw(list(child._all_vars)):
        arr = root[name]
        dims = list(arr.attrs["_ARRAY_DIMENSIONS"])
        axes = []
        for dim, size, chunk in zip(dims, arr.shape, arr.chunks):
            if dim in span:
                if size != len(x_axis if dim == child.x_dim else y_axis):
                    raise ValueError(f"{child.path}: `{name}` does not span the store's `{dim}` axis")
                first, last = span[dim]
            elif dim == "year" and year is not None:
                first = last = int(np.flatnonzero(np.asarray(root["year"][:]) == int(year))[0])
            else:
                first, last = 0, size - 1
            axes.append(range(first // chunk, last // chunk + 1))
        for index in itertools.product(*axes):
            needed += 1
            if arr._chunk_key(index) not in arr.chunk_store:
                missing += 1
                for dim, i in zip(dims, index):
                    if dim in lost:
                        lost[dim].append(i)
        chunk_of = dict(zip(dims, arr.chunks))
    bounds = None
    if missing:
        box = []
        for dim, axis in ((child.x_dim, x_axis), (child.y_dim, y_axis)):
            lo = min(lost[dim]) * chunk_of[dim]
            hi = min((max(lost[dim]) + 1) * chunk_of[dim], len(axis)) - 1
            box += sorted((float(axis[lo]), float(axis[hi])))
        bounds = tuple(box)
    return {"needed": needed, "missing": missing, "bounds": bounds}


def check_coverage(child, xs: slice, ys: slice, what: str, *, year: int | None = None, to_lonlat=None) -> dict:
    """Raise when the window is not fully stored in ``child``'s store; the message says which part is missing."""
    found = missing_chunks(child, xs, ys, year)
    if not found["missing"]:
        return found
    x0, x1, y0, y1 = found["bounds"]
    where = f"x {x0:.0f} to {x1:.0f} m, y {y0:.0f} to {y1:.0f} m"
    if to_lonlat is not None:
        (w, e), (s, n) = to_lonlat.transform([x0, x1], [y0, y1])
        where += f" (about {s:.3f} to {n:.3f} N, {w:.3f} to {e:.3f} E)"
    raise ValueError(
        f"The {what} store {child.path} does not cover the domain: {found['missing']} of the {found['needed']} "
        f"chunks it needs are not stored, within {where}. The data release holds {what} only where its samples "
        f"lie; choose a region inside it or pass a complete store."
    )
