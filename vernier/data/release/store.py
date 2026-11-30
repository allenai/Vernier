"""Per-sample record access for one split of a materialized release (:class:`ReleaseSplit`).

* ``n``                     number of samples (the loader's index range)
* ``ok(i)``                 sample ``i`` was kept when the release was built (fixed val / test sets can drop draws)
* ``attempt(i)``            the deterministic retry that produced sample ``i`` (train; 0 for val / test)
* ``hash(i)``               blake2b-64 of the model-ready sample recorded when the release was built (release v1 only:
                            ``has_hashes`` is False for a store that ships none)
* ``query(i)``              the lattice-snapped fetch box ``(x0, x1, y0, y1)`` the static children read
* ``trace(i)``              the sampling trace (station id, centroid, time window, init, lead)
* ``child_outputs(i)``      ``{child: raw read}`` of the per-sample children (``None`` when not ``ok``)

Layout (``<root>/<group>/<split>/``, Zarr v2): ``templates`` (uint8 pickle of ``{group: codec template}``), ``index ok
attempt hash query row`` (per sample; ``row`` = the sample's row in the child groups, -1 when not ok), and per group
(``trace`` per sample, children per ok row) one sub-group per codec leaf holding its arrays: ``val`` plus ``off shape
fill dense ioff idx`` as the leaf kind needs (offsets are global into ``val`` / ``idx``).
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from vernier.data.release import codec


# The only class the templates of a release name: the projection of the grids.
_TEMPLATE_CLASSES = {("pyproj.crs.crs", "CRS")}


class _TemplateUnpickler(pickle.Unpickler):
    """Reads the pickled templates of a store, which may have been downloaded: plain containers, numbers, strings and
    the classes of :data:`_TEMPLATE_CLASSES`. Any other class is refused, so a store cannot run code on load."""

    def find_class(self, module: str, name: str):
        if (module, name) not in _TEMPLATE_CLASSES:
            raise pickle.UnpicklingError(
                f"the templates of this store name {module}.{name}, which a release never does"
            )
        return super().find_class(module, name)


def load_templates(raw: bytes) -> dict:
    return _TemplateUnpickler(io.BytesIO(raw)).load()


class ReleaseSplit:
    """One split of an assembled release (``<root>/<split>``), read lazily with zarr.

    Reads go through row WINDOWS: a zarr v2 read decodes every chunk it touches whole (the release's chunks hold 4M
    elements, ~1-3k samples), so each access loads ``window`` consecutive rows of every array of a group at once and
    serves the following rows from memory. The loaders read contiguous runs (a training batch is a contiguous slice of
    the index-addressed stream; a fixed eval set is strided by world size), so a batch costs about one chunk decode per
    array instead of one per sample (0.85 s/sample record reads on the 11.2M train split before)."""

    def __init__(self, root: str | Path, split: str, window: int = 1024, children: tuple[str, ...] | None = None):
        import zarr

        self.root = Path(root)
        self.split = split
        self.window = max(1, int(window))
        self.g = zarr.open_group(str(self.root / split), mode="r")
        self.tpls = load_templates(bytes(np.asarray(self.g["templates"][:], np.uint8)))
        # children: the child groups to read (None = all). Release v1 also stored an HRRR-analysis reference
        # (an_ref) with each val / test record; no reader asks for it, and release v1.1 does not ship it.
        self.children = None if children is None else tuple(children)
        self.n = int(self.g["index"].shape[0])
        self._small: dict[str, np.ndarray] = {}
        self._cells: dict[str, tuple[int, np.ndarray]] = {}  # per-sample column -> (first row, window)
        self._win: dict[str, tuple[int, int, dict[str, dict[str, Any]]]] = {}  # group -> (r0, r1, per-leaf window)
        self._rows: dict[str, int] = {}

    def _arr(self, path: str):
        return self.g[path]

    def _col(self, name: str) -> np.ndarray:
        if name not in self._small:
            self._small[name] = np.asarray(self.g[name][:])
        return self._small[name]

    def _cell(self, name: str, i: int):
        """Row ``i`` of a per-sample column (``ok attempt hash query row``), windowed."""
        w = self._cells.get(name)
        if w is None or not (w[0] <= i < w[0] + len(w[1])):
            if not 0 <= i < self.n:
                raise IndexError(f"{self.split}: sample {i} out of range [0, {self.n})")
            w = (i, np.asarray(self.g[name][i : min(self.n, i + self.window)]))
            self._cells[name] = w
        return w[1][i - w[0]]

    def ok(self, i: int) -> bool:
        return bool(self._cell("ok", i))

    def attempt(self, i: int) -> int:
        return int(self._cell("attempt", i))

    @property
    def has_hashes(self) -> bool:
        """False for a store that ships no per-sample hashes (release v1.1 and later)."""
        return "hash" in self.g

    def hash(self, i: int) -> int:
        if not self.has_hashes:
            raise KeyError(
                f"{self.root / self.split}: this store has no per-sample hashes (they are not shipped since release "
                "v1.1). Check its files with `python -m vernier.data.release.manifest check` instead."
            )
        return int(self._cell("hash", i))

    def query(self, i: int) -> tuple[float, float, float, float]:
        return tuple(float(v) for v in self._cell("query", i))  # type: ignore[return-value]

    def _group_rows(self, group: str) -> int:
        if group not in self._rows:
            n = 0
            for key, (kd, _info) in self.tpls[group].items():
                if kd in ("dict", "const"):
                    continue
                base = f"{group}/{key}"
                n = (
                    self._arr(f"{base}/val").shape[0]
                    if kd in ("ts", "scalar", "grid")
                    else self._arr(f"{base}/off").shape[0] - 1
                )
                break
            self._rows[group] = int(n)
        return self._rows[group]

    def _window(self, group: str, r: int) -> tuple[int, dict[str, dict[str, Any]]]:
        w = self._win.get(group)
        if w is not None and w[0] <= r < w[1]:
            return w[0], w[2]
        n = self._group_rows(group)
        if not 0 <= r < n:
            raise IndexError(f"{self.split}/{group}: row {r} out of range [0, {n})")
        r0, r1 = r, min(n, r + self.window)
        data: dict[str, dict[str, Any]] = {}
        for key, (kd, _info) in self.tpls[group].items():
            if kd in ("dict", "const"):
                continue
            base = f"{group}/{key}"
            if kd in ("ts", "scalar", "grid"):
                data[key] = {"val": np.asarray(self._arr(f"{base}/val")[r0:r1])}
                continue
            off = np.asarray(self._arr(f"{base}/off")[r0 : r1 + 1], dtype=np.int64)
            d: dict[str, Any] = {"off": off, "val": np.asarray(self._arr(f"{base}/val")[int(off[0]) : int(off[-1])])}
            if kd in ("dense", "sparse"):
                d["shape"] = np.asarray(self._arr(f"{base}/shape")[r0:r1])
            if kd == "sparse":
                d["fill"] = np.asarray(self._arr(f"{base}/fill")[r0:r1])
                d["dense"] = np.asarray(self._arr(f"{base}/dense")[r0:r1])
                ioff = np.asarray(self._arr(f"{base}/ioff")[r0 : r1 + 1], dtype=np.int64)
                d["ioff"] = ioff
                d["idx"] = np.asarray(self._arr(f"{base}/idx")[int(ioff[0]) : int(ioff[-1])])
            data[key] = d
        self._win[group] = (r0, r1, data)
        return r0, data

    def _record(self, group: str, r: int) -> dict[str, Any]:
        r0, win = self._window(group, r)
        j = r - r0
        rec: dict[str, Any] = {}
        for key, (kd, _info) in self.tpls[group].items():
            if kd in ("dict", "const"):
                continue
            d = win[key]
            if kd in ("ts", "scalar", "grid"):
                rec[key] = d["val"][j].copy()
                continue
            off = d["off"]
            a, b = int(off[j] - off[0]), int(off[j + 1] - off[0])
            entry: dict[str, Any] = {"val": d["val"][a:b].copy()}
            if kd in ("dense", "sparse"):
                entry["shape"] = d["shape"][j].copy()
            if kd == "sparse":
                entry["fill"] = d["fill"][j].copy()
                entry["dense"] = bool(d["dense"][j])
                ioff = d["ioff"]
                ia, ib = int(ioff[j] - ioff[0]), int(ioff[j + 1] - ioff[0])
                entry["idx"] = d["idx"][ia:ib].copy()
            rec[key] = entry
        return rec

    def trace(self, i: int) -> dict:
        return codec.decode(self._record("trace", int(i)), self.tpls["trace"])

    def child_outputs(self, i: int) -> dict[str, dict] | None:
        r = int(self._cell("row", i))
        if r < 0:
            return None
        return {
            g: codec.decode(self._record(g, r), t)
            for g, t in self.tpls.items()
            if g != "trace" and (self.children is None or g in self.children)
        }
