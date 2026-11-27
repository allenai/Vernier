"""Lossless, generic encoding of per-sample python structures (a dataset child's output dict, a sampler trace).

A structure is flattened to leaves (``key/subkey/...``). Each leaf gets a KIND from the first sample (the
*template*); every sample's leaf value is then stored as numbers:

* ``dense``    small tensor / ndarray: flat values + shape (dtype from the template)
* ``sparse``   tensor / ndarray of >= ``SPARSE_MIN`` elements: a fill value (0, -1 or NaN — whichever covers most of
               it) + flat indices and values of the other elements (the 288 px station rasters, padded id lists)
* ``scalar``   python / numpy number or bool
* ``ts``       pandas Timestamp (int64 ns; unit and tz from the template)
* ``dti``      pandas DatetimeIndex (int64 ns values; dtype / freq / name from the template)
* ``grid``     :class:`~vernier.data.observation_operator.GridSpec` (origin + shape per sample; step and CRS from the
               template)
* ``num``      tuple / list of numbers (bbox, coord_proj)
* ``str``      str
* ``const``    anything else: must equal the template's value (asserted on every sample)

:func:`encode` returns ``{leaf: np.ndarray}`` for one sample; :class:`Block` stacks samples (every leaf as a flat
value array + per-sample offsets, shapes, fills) and round-trips through ``npz``; :func:`decode` rebuilds the exact
structure. :func:`same` is the strict equality the extractor asserts after every round trip (dtype, shape, values,
NaN positions, python types).
"""

from __future__ import annotations

import dataclasses
import pickle
from typing import Any

import numpy as np
import pandas as pd
import torch

SPARSE_MIN = 512
_FILLS = (0.0, -1.0, float("nan"))


def _is_number(v: Any) -> bool:
    return isinstance(v, (bool, int, float, np.integer, np.floating, np.bool_))


def kind_of(v: Any) -> str:
    from vernier.data.observation_operator import GridSpec

    if isinstance(v, (torch.Tensor, np.ndarray)):
        n = v.numel() if isinstance(v, torch.Tensor) else v.size
        return "sparse" if n >= SPARSE_MIN else "dense"
    if isinstance(v, pd.DatetimeIndex):
        return "dti"
    if isinstance(v, pd.Timestamp):
        return "ts"
    if isinstance(v, GridSpec):
        return "grid"
    if isinstance(v, dict):
        return "dict"
    if _is_number(v):
        return "scalar"
    if isinstance(v, (tuple, list)) and len(v) > 0 and all(_is_number(x) for x in v):
        return "num"
    if isinstance(v, str):
        return "str"
    return "const"


def make_template(obj: dict) -> dict:
    """``{leaf: (kind, info)}`` from one sample; ``info`` holds what every sample shares (dtype, unit, CRS ...)."""
    out: dict[str, tuple[str, Any]] = {}

    def rec(prefix: str, d: dict) -> None:
        for k, v in d.items():
            key = f"{prefix}{k}"
            kd = kind_of(v)
            if kd == "dict":
                out[key] = ("dict", list(v.keys()))
                rec(key + "/", v)
            elif kd in ("dense", "sparse"):
                is_t = isinstance(v, torch.Tensor)
                dt = str(v.dtype)
                out[key] = (kd, {"torch": is_t, "dtype": dt, "ndim": v.ndim})
            elif kd == "ts":
                out[key] = ("ts", {"unit": getattr(v, "unit", "ns"), "tz": None if v.tz is None else str(v.tz)})
            elif kd == "dti":
                out[key] = ("dti", {"dtype": str(v.dtype), "freq": v.freqstr, "name": v.name})
            elif kd == "grid":
                out[key] = ("grid", {"dx": v.dx, "dy": v.dy, "crs": v.crs})
            elif kd == "scalar":
                out[key] = ("scalar", {"type": type(v).__name__, "np": type(v).__module__ == "numpy"})
            elif kd == "num":
                out[key] = ("num", {"seq": type(v).__name__, "types": [type(x).__name__ for x in v]})
            elif kd == "str":
                out[key] = ("str", None)
            else:
                out[key] = ("const", v)

    rec("", obj)
    return out


def _np(v) -> np.ndarray:
    return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)


def _fill_of(a: np.ndarray) -> float:
    if a.dtype == np.bool_:
        return 0.0
    best, cnt = 0.0, -1
    for f in _FILLS:
        if np.isnan(f):
            if not np.issubdtype(a.dtype, np.floating):
                continue
            c = int(np.isnan(a).sum())
        else:
            c = int((a == f).sum())
        if c > cnt:
            best, cnt = f, c
    return best


def encode(obj: dict, tpl: dict) -> dict[str, Any]:
    """One sample -> ``{leaf: value}`` (numpy arrays / numbers / bytes), checked against the template."""
    rec: dict[str, Any] = {}

    def get(d: dict, key: str):
        cur: Any = d
        for part in key.split("/"):
            cur = cur[part]
        return cur

    for key, (kd, info) in tpl.items():
        v = get(obj, key)
        if kd == "dict":
            if list(v.keys()) != info:
                raise ValueError(f"{key}: keys {list(v.keys())} != template {info}")
            continue
        if kind_of(v) != kd and not (kd in ("dense", "sparse") and kind_of(v) in ("dense", "sparse")):
            raise ValueError(f"{key}: kind {kind_of(v)} != template {kd}")
        if kd in ("dense", "sparse"):
            a = _np(v)
            if str(v.dtype) != info["dtype"] or a.ndim != info["ndim"]:
                raise ValueError(f"{key}: dtype/ndim {v.dtype}/{a.ndim} != template {info}")
            flat = a.reshape(-1)
            if kd == "sparse":
                f = _fill_of(flat)
                keep = ~np.isnan(flat) if (np.isnan(f) and flat.dtype.kind == "f") else (flat != f)
                if flat.dtype == np.bool_:
                    keep = flat
                if int(keep.sum()) * 4 > flat.size:  # mostly data: store it dense (no indices), marked by an empty idx
                    rec[key] = {
                        "shape": np.asarray(a.shape, np.int64),
                        "fill": f,
                        "dense": True,
                        "idx": np.zeros(0, np.uint32),
                        "val": flat,
                    }
                else:
                    idx = np.nonzero(keep)[0].astype(np.uint32)
                    rec[key] = {
                        "shape": np.asarray(a.shape, np.int64),
                        "fill": f,
                        "dense": False,
                        "idx": idx,
                        "val": flat[idx],
                    }
            else:
                rec[key] = {"shape": np.asarray(a.shape, np.int64), "val": flat}
        elif kd == "ts":
            rec[key] = np.int64(v.value)
        elif kd == "dti":
            rec[key] = {"val": np.asarray(v.values.astype("datetime64[ns]")).view(np.int64)}
        elif kd == "grid":
            if v.dx != info["dx"] or v.dy != info["dy"] or v.crs != info["crs"]:
                raise ValueError(f"{key}: grid step / CRS differ from the template")
            rec[key] = np.asarray([v.origin_x, v.origin_y, v.nx, v.ny], np.float64)
        elif kd == "scalar":
            rec[key] = np.float64(v) if not isinstance(v, (int, np.integer)) or isinstance(v, bool) else np.int64(v)
        elif kd == "num":
            rec[key] = {"val": np.asarray([float(x) for x in v], np.float64)}
        elif kd == "str":
            rec[key] = {"val": np.frombuffer(v.encode("utf-8"), np.uint8)}
        else:
            if not _const_equal(v, info):
                raise ValueError(f"{key}: value {v!r} differs from the template constant {info!r}")
    return rec


def _const_equal(a, b) -> bool:
    try:
        r = a == b
        return bool(r) if not isinstance(r, np.ndarray) else bool(r.all())
    except Exception:
        return pickle.dumps(a) == pickle.dumps(b)


def decode(rec: dict, tpl: dict) -> dict:
    """``{leaf: value}`` of one sample -> the original structure."""
    out: dict[str, Any] = {}

    def put(key: str, value: Any) -> None:
        parts = key.split("/")
        cur = out
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = value

    from vernier.data.observation_operator import GridSpec

    for key, (kd, info) in tpl.items():
        if kd == "dict":
            put(key, {})
            continue
        if kd in ("dense", "sparse"):
            r = rec[key]
            shape = tuple(int(s) for s in r["shape"])
            dt = np.dtype(info["dtype"].replace("torch.", "")) if info["torch"] else np.dtype(info["dtype"])
            if info["dtype"] == "torch.bool":
                dt = np.dtype(bool)
            if kd == "sparse" and not bool(r["dense"]):
                n = int(np.prod(shape)) if shape else 1
                flat = np.full(n, r["fill"], dtype=dt) if dt != np.bool_ else np.zeros(n, bool)
                flat[r["idx"].astype(np.int64)] = r["val"]
            elif kd == "sparse":
                flat = np.asarray(r["val"], dtype=dt)
            else:
                flat = np.asarray(r["val"], dtype=dt)
            a = flat.reshape(shape)
            a = a.copy()  # contiguous; keeps 0-d (np.ascontiguousarray would return shape (1,))
            put(key, torch.from_numpy(a) if info["torch"] else a)
        elif kd == "ts":
            t = pd.Timestamp(int(rec[key]), unit="ns", tz=info["tz"])
            put(key, t.as_unit(info["unit"]) if hasattr(t, "as_unit") else t)
        elif kd == "dti":
            vals = np.asarray(rec[key]["val"], np.int64)
            idx = pd.DatetimeIndex(vals.astype("datetime64[ns]"), name=info["name"], freq=None)
            if info["dtype"] != "datetime64[ns]":
                idx = idx.astype(info["dtype"])
            if info["freq"] is not None:
                idx = pd.DatetimeIndex(idx, freq=info["freq"])
            put(key, idx)
        elif kd == "grid":
            ox, oy, nx, ny = (rec[key][i] for i in range(4))
            put(key, GridSpec(float(ox), float(oy), info["dx"], info["dy"], int(nx), int(ny), info["crs"]))
        elif kd == "scalar":
            t, isnp = info["type"], info["np"]
            v = rec[key]
            if isnp:
                put(key, getattr(np, t)(v))
            else:
                put(key, {"bool": bool, "int": int, "float": float}[t](v))
        elif kd == "num":
            vals = rec[key]["val"]
            cast = {
                "float": float,
                "int": int,
                "bool": bool,
                "float64": np.float64,
                "float32": np.float32,
                "int64": np.int64,
                "int32": np.int32,
            }
            seq = [cast.get(t, float)(x) for t, x in zip(info["types"], vals, strict=True)]
            put(key, tuple(seq) if info["seq"] == "tuple" else seq)
        elif kd == "str":
            put(key, bytes(np.asarray(rec[key]["val"], np.uint8)).decode("utf-8"))
        else:
            put(key, info)
    return out


def same(a: Any, b: Any, path: str = "") -> str | None:
    """Strict structural equality; returns the first difference (or None)."""
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            return f"{path}: keys {list(a.keys())} != {list(b.keys())}"
        for k in a:
            d = same(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, torch.Tensor):
        if a.dtype != b.dtype or a.shape != b.shape:
            return f"{path}: tensor {a.dtype}{tuple(a.shape)} != {b.dtype}{tuple(b.shape)}"
        if a.dtype.is_floating_point:
            return (
                None
                if torch.equal(torch.nan_to_num(a, nan=1.2345e-7), torch.nan_to_num(b, nan=1.2345e-7))
                and torch.equal(torch.isnan(a), torch.isnan(b))
                else f"{path}: tensor values differ"
            )
        return None if torch.equal(a, b) else f"{path}: tensor values differ"
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return f"{path}: array {a.dtype}{a.shape} != {b.dtype}{b.shape}"
        return None if np.array_equal(a, b, equal_nan=a.dtype.kind == "f") else f"{path}: array values differ"
    if isinstance(a, pd.DatetimeIndex):
        return (
            None
            if (a.equals(b) and a.dtype == b.dtype and a.freqstr == b.freqstr)
            else f"{path}: DatetimeIndex differs"
        )
    if isinstance(a, (float, np.floating)) and np.isnan(a):
        return None if np.isnan(b) else f"{path}: nan != {b}"
    if dataclasses.is_dataclass(a):
        return None if a == b else f"{path}: {a} != {b}"
    try:
        eq = a == b
        if isinstance(eq, np.ndarray):
            eq = eq.all()
        return None if bool(eq) else f"{path}: {a!r} != {b!r}"
    except Exception:
        return None if pickle.dumps(a) == pickle.dumps(b) else f"{path}: values differ"


class Block:
    """Many samples of one structure -> flat arrays (``to_arrays``) and back (``record``)."""

    def __init__(self, tpl: dict):
        self.tpl = tpl
        self.recs: list[dict] = []

    def add(self, rec: dict) -> None:
        self.recs.append(rec)

    def to_arrays(self, prefix: str) -> dict[str, np.ndarray]:
        n = len(self.recs)
        out: dict[str, np.ndarray] = {}
        for key, (kd, _info) in self.tpl.items():
            if kd in ("dict", "const"):
                continue
            name = f"{prefix}{key}"
            vals = [r[key] for r in self.recs]
            if kd in ("ts", "scalar"):
                out[name] = np.asarray(vals)
            elif kd == "grid":
                out[name] = np.stack(vals)
            else:  # ragged: dense / sparse / dti / num / str
                if kd in ("dense", "sparse"):
                    out[name + "#shape"] = np.stack([v["shape"] for v in vals]) if vals else np.zeros((0, 0), np.int64)
                if kd == "sparse":
                    out[name + "#fill"] = np.asarray([v["fill"] for v in vals], np.float64)
                    out[name + "#dense"] = np.asarray([bool(v["dense"]) for v in vals], bool)
                    idx = [v["idx"] for v in vals]
                    ilens = np.asarray([len(i) for i in idx], np.int64)
                    out[name + "#ioff"] = np.concatenate([[0], np.cumsum(ilens)]).astype(np.int64)
                    out[name + "#idx"] = np.concatenate(idx) if idx else np.zeros(0, np.uint32)
                v_list = [np.asarray(v["val"]) for v in vals]
                lens = np.asarray([len(v) for v in v_list], np.int64)
                out[name + "#off"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
                out[name] = np.concatenate(v_list) if n else np.zeros(0)
        return out

    @staticmethod
    def record(arrs: dict[str, np.ndarray], tpl: dict, prefix: str, j: int) -> dict:
        """Sample ``j`` of a block's arrays -> the ``{leaf: value}`` record :func:`decode` takes."""
        rec: dict[str, Any] = {}
        for key, (kd, _info) in tpl.items():
            if kd in ("dict", "const"):
                continue
            name = f"{prefix}{key}"
            if kd in ("ts", "scalar"):
                rec[key] = arrs[name][j]
            elif kd == "grid":
                rec[key] = arrs[name][j]
            else:
                off = arrs[name + "#off"]
                a, b = int(off[j]), int(off[j + 1])
                r: dict[str, Any] = {"val": arrs[name][a:b]}
                if kd in ("dense", "sparse"):
                    r["shape"] = arrs[name + "#shape"][j]
                if kd == "sparse":
                    r["fill"] = arrs[name + "#fill"][j]
                    r["dense"] = bool(arrs[name + "#dense"][j])
                    ioff = arrs[name + "#ioff"]
                    r["idx"] = arrs[name + "#idx"][int(ioff[j]) : int(ioff[j + 1])]
                rec[key] = r
        return rec
