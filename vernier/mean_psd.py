"""Mean radial power spectrum of the dense eval fields over a WHOLE val/test set (``val.mean_psd``).

The HiRO-ACE Fig. 2b analogue for tiles: one radially averaged power spectrum per tile and curve, summed over every
scored tile of the set, saved as ``mean_psd_<rescore_tag>.npz`` in the run dir. Curves: ``model`` (the scored member's
physical field on the target grid), ``prior`` (the physics prior, same grid), ``hrrr_fc`` / ``hrrr_an`` (the coarse
conditioner and the analysis reference at their NATIVE 3 km spacing, so those curves stop at the 6 km Nyquist).
Variables: ``u10 v10 ws t2m td`` (``ws`` = per-pixel ``hypot(u10, v10)`` of each curve's own field), whichever the run
carries. Different runs of the same split share ``prior`` / ``hrrr_*`` tiles: ``scripts/plot_mean_psd.py`` checks that
those curves agree before overlaying the ``model`` curves (wiki/mean_psd.md).

The Searchlight eval (``vernier.inference.searchlight_eval``) feeds the same accumulator with windows cut from each dense
domain (:func:`window_origins`): by default ONE window per domain, the largest square inside the cell mask, so the
curves reach the domain size (~1000 km) instead of a training tile's 14.4 km; ``psd_tile_px=144`` gives the crop
eval's windows instead (comparable with a crop-eval npz).

Estimator (``ring_psd``): tile mean removed; 2-D Hann window on fields of at least ``MIN_WINDOW_PX`` px (power
compensated by ``1 / mean(w^2)``; the 5-6 px HRRR patch under a training tile is too small to window and is taken
periodic, the ~327-cell patch under a whole 1000 km domain is windowed like the fine fields); ``fft2``;
power ``|X|^2 / N_px^2`` (variance per Fourier cell, Parseval: summed over every cell it is the field variance --
the ``phys_viz._curve`` normalisation of the sample-figure RAPSD); averaged over INTEGER wavenumber rings
``r = round(|k| * n)`` (n = the shorter side), rings ``1 .. n // 2`` so the curve stops at the grid's own Nyquist
``2 dx`` and ``lam = n * dx / r``. The sample figure's ``vernier.metrics.rapsd`` bins uniformly up to the corner frequency
instead, which on a 6 px patch folds the k = 1 ring into the DC bin: the ring estimator keeps the coarse patch honest
and is within a bin of the figure's curve on the 144 px grid.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

PSD_VARS: tuple[str, ...] = ("u10", "v10", "ws", "t2m", "td")
MIN_WINDOW_PX = 32
COMMON_STYLE = {"prior": ("k", "--"), "hrrr_fc": ("0.45", ":"), "hrrr_an": ("0.45", "-.")}


def ring_psd(x: torch.Tensor, dx: float) -> tuple[np.ndarray, torch.Tensor, bool]:
    """``x`` (N, H, W) physical -> (wavelength m (K,), variance density (N, K) float64, windowed?)."""
    N, H, W = x.shape
    n = min(H, W)
    x = torch.nan_to_num(x.float() - x.float().nanmean(dim=(-2, -1), keepdim=True), nan=0.0, posinf=0.0, neginf=0.0)
    windowed = n >= MIN_WINDOW_PX
    if windowed:
        win = (
            torch.hann_window(H, periodic=False, device=x.device)[:, None]
            * torch.hann_window(W, periodic=False, device=x.device)[None, :]
        )
        x = x * win / win.square().mean().sqrt()  # unit mean-square window: Parseval holds after windowing
    power = torch.fft.fft2(x).abs().square().double() / float(H * W) ** 2
    fy = torch.fft.fftfreq(H, device=x.device)[:, None]
    fx = torch.fft.fftfreq(W, device=x.device)[None, :]
    ring = torch.round(torch.sqrt(fy * fy + fx * fx) * n).long()  # integer wavenumber on the shorter side
    k_max = n // 2
    keep = (ring >= 1) & (ring <= k_max)
    idx = (ring[keep] - 1).reshape(-1)
    p = power.reshape(N, -1)[:, keep.reshape(-1)]
    psd = torch.zeros(N, k_max, dtype=torch.float64, device=x.device).index_add_(1, idx, p)
    cnt = torch.zeros(k_max, dtype=torch.float64, device=x.device).index_add_(0, idx, torch.ones_like(p[0]))
    lam = n * float(dx) / np.arange(1, k_max + 1, dtype=np.float64)
    return lam, psd / cnt.clamp_min(1.0), windowed


def with_ws(x: torch.Tensor, names: list[str]) -> tuple[torch.Tensor, list[str]]:
    """(N, V, H, W) + ``ws = hypot(u10, v10)`` when both components are present."""
    if "u10" in names and "v10" in names:
        ws = torch.hypot(x[:, names.index("u10")], x[:, names.index("v10")]).unsqueeze(1)
        return torch.cat([x, ws], 1), [*names, "ws"]
    return x, list(names)


class MeanPSD:
    """Σ psd and Σ psd² over tiles per (curve, variable) -> set mean + across-tile std; ``state()`` is plain numpy
    for ``all_gather_object`` + :func:`merge`."""

    def __init__(self) -> None:
        self.sum: dict[str, dict[str, np.ndarray]] = {}
        self.sumsq: dict[str, dict[str, np.ndarray]] = {}
        self.lam: dict[str, np.ndarray] = {}
        self.n: dict[str, int] = {}
        self.info: dict[str, dict[str, Any]] = {}

    def add(self, curve: str, fields: torch.Tensor, names: list[str], dx: float, field: str = "") -> None:
        """``fields`` (N, V, H, W) PHYSICAL units in ``names`` order; one tile per row. ``field`` names what the
        curve was computed from (recorded in the meta, e.g. ``ens_mean(K=8)``)."""
        x, vn = with_ws(fields.float(), list(names))
        acc, acc2 = self.sum.setdefault(curve, {}), self.sumsq.setdefault(curve, {})
        for vi, v in enumerate(vn):
            if v not in PSD_VARS:
                continue
            lam, psd, windowed = ring_psd(x[:, vi], dx)
            s, s2 = psd.sum(0).cpu().numpy(), psd.square().sum(0).cpu().numpy()
            acc[v] = acc[v] + s if v in acc else s
            acc2[v] = acc2[v] + s2 if v in acc2 else s2
            self.lam[curve] = lam
            self.info[curve] = {
                "dx_m": float(dx),
                "window": "hann" if windowed else "none",
                "px": int(min(x.shape[-2:])),
                "field": field,
            }
        self.n[curve] = self.n.get(curve, 0) + int(x.shape[0])

    def state(self) -> dict[str, Any]:
        return {"sum": self.sum, "sumsq": self.sumsq, "lam": self.lam, "n": self.n, "info": self.info}


def merge(states: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum the per-rank states (same curves / bins on every rank; a rank that saw no tile of a curve skips it)."""
    out: dict[str, Any] = {"sum": {}, "sumsq": {}, "lam": {}, "n": {}, "info": {}}
    for st in states:
        for curve, per_var in st["sum"].items():
            for key in ("sum", "sumsq"):
                acc = out[key].setdefault(curve, {})
                for v, s in st[key][curve].items():
                    acc[v] = acc[v] + s if v in acc else np.array(s, dtype=np.float64)
            out["lam"][curve] = st["lam"][curve]
            out["info"][curve] = st["info"][curve]
            out["n"][curve] = out["n"].get(curve, 0) + int(st["n"][curve])
    return out


def save(path: Path, state: dict[str, Any], meta: dict[str, Any]) -> None:
    """``psd/<curve>/<var>`` = mean variance density (K,), ``psd_std/<curve>/<var>`` = its std ACROSS TILES (the
    spread of per-tile spectra, not an uncertainty of the mean: divide by sqrt(n) for that), ``lam/<curve>``
    wavelengths m (coarse -> fine, last bin = 2 dx), ``n/<curve>`` tiles, ``meta`` = one JSON string (split, sample
    set, tags, per-curve dx / window / source field)."""
    arrays: dict[str, Any] = {}
    for curve, per_var in state["sum"].items():
        n = max(1, int(state["n"][curve]))
        for v, s in per_var.items():
            mean = np.asarray(s, dtype=np.float64) / n
            arrays[f"psd/{curve}/{v}"] = mean
            arrays[f"psd_std/{curve}/{v}"] = np.sqrt(
                np.maximum(np.asarray(state["sumsq"][curve][v]) / n - mean**2, 0.0)
            )
        arrays[f"lam/{curve}"] = np.asarray(state["lam"][curve], dtype=np.float64)
        arrays[f"n/{curve}"] = np.array(int(state["n"][curve]))
    arrays["meta"] = np.array(json.dumps({**meta, "curves": state["info"]}, sort_keys=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def inscribed_square(mask: torch.Tensor) -> tuple[int, int, int]:
    """The largest axis-aligned square of true pixels in ``mask`` (H, W) -> ``(row0, col0, side)``; side 0 if none.
    Binary search on the side over a summed-area table: a full ``s`` x ``s`` window contains full smaller ones, so
    feasibility is monotone in ``s``. Ties: the top-left-most window."""
    m = torch.as_tensor(mask).to(torch.int64)
    h, w = m.shape
    ii = torch.zeros(h + 1, w + 1, dtype=torch.int64, device=m.device)
    ii[1:, 1:] = m.cumsum(0).cumsum(1)
    lo, hi, best = 0, min(h, w), (0, 0, 0)
    while lo < hi:
        s = (lo + hi + 1) // 2
        full = (ii[s:, s:] - ii[:-s, s:] - ii[s:, :-s] + ii[:-s, :-s]) == s * s  # every s x s window's top-left
        hits = full.nonzero()
        if len(hits):
            lo, best = s, (int(hits[0, 0]), int(hits[0, 1]), s)
        else:
            hi = s - 1
    return best


def window_origins(mask: torch.Tensor, tile: int) -> tuple[list[tuple[int, int]], int]:
    """Where the PSD windows of one dense domain with scored-pixel ``mask`` (H, W) sit -> ``([(row0, col0), ...],
    side)``. ``tile > 0``: the non-overlapping ``tile``-px grid the crop evaluation scores (14.4 km at 144 px),
    dropping any window not fully inside ``mask`` and the partial windows at the edge. ``tile == 0``: ONE window,
    the largest square inside ``mask`` -- the whole-domain spectrum, reaching the domain's own size (~1000 km on a
    1000 km Searchlight cell) instead of the 14.4 km of a training tile."""
    h, w = mask.shape
    if tile == 0:
        r0, c0, side = inscribed_square(mask)
        return ([(r0, c0)] if side else []), side
    kept: list[tuple[int, int]] = []
    for r in range(h // tile):
        for c in range(w // tile):
            if bool(mask[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile].all()):
                kept.append((r * tile, c * tile))
    return kept, tile


def cut(field: torch.Tensor, origins: list[tuple[int, int]], side: int) -> torch.Tensor:
    """``field`` (V, H, W) -> the ``side``-px windows at ``origins`` as ``(N, V, side, side)`` (N may be 0)."""
    if not origins:
        return field.new_zeros((0, field.shape[0], side, side))
    return torch.stack([field[:, r0 : r0 + side, c0 : c0 + side] for r0, c0 in origins])


def domain_tiles(
    field: torch.Tensor, tile: int, mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """:func:`window_origins` + :func:`cut` in one call -> ``((N, V, side, side), origins)``; no mask = all scored."""
    if mask is None:
        mask = torch.ones(field.shape[-2:], dtype=torch.bool, device=field.device)
    origins, side = window_origins(mask, tile)
    return cut(field, origins, side), origins


def coarse_windows(
    field: torch.Tensor,
    first_yx: tuple[float, float],
    spacing: float,
    tile: int,
    origins: list[tuple[int, int]],
    cells: int,
) -> torch.Tensor:
    """The ``cells`` x ``cells`` native coarse window under each ``tile``-px fine window (the crop loader's 5 x 5
    HRRR cells for a 144 px tile; ~327 cells under a whole 1000 km domain): ``field`` (V, h, w) with cell (0, 0)
    centred at ``first_yx`` fine px from the domain edge and ``spacing`` fine px per cell (the Searchlight
    ``hrrr_first`` / ``hrrr_spacing`` registration). Windows that would leave the coarse crop are dropped
    (returned N may be smaller)."""
    _, h, w = field.shape
    out = []
    for r0, c0 in origins:
        jy = int(np.floor((r0 + tile / 2 - first_yx[0]) / spacing + 0.5)) - cells // 2
        jx = int(np.floor((c0 + tile / 2 - first_yx[1]) / spacing + 0.5)) - cells // 2
        if jy < 0 or jx < 0 or jy + cells > h or jx + cells > w:
            continue
        out.append(field[:, jy : jy + cells, jx : jx + cells])
    return torch.stack(out) if out else field.new_zeros((0, field.shape[0], cells, cells))


COMMON_CURVES: tuple[str, ...] = ("prior", "hrrr_fc", "hrrr_an")


def compare_common(ref: dict[str, Any], other: dict[str, Any]) -> list[tuple[str, str, float]]:
    """``[(curve, var, max relative deviation)]`` over the common curves both loaded runs carry: two evals of the same
    sample set read the same hrrr tiles, so ``hrrr_*`` must agree to float precision; ``prior`` agrees only between
    runs of one prior catalog. A missing bin layout (different tile size) reports ``inf``."""
    out: list[tuple[str, str, float]] = []
    for curve in COMMON_CURVES:
        a, b = ref["psd"].get(curve), other["psd"].get(curve)
        if not a or not b:
            continue
        for v in sorted(set(a) & set(b)):
            if a[v].shape != b[v].shape or not np.allclose(ref["lam"][curve], other["lam"][curve]):
                out.append((curve, v, float("inf")))
                continue
            scale = np.maximum(np.abs(a[v]), np.abs(b[v]))
            dev = np.abs(a[v] - b[v]) / np.where(scale > 0, scale, 1.0)
            out.append((curve, v, float(dev.max()) if dev.size else 0.0))
    return out


def load(path: Path) -> dict[str, Any]:
    """-> ``{"meta": dict, "lam": {curve: (K,)}, "n": {curve: int}, "psd" | "psd_std": {curve: {var: (K,)}}}``."""
    with np.load(path) as z:
        out: dict[str, Any] = {"meta": json.loads(str(z["meta"])), "lam": {}, "n": {}, "psd": {}, "psd_std": {}}
        for k in z.files:
            kind, _, rest = k.partition("/")
            if kind == "lam":
                out["lam"][rest] = z[k]
            elif kind == "n":
                out["n"][rest] = int(z[k])
            elif kind in ("psd", "psd_std"):
                curve, _, v = rest.partition("/")
                out[kind].setdefault(curve, {})[v] = z[k]
    return out


def figure(
    runs: dict[str, dict[str, Any]],
    *,
    vars_: tuple[str, ...] = PSD_VARS,
    xmin_m: float = 200.0,
    title: str | None = None,
    square: bool = False,
    rtol: float = 1e-3,
) -> tuple[Any, list[tuple[str, str, str, float, float]]]:
    """``{label: load(npz)}`` -> (matplotlib Figure, every drawn curve as ``(run, curve, var, lam_m, psd)`` rows).

    One panel per variable: every run's ``model`` curve (solid, ``C<i>``) and the common curves drawn ONCE from the
    first run that carries them — except where a later run's common curve deviates from the reference by more than
    ``rtol`` (another prior catalog, another physics stitch): that curve is drawn again in the run's colour with the
    curve's own linestyle. ONE legend for the whole figure: ``generated field`` / ``prior`` / ``hrrr`` (the run's
    label in parentheses when there are several runs or a redrawn common curve). Log-log, wavelength coarse -> fine
    (left -> right), right edge ``xmin_m``. ``square``: panels on a grid with the spare cell holding the reference
    run's identity note."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(runs)
    ref = runs[labels[0]]
    differs = {(lab, curve, v) for lab in labels[1:] for curve, v, dev in compare_common(ref, runs[lab]) if dev > rtol}
    chosen = [v for v in vars_ if any(v in r["psd"].get("model", {}) for r in runs.values())]
    if square:
        ncol = 3 if len(chosen) > 4 else 2
        fig, axes = plt.subplots(-(-len(chosen) // ncol), ncol, figsize=(13, 13), squeeze=False)
    else:
        fig, axes = plt.subplots(1, len(chosen), figsize=(4.2 * len(chosen), 3.8), squeeze=False)
    panels = list(axes.flat)
    for ax in panels[len(chosen) :]:  # spare cells: the sample-set identity + estimator note
        ax.axis("off")
    if len(panels) > len(chosen):
        m = ref["meta"]
        curves = m.get("curves", {})
        note = (
            f"reference run: {m.get('run_name')}\nckpt: {m.get('rescore')}   tag: {m.get('rescore_tag')}\n"
            f"split: {m.get('split')}   n_samples: {m.get('n_samples')}   seed: {m.get('seed')}   "
            f"alpha: {m.get('sampler_alpha')}\nmodel field: {curves.get('model', {}).get('field')}   "
            f"wind frame: {m.get('wind_frame')}\n\n"
            + "\n".join(
                f"{c}: {ref['n'].get(c)} tiles, {i.get('px')} px @ {i.get('dx_m'):g} m, window {i.get('window')}"
                for c, i in curves.items()
            )
            + "\n\nper tile: mean removed, |X|^2 / N_px^2 (variance per Fourier cell),\n"
            "integer-wavenumber rings to each grid's Nyquist; mean over tiles."
        )
        panels[len(chosen)].text(0.0, 1.0, note, va="top", ha="left", fontsize=8.5, family="monospace", wrap=True)
    px = ref["meta"].get("curves", {}).get("model", {}).get("px")
    fig.suptitle(
        title or f"{ref['meta'].get('run_name')}  [{ref['meta'].get('split')}]  n={ref['n'].get('model')} x {px} px",
        fontsize=11,
    )
    names = {"model": "generated field", "prior": "prior", "hrrr_fc": "hrrr", "hrrr_an": "hrrr analysis"}
    rows: list[tuple[str, str, str, float, float]] = []
    handles: dict[str, Any] = {}  # one legend for the figure: label -> first line drawn with it
    for ax, v in zip(panels, chosen, strict=False):
        drawn: set[str] = set()
        for ri, (lab, r) in enumerate(runs.items()):
            color = f"C{ri % 10}"
            if v in r["psd"].get("model", {}):
                label = names["model"] if len(runs) == 1 else f"{names['model']} ({lab})"
                (line,) = ax.loglog(r["lam"]["model"], r["psd"]["model"][v], color=color, lw=1.6, label=label)
                handles.setdefault(label, line)
                rows += [
                    (lab, "model", v, float(lm), float(p)) for lm, p in zip(r["lam"]["model"], r["psd"]["model"][v])
                ]
            for curve, (col, ls) in COMMON_STYLE.items():
                if v not in r["psd"].get(curve, {}) or (curve in drawn and (lab, curve, v) not in differs):
                    continue
                lam, p = r["lam"][curve], r["psd"][curve][v]
                own = curve in drawn  # this run's version differs from the reference's: drawn again, in its colour
                label = f"{names[curve]} ({lab})" if own else names[curve]
                (line,) = ax.loglog(
                    lam,
                    p,
                    color=color if own else col,
                    ls=ls,
                    lw=1.4,
                    marker="o" if len(lam) < 8 else None,
                    ms=3,
                    label=label,
                )
                handles.setdefault(label, line)
                drawn.add(curve)
                rows += [(lab, curve, v, float(lm), float(pp)) for lm, pp in zip(lam, p)]
        xmax = max(float(r["lam"][c][0]) for r in runs.values() for c in r["lam"])
        ax.set_xlim(xmax * 1.05, xmin_m)  # coarse -> fine, left to right
        ax.set_xlabel("wavelength (m)")
        ax.set_ylabel("power (variance per Fourier cell)")
        ax.set_title(v, fontsize=10)
        ax.grid(alpha=0.25, which="both")
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=min(len(handles), 6), frameon=False)
    fig.tight_layout(rect=(0, 0.07 if not square else 0.03, 1, 0.975))
    return fig, rows
