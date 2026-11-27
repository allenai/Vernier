"""The physics-head sample figure (see wiki/physics/head/wind_head.md, "The sample figure").

Three CONCEPTUAL rows, drawn so the boundaries are visible rather than implied:

    ROW 1  FIELDS   three conceptual columns, each up to three conceptual sub-rows
             col 1  INPUT SIDE       HRRR_fc            (proposal, arch B/C)
             col 2  OUTPUT SIDE      HRRR_an   Stations  Generated
             col 3  SIMULATION       WindNinja, when the sample has it
    ROW 2  RAPSD    one panel per variable, every dense field above overlaid
    ROW 3  AUX      terrain (and AEF when present)

Rows 2 and 3 have a single conceptual column. Every wind field also gets a quiver panel,
so a "field cell" is three matplotlib columns wide: u10 | v10 | quiver. Conceptual
boundaries are drawn as figure-coordinate rules with group headers and row labels.

FOUR-VARIABLE recipes (``phys_head.temperature_mode`` and the extra-vars recipes such as
phys_mean_fc_4vars) keep ONE block: every field cell is ``u10 | v10 | wind_speed | quiver``
followed by the scalar channels (``t2m | td`` [| ``skin_t``]), channels looked up by NAME so
either channel order renders identically. The RAPSD row gives each wind channel its own
panel and overlays the scalars in one. The SIMULATION /
OBSERVATION column carries WindNinja on the wind cells and, when present, the ECOSTRESS
observation on the one scalar cell it exists for (a field entry's optional 4th element).

Nothing here re-implements a panel: the map/quiver/terrain primitives are the same
module-level helpers ``_render_sample`` uses (``vernier.data.utils``), and the spectra come
from ``vernier.metrics.rapsd``. This module only owns the LAYOUT.

Selected instead of the generic figure whenever a run has a physics head, under the same
``val/samples/...`` wandb key — the generic grammar has no place for the construction
proposal or the physics comparison, and drawing both would just duplicate panels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vernier.data.utils import (
    _dilate_px,
    add_boundaries,
    display_wind_angle,
    hrrr_lcc_cartopy,
    lcc_to_lonlat,
    normalise_rgb,
    normals_panel,
    terrain_panel,
    wind_vector_panel,
)

# The conceptual column each field belongs to, and the sub-row it occupies.
INPUT, OUTPUT, SIM = 0, 1, 2
CCOL_TITLES = ("INPUT SIDE", "OUTPUT SIDE", "SIMULATION / OBSERVATION")  # WindNinja sims; ECOSTRESS obs
CROW_TITLES = ("FIELDS", "RAPSD", "AUX")
RES_M = 100.0  # TARGET grid spacing (m); coarser fields get their own, derived from shape


WIND_CELLS = ("u10", "v10", "wind_speed")  # drawn left of the quiver; every other channel right of it


def _align_sample_field(value, mask, var_names):
    """Place a wind-only ``(u10, v10)`` reference (WindNinja, the solved wind) into the
    ``var_names`` channel layout by NAME, NaN (and mask False) on every other channel —
    absent temperatures are never drawn as observed zeros. Returns ``(value, mask,
    channels)``: the var_names indices the field really carries (None = all of them)."""
    if value.shape[0] != 2 or len(var_names) <= 2:
        return value, mask, None
    if not {"u10", "v10"} <= set(var_names):
        raise ValueError(f"Wind-only sample references need u10/v10 among {list(var_names)}")
    idx = [list(var_names).index("u10"), list(var_names).index("v10")]
    shape = (len(var_names), *value.shape[1:])
    if torch.is_tensor(value):
        full = value.new_full(shape, float("nan"))
        full[idx] = value
        if mask is not None:
            fm = value.new_zeros(shape, dtype=torch.bool)
            fm[idx] = mask.bool().expand_as(value)
            mask = fm
        return full, mask, idx
    full_np = np.full(shape, np.nan)
    full_np[idx] = value
    if mask is not None:
        fm_np = np.zeros(shape, dtype=bool)
        fm_np[idx] = np.broadcast_to(mask, value.shape)
        mask = fm_np
    return full_np, mask, idx


def derived_sample_fields(member_fields: list[dict], var_names: list[str]) -> tuple[list[dict], list[str]]:
    """Add scalar-derived panels; image 0 derives from the mean source vector.

    Inputs follow the existing [mean, member0, ...] visualization ordering.
    Reuse this before selecting shared color scales so displayed members contribute
    their derived-variable extremes as well as their original component extremes.
    """
    from vernier.data.derived import DERIVED_VARS, append_derived_fields

    result: list[dict[str, Any]] = []
    names = list(var_names)
    for fields in member_fields:
        expanded: dict[str, Any] = {}
        for label, entry in fields.items():
            arr, col, row, chans = _entry(entry)
            value, mask = arr if isinstance(arr, tuple) else (arr, None)
            value, mask, real = _align_sample_field(value, mask, var_names)
            value, mask, names = append_derived_fields(value, var_names, mask)
            if real is not None:  # padded wind-only field: its channels + what derives from them
                have = {var_names[i] for i in real}
                real += [j for j, n in enumerate(names) if j >= len(var_names) and set(DERIVED_VARS[n].deps) <= have]
                chans = real if chans is None else [c for c in chans if c in real]
            out_arr = (value, mask) if isinstance(arr, tuple) else value
            expanded[label] = (out_arr, col, row) if chans is None else (out_arr, col, row, chans)
        result.append(expanded)
    # Input 0 already contains mean u/v. Its derived speed must stay hypot(mean
    # u, mean v), consistent with its quiver, spectra and val_ens_mean metrics.
    return result, names


@dataclass(frozen=True)
class PhysSampleColorScales:
    """Reusable scalar/vector color limits for one geographic sample."""

    variable_ranges: dict[str, tuple[float, float]]
    wind_speed_max: float | None
    terrain_range: tuple[float, float] | None


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _uv_index(var_names) -> tuple[int, int]:
    """Channel indices of the wind pair; (0, 1) for a wind-less / legacy caller."""
    names = list(var_names)
    return (names.index("u10"), names.index("v10")) if {"u10", "v10"} <= set(names) else (0, 1)


def _entry(e):
    """Normalize a fields entry ``(array, ccol, srow)`` | ``(array, ccol, srow, channels)`` to
    ``(array, ccol, srow, channels | None)``. ``channels`` = the variable indices this field is
    DRAWN for (an observation that exists for one variable only, e.g. ECOSTRESS = skin_t)."""
    arr, ccol, srow = e[0], e[1], e[2]
    return arr, ccol, srow, (list(e[3]) if len(e) > 3 and e[3] is not None else None)


def _curve(field2d, res_m: float = RES_M):
    """(wavelength_m, power) for one 2-D field — the same recipe the generic figure's
    RAPSD row uses: nan->0, float32, DC bin dropped so log-log works.

    ``res_m`` is THAT field's own grid spacing. The coarse HRRR panels share this axis
    with the 100 m fields; plotting them at the target spacing would plant their spectrum
    30x too fine and read as if HRRR carried 200-400 m energy."""
    from vernier.metrics import rapsd, rapsd_freqs

    x = torch.from_numpy(np.ascontiguousarray(np.nan_to_num(field2d), dtype=np.float32))
    p = rapsd(x).cpu().numpy()
    # NORMALIZE TO VARIANCE DENSITY. rapsd() ffts with norm="backward", so raw power
    # scales with the pixel count SQUARED — the 3 km HRRR panels (8x8) would sit ~6
    # ORDERS below the 100 m fields (240x240) for an identical physical signal, which
    # is meaningless on a shared axis. Dividing by (H*W)^2 makes the curves comparable
    # (Parseval: sum|X|^2 / N^2 == variance), which is the whole point of overlaying them.
    n = float(x.shape[-2] * x.shape[-1])
    return res_m / rapsd_freqs(len(p))[1:], p[1:] / (n * n)


def _rule(fig, xs, ys, **kw):
    """A figure-coordinate separator between conceptual blocks."""
    from matplotlib.lines import Line2D

    fig.add_artist(Line2D(xs, ys, transform=fig.transFigure, **{"color": "0.55", "lw": 1.2, **kw}))


def _gap(fig, gs, a, b, axis: str) -> float:
    """The midpoint of the gutter between two GridSpec cells, in figure coords.

    Derived from the grid itself rather than assumed to be at a fraction of the figure:
    the field cells do not span edge-to-edge, so a rule drawn at "one third across"
    lands inside a panel block instead of between two of them."""
    pa, pb = gs[a].get_position(fig), gs[b].get_position(fig)
    return (pa.x1 + pb.x0) / 2 if axis == "x" else (pa.y0 + pb.y1) / 2


def _variable_ranges(fields: dict, var_names: list[str]) -> dict[str, tuple[float, float]]:
    """One padded (lo, hi) per variable over every field of a block (dense + station values).
    A sparse ``(array, mask)`` field counts only its observed cells: its fill is 0 in physical
    units, which stretched an absolute t2m/td scale to 0-300 K and flattened every panel."""
    dense = []
    for a, _c, _r, _ch in map(_entry, fields.values()):
        value, mask = a if isinstance(a, tuple) else (a, None)
        value = _np(value).astype(np.float64)
        if mask is not None:
            value = np.where(np.broadcast_to(_np(mask).astype(bool), value.shape), value, np.nan)
        dense.append(value)
    out: dict[str, tuple[float, float]] = {}
    for v, name in enumerate(var_names):
        vals = np.concatenate([d[v][np.isfinite(d[v])].ravel() for d in dense if d.shape[0] > v] or [np.zeros(0)])
        lo, hi = (float(vals.min()), float(vals.max())) if vals.size else (-1.0, 1.0)
        pad = 0.1 * (hi - lo or 1.0)
        out[name] = (lo - pad, hi + pad)
    return out


def phys_sample_color_scales(*, fields: dict, terrain, var_names: list[str]) -> PhysSampleColorScales:
    """Derive the shared field, vector, and terrain limits for one sample figure.

    Ensemble visualization supplies the union of fields from the displayed mean
    and capped members, then reuses the result for every image. W&B's Example Index
    changes the realization, never the color scale. The wind speed scale reads
    u10/v10 by name, so it is wind-only in any channel order.
    """
    iu, iv = _uv_index(var_names)
    # wind-carrying fields only: a channel-restricted observation (ECOSTRESS) has no wind
    winds = [
        _np(a[0] if isinstance(a, tuple) else a)
        for a, _c, _r, ch in map(_entry, fields.values())
        if ch is None or {iu, iv} <= set(ch)
    ]
    wind_speed_max = max(
        (float(np.nanmax(np.hypot(d[iu], d[iv]))) for d in winds if d.shape[0] > max(iu, iv)),
        default=None,
    )
    variable_ranges = _variable_ranges(fields, var_names)

    terrain_range = None
    if terrain is not None:
        terr = _np(terrain)
        if terr.ndim != 3:
            raise ValueError(f"phys_viz terrain must be (C, H, W), got {terr.shape}")
        elev = terr[0]
        terrain_range = (float(np.nanmin(elev)), float(np.nanmax(elev)))
    return PhysSampleColorScales(variable_ranges, wind_speed_max, terrain_range)


def render_phys_sample(
    *,
    fields: dict,
    terrain,
    aef,
    var_names: list[str],
    stations: tuple | None = None,
    view_extent,
    station_px: int = 3,
    header: str | None = None,
    variant: str = "",
    solver: str = "",
    struct_payload: dict | None = None,
    struct_bands=None,
    color_scales: PhysSampleColorScales | None = None,
    wind_frame: str = "grid",
    embed_label: str = "AEF",
    ensemble_spread=None,
    spread_of: str = "Generated",
):
    """Build ONE figure for a sample.

    ``fields`` maps a panel name to ``(array, conceptual_column, sub_row)``, where the
    array is ``(C, H, W)`` in PHYSICAL m/s — or ``(array, mask)`` for the sparse station
    field, whose mask is ``(C, H, W)`` or ``(1, H, W)`` (broadcast across variables).
    Absent panels — HRRR_an outside the validator, WindNinja without that child, the
    proposal under ``simple_1pass`` or the solver-off control — are simply left out and
    the LAYOUT COLLAPSES around them (2026-08-26): empty conceptual columns disappear and
    each column's sub-rows compact upward, so every run's figure shows exactly its own
    cells (declared ``ccol``/``srow`` give the ORDERING, not fixed positions).

    An entry may carry a 4th element, the var_names indices it is DRAWN for (a padded
    wind-only reference, or the ECOSTRESS observation that exists for one scalar only);
    fields sharing a (column, sub-row) slot then share one display row.

    ``struct_payload`` and ``struct_bands`` are accepted for older callers but no longer
    drawn; structure diagnostics remain in the separate pooled validation figures.

    ``ensemble_spread`` (the ensemble-MEAN figure only): the ``(C, H, W)`` per-pixel std across
    all K members in physical units, channels as ``var_names``. The ``spread_of`` field is then
    titled ``mean <var>`` and the spread gets its own display row directly beneath it, titled
    ``stdev <var>`` on a 0-based sequential scale per variable (no quiver, no RAPSD curve)."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    proj = hrrr_lcc_cartopy()
    # Earth-relative winds (hrrr_wind_frame: earth) are rotated back to grid components for
    # the quiver panels, with one angle at the view centre (None in the grid frame).
    cx = 0.5 * (view_extent[0] + view_extent[1])
    cy = 0.5 * (view_extent[2] + view_extent[3])
    cen_lon, cen_lat = lcc_to_lonlat(cx, cy)
    quiver_angle = display_wind_angle(cx, cy, wind_frame)
    wind_vars = [v for v in var_names if v in WIND_CELLS]
    scalars = [v for v in var_names if v not in WIND_CELLS]  # t2m / td [/ skin_t], right of the quiver
    iu, iv = _uv_index(var_names)
    entries = {name: _entry(e) for name, e in fields.items()}

    def _drawn(chans) -> set[str]:
        return set(var_names) if chans is None else {var_names[c] for c in chans}

    spread = None
    if ensemble_spread is not None and spread_of in entries:
        spread = _np(ensemble_spread).astype(np.float64)
        if spread.ndim != 3:
            raise ValueError(f"phys_viz ensemble_spread must be (C, H, W) physical units, got {spread.shape}")
    shown = {spread_of: "mean"} if spread is not None else {}

    def _label(name: str) -> str:
        return shown.get(name, name)

    # Wind cells, the quiver, then the scalars. SIMULATION carries scalar cells only for a
    # field that exists there (the ECOSTRESS observation), never for padded wind references.
    sim_scalars = set().union(*(_drawn(ch) for _a, cc, _r, ch in entries.values() if cc == SIM and ch is not None))
    col_cells = {
        c: [*wind_vars, "quiver", *(v for v in scalars if c != SIM or v in sim_scalars)] for c in (INPUT, OUTPUT, SIM)
    }
    # -- collapse: keep only conceptual columns with a field; compact sub-rows per column --
    present_cols = [c for c in (INPUT, OUTPUT, SIM) if any(cc == c for _a, cc, _r, _ch in entries.values())]
    col_start = {c: sum(len(col_cells[p]) for p in present_cols[:i]) for i, c in enumerate(present_cols)}
    row_pos: dict[int, dict[float, int]] = {}  # conceptual col -> {declared srow -> display row}
    for c in present_cols:
        rows = {r for _a, cc, r, _ch in entries.values() if cc == c}
        if spread is not None and entries[spread_of][1] == c:
            rows.add(entries[spread_of][2] + 0.5)  # the stdev row sits directly under the mean
        row_pos[c] = {r: i for i, r in enumerate(sorted(rows))}
    n_field_rows = max((len(m) for m in row_pos.values()), default=1)
    n_cols = max(1, sum(len(col_cells[c]) for c in present_cols))
    n_rows = n_field_rows + 2  # field sub-rows + RAPSD + AUX
    R_RAPSD, R_AUX = n_field_rows, n_field_rows + 1

    fig = plt.figure(figsize=(4.6 * n_cols, 4.2 * n_rows + 1.0))
    gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.34, wspace=0.24)

    # One 0..vmax speed scale across every quiver, and one range per variable, so the
    # panels are directly comparable rather than each auto-scaled to itself. FM/FGN
    # visualization passes image index 0's (ensemble mean) scales for every sample.
    dense = [_np(a[0] if isinstance(a, tuple) else a) for a, _c, _r, _ch in map(_entry, fields.values())]
    scales = color_scales or phys_sample_color_scales(fields=fields, terrain=terrain, var_names=var_names)
    missing_ranges = [name for name in var_names if name not in scales.variable_ranges]
    if missing_ranges:
        raise ValueError(f"phys_viz color scales are missing variables: {missing_ranges}")
    vmax = scales.wind_speed_max
    rng = scales.variable_ranges

    def _col0(ccol: int) -> int:
        return col_start[ccol]

    # the finest field on the page defines the target grid; coarser ones scale off it
    fine_px = max((d.shape[-1] for d in dense), default=1)

    stn_v = stn_m = None
    if stations is not None and stations[0] is not None and stations[1] is not None:
        stn_v, stn_m = _np(stations[0]), _np(stations[1]).astype(bool)

    def _station_mae(field: np.ndarray, v: int) -> float | None:
        """MAE of a DENSE field against the station truth, at the valid station cells.
        Coarse fields (HRRR) are skipped rather than interpolated — scoring them here
        would silently compare a 3 km cell to a point gauge."""
        if stn_v is None or stn_m is None or stn_v.shape[0] <= v:
            return None
        if field.shape[-2:] != stn_v.shape[-2:]:
            return None
        mv = stn_m[v if stn_m.shape[0] > v else 0]
        d = np.abs(field - stn_v[v])[mv & np.isfinite(field) & np.isfinite(stn_v[v])]
        return float(d.mean()) if d.size else None

    # --- CONCEPTUAL ROW 1: fields (positions collapsed to the present cells) ---
    for name, (arr, ccol, decl_row, chans) in entries.items():
        srow = row_pos[ccol][decl_row]
        drawn = _drawn(chans)
        data, mask = arr if isinstance(arr, tuple) else (arr, None)
        d = _np(data)
        if d.ndim != 3:
            raise ValueError(f"phys_viz field {name!r} must be (C, H, W) physical units, got {d.shape}")
        m = _np(mask).astype(bool) if mask is not None else None
        c0 = _col0(ccol)
        for offset, vn in enumerate(col_cells[ccol]):
            if vn == "quiver" or vn not in drawn:
                continue
            v = var_names.index(vn)
            if d.shape[0] <= v:
                continue
            ax = fig.add_subplot(gs[srow, c0 + offset], projection=proj)
            ax.set_extent(view_extent, crs=proj)
            mv = None if m is None else m[v if m.shape[0] > v else 0]
            plot = d[v] if mv is None else _dilate_px(d[v], mv, station_px)
            im = ax.imshow(
                plot,
                extent=view_extent,
                origin="lower",
                vmin=rng[vn][0],
                vmax=rng[vn][1],
                transform=proj,
                interpolation="nearest",
                zorder=5 if m is not None else 1,
            )
            add_boundaries(ax)
            ax.set_title(f"{_label(name)} {vn}", fontsize=11)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if m is None and (mae := _station_mae(d[v], v)) is not None:
                # axes-coordinate text, not set_xlabel: a cartopy GeoAxes suppresses
                # axis labels, so the annotation would silently never draw.
                ax.text(
                    0.5,
                    -0.06,
                    f"station MAE {mae:.3f} {'m/s' if vn in WIND_CELLS else 'K'}",
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=9.5,
                    color="0.25",
                )
        if d.shape[0] > max(iu, iv) and {"u10", "v10"} <= drawn:
            wind_vector_panel(
                fig,
                gs[srow, c0 + col_cells[ccol].index("quiver")],
                d[iu],
                d[iv],
                view_extent,
                f"{_label(name)} wind vector",
                proj=proj,
                extent=view_extent,
                valid2d=None if m is None else (m[0] if m.shape[0] == 1 else (m[iu] & m[iv])),
                vmax=vmax,
                # sparse station arrows are 2x the dense length (quiver scale is
                # inverse): a handful of gauges have room, and at the dense density
                # they were too short to read a direction off.
                arrow_scale=14 if m is not None else 28,
                angle_rad=quiver_angle,
            )

    if spread is not None:
        # member stdev row: one 0..max scale per variable, own colormap so it never reads as a field
        _a, s_col, s_row, s_chans = entries[spread_of]
        srow, c0 = row_pos[s_col][s_row + 0.5], _col0(s_col)
        for offset, vn in enumerate(col_cells[s_col]):
            v = var_names.index(vn) if vn in var_names else -1
            if vn == "quiver" or vn not in _drawn(s_chans) or spread.shape[0] <= v:
                continue
            finite = spread[v][np.isfinite(spread[v])]
            ax = fig.add_subplot(gs[srow, c0 + offset], projection=proj)
            ax.set_extent(view_extent, crs=proj)
            im = ax.imshow(
                spread[v],
                extent=view_extent,
                origin="lower",
                cmap="magma",
                vmin=0.0,
                vmax=float(finite.max()) if finite.size and finite.max() > 0 else 1e-6,
                transform=proj,
                interpolation="nearest",
            )
            add_boundaries(ax)
            ax.set_title(f"stdev {vn}", fontsize=11)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if finite.size:
                ax.text(
                    0.5,
                    -0.06,
                    f"mean stdev {finite.mean():.3f} {'m/s' if vn in WIND_CELLS else 'K'}",
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=9.5,
                    color="0.25",
                )

    # --- CONCEPTUAL ROW 2: RAPSD (one conceptual column) ---
    rapsd_groups = [[v] for v in wind_vars] + ([scalars] if scalars else [])
    rapsd_grid = gs[R_RAPSD, :].subgridspec(1, len(rapsd_groups), wspace=0.24)
    for panel, variables in enumerate(rapsd_groups):
        ax = fig.add_subplot(rapsd_grid[panel])
        for vi, vn in enumerate(variables):
            v = var_names.index(vn)
            for fi, (name, (arr, _col, _r, chans)) in enumerate(entries.items()):
                if isinstance(arr, tuple) or vn not in _drawn(chans):
                    continue  # sparse stations have no meaningful radial spectrum; padded channels none at all
                d = _np(arr)
                # mostly off-coverage (WindNinja gaps, no ECOSTRESS overpass): the nan->0 fill would fake a spectrum
                if d.shape[0] <= v or min(d.shape[-2:]) < 8 or float(np.isfinite(d[v]).mean()) < 0.98:
                    continue
                # same geographic footprint for every panel, so a field's spacing is the
                # target spacing scaled by how many fewer pixels it spans.
                res = RES_M * fine_px / max(1, d.shape[-1])
                lam, p = _curve(d[v], res)
                label = f"{name} {vn}" if len(variables) > 1 else name
                ax.loglog(lam, p, label=label, lw=1.6, color=f"C{fi % 10}", ls="--" if vi else "-")
        ax.set_xlim(max(ax.get_xlim()[1], 400.0), 200.0)  # coarse -> fine; stop at 200 m
        ax.set_xlabel("wavelength (m)")
        ax.set_ylabel("power")
        ax.set_title(f"RAPSD {' + '.join(variables)}", fontsize=11)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)

    # --- CONCEPTUAL ROW 3: AUX (terrain and/or AEF) ---
    aux = []
    for kind, arr in (("terrain", terrain), ("aef", aef)):
        if arr is None:
            continue
        a = _np(arr)
        if a.ndim != 3:
            raise ValueError(f"phys_viz {kind} must be (C, H, W), got {a.shape}")
        aux.append((kind, a))
        # the terrain child carries [elevation, n_e, n_n, n_up]; the unit surface
        # normals are what the flow-around physics actually keys on, so they belong
        # beside the elevation rather than being implied by it.
        if kind == "terrain" and a.shape[0] >= 4:
            aux.append(("normals", a))
    # proportional column boundaries: every aux panel gets >= 1 grid column even on a
    # narrow collapsed figure (the old n_cols//(len+1) span hit 0 there and GridSpec
    # rejects an empty slice); panels beyond the column count are dropped, not crashed
    _bnd = [round(i * n_cols / max(1, len(aux))) for i in range(len(aux) + 1)]
    for i, (kind, arr) in enumerate(aux):
        if _bnd[i] >= _bnd[i + 1]:
            continue
        sl = gs[R_AUX, _bnd[i] : _bnd[i + 1]]
        if kind == "normals":
            normals_panel(fig, sl, arr, "Terrain normals (RGB)", proj=proj, extent=view_extent, ext=view_extent)
        elif kind == "terrain":
            e = arr[0]
            terrain_range = scales.terrain_range or (float(np.nanmin(e)), float(np.nanmax(e)))
            terrain_panel(
                fig,
                sl,
                arr,
                "Terrain elevation (m)",
                proj=proj,
                extent=view_extent,
                ext=view_extent,
                cmap="terrain",
                vmin=terrain_range[0],
                vmax=terrain_range[1],
            )
        else:
            ax = fig.add_subplot(sl, projection=proj)
            ax.set_extent(view_extent, crs=proj)
            bands = [b for b in (1, 4, 16) if b < arr.shape[0]] or [0]
            ax.imshow(
                normalise_rgb([arr[b] for b in bands]),
                extent=view_extent,
                origin="lower",
                transform=proj,
                interpolation="nearest",
            )
            add_boundaries(ax)
            ax.set_title(f"{embed_label} (RGB)", fontsize=11)

    # --- conceptual-boundary furniture ---
    # Every coordinate comes from the GridSpec, so the rules land in the gutters BETWEEN
    # blocks at any variable count / figure size rather than at assumed fractions.
    fields_top = gs[0, 0].get_position(fig).y1
    fields_bot = gs[n_field_rows - 1, 0].get_position(fig).y0
    y_rapsd = _gap(fig, gs, (n_field_rows - 1, 0), (R_RAPSD, 0), "y")
    y_aux = _gap(fig, gs, (R_RAPSD, 0), (R_AUX, 0), "y")

    for c in present_cols:
        mid = (gs[0, _col0(c)].get_position(fig).x0 + gs[0, _col0(c) + len(col_cells[c]) - 1].get_position(fig).x1) / 2
        fig.text(
            mid, fields_top + 0.012, CCOL_TITLES[c], ha="center", va="bottom", fontsize=13, weight="bold", color="0.35"
        )
    # the CCOL rules bound the FIELDS block only — rows 2 and 3 are one conceptual column
    for a, b in zip(present_cols, present_cols[1:]):
        x = _gap(fig, gs, (0, _col0(a) + len(col_cells[a]) - 1), (0, _col0(b)), "x")
        _rule(fig, [x, x], [fields_bot - 0.01, fields_top + 0.008], ls=":")
    for y in (y_rapsd, y_aux):
        _rule(fig, [0.015, 0.985], [y, y])
    for y_lo, y_hi, t in (
        (y_rapsd, fields_top, CROW_TITLES[0]),
        (y_aux, y_rapsd, CROW_TITLES[1]),
        (gs[R_AUX, 0].get_position(fig).y0, y_aux, CROW_TITLES[2]),
    ):
        fig.text(
            0.006,
            (y_lo + y_hi) / 2,
            t,
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
            color="0.35",
            rotation=90,
        )

    bits = [
        b
        for b in (
            header,
            f"centroid (lat, lon) = ({cen_lat:.4f}, {cen_lon:.4f})",
            f"phys_head: {variant}" if variant else "",
            f"solver: {solver}" if solver else "",
        )
        if b
    ]
    fig.suptitle("  ·  ".join(bits), fontsize=13, y=0.995)
    return fig


def phys_sample_fields(
    ph_out,
    *,
    station_phys,
    station_mask,
    hrrr_fc,
    generated_phys=None,
    hrrr_an=None,
    wn=None,
    forecast_physics=None,
    analysis_physics=None,
    observation=None,
    observation_label: str = "ECOSTRESS",
    observation_channels=None,
    cond_tag: str = "fc",
    physics_label: str | None = None,
) -> dict:
    """Assemble :func:`render_phys_sample`'s ``fields`` from one physics-head prediction.

    Placement follows the brief: HRRR_fc top-left, HRRR_an top-right, stations mid-right,
    WindNinja mid-simulation, and — for the variants that build one — the construction
    proposal bottom-left with the generated output bottom-right, so the proposal and what
    the network made of it sit side by side. ``forecast_physics`` (the solved
    zero-residual FORECAST physics) sits on the INPUT side directly under HRRR_fc;
    ``analysis_physics`` (the solved ANALYSIS physics — the struct_an reference) fills
    SIMULATION row 3 directly under WindNinja. ``observation`` (the ECOSTRESS skin_t of this
    sample in physical K — all-NaN without an overpass, which draws the "empty box") shares
    WindNinja's SIMULATION / OBSERVATION row, restricted to ``observation_channels`` (the one
    scalar it exists for: skin_t, or t2m in the LST-guidance recipe).

    ``cond_tag='an'`` (conditioner=hrrr_an): the ``hrrr_fc``/``forecast_physics`` slots
    carry the ANALYSIS background and its solved physics — label them truthfully and
    reject the fc-mode-only extras, so nothing forecast-flavoured appears in the figure."""
    if cond_tag == "an" and (hrrr_an is not None or analysis_physics is not None):
        raise ValueError(
            "phys_sample_fields: under cond_tag='an' the background IS the analysis — "
            "pass it as hrrr_fc/forecast_physics and leave hrrr_an/analysis_physics unset"
        )
    bg_lab = "HRRR_fc" if cond_tag == "fc" else "HRRR_an"
    bg_phys_lab = physics_label or ("Forecast physics" if cond_tag == "fc" else "Analysis physics")
    # The head recipes are T=1 (sizes.xt_size[1] == 1); render that frame. `u_*` are
    # (B, T, H, W) physical m/s, so [0, 0] is this sample's single frame.
    if generated_phys is None:  # the wind-only head figure draws the delivered wind itself
        u_f, v_f = ph_out["u_final"]
        generated_phys = torch.stack([u_f[0, 0], v_f[0, 0]])
    fields: dict = {
        bg_lab: (hrrr_fc, INPUT, 0),
        "Stations": ((station_phys, station_mask), OUTPUT, 1),
        "Generated": (generated_phys, OUTPUT, 2),
    }
    if hrrr_an is not None:
        fields["HRRR_an"] = (hrrr_an, OUTPUT, 0)
    if wn is not None:
        fields["WindNinja"] = (wn, SIM, 1)
    if observation is not None:
        fields[observation_label] = (observation, SIM, 1, observation_channels)
    if forecast_physics is not None:
        # The complete zero-residual calibrated field (background -> construction ->
        # pinned mass+momentum solve) — the SAME tensor the prior panel
        # already uses, so no extra solve happens for this cell. INPUT side, directly
        # under the coarse background it derives from.
        fields[bg_phys_lab] = (forecast_physics, INPUT, 1)
    if analysis_physics is not None:
        # The solved ANALYSIS physics (HRRR_an -> construction -> pinned solve) — the
        # struct_an reference field, SIMULATION column directly under WindNinja. This one
        # DOES cost one extra (no-grad) solve per rendered sample.
        fields["Analysis physics"] = (analysis_physics, SIM, 2)
    return fields


def phys_sample_struct_payload(
    *, obs, mask, gen, hrrr, prior=None, res_m: float, bands, var_names=None
) -> dict[str, float]:
    """Finalized ``val/struct/*`` payload for ONE sample, for standalone diagnostics.

    ``(C, T, H, W)`` PHYSICAL tensors (obs = station field, gen = delivered wind,
    hrrr = interpolated raw background, prior = the calibrated physics), run through the
    SAME station_structure_sums -> n_pairs -> finalize_structure_metrics pipeline the
    pooled val metrics use, so the per-sample curves and the val figure read identically.
    ``mask`` may be (1, T, H, W) (broadcast across channels). Returns {} when the sample
    has no co-valid station pair in any band."""
    from vernier.data.derived import append_derived_fields
    from vernier.metrics import finalize_structure_metrics, station_structure_sums

    variables = list(var_names or ["u10", "v10"])
    obs, mask, names = append_derived_fields(obs, variables, mask)

    def expand(field):
        if field is None or field.shape[0] == len(names):
            return field
        field = _align_sample_field(field, None, variables)[0]
        return append_derived_fields(field, variables)[0]

    gen, hrrr, prior = expand(gen), expand(hrrr), expand(prior)

    m = mask.bool()
    if m.shape[0] == 1 and obs.shape[0] > 1:
        m = m.expand_as(obs)
    ss = station_structure_sums(
        obs[None].float().cpu(),
        m[None].cpu(),
        [[i] for i in range(len(names))],
        names,
        res_m=float(res_m),
        bands=bands,
        gen=gen[None].float().cpu(),
        hrrr=hrrr[None].float().cpu() if hrrr is not None else None,
        prior=prior[None].float().cpu() if prior is not None else None,
        prior_channels=list(range(len(names))) if prior is not None else None,
    )
    if not ss:
        return {}
    payload = {k: (num / cnt if cnt else float("nan")) for k, (num, cnt) in ss.items()}
    for k, (_num, cnt) in ss.items():  # same n_pairs derivation as _combine_val_metrics
        if "/s_obs@" in k:
            payload[k.replace("/s_obs@", "/n_pairs@")] = float(cnt)
    finalize_structure_metrics(payload)
    return payload
