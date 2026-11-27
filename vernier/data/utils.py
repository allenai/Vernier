"""Cross-module utility shims for `vernier.data`.

Two clusters of helpers:

* Lightweight shims (`GeoSlice`, `array_to_tensor`, `lazy_import`) used by the
  data pipeline (`dataset.py`, `sampler.py`). No heavy imports at module load.
* Cartopy-backed viz helpers (`hrrr_lcc_cartopy`, `add_boundaries`, ESRI tile
  provider + `add_hillshade`) shared between `station_sampling.py` and
  `benchmark/benchmark_loader.py`. Cartopy is imported lazily *inside* each function so
  importing this module stays cheap for the non-viz code paths.
"""

from __future__ import annotations

import importlib
import math
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

# Spatiotemporal slice used by GeoDataset / GeoSampler. A 3-tuple
# (x_slice, y_slice, t_slice) is the canonical form; a bare slice is
# accepted by GeoDataset._disambiguate_slice and broadcast.
GeoSlice = tuple[slice, slice, slice] | tuple[slice, ...] | slice


def array_to_tensor(arr: Any) -> Tensor:
    """Convert a numpy / xarray-backed array to a CPU `torch.Tensor`.

    Falls through `np.asarray` so xarray DataArrays and dask-backed
    arrays both compute before tensorisation.
    """
    return torch.from_numpy(np.ascontiguousarray(np.asarray(arr)))


def lazy_import(name: str):
    """Import a module only when first called, mirroring TorchGeo's helper.

    Used to defer optional heavy imports (rioxarray, xarray, tqdm,
    timezonefinder) so module-import time stays low and missing optional
    deps don't break unrelated codepaths.
    """
    return importlib.import_module(name)


# =============================================================================
# Viz helpers — shared between `station_sampling.py` and `benchmark/benchmark_loader.py`.
# Cartopy is imported lazily *inside* each function so importing utils.py
# stays cheap for hot-path callers (dataset.py, sampler.py).
# =============================================================================

# Public ESRI ArcGIS REST tile endpoints — no API key required. World_Hillshade
# and World_Shaded_Relief are the highest-resolution shaded-relief layers ESRI
# serves under their open terms-of-use. All return 256 px Web Mercator tiles;
# cartopy reprojects into the GeoAxes' projection automatically.
ESRI_TILE_URLS: dict[str, str] = {
    "esri-hillshade": "https://server.arcgisonline.com/ArcGIS/rest/services/Elevation/World_Hillshade/MapServer/tile/{z}/{y}/{x}",
    "esri-shaded-relief": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}",
    "esri-terrain": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Terrain_Base/MapServer/tile/{z}/{y}/{x}",
    "esri-natgeo": "https://server.arcgisonline.com/ArcGIS/rest/services/NatGeo_World_Map/MapServer/tile/{z}/{y}/{x}",
}
DEFAULT_TERRAIN_PROVIDER = "esri-hillshade"


def esri_tiler(provider: str = DEFAULT_TERRAIN_PROVIDER):
    """Factory: cartopy `GoogleWTS`-compatible tile provider for the given
    ESRI ArcGIS REST endpoint."""
    import cartopy.io.img_tiles as cimg_tiles

    if provider not in ESRI_TILE_URLS:
        raise ValueError(f"unknown ESRI provider {provider!r}; choices: {sorted(ESRI_TILE_URLS)}")

    class _Tiler(cimg_tiles.GoogleWTS):
        def __init__(self):
            super().__init__()
            self.url_template = ESRI_TILE_URLS[provider]

        def _image_url(self, tile):
            x, y, z = tile
            return self.url_template.format(z=z, y=y, x=x)

    return _Tiler()


def auto_terrain_zoom(window_m: float, target_px: int = 900) -> int:
    """Pick a Web Mercator tile zoom so a *window_m*-wide extent renders at
    ~*target_px* pixels. 156543.03 m/px is the equator resolution at z=0;
    each zoom level halves it. Clamped to [4, 14] — z=14 is the deepest
    ESRI hillshade coverage globally."""
    z = int(round(np.log2(156543.03 * target_px / max(window_m, 1.0))))
    return max(4, min(14, z))


def hrrr_lcc_cartopy():
    """cartopy CRS matching the HRRR LCC grid_mapping (lon0=-97.5,
    lat0=lat1=lat2=38.5, GRS80-sphere radius 6,371,229 m)."""
    import cartopy.crs as ccrs

    return ccrs.LambertConformal(
        central_longitude=-97.5,
        central_latitude=38.5,
        standard_parallels=(38.5, 38.5),
        false_easting=0.0,
        false_northing=0.0,
        globe=ccrs.Globe(semimajor_axis=6371229, semiminor_axis=6371229, ellipse=None),
    )


HRRR_LCC_PROJ4 = (
    "+proj=lcc +a=6371229 +b=6371229 +lon_0=-97.5 +lat_0=38.5 +lat_1=38.5 +lat_2=38.5 +x_0=0.0 +y_0=0.0 +no_defs"
)


def lcc_to_lonlat(x_m, y_m):
    """HRRR Lambert-conformal metres -> (lon, lat) degrees (scalars or arrays)."""
    from pyproj import Transformer

    return Transformer.from_crs(HRRR_LCC_PROJ4, "EPSG:4326", always_xy=True).transform(x_m, y_m)


def display_wind_angle(cx_m: float, cy_m: float, wind_frame: str = "grid") -> float | None:
    """Angle [rad] that turns the EARTH-relative ``(u, v)`` a figure holds under
    ``hrrr_wind_frame: earth`` back into Lambert grid components, so a quiver drawn on
    the HRRR LCC map (``transform=proj``) points the right way. One angle per sample from
    the sample centre ``(cx_m, cy_m)``, like the physics prior (the per-pixel variation
    across a tile is < 0.25 deg: ``wind_frame.max_centre_angle_error_deg``). ``None`` for
    the grid frame, where the components already are grid components."""
    from vernier.data.wind_frame import HRRR_LATIN1_DEG, HRRR_LATIN2_DEG, HRRR_LOV_DEG, check_frame, grid_angle

    if check_frame(wind_frame) != "earth":
        return None
    lon, _lat = lcc_to_lonlat(float(cx_m), float(cy_m))
    return float(grid_angle(float(lon), HRRR_LOV_DEG, HRRR_LATIN1_DEG, HRRR_LATIN2_DEG))


def embedding_label(cfg) -> str:
    """Display name of the surface-embedding stream for figure titles and logs: ``"OlmoEarth"``
    when the ``AEFZarrDataset`` child serves an OlmoEarth store (its ``name``/``path`` says so,
    e.g. ``name: olmoearth_int8`` from ``+embedding=olmoearth64``), else ``"AEF"``. The stream
    SLOT is still called ``aef`` in the config whichever store it reads."""
    children = None
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(cfg, DictConfig):
            children = OmegaConf.select(cfg, "dataset.datasets", default=None)
    except ImportError:  # pragma: no cover
        pass
    if children is None and isinstance(cfg, dict):
        children = (cfg.get("dataset") or {}).get("datasets")
    for child in (children or {}).values():
        if not str(child.get("_target_", "")).endswith("AEFZarrDataset"):
            continue
        tag = f"{child.get('name', '')} {child.get('path', '')}".lower()
        return "OlmoEarth" if "olmoearth" in tag else "AEF"
    return "AEF"


def add_boundaries(ax, *, zorder: int = 20) -> None:
    """Coastline + state + country borders drawn on top of any imagery."""
    import cartopy.feature as cfeature

    ax.add_feature(cfeature.COASTLINE, edgecolor="black", linewidth=0.7, zorder=zorder)
    ax.add_feature(cfeature.STATES, edgecolor="dimgray", linewidth=0.5, zorder=zorder)
    ax.add_feature(cfeature.BORDERS, edgecolor="black", linewidth=0.5, zorder=zorder)


def add_hillshade(
    ax,
    *,
    provider: str = DEFAULT_TERRAIN_PROVIDER,
    zoom: int | None = None,
    window_m: float | None = None,
    zorder: int = 1,
    interpolation: str = "bilinear",
) -> bool:
    """Render an ESRI tiled hillshade (or related terrain layer) under the
    plotted imagery on `ax`. If `zoom` is None, derived from `window_m` via
    :func:`auto_terrain_zoom`. Returns True on success, False on network /
    rate-limit failure so callers can fall back cleanly."""
    import warnings

    try:
        tiler = esri_tiler(provider)
        z = zoom if zoom is not None else auto_terrain_zoom(window_m or 250_000.0)
        ax.add_image(tiler, z, zorder=zorder, interpolation=interpolation)
        return True
    except Exception as e:  # pragma: no cover — network-dependent
        warnings.warn(f"add_hillshade: failed to load ESRI {provider!r} tiles ({e})")
        return False


def normalise_rgb(channels: list[np.ndarray]) -> np.ndarray:
    """Per-channel percentile stretch into [0, 1]. NaN-tolerant: all-NaN
    channels (e.g. no coverage in the query) render as zeros instead of
    triggering a runtime warning. Returns an `(H, W, len(channels))` stack."""
    out = []
    for ch in channels:
        valid = np.isfinite(ch)
        if not valid.any():
            out.append(np.zeros_like(ch, dtype=np.float64))
            continue
        lo, hi = np.nanpercentile(ch, [2, 98])
        span = max(hi - lo, 1e-9)
        norm = np.clip((ch - lo) / span, 0, 1)
        out.append(np.where(valid, norm, 0.0))
    return np.stack(out, axis=-1)


def compute_key_extents(
    query: GeoSlice,
    dataset: Any,
    key_to_ds_name: dict[str, str] | None = None,
    matroshka: dict[str, float] | None = None,
) -> dict[str, tuple[float, float, float, float]]:
    """Map each top-level sample key → ``(xmin, xmax, ymin, ymax)`` physical extent
    in the dataset's CRS, accounting for per-child ``matroshka`` query expansion
    (centroid-preserving, mirrors :py:meth:`MetaZarrDataset._expand_query`).

    Used by alignment-verification viz to place each stream's ``imshow`` at its
    *own* physical extent while a shared ``ax.set_extent`` keeps the cartopy
    boundary overlays anchored to a single base view.

    ``matroshka`` defaults to ``dataset.matroshka``. ``key_to_ds_name`` defaults
    to auto-discovery via each child's ``.data_vars``; pass it explicitly for
    children (e.g. ``StationDataset``) whose output keys are rewritten by a
    transform after the dataset emits them.
    """
    if matroshka is None:
        matroshka = getattr(dataset, "matroshka", {})
    if isinstance(query, slice):
        raise TypeError("compute_key_extents requires a tuple GeoSlice, not a bare slice")
    x_slice, y_slice = query[0], query[1]
    xmin, xmax = min(x_slice.start, x_slice.stop), max(x_slice.start, x_slice.stop)
    ymin, ymax = min(y_slice.start, y_slice.stop), max(y_slice.start, y_slice.stop)
    x_center, y_center = (xmin + xmax) / 2, (ymin + ymax) / 2
    if key_to_ds_name is None:
        key_to_ds_name = {k: name for name, ds in dataset.datasets.items() for k in getattr(ds, "data_vars", {})}
    extents: dict[str, tuple[float, float, float, float]] = {}
    for k, ds_name in key_to_ds_name.items():
        mult = matroshka.get(ds_name, 1.0)
        x_half = (xmax - xmin) / 2 * mult
        y_half = (ymax - ymin) / 2 * mult
        extents[k] = (x_center - x_half, x_center + x_half, y_center - y_half, y_center + y_half)
    return extents


def centered_extent(cx: float, cy: float, side_m: float) -> tuple[float, float, float, float]:
    """Square ``(xmin, xmax, ymin, ymax)`` of side ``side_m`` centred on ``(cx, cy)``.

    The single shared viz extent for streams that were cropped to one common
    (centroid-aligned) footprint — see ``_render_sample``'s ``view_extent``."""
    h = side_m / 2.0
    return (cx - h, cx + h, cy - h, cy + h)


def viz_footprint_m(ds, target_px: int | None = None) -> float | None:
    """Side length (m) of the single post-crop footprint every viz stream shares.

    After ``StreamRandomCrop`` all streams are center-aligned on ONE footprint, so
    the viz must place every panel (and the cartopy view/coastline) at that one
    extent — not the raw, pre-crop query window, which over-states the rendered
    area and misregisters the overlays (most visibly on the high-res AEF).

    Read from the ``StreamRandomCrop`` on ``ds``'s transform chain. With
    ``target_px`` set, fall back to the ``target`` child's ``grid_res_m`` ×
    ``target_px`` (the rendered target size) — for callers that crop to model
    sizes via ``fit_shape`` rather than a ``StreamRandomCrop``. Returns ``None``
    when no crop is involved (caller keeps the legacy base-query extent), so it is
    safe to call on an un-cropped (raw) dataset: pass no ``target_px`` and it
    yields ``None`` unless a crop is actually attached."""
    from vernier.data.transforms import Compose, StreamRandomCrop

    tf = getattr(ds, "transforms", None)
    stages = tf.transforms if isinstance(tf, Compose) else ([tf] if tf is not None else [])
    for st in stages:
        if isinstance(st, StreamRandomCrop):
            return float(st.footprint_m)
    if target_px is not None:
        for child in getattr(ds, "datasets", {}).values():
            if getattr(child, "target", False) and getattr(child, "grid_res_m", None):
                return float(child.grid_res_m) * int(target_px)
    return None


def upsample_to(arr: np.ndarray, target_shape: tuple[int, int], order: int = 0) -> np.ndarray:
    """Resize a 2-D array to `target_shape` via `scipy.ndimage.zoom`. Default
    `order=0` (nearest-neighbour) — preserves the source values, replicates
    them across the target grid. Use `order=1` for bilinear. No-op when
    shapes already match. scipy is lazy-imported."""
    if arr.shape == tuple(target_shape):
        return arr
    from scipy.ndimage import zoom as _zoom

    zoom_factors = (target_shape[0] / arr.shape[0], target_shape[1] / arr.shape[1])
    return _zoom(arr, zoom_factors, order=order)


def _descent_to_geoslice(trace: dict, half_width_m: float) -> GeoSlice:
    """Trajectory ``trace`` (from a ``StationSampler`` or ``PatchSampler``) → a
    ``(x, y, t)`` GeoSlice: a ``half_width_m`` square around the projected centroid
    over the time window.

    If the trace carries ``lead_hour`` + ``init_time`` (``PatchSampler``,
    forecast→analysis), they are packed into the time-slice ``step`` so a
    ``ForecastZarrDataset`` can address ``(init, lead)``. The step is otherwise
    ``None`` and ignored by every other dataset — the station path is unchanged."""
    cx, cy = float(trace["coord_proj"][0]), float(trace["coord_proj"][1])
    ts = trace["ts_window"]
    lead = trace.get("lead_hour")
    t_step = (lead, trace.get("init_time")) if lead is not None else None
    return (
        slice(cx - half_width_m, cx + half_width_m, None),
        slice(cy - half_width_m, cy + half_width_m, None),
        slice(ts[0], ts[-1], t_step),
    )


def _dilate_px(vals: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """Viz-only halo for sparse station rasters: spread each valid cell's value
    into a ``k×k`` pixel block (``k`` = FINAL pixel span, odd; an even ``k`` acts
    as ``k-1``; ``k<=1`` returns the plain masked array). Filled centre-out, so
    where two halos collide the nearer station wins. Invalid cells stay NaN."""
    out = np.where(mask, vals, np.nan).astype(float)
    r = (int(k) - 1) // 2
    if r < 1 or not mask.any():
        return out
    filled = mask.copy()
    offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if (dy, dx) != (0, 0)]
    offs.sort(key=lambda o: (max(abs(o[0]), abs(o[1])), abs(o[0]) + abs(o[1])))  # ring-by-ring
    h, w = mask.shape
    for dy, dx in offs:
        src_y, src_x = slice(max(-dy, 0), h - max(dy, 0)), slice(max(-dx, 0), w - max(dx, 0))
        dst_y, dst_x = slice(max(dy, 0), h - max(-dy, 0)), slice(max(dx, 0), w - max(-dx, 0))
        take = mask[src_y, src_x] & ~filled[dst_y, dst_x]
        out[dst_y, dst_x][take] = vals[src_y, src_x][take]
        filled[dst_y, dst_x] |= take
    return out


# --- panel primitives -------------------------------------------------------
# Module-level so BOTH _render_sample (which used to own them as closures) and the
# physics-head figure (vernier/phys_viz.py) draw from ONE implementation. Everything the
# closures used to capture is now an explicit keyword: `proj` (the cartopy CRS), `extent`
# (the axes view box) and `ext` (the DATA box passed to imshow/quiver — they differ only
# in the legacy key_extents mode).


def terrain_panel(fig, spec, arr, title, *, proj, extent, ext, cmap, vmin, vmax):
    """Elevation panel — channel 0 of a ``[elevation_m, n_e, n_n, n_up]`` terrain field."""
    axt = fig.add_subplot(spec, projection=proj)
    axt.set_extent(extent, crs=proj)
    imt = axt.imshow(
        arr[0],  # channel 0 = elevation (m)
        extent=ext,
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        transform=proj,
        interpolation="nearest",
    )
    add_boundaries(axt)
    axt.set_title(title, fontsize=11)
    fig.colorbar(imt, ax=axt, fraction=0.046, pad=0.04)


def normals_panel(fig, spec, arr, title, *, proj, extent, ext):
    axn = fig.add_subplot(spec, projection=proj)
    axn.set_extent(extent, crs=proj)
    # Normal-map RGB: channels 1..3 = (e, n, up) unit normal -> (n+1)/2.
    rgb = np.clip((np.moveaxis(np.nan_to_num(arr[1:4]), 0, -1) + 1.0) / 2.0, 0.0, 1.0)
    axn.imshow(rgb, extent=ext, origin="lower", transform=proj, interpolation="nearest")
    add_boundaries(axn)
    axn.set_title(title, fontsize=11)


def wind_vector_panel(
    fig, spec, u2d, v2d, ext, title, *, proj, extent, valid2d=None, vmax=None, arrow_scale=28, angle_rad=None
):
    """Quiver panel: unit-length arrows point in the (u,v) direction; color
    (magma_r: bright = calm, dark = fast) carries the actual wind SPEED
    |(u,v)| at that pixel — direction and magnitude are deliberately
    decoupled (arrow length is uninformative) so the direction stays legible
    everywhere. Gray background (`valid2d` leaves ungridded/off-station cells
    bare). Dense fields are subsampled to a readable arrow density; a sparse
    (station) field plots every valid cell directly (already sparse).
    ``vmax`` (0..vmax color range) is shared across every wind-vector panel
    of the sample (HRRR/station/generated/sims all show the SAME physical
    wind field) so speeds compare directly.

    The arrows are drawn as Lambert grid components (``transform=proj``). Under
    ``hrrr_wind_frame: earth`` the fields are east/north components, so pass the
    sample's :func:`display_wind_angle` as ``angle_rad`` and they are rotated
    earth->grid here before drawing (speed is unchanged); without it earth winds would
    sit up to ~23 deg off the map (15 deg over California)."""
    axw = fig.add_subplot(spec, projection=proj)
    axw.set_extent(extent, crs=proj)
    axw.set_facecolor("lightgray")
    ny, nx = u2d.shape
    if valid2d is not None:  # sparse (station) field — every valid cell, no striding
        iy, ix = np.nonzero(valid2d & np.isfinite(u2d) & np.isfinite(v2d))
    else:  # dense field — stride down to ~24 arrows on the short axis
        step = max(1, min(ny, nx) // 24)
        yy, xx = np.mgrid[0:ny:step, 0:nx:step]
        fin = np.isfinite(u2d[yy, xx]) & np.isfinite(v2d[yy, xx])
        iy, ix = yy[fin], xx[fin]
    x0, x1, y0, y1 = ext
    qx = x0 + (ix.astype(float) + 0.5) * (x1 - x0) / nx
    qy = y0 + (iy.astype(float) + 0.5) * (y1 - y0) / ny
    u, v = u2d[iy, ix], v2d[iy, ix]
    if angle_rad is not None:
        from vernier.data.wind_frame import rotate_earth_to_grid

        u, v = rotate_earth_to_grid(u, v, math.cos(float(angle_rad)), math.sin(float(angle_rad)))
    speed = np.hypot(u, v)
    nz = speed > 1e-8
    u_hat = np.where(nz, u / np.where(nz, speed, 1.0), 0.0)
    v_hat = np.where(nz, v / np.where(nz, speed, 1.0), 0.0)
    q = axw.quiver(
        qx,
        qy,
        u_hat,
        v_hat,
        speed,
        cmap="magma_r",
        transform=proj,
        pivot="middle",
        angles="xy",
        scale=arrow_scale,
        scale_units="width",
        width=0.005,
        zorder=5,
    )
    if vmax is not None and vmax > 0:
        q.set_clim(0.0, vmax)
    add_boundaries(axw)
    axw.set_title(title, fontsize=11)
    fig.colorbar(q, ax=axw, fraction=0.046, pad=0.04, label="m/s")


def _render_sample(
    sample,
    query,
    sample_idx: int,
    *,
    out_dir: Path | None = None,
    hrrr_vars: list[str],
    station_vars: list[str],
    aef_rgb_bands: list[int],
    station_hillshade: bool = True,
    hillshade_provider: str = DEFAULT_TERRAIN_PROVIDER,
    stn_residual: bool = False,
    residual_interp: str = "bilinear",
    key_extents: dict[str, tuple[float, float, float, float]] | None = None,
    view_extent: tuple[float, float, float, float] | None = None,
    max_timesteps: int | None = None,
    frames: list[int] | None = None,
    generated=None,
    generated_scale_reference=None,
    gen_vars: list[str] | None = None,
    mean=None,
    gen_independent_scale: bool = False,
    color_pad: float | None = None,
    station_px: int = 3,
    timestamps=None,
    header: str | None = None,
    return_figs: bool = False,
    terrain=None,
    gen_terrain=None,
    sims=None,
    sims_vars: list[str] | None = None,
    prior=None,
    prior_vars: list[str] | None = None,
    rapsd: bool = False,
    wind_frame: str = "grid",
    embed_label: str = "AEF",
) -> list | None:
    """One figure per timestep. Rows: HRRR | stations (or HRRR−station residual) |
    AEF RGB. When ``generated`` is given, AEF drops to the bottom and the
    generated field is inserted as row 3: HRRR | stations | generated | AEF RGB.

    Wind vector: whenever ``u10``+``v10`` are BOTH present as primary variables
    (``station_vars``), one extra column follows the per-variable ones — a quiver
    panel per row (HRRR / station / generated) on a gray background, unit-length
    arrows pointing in the (u,v) direction, colored (magma_r) by wind SPEED. When the
    dense ``sims`` target ALSO carries u10+v10 (``sims_vars``), it gets its own such
    panel appended after the sims columns. An optional ``prior`` (the analytic
    physics-prior dense field, ``(C, T, H, W)``, PHYSICAL units, ``prior_vars``
    labelling its channels) renders EXACTLY like ``sims`` — extra station-row columns
    (+ a "Phys prior wind vector" quiver when it carries u10+v10) appended after the
    sims block, sharing each wind var's range so the prior sits directly comparable to
    the WindNinja reference. Every wind-vector panel of the figure shares one
    0..max(speed) color scale across HRRR/station/generated/sims/prior, so
    magnitudes compare directly (arrow length is intentionally uninformative — it's
    a pure direction+color encoding).

    Terrain panels (both ``(C, [1,] H, W)``, PHYSICAL units, channels =
    ``[elevation_m, normal_e, normal_n, normal_up]``). Each terrain field draws
    as TWO columns: elevation (``terrain`` cmap, range shared truth↔generated)
    and the unit surface normals as a normal-map RGB (``(n+1)/2`` per
    component; skipped if the field has < 4 channels):
    * ``terrain`` — the true field, drawn in the static bottom row: alongside
      AEF when both are present, in AEF's full-row position when AEF is absent.
    * ``gen_terrain`` — a generated terrain target (multi-target models), drawn
      as EXTRA COLUMNS in the generated row; the true terrain then sits in the
      bottom row's last columns, directly underneath, for comparison.
    ``sample["surf"]`` (AEF) is optional — its panel is skipped when absent.

    ``generated`` (a ``(C, T, H, W)`` model output on the station grid) is drawn
    as **row 3** — one single-channel subplot per output channel, column-aligned
    with the HRRR/station rows above and sharing each variable's ``vmin``/``vmax``
    for direct comparison (labels from ``gen_vars`` else ``station_vars``).
    ``generated_scale_reference`` optionally supplies another generated field used
    only when deriving generated-dependent color limits (currently wind-vector
    speed). Ensemble visualization passes member 0 here for every member so changing
    W&B's Example Index never changes the color scale.

    ``mean`` (joint runs; a ``(C, T, H, W)`` PHYSICAL field on the station grid —
    the deterministic product U(μ)) inserts its OWN row between the stations and
    the generated samples: one panel per variable (shared range), a "Mean μ wind
    vector" quiver when u10+v10 are present, an "MAE=… for stn" annotation
    (stations only), and a GREEN "mean μ" curve overlaid in each RAPSD panel.

    ``timestamps`` (a length-``T`` ``DatetimeIndex``, e.g. ``trace["ts_window"]``)
    adds each frame's valid time to the suptitle.

    Frame selection: ``frames`` is an explicit list of frame indices to render
    (negatives count from the end, e.g. ``[0, 1, -1]`` = first, second, last) and
    takes precedence; otherwise ``max_timesteps`` renders the first N frames (all
    frames when both are ``None``). One figure is produced per selected frame, in
    the given order.

    By default each figure is saved to ``out_dir`` as a PNG and closed. With
    ``return_figs=True`` (or ``out_dir=None``) the figures are returned in a list
    and NOT closed (the caller closes them, e.g. after ``wandb.Image(fig)``).

    ``station_hillshade``/``hillshade_provider`` render an ESRI tiled basemap under
    the station row. ``stn_residual``+``residual_interp`` switch row 2 to a symmetric
    HRRR−station residual.

    ``station_px`` (default 3) dilates each valid station cell to a
    ``station_px×station_px`` pixel halo in the station/residual raster — viz only,
    the field itself is NOT rescaled (1 disables). The two residual extremes
    (most positive / most negative HRRR−station) are red-ringed at their true cell
    centres and their values printed below each station panel.

    Extent handling (mutually exclusive):
    * ``view_extent`` — a single ``(xmin, xmax, ymin, ymax)`` box used IDENTICALLY
      for the cartopy view (coastline) and every stream's ``imshow``. Pass this
      when the streams have already been cropped to one shared footprint (e.g.
      after ``StreamRandomCrop`` in :func:`vernier.train.render_val_samples`): the raw
      query window then over-states the rendered area and misregisters the
      overlays (most visibly on high-res AEF). Takes precedence over
      ``key_extents``.
    * ``key_extents`` (from :func:`compute_key_extents`) — place each stream's
      ``imshow`` at its own physical extent (matroshka-aware) while the cartopy
      view stays anchored to the base query extent. Correct for RAW, un-cropped
      alignment-check viz.
    * neither — every stream uses the base query extent."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from tqdm.auto import tqdm

    resid_order = {"bilinear": 1, "nearest": 0}.get(residual_interp)
    if resid_order is None:
        raise ValueError(f"residual_interp must be 'bilinear' or 'nearest', got {residual_interp!r}")

    proj = hrrr_lcc_cartopy()
    x_slice, y_slice, _ = query
    if view_extent is not None:
        # Single identical extent for the cartopy view AND every stream's imshow —
        # the streams are center-aligned on one post-crop footprint, so anything
        # per-stream (or the raw query window) would misregister them. See the
        # docstring + render_val_samples.
        extent = tuple(view_extent)
        ext_lr = ext_stn = ext_aef = extent
    else:
        extent = (x_slice.start, x_slice.stop, y_slice.start, y_slice.stop)
        # Per-key extents (matroshka-aware) for each row's imshow; fall back to the
        # base extent when not provided so existing callers keep working unchanged.
        ext_lr = (key_extents or {}).get("lr", extent)
        ext_stn = (key_extents or {}).get("stations_x", extent)
        ext_aef = (key_extents or {}).get("surf", extent)
    window_m = max(extent[1] - extent[0], extent[3] - extent[2])

    # Centroid in LCC meters → (lon, lat) for the suptitle, and the earth->grid display
    # angle of the wind-vector panels under ``wind_frame='earth'`` (None in the grid frame).
    cx = 0.5 * (extent[0] + extent[1])
    cy = 0.5 * (extent[2] + extent[3])
    cen_lon, cen_lat = lcc_to_lonlat(cx, cy)
    quiver_angle = display_wind_angle(cx, cy, wind_frame)

    def _np(x):  # tensor/array -> numpy, squeezing a (C, 1, H, W) T-axis to (C, H, W)
        a = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        return a[:, 0] if a.ndim == 4 else a

    hrrr = sample["lr"].cpu().numpy()  # (V, T, ny_h, nx_h)
    stn = sample["stations_x"].cpu().numpy()  # (V, T, ny_s, nx_s)
    msk = sample["stations_mask"].cpu().numpy().astype(bool)
    aef = _np(sample["surf"]) if "surf" in sample else None  # (64, ny_a, nx_a) | None
    terr = _np(terrain) if terrain is not None else None  # (C, H, W) physical
    gen_terr = _np(gen_terrain) if gen_terrain is not None else None
    # sims target: dense simulation field(s), PHYSICAL absolute units (de-residualized),
    # kept as (C, T, H, W) so we index per frame like hrrr/stations (NOT _np, which would
    # collapse the T axis). Shares each wind var's range with HRRR (= union of the two);
    # also scored vs the generated wind below.
    sims_arr = None
    if sims is not None:
        sims_arr = sims.detach().cpu().numpy() if hasattr(sims, "detach") else np.asarray(sims)
    # Physics-prior target: the analytic dense field (PHYSICAL absolute units), kept
    # (C, T, H, W) like sims so we index per frame. Rendered identically to sims (extra
    # station-row columns + a wind-vector panel), sharing each wind var's range.
    prior_arr = None
    if prior is not None:
        prior_arr = prior.detach().cpu().numpy() if hasattr(prior, "detach") else np.asarray(prior)
    gen = None
    if generated is not None:
        gen = generated.detach().cpu().numpy() if hasattr(generated, "detach") else np.asarray(generated)
    gen_scale_ref = gen
    if generated_scale_reference is not None:
        gen_scale_ref = (
            generated_scale_reference.detach().cpu().numpy()
            if hasattr(generated_scale_reference, "detach")
            else np.asarray(generated_scale_reference)
        )
    # Joint mean head: the DETERMINISTIC product U(μ) (physical, station grid,
    # (C, T, H, W)) — its own row between the stations and the generated samples.
    mean_arr = None
    if mean is not None:
        mean_arr = mean.detach().cpu().numpy() if hasattr(mean, "detach") else np.asarray(mean)
    has_mean = mean_arr is not None

    # All arrays here are already absolute physical values. Expand AFTER that
    # conversion, never derive speed from normalized/residual components.
    from vernier.data.derived import append_derived_fields

    base_station_vars = station_vars
    stn, msk, station_vars = append_derived_fields(stn, station_vars, msk)
    hrrr, _, hrrr_vars = append_derived_fields(hrrr, hrrr_vars)
    if gen is not None:
        base_gen_vars = gen_vars or base_station_vars
        gen, _, gen_vars = append_derived_fields(gen, base_gen_vars)
        gen_scale_ref = append_derived_fields(gen_scale_ref, base_gen_vars)[0]
    if mean_arr is not None:
        mean_arr = append_derived_fields(mean_arr, base_station_vars)[0]
    if sims_arr is not None and sims_vars:
        sims_arr, _, sims_vars = append_derived_fields(sims_arr, sims_vars)
    if prior_arr is not None and prior_vars:
        prior_arr, _, prior_vars = append_derived_fields(prior_arr, prior_vars)

    # One column per variable, in channel order (= the dataset variable-list
    # order; hrrr_vars/station_vars label the same channels).
    n_vars = stn.shape[0]
    if hrrr.shape[0] != n_vars or len(station_vars) < n_vars or len(hrrr_vars) < n_vars:
        raise ValueError(
            f"_render_sample: channel/label mismatch — stations {stn.shape[0]}, HRRR {hrrr.shape[0]}, "
            f"station_vars {len(station_vars)}, hrrr_vars {len(hrrr_vars)} (need one label per channel)."
        )
    n_static = int(aef is not None) + int(terr is not None)
    # RAPSD row (log-log spectra) sits directly below the generated row; needs the
    # generated (dense) field to have a spectrum to plot.
    show_rapsd = rapsd and gen is not None
    # per-sample phase/amplitude band profile (gen vs dense sims, wiki/evals.md): needs the
    # RAPSD row's inputs + a sims target + a crop big enough for 4 octaves (>32 px)
    show_bands = show_rapsd and gen is not None and sims is not None and bool(sims_vars) and min(gen.shape[-2:]) > 32
    # Row layout: HRRR | stations | [mean μ] | generated | [RAPSD] | [bands] | [static].
    mean_row = 2 if has_mean else None
    gen_row = 2 + int(has_mean)
    n_rows = 2 + int(has_mean) + int(gen is not None) + int(show_rapsd) + int(show_bands) + int(n_static > 0)
    # Terrain draws as elevation + (when the 3 normal channels are present) a
    # normal-map RGB — two columns per terrain field.
    _t = terr if terr is not None else gen_terr
    terr_norms = _t is not None and _t.shape[0] >= 4
    n_terr_cols = (2 if terr_norms else 1) if _t is not None else 0
    # Wind-vector column: whenever u10+v10 are BOTH among the primary variables, one
    # extra column (right after the per-variable ones) holds a quiver panel per row
    # (HRRR / station / generated) — see _wind_vector_panel below. hrrr_vars ==
    # station_vars in channel order (the docstring invariant), so one index pair serves
    # all three rows.
    _svars = station_vars[:n_vars]
    has_uv = "u10" in _svars and "v10" in _svars
    uv_idx = (_svars.index("u10"), _svars.index("v10")) if has_uv else None
    uv_col = n_vars if has_uv else None
    gt_col = n_vars + int(has_uv)  # where generated-terrain columns start (after uv_col, if any)
    has_gen_terr_cols = gen is not None and gen_terr is not None
    # Base columns = per-variable (+ wind-vector + generated-terrain) columns; the
    # AEF/terrain static row and the gen-terrain panels lay out against THIS count.
    # Sims-target columns are appended AFTER (first row only), so they don't disturb
    # that layout.
    n_base_cols = gt_col + (n_terr_cols if has_gen_terr_cols else 0)
    # Ensure the static bottom row can give every panel (AEF + terrain truth) its own
    # column when they split the row evenly (no generated-terrain columns to align under).
    n_static_panels = (1 if aef is not None else 0) + (n_terr_cols if terr is not None and not has_gen_terr_cols else 0)
    n_base_cols = max(n_base_cols, n_static_panels)
    n_sims_cols = sims_arr.shape[0] if sims_arr is not None else 0
    # A second wind-vector column for the dense SIMS target, when IT carries both
    # u10+v10 (e.g. sims.channel_vars=[u10,v10]) — appended after the sims columns.
    has_sims_uv = sims_vars is not None and "u10" in sims_vars and "v10" in sims_vars
    sims_uv_idx = (sims_vars.index("u10"), sims_vars.index("v10")) if has_sims_uv and sims_vars else None
    n_prior_cols = prior_arr.shape[0] if prior_arr is not None else 0
    # The physics-prior columns append AFTER the sims block (same row); a wind-vector
    # column follows when the prior carries u10+v10, mirroring the sims layout.
    has_prior_uv = prior_vars is not None and "u10" in prior_vars and "v10" in prior_vars
    prior_uv_idx = (prior_vars.index("u10"), prior_vars.index("v10")) if has_prior_uv and prior_vars else None
    prior_col0 = n_base_cols + n_sims_cols + int(has_sims_uv)  # first physics-prior column
    n_cols = prior_col0 + n_prior_cols + int(has_prior_uv)
    collect = return_figs or out_dir is None
    if not collect:
        assert out_dir is not None  # `not collect` implies out_dir was provided (see collect above)
        out_dir.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(alpha=0)  # NaN → transparent
    res_cmap = plt.get_cmap("RdBu_r").copy()
    res_cmap.set_bad(alpha=0)
    # Terrain panels (truth + generated) share one elevation range + cmap,
    # anchored on the TRUE field only ± 10% of its span — fixed across val
    # passes (a fixed-seed viz redraws the same crops), so an out-of-range
    # generation saturates visibly instead of silently rescaling the panel.
    t_vmin, t_vmax = 0.0, 1.0
    src = terr if terr is not None else gen_terr
    if src is not None:
        fin = src[0][np.isfinite(src[0])]
        if fin.size:
            lo, hi = float(fin.min()), float(fin.max())
            pad = 0.1 * (hi - lo) if hi > lo else max(0.1 * abs(hi), 1.0)
            t_vmin, t_vmax = lo - pad, hi + pad
    t_cmap = plt.get_cmap("terrain")
    n_t = hrrr.shape[1]
    if frames is not None:
        frame_idxs = [int(f) % n_t for f in frames]  # negatives count from the end
    else:
        n_timesteps = n_t if max_timesteps is None else min(n_t, max_timesteps)
        frame_idxs = list(range(n_timesteps))
    figs: list = []

    for t_idx in tqdm(frame_idxs, desc=f"viz s{sample_idx}", leave=False, unit="frame"):
        fig = plt.figure(figsize=(5.5 * n_cols, 4.5 * n_rows + 0.5))
        gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.35, wspace=0.22)
        # The panel primitives are module-level (shared with vernier/phys_viz.py); bind this
        # frame's drawing context once so the call sites below stay unchanged.
        _terrain_panel = partial(
            terrain_panel, fig, proj=proj, extent=extent, ext=ext_stn, cmap=t_cmap, vmin=t_vmin, vmax=t_vmax
        )
        _normals_panel = partial(normals_panel, fig, proj=proj, extent=extent, ext=ext_stn)
        _wind_vector_panel = partial(wind_vector_panel, fig, proj=proj, extent=extent, angle_rad=quiver_angle)

        # Each var's color range, captured so the sims columns reuse the matching wind
        # var's range. For wind vars with a sims target, the sims field is unioned in, so
        # HRRR and sims (and station/generated) share ONE range = the union of their ranges.
        var_ranges: dict[str, tuple[float, float]] = {}
        for v in range(n_vars):
            h = hrrr[v, t_idx]
            # sims target for this var (wind only), if any — its range joins the pool.
            sf_fin = None
            if sims_arr is not None and sims_vars and hrrr_vars[v] in sims_vars:
                sf = sims_arr[sims_vars.index(hrrr_vars[v]), t_idx]
                sf_fin = sf[np.isfinite(sf)]
            # physics-prior field for this var (wind only), if any — unioned in too, so the
            # prior panel shares the HRRR/sims scale and compares directly.
            pf_fin = None
            if prior_arr is not None and prior_vars and hrrr_vars[v] in prior_vars:
                pf = prior_arr[prior_vars.index(hrrr_vars[v]), t_idx]
                pf_fin = pf[np.isfinite(pf)]
            if color_pad is not None:
                # Shared per-variable range from the union of HRRR + the valid
                # (masked-in) station cells (+ the dense sims field for wind vars),
                # padded by ``color_pad`` of the span. Used for HRRR / station /
                # generated / sims alike so the panels are on one comparable scale
                # (and the generated saturates visibly if it lands outside the range).
                sv = stn[v, t_idx][msk[v, t_idx]]
                arrs = [h[np.isfinite(h)], sv[np.isfinite(sv)]]
                if sf_fin is not None:
                    arrs.append(sf_fin)
                if pf_fin is not None:
                    arrs.append(pf_fin)
                pool = [a.ravel() for a in arrs if a.size]
                if pool:
                    allv = np.concatenate(pool)
                    lo, hi = float(allv.min()), float(allv.max())
                    span = hi - lo
                    pad = color_pad * span if span > 0 else (color_pad * abs(hi) if hi else 1.0)
                    vmin, vmax = lo - pad, hi + pad
                else:
                    vmin, vmax = 0.0, 1.0
            elif np.isfinite(h).any():
                vmin = float(np.nanmin(h))
                vmax = float(np.nanmax(h))
                if sf_fin is not None and sf_fin.size:  # union the sims wind range
                    vmin, vmax = min(vmin, float(sf_fin.min())), max(vmax, float(sf_fin.max()))
                if pf_fin is not None and pf_fin.size:  # union the physics-prior wind range
                    vmin, vmax = min(vmin, float(pf_fin.min())), max(vmax, float(pf_fin.max()))
            else:
                vmin, vmax = 0.0, 1.0
            var_ranges[hrrr_vars[v]] = (vmin, vmax)

            ax = fig.add_subplot(gs[0, v], projection=proj)
            ax.set_extent(extent, crs=proj)
            im = ax.imshow(
                h,
                extent=ext_lr,
                origin="lower",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                transform=proj,
                interpolation="nearest",
            )
            add_boundaries(ax)
            ax.set_title(f"HRRR {hrrr_vars[v]}", fontsize=11)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            # Row 2: stations on top of an ESRI hillshade basemap (zorder=1).
            # Masked station cells are NaN → transparent via cmap.set_bad,
            # letting the hillshade show through; each valid cell is dilated to a
            # station_px × station_px halo (viz only) so sparse stations stay
            # visible. State borders draw on top (zorder=20) for spatial-alignment
            # sanity-checking.
            #
            # With stn_residual=True, plot HRRR-upsampled minus station value
            # instead — per-subplot symmetric diverging cmap. Either way the two
            # residual EXTREMES (most positive / most negative HRRR−station) are
            # red-ringed and their values printed below the panel.
            s = stn[v, t_idx]
            m = msk[v, t_idx]
            ax = fig.add_subplot(gs[1, v], projection=proj)
            ax.set_extent(extent, crs=proj)
            if station_hillshade:
                add_hillshade(ax, provider=hillshade_provider, window_m=window_m, zorder=1)

            # HRRR−station residual at the valid cells (drives the residual mode's
            # raster AND the extreme markers/annotation in both modes). Bilinear by
            # default (smooth field), nearest snaps each station cell to its
            # enclosing HRRR cell.
            h_up = upsample_to(h, s.shape, order=resid_order)
            ny = min(h_up.shape[0], s.shape[0])
            nx = min(h_up.shape[1], s.shape[1])
            resid = np.where(m[:ny, :nx], h_up[:ny, :nx] - s[:ny, :nx], np.nan)
            n_stations = int(np.isfinite(resid).sum())
            if n_stations:
                rmin = float(np.nanmin(resid))
                rmax = float(np.nanmax(resid))
                annot = f"HRRR−stn resid: min={rmin:+.2f}  max={rmax:+.2f}  (N={n_stations})"
            else:
                annot = "N=0  (no station data in patch)"

            if stn_residual:
                if n_stations:
                    abs_max = max(float(np.nanmax(np.abs(resid))), 1e-6)
                    vmin_r, vmax_r = -abs_max, abs_max
                else:
                    vmin_r, vmax_r = -1.0, 1.0
                im2 = ax.imshow(
                    _dilate_px(resid, np.isfinite(resid), station_px),
                    extent=ext_stn,
                    origin="lower",
                    cmap=res_cmap,
                    vmin=vmin_r,
                    vmax=vmax_r,
                    transform=proj,
                    interpolation="nearest",
                    zorder=5,
                )
                add_boundaries(ax)
                ax.set_title(f"HRRR − Station {station_vars[v]}", fontsize=11)
                fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
            else:
                im2 = ax.imshow(
                    _dilate_px(s, m, station_px),
                    extent=ext_stn,
                    origin="lower",
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    transform=proj,
                    interpolation="nearest",
                    zorder=5,
                )
                add_boundaries(ax)
                ax.set_title(f"Station {station_vars[v]}", fontsize=11)
                fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

            # Red-ring ONLY the residual extremes: the station the HRRR baseline
            # overshoots the most (max) and undershoots the most (min).
            if n_stations:
                hh, ww = s.shape
                x0e, x1e, y0e, y1e = ext_stn
                ext_cells = {np.nanargmax(resid), np.nanargmin(resid)}  # one cell if N==1
                for flat in ext_cells:
                    iy_s, ix_s = np.unravel_index(int(flat), resid.shape)
                    sx = x0e + (ix_s + 0.5) * (x1e - x0e) / ww
                    sy = y0e + (iy_s + 0.5) * (y1e - y0e) / hh
                    ax.scatter(
                        sx, sy, s=60, facecolor="none", edgecolor="red", linewidths=1.0, transform=proj, zorder=30
                    )
            ax.text(0.5, -0.12, annot, transform=ax.transAxes, ha="center", va="top", fontsize=10, family="monospace")

            # Mean-head row (joint runs): the DETERMINISTIC product U(μ) per channel,
            # between the stations and the generated samples, sharing the variable's
            # range. Annotated with its MAE against the STATIONS only.
            if has_mean and mean_arr is not None and mean_row is not None:
                mfield = mean_arr[v, t_idx]
                axm = fig.add_subplot(gs[mean_row, v], projection=proj)
                axm.set_extent(extent, crs=proj)
                imm = axm.imshow(
                    mfield,
                    extent=ext_stn,
                    origin="lower",
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    transform=proj,
                    interpolation="nearest",
                )
                add_boundaries(axm)
                axm.set_title(f"Mean μ {(gen_vars or station_vars)[v]}", fontsize=11)
                fig.colorbar(imm, ax=axm, fraction=0.046, pad=0.04)
                mny, mnx = min(mfield.shape[0], s.shape[0]), min(mfield.shape[1], s.shape[1])
                mm = m[:mny, :mnx]
                if mm.any():
                    dmu = (mfield[:mny, :mnx] - s[:mny, :mnx])[mm]
                    mean_annot = f"MAE={float(np.mean(np.abs(dmu))):.3f} for stn"
                else:
                    mean_annot = "no station data in patch"
                axm.text(
                    0.5,
                    -0.12,
                    mean_annot,
                    transform=axm.transAxes,
                    ha="center",
                    va="top",
                    fontsize=10,
                    family="monospace",
                )

            # Generated row: the sampled field per channel, directly under and column-
            # aligned with the HRRR/station/mean rows, sharing this variable's
            # vmin/vmax for a like-for-like comparison. AEF moves to the bottom row.
            if gen is not None:
                g_field = gen[v, t_idx]
                # Color limits: when ``color_pad`` is set, share the per-variable
                # station/HRRR range (so the generated saturates visibly if it's
                # out of the real field's range). Else ``gen_independent_scale``
                # gives it its own limits; otherwise it shares the HRRR scale.
                if color_pad is not None:
                    gvmin, gvmax = vmin, vmax
                elif gen_independent_scale and np.isfinite(g_field).any():
                    gvmin, gvmax = float(np.nanmin(g_field)), float(np.nanmax(g_field))
                else:
                    gvmin, gvmax = vmin, vmax
                axg = fig.add_subplot(gs[gen_row, v], projection=proj)
                axg.set_extent(extent, crs=proj)
                img = axg.imshow(
                    g_field,
                    extent=ext_stn,
                    origin="lower",
                    cmap=cmap,
                    vmin=gvmin,
                    vmax=gvmax,
                    transform=proj,
                    interpolation="nearest",
                )
                add_boundaries(axg)
                axg.set_title(f"Generated {(gen_vars or station_vars)[v]}", fontsize=11)
                fig.colorbar(img, ax=axg, fraction=0.046, pad=0.04)
                # Per-sample MSE/MAE for THIS generated variable + frame (display units),
                # beneath the panel: vs the sparse station cells always, AND — for the
                # wind var(s) the sims target supervises — vs the dense sims field too.
                # Format: "MSE=a, MAE=b for stn" or "MSE={a,b}, MAE={c,d} for stn, sims".
                # gen/stn/sims share the target grid in real runs; crop to the common
                # top-left window to absorb any size slack.
                vn = (gen_vars or station_vars)[v]
                mses: list[float] = []
                maes: list[float] = []
                lbls: list[str] = []
                gny, gnx = min(g_field.shape[0], s.shape[0]), min(g_field.shape[1], s.shape[1])
                mg = m[:gny, :gnx]
                if mg.any():
                    d = (g_field[:gny, :gnx] - s[:gny, :gnx])[mg]
                    mses.append(float(np.mean(d**2)))
                    maes.append(float(np.mean(np.abs(d))))
                    lbls.append("stn")
                if sims_arr is not None and sims_vars and vn in sims_vars:
                    sf = sims_arr[sims_vars.index(vn), t_idx]
                    sny, snx = min(g_field.shape[0], sf.shape[0]), min(g_field.shape[1], sf.shape[1])
                    valid = np.isfinite(g_field[:sny, :snx]) & np.isfinite(sf[:sny, :snx])
                    if valid.any():
                        d = (g_field[:sny, :snx] - sf[:sny, :snx])[valid]
                        mses.append(float(np.mean(d**2)))
                        maes.append(float(np.mean(np.abs(d))))
                        lbls.append("sims")
                if not lbls:
                    gen_annot = "no station data in patch"
                elif len(lbls) == 1:
                    gen_annot = f"MSE={mses[0]:.3f}, MAE={maes[0]:.3f} for {lbls[0]}"
                else:
                    mse_s = ", ".join(f"{x:.3f}" for x in mses)
                    mae_s = ", ".join(f"{x:.3f}" for x in maes)
                    gen_annot = f"MSE={{{mse_s}}}, MAE={{{mae_s}}} for {', '.join(lbls)}"
                axg.text(
                    0.5,
                    -0.12,
                    gen_annot,
                    transform=axg.transAxes,
                    ha="center",
                    va="top",
                    fontsize=10,
                    family="monospace",
                )

        # Wind-vector column(s): u10+v10 both present as PRIMARY vars (HRRR/station/
        # generated rows, sharing column `uv_col`) and/or as the dense SIMS target
        # (its own column, appended after the sims panels below). Every panel that
        # shows this sample's physical wind field shares ONE speed color-scale
        # (0..wind_vmax = the max over every source), mirroring the shared
        # per-variable range convention used elsewhere in this figure.
        wind_vmax = None
        if has_uv or has_sims_uv or has_prior_uv:
            speeds = []
            if has_uv:
                assert uv_idx is not None
                ui, vi = uv_idx
                speeds.append(np.hypot(hrrr[ui, t_idx], hrrr[vi, t_idx]))
                stn_valid = msk[ui, t_idx] & msk[vi, t_idx]
                sp_stn = np.hypot(stn[ui, t_idx], stn[vi, t_idx])
                if stn_valid.any():
                    speeds.append(sp_stn[stn_valid])
                if gen_scale_ref is not None:
                    speeds.append(np.hypot(gen_scale_ref[ui, t_idx], gen_scale_ref[vi, t_idx]))
                if has_mean and mean_arr is not None:
                    speeds.append(np.hypot(mean_arr[ui, t_idx], mean_arr[vi, t_idx]))
            if has_sims_uv:
                assert sims_uv_idx is not None and sims_arr is not None
                sui, svi = sims_uv_idx
                speeds.append(np.hypot(sims_arr[sui, t_idx], sims_arr[svi, t_idx]))
            if has_prior_uv:
                assert prior_uv_idx is not None and prior_arr is not None
                pui, pvi = prior_uv_idx
                speeds.append(np.hypot(prior_arr[pui, t_idx], prior_arr[pvi, t_idx]))
            finite = [s[np.isfinite(s)] for s in speeds]
            finite = [s for s in finite if s.size]
            wind_vmax = max((float(s.max()) for s in finite), default=1.0)

        if has_uv:
            assert uv_idx is not None and uv_col is not None
            ui, vi = uv_idx
            _wind_vector_panel(
                gs[0, uv_col], hrrr[ui, t_idx], hrrr[vi, t_idx], ext_lr, "HRRR wind vector", vmax=wind_vmax
            )
            stn_valid = msk[ui, t_idx] & msk[vi, t_idx]
            _wind_vector_panel(
                gs[1, uv_col],
                stn[ui, t_idx],
                stn[vi, t_idx],
                ext_stn,
                "Station wind vector",
                valid2d=stn_valid,
                vmax=wind_vmax,
            )
            if has_mean and mean_arr is not None and mean_row is not None:
                _wind_vector_panel(
                    gs[mean_row, uv_col],
                    mean_arr[ui, t_idx],
                    mean_arr[vi, t_idx],
                    ext_stn,
                    "Mean μ wind vector",
                    vmax=wind_vmax,
                )
            if gen is not None:
                _wind_vector_panel(
                    gs[gen_row, uv_col],
                    gen[ui, t_idx],
                    gen[vi, t_idx],
                    ext_stn,
                    "Generated wind vector",
                    vmax=wind_vmax,
                )

        # Extra generated-terrain columns (elevation + normals RGB) at the end
        # of the generated row.
        if has_gen_terr_cols:
            _terrain_panel(gs[gen_row, gt_col], gen_terr, "Generated terrain elev (m)")
            if terr_norms:
                _normals_panel(gs[gen_row, gt_col + 1], gen_terr, "Generated terrain normals (RGB)")

        # Extra SIMS-target columns appended to the STATION row (the dense sims field
        # is a target, like the stations): one column per sims var (wind_speed, or
        # u10+v10), drawn directly from the (de-residualized) target. Reuses the matching
        # wind var's shared range (= union of HRRR + sims), so HRRR and sims match.
        if sims_arr is not None:
            for i in range(n_sims_cols):
                f = sims_arr[i, t_idx]
                label = sims_vars[i] if (sims_vars and i < len(sims_vars)) else str(i)
                rng = var_ranges.get(label)
                if rng is not None:
                    vmin, vmax = rng  # shared range = union(HRRR, sims) for this wind var
                elif np.isfinite(f).any():
                    lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
                    span = hi - lo
                    p = color_pad if color_pad is not None else 0.1
                    pad = p * span if span > 0 else (p * abs(hi) if hi else 1.0)
                    vmin, vmax = lo - pad, hi + pad
                else:
                    vmin, vmax = 0.0, 1.0
                axs = fig.add_subplot(gs[1, n_base_cols + i], projection=proj)
                axs.set_extent(extent, crs=proj)
                ims = axs.imshow(
                    f,
                    extent=ext_stn,
                    origin="lower",
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    transform=proj,
                    interpolation="nearest",
                )
                add_boundaries(axs)
                axs.set_title(f"Sims {label}", fontsize=11)
                fig.colorbar(ims, ax=axs, fraction=0.046, pad=0.04)
            if has_sims_uv:
                assert sims_uv_idx is not None
                sui, svi = sims_uv_idx
                _wind_vector_panel(
                    gs[1, n_base_cols + n_sims_cols],
                    sims_arr[sui, t_idx],
                    sims_arr[svi, t_idx],
                    ext_stn,
                    "Sims wind vector",
                    vmax=wind_vmax,
                )

        # Extra PHYSICS-PRIOR columns, appended after the sims block on the STATION row:
        # the analytic prior dense field (interp + physics), PHYSICAL m/s, drawn IDENTICALLY
        # to the WN/sims panel (same viridis cmap + the wind var's shared range = union of
        # HRRR + sims + prior) so the prior sits directly comparable to WindNinja. One column
        # per prior var (+ a "Phys prior wind vector" quiver when it carries u10+v10).
        if prior_arr is not None:
            for i in range(n_prior_cols):
                f = prior_arr[i, t_idx]
                label = prior_vars[i] if (prior_vars and i < len(prior_vars)) else str(i)
                rng = var_ranges.get(label)
                if rng is not None:
                    vmin, vmax = rng  # shared range = union(HRRR, sims, prior) for this wind var
                elif np.isfinite(f).any():
                    lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
                    span = hi - lo
                    p = color_pad if color_pad is not None else 0.1
                    pad = p * span if span > 0 else (p * abs(hi) if hi else 1.0)
                    vmin, vmax = lo - pad, hi + pad
                else:
                    vmin, vmax = 0.0, 1.0
                axp = fig.add_subplot(gs[1, prior_col0 + i], projection=proj)
                axp.set_extent(extent, crs=proj)
                imp = axp.imshow(
                    f,
                    extent=ext_stn,
                    origin="lower",
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    transform=proj,
                    interpolation="nearest",
                )
                add_boundaries(axp)
                axp.set_title(f"Phys prior {label}", fontsize=11)
                fig.colorbar(imp, ax=axp, fraction=0.046, pad=0.04)
            if has_prior_uv:
                assert prior_uv_idx is not None
                pui, pvi = prior_uv_idx
                _wind_vector_panel(
                    gs[1, prior_col0 + n_prior_cols],
                    prior_arr[pui, t_idx],
                    prior_arr[pvi, t_idx],
                    ext_stn,
                    "Phys prior wind vector",
                    vmax=wind_vmax,
                )

        # RAPSD row (log-log spectra), directly below the generated outputs: one panel
        # per generated variable (model spectrum, + the dense sim overlaid dashed when
        # present), plus — sims only — one panel below each dense target. Per variable,
        # every RAPSD panel shares y-limits (min/max across its curves) so the generated
        # and sim spectra are read on ONE scale. Ordinary (non-cartopy) axes.
        if show_rapsd:
            import torch

            from vernier.metrics import rapsd as _rapsd
            from vernier.metrics import rapsd_freqs as _rapsd_freqs

            assert gen is not None  # show_rapsd ⟹ gen present (narrows for the indexing below)
            rr = gen_row + 1  # the row right below the generated row
            gen_names = gen_vars or station_vars

            res_m = 100.0  # target grid spacing (the 100 m recipe standard) -> physical wavelengths

            def _curve(field2d):
                x = torch.from_numpy(np.ascontiguousarray(np.nan_to_num(field2d), dtype=np.float32))
                p = _rapsd(x).cpu().numpy()
                lam = res_m / _rapsd_freqs(len(p))[1:]  # wavelength (m); DC bin dropped for log-log
                return lam, p[1:]

            gen_curve = {v: _curve(gen[v, t_idx]) for v in range(n_vars)}
            sims_curve = {i: _curve(sims_arr[i, t_idx]) for i in range(n_sims_cols)} if sims_arr is not None else {}
            prior_curve = {i: _curve(prior_arr[i, t_idx]) for i in range(n_prior_cols)} if prior_arr is not None else {}
            mean_curve = {v: _curve(mean_arr[v, t_idx]) for v in range(n_vars)} if mean_arr is not None else {}
            ylim: dict[str, tuple[float, float]] = {}

            def _grow(name, p):  # accumulate the shared per-variable y-range (positive power only)
                pos = p[p > 0]
                if pos.size:
                    lo, hi = float(pos.min()), float(pos.max())
                    cur = ylim.get(name, (lo, hi))
                    ylim[name] = (min(cur[0], lo), max(cur[1], hi))

            for v in range(n_vars):
                _grow(gen_names[v], gen_curve[v][1])
            for v in mean_curve:
                _grow(gen_names[v], mean_curve[v][1])
            for i in range(n_sims_cols):
                _grow(sims_vars[i] if (sims_vars and i < len(sims_vars)) else str(i), sims_curve[i][1])
            for i in range(n_prior_cols):
                _grow(prior_vars[i] if (prior_vars and i < len(prior_vars)) else str(i), prior_curve[i][1])

            _band_edges_m = (400.0, 800.0, 1600.0, 3200.0)  # a-trous octave edges (4/8/16/32 px)

            def _fit_beta(lam, p):
                """Spectral slope β where P ∝ k^β (k = 1/λ), log-log least-squares over the
                inertial a-trous band (~350–3500 m). β ≈ −5/3 is Kolmogorov; steeper (more
                negative) = less fine-scale energy. Returns None if too few positive points."""
                lam = np.asarray(lam, dtype=np.float64)
                p = np.asarray(p, dtype=np.float64)
                ok = (p > 0) & np.isfinite(p) & (lam > 0)
                lam, p = lam[ok], p[ok]
                if lam.size < 3:
                    return None
                band = (lam >= 350.0) & (lam <= 3500.0)
                if int(band.sum()) >= 3:
                    lam, p = lam[band], p[band]
                return float(np.polyfit(np.log(1.0 / lam), np.log(p), 1)[0])

            def _rapsd_panel(spec, curves, name, title):
                from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

                axr = fig.add_subplot(spec)
                for lam, p, lbl, style in curves:
                    b = _fit_beta(lam, p) if lbl == "generated" else None  # fitted slope on the generated curve only
                    lab = f"{lbl} (β={b:+.2f})" if b is not None else lbl
                    axr.loglog(lam, p, style, linewidth=1.5, label=lab)
                # k^-5/3 (Kolmogorov) + k^-2 slope references, anchored to the GENERATED curve's
                # median level so its fitted slope reads directly against both guides.
                lam_a = np.asarray(curves[0][0], dtype=np.float64)
                p_a = np.asarray(curves[0][1], dtype=np.float64)
                okg = (p_a > 0) & np.isfinite(p_a) & (lam_a > 0)
                if int(okg.sum()) >= 2:
                    lam_g, p_g = lam_a[okg], p_a[okg]
                    lam_mid = float(np.exp(np.median(np.log(lam_g))))
                    p_mid = float(np.median(p_g))
                    xr = np.array([float(lam_g.min()), float(lam_g.max())])
                    for beta_ref, sty, lab in (
                        (-5.0 / 3.0, (0, (5, 3)), r"$k^{-5/3}$"),
                        (-2.0, (0, (1, 2)), r"$k^{-2}$"),
                    ):
                        axr.loglog(
                            xr,
                            p_mid * (xr / lam_mid) ** (-beta_ref),
                            color="0.45",
                            ls=sty,
                            linewidth=1.0,
                            label=lab,
                            zorder=1,
                        )
                # thin gray verticals at the a-trous band edges (the phys band_weights /
                # val/sims band-metric crossovers), full panel height via axis-fraction y
                axr.vlines(
                    _band_edges_m, 0, 1, transform=axr.get_xaxis_transform(), colors="0.8", linewidth=0.4, zorder=0
                )
                if name in ylim:
                    lo, hi = ylim[name]
                    axr.set_ylim(lo * 0.5, hi * 2.0)  # half-decade pad in log space
                lam0 = curves[0][0]
                ticks = [t for t in (200, 400, 800, 1600, 3200, 6400, 12800, 25600) if lam0.min() <= t <= lam0.max()]
                if ticks:
                    axr.xaxis.set_major_locator(FixedLocator(ticks))
                    axr.xaxis.set_major_formatter(
                        FuncFormatter(lambda v, _: f"{v / 1000:g}km" if v >= 1000 else f"{v:g}m")
                    )
                axr.xaxis.set_minor_formatter(NullFormatter())
                # explicit DESCENDING limits: coarse (km) left, fine (m) right — set directly
                # instead of invert_xaxis(), whose autoscale ran wild with the guide collection
                axr.set_xlim(max(float(lam0.max()), 3200.0) * 1.2, 200.0)
                axr.set_xlabel("wavelength")
                axr.set_ylabel("power")
                axr.set_title(title, fontsize=10)
                axr.grid(True, which="both", alpha=0.3)
                axr.legend(fontsize=7, loc="best")

            for v in range(n_vars):  # below each generated output
                vn = gen_names[v]
                curves = [(*gen_curve[v], "generated", "-")]
                if v in mean_curve:  # joint mean product U(μ) — green, overlaid
                    curves.append((*mean_curve[v], "mean μ", "g-"))
                if sims_arr is not None and sims_vars and vn in sims_vars:
                    curves.append((*sims_curve[sims_vars.index(vn)], "sims", "--"))
                if prior_arr is not None and prior_vars and vn in prior_vars:  # physics prior — magenta dotted
                    curves.append((*prior_curve[prior_vars.index(vn)], "phys prior", "m:"))
                _rapsd_panel(gs[rr, v], curves, vn, f"RAPSD {vn}")
            if sims_arr is not None:  # below each dense (sims-only) target
                for i in range(n_sims_cols):
                    nm = sims_vars[i] if (sims_vars and i < len(sims_vars)) else str(i)
                    _rapsd_panel(gs[rr, n_base_cols + i], [(*sims_curve[i], "sims", "-")], nm, f"RAPSD sims {nm}")

        # Per-sample PHASE/AMPLITUDE band profile (generated vs dense sim, this crop only):
        # the sample-level twin of the split-pooled val/sims/<v>/<band>/{corr,amp_ratio}
        # metrics (wiki/evals.md). corr (left axis) = placement per octave; amp_ratio
        # (right axis, log) = energy per octave. NB per-sample fine-band corr is noisy —
        # the pooled val metrics are the truth; these panels are the eyeball drill-down.
        if show_bands and sims_arr is not None and sims_vars:
            assert gen is not None  # show_bands implies it, but narrow for the type checker
            import torch

            from vernier.metrics import atrous_bands as _atrous

            br = gen_row + 2  # right below the RAPSD row
            lam_c = 100.0 * 2.0 ** np.array(
                [1.5, 2.5, 3.5, 4.5, 5.5]
            )  # octave geo-centres (m); coarse plotted at ~4.5 km
            gen_names_b = gen_vars or station_vars

            def _band_stats(g2d, s2d):
                gt = torch.from_numpy(np.ascontiguousarray(np.nan_to_num(g2d), dtype=np.float32))[None, None]
                st = torch.from_numpy(np.ascontiguousarray(np.nan_to_num(s2d), dtype=np.float32))[None, None]
                corrs, ratios = [], []
                for gb, sb in zip(_atrous(gt, 4), _atrous(st, 4)):
                    gf, sf = gb.flatten(), sb.flatten()
                    gs_, ss_ = float(gf.std()), float(sf.std())
                    cov = float(((gf - gf.mean()) * (sf - sf.mean())).mean())
                    corrs.append(cov / (gs_ * ss_) if gs_ > 1e-9 and ss_ > 1e-9 else np.nan)
                    ratios.append(gs_ / ss_ if ss_ > 1e-9 else np.nan)
                return np.array(corrs), np.array(ratios)

            def _band_profile_panel(spec, g2d, s2d, title):
                from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

                corrs, ratios = _band_stats(g2d, s2d)
                axb = fig.add_subplot(spec)
                axb.set_xscale("log")
                axb.plot(lam_c, corrs, "o-", color="tab:blue", linewidth=1.5, label="corr (phase)")
                axb.axhline(0.0, color="0.6", linewidth=0.5)
                axb.set_ylim(-0.35, 1.05)
                axb.set_ylabel("corr", color="tab:blue", fontsize=9)
                axb.vlines(
                    (400, 800, 1600, 3200),
                    0,
                    1,
                    transform=axb.get_xaxis_transform(),
                    colors="0.8",
                    linewidth=0.4,
                    zorder=0,
                )
                ax2 = axb.twinx()
                ax2.plot(lam_c, ratios, "s--", color="tab:red", linewidth=1.2, label="amp ratio")
                ax2.set_yscale("log")
                ax2.axhline(1.0, color="tab:red", linewidth=0.4, alpha=0.4)
                ax2.set_ylim(0.25, 4.0)
                ax2.set_ylabel("σ_gen/σ_sim", color="tab:red", fontsize=9)
                ticks = [t for t in (400, 800, 1600, 3200, 6400) if lam_c.min() * 0.8 <= t <= lam_c.max() * 1.3]
                axb.xaxis.set_major_locator(FixedLocator(ticks))
                axb.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}km" if v >= 1000 else f"{v:g}m"))
                axb.xaxis.set_minor_formatter(NullFormatter())
                axb.set_xlim(float(lam_c.max()) * 1.4, float(lam_c.min()) / 1.4)  # coarse left, fine right
                axb.set_xlabel("wavelength")
                axb.set_title(title, fontsize=10)
                h1, l1 = axb.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                axb.legend(h1 + h2, l1 + l2, fontsize=7, loc="best")

            assert gen is not None  # show_bands (this block's guard) implies a generated field
            for i, vn in enumerate(sims_vars):
                if vn in (gen_names_b or []):
                    v = (gen_names_b or []).index(vn)
                    _band_profile_panel(gs[br, v], gen[v, t_idx], sims_arr[i, t_idx], f"bands {vn} (gen vs sims)")

        # Static-conditioner bottom row: AEF RGB and/or terrain (elevation +
        # normals RGB). With generated-terrain columns above, the terrain truth
        # takes the matching last columns — directly under the generated panels;
        # otherwise the panels split the row evenly (terrain alone takes AEF's
        # full-row position).
        aef_spec = None
        if n_static:
            row = n_rows - 1
            terr_keys = (["elev"] + (["norm"] if terr_norms else [])) if terr is not None else []
            if terr is not None and has_gen_terr_cols:  # align truth under the generated columns
                spec_of = {k: gs[row, gt_col + i] for i, k in enumerate(terr_keys)}
                if aef is not None:
                    spec_of["aef"] = gs[row, :gt_col]
            else:
                keys = (["aef"] if aef is not None else []) + terr_keys
                # Each static panel needs its OWN column. With a single output variable
                # (n_base_cols == 1) but multiple panels (elev + normals), a linspace over
                # n_base_cols collapses to a 0:0 slice and crashes add_subplot — so widen the
                # split toward n_cols, and skip any panel that still can't get a column.
                avail = max(n_base_cols, min(n_cols, len(keys)))
                edges = np.linspace(0, avail, len(keys) + 1).astype(int)
                spec_of = {
                    k: gs[row, int(edges[i]) : int(edges[i + 1])]
                    for i, k in enumerate(keys)
                    if int(edges[i + 1]) > int(edges[i])
                }
            if "elev" in spec_of:
                _terrain_panel(spec_of["elev"], terr, "Terrain elev (m)")
            if "norm" in spec_of:
                _normals_panel(spec_of["norm"], terr, "Terrain normals (RGB)")
            aef_spec = spec_of.get("aef")
        if aef is not None:
            # The RGB is percentile-stretched for display, so it can't carry a
            # meaningful colorbar — instead annotate the raw AEF value range (all
            # bands + the displayed bands) so dequantization can be sanity-checked.
            rgb = normalise_rgb([aef[b] for b in aef_rgb_bands])
            ax = fig.add_subplot(aef_spec, projection=proj)
            ax.set_extent(extent, crs=proj)
            ax.imshow(rgb, extent=ext_aef, origin="lower", transform=proj, interpolation="nearest")
            add_boundaries(ax)
            ax.set_title(f"{embed_label} RGB (bands {list(aef_rgb_bands)})", fontsize=11)
            # Dequantized AEF should land in ≈[-1, 1] (signed-square of int8/127.5).
            if np.isfinite(aef).any():
                a_all = (float(np.nanmin(aef)), float(np.nanmax(aef)), float(np.nanmean(aef)))
                disp = np.stack([aef[b] for b in aef_rgb_bands])
                a_disp = (float(np.nanmin(disp)), float(np.nanmax(disp)))
                zero_frac = float(np.mean(aef == 0.0))  # missing data is set to 0 on read
                aef_annot = (
                    f"{embed_label} values · all {aef.shape[0]} bands: min={a_all[0]:.4g} max={a_all[1]:.4g} "
                    f"mean={a_all[2]:.4g} · zeros(missing)={zero_frac:.1%} · "
                    f"displayed bands {list(aef_rgb_bands)}: min={a_disp[0]:.4g} max={a_disp[1]:.4g}"
                )
            else:
                aef_annot = f"{embed_label} values: all-NaN patch"
            ax.text(
                0.5,
                -0.06,
                aef_annot,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=10,
                family="monospace",
            )

        title = f"sample {sample_idx}  ·  t_idx={t_idx}  ·  centroid (lat, lon) = ({cen_lat:.4f}, {cen_lon:.4f})"
        if header:  # e.g. forecast provenance: "init 2021-06-01 00Z  +12h  → valid 2021-06-01 12Z"
            title = f"{header}\n{title}"
        if timestamps is not None:
            import pandas as pd

            from vernier.data.dataset import convert_to_local_solar_time

            ts_utc = pd.Timestamp(timestamps[t_idx])
            # Local mean solar time at the crop centroid — the same convention the
            # solar / time-of-day embedders consume (4 min per degree of longitude).
            ts_local = convert_to_local_solar_time(ts_utc, (cen_lon, cen_lat))
            title += f"  ·  {ts_utc:%Y-%m-%d %H:%MZ}  ·  local solar {ts_local:%Y-%m-%d %H:%M}"
        fig.suptitle(title, fontsize=14)

        if collect:
            figs.append(fig)  # caller closes (e.g. after wandb.Image(fig))
        else:
            assert out_dir is not None  # `not collect` implies out_dir was provided (see collect above)
            fig.savefig(out_dir / f"sample{sample_idx:03d}_t{t_idx:02d}.png", dpi=100, bbox_inches="tight")
            plt.close(fig)
    return figs if collect else None


def draw_struct_curve_panels(ax_s, ax_c, payload, gn: str, bands, *, title_suffix: str = "") -> None:
    """The two structure-function panels — S(d) left, corr(Δ·, Δobs) right — drawn into
    caller-owned axes. THE single drawing path  used by the pooled val figure
    (train.render_structure_curves) and the per-sample row in the physics-head sample
    figure (vernier.phys_viz), so the two can never diverge. ``payload`` holds the finalized
    ``val/struct/<gn>/<stat>@<lo>_<hi>`` scalars."""
    tags = [f"{int(lo)}_{int(hi)}" for lo, hi in bands]
    centers = [0.5 * (lo + hi) for lo, hi in bands]

    def _series(stat: str) -> list[float]:
        return [payload.get(f"val/struct/{gn}/{stat}@{tag}", float("nan")) for tag in tags]

    n_series = _series("n_pairs")
    xlabels = [f"{int(c)}\nn={int(n)}" if n == n else f"{int(c)}" for c, n in zip(centers, n_series)]
    s_labels = {"obs": "obs", "gen": "gen", "hrrr": "hrrr", "sim": "sim", "prior": "phys prior"}
    for fld, style in (("obs", "k-o"), ("gen", "C0-o"), ("hrrr", "C1--s"), ("sim", "C2-.^"), ("prior", "m:d")):
        ys = _series(f"s_{fld}")
        if any(y == y for y in ys):  # skip all-NaN (field absent)
            ax_s.plot(centers, ys, style, label=s_labels[fld], markersize=4)
    amp = payload.get(f"val/struct/{gn}/amp_ratio", float("nan"))
    amp_txt = f"  ·  amp_ratio={amp:.2f}" if amp == amp else ""
    ax_s.set_title(f"structure function S(d) — {gn}{amp_txt}{title_suffix}")
    ax_s.set_xlabel("pair separation (m)  ·  n = station pairs")
    ax_s.set_ylabel("⟨|Δ|²⟩ (phys²)")
    ax_s.grid(alpha=0.3)
    ax_s.legend(fontsize=8)
    corr_labels = {"corr": "gen", "corr_hrrr": "hrrr", "corr_sim": "sim", "corr_prior": "phys prior"}
    for fld, style in (("corr", "C0-o"), ("corr_hrrr", "C1--s"), ("corr_sim", "C2-.^"), ("corr_prior", "m:d")):
        ys = _series(fld)
        if any(y == y for y in ys):
            ax_c.plot(centers, ys, style, label=corr_labels[fld], markersize=4)
    gcorr = payload.get(f"val/struct/{gn}/corr", float("nan"))
    corr_txt = f"  ·  gen corr={gcorr:.2f}" if gcorr == gcorr else ""
    ax_c.set_title(f"corr(Δ, Δobs) — {gn}{corr_txt}{title_suffix}")
    ax_c.set_xlabel("pair separation (m)  ·  n = station pairs")
    ax_c.set_ylabel("Pearson corr")
    ax_c.set_ylim(-0.1, 1.05)
    ax_c.grid(alpha=0.3)
    ax_c.legend(fontsize=8)
    for _ax in (ax_s, ax_c):
        _ax.set_xticks(centers)
        _ax.set_xticklabels(xlabels, fontsize=7)


__all__ = [
    "GeoSlice",
    "Path",
    "array_to_tensor",
    "lazy_import",
    "ESRI_TILE_URLS",
    "DEFAULT_TERRAIN_PROVIDER",
    "esri_tiler",
    "auto_terrain_zoom",
    "hrrr_lcc_cartopy",
    "add_boundaries",
    "add_hillshade",
    "normalise_rgb",
    "upsample_to",
    "compute_key_extents",
    "centered_extent",
    "viz_footprint_m",
    "_descent_to_geoslice",
    "terrain_panel",
    "normals_panel",
    "wind_vector_panel",
    "_dilate_px",
    "_render_sample",
    "draw_struct_curve_panels",
]
