"""Geographic sampling-coverage logger for the station task.

For each crop it records the **exact post-crop window** as a projected bbox:
``StreamRandomCrop`` writes the per-stream pixel offset to ``meta['crop']``, so the
target's ``(oi, oj, th, tw)`` maps back to projected coords as
``[cx-hw + oj·res, cx-hw + (oi)·res]`` … (the fetched window's origin is the
centroid ``∓ half_width_m``; Y is ascending post-orientation). Val uses the
deterministic centered crop footprint; with no crop stage it falls back to the
fetch window. It counts the kept stations inside each box
(``subset.kept_indices_in_bbox``) and accumulates one GeoJSON feature per box
(WGS84 polygon + ``n_stations``). Every ``log_every`` the trainer renders a
**cumulative** figure: the split's own ROI boundary ``subset.roi_polygon``
(thin red, exterior + interior rings — checkerboard train regions have holes
at held-out tiles) + every box, coloured by station count. Logging stops after
``stop_logging_after`` steps — the trainer drops the logger entirely then, so
the per-sample count + render path goes dead.

Rank-0 only; gated on a polygon ROI (the gridded/forecast PatchSampler path has none).
Train boxes come through the batch (``sample_centroid`` + ``crop_px``); val boxes from
the fixed trace list (centered crop).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_MAX_BOXES_PLOT = 4000  # cap the rendered boxes (geojson keeps all); stride beyond this


class GeoSampleLogger:
    """Accumulate exact post-crop window boxes (+ in-box station counts) and render a
    cumulative coverage figure over the region outline. See module docstring."""

    def __init__(
        self,
        *,
        out_dir: str | Path,
        region: str,
        subset: Any,
        half_width_m: float,
        target_grid_res_m: float | None,
        target_res_px: int | None,
        prefix: str,
        stop_after: int,
        max_windows: int = _MAX_BOXES_PLOT,
        rank: int = 0,
    ) -> None:
        from pyproj import Transformer
        from shapely.ops import transform as shapely_transform

        self.prefix = prefix
        self.region = region
        self.half_width_m = float(half_width_m)
        self.stop_after = int(stop_after)
        self.max_windows = int(max_windows)  # boxes drawn per figure (strided); <=0 => no cap (draw all)
        self.subset = subset
        self.res = float(target_grid_res_m) if target_grid_res_m else None
        # Center-crop (val) footprint half-side, when both the crop size and grid res are known.
        self.crop_half_m = (float(target_res_px) * self.res / 2.0) if (target_res_px and self.res) else None
        # (x0, y0, x1, y1, n_stations) projected bboxes — the exact post-crop windows.
        self._boxes: list[tuple[float, float, float, float, int]] = []
        self.enabled = int(rank) == 0 and getattr(subset, "roi_polygon", None) is not None
        self._geojson_path = Path(out_dir) / f"sampled_coverage_{prefix}.geojson"
        if not self.enabled:
            return
        # Projected (bundle CRS) -> WGS84 for the GeoJSON + figure (GeoJSON is WGS84 by spec).
        self._to_wgs84 = Transformer.from_crs(subset.bundle_crs, "EPSG:4326", always_xy=True).transform
        self._roi_wgs84 = shapely_transform(self._to_wgs84, subset.roi_polygon)

    # -- accumulation -------------------------------------------------------

    def _bbox(self, cx: float, cy: float, crop_px: Any | None) -> tuple[float, float, float, float]:
        """Projected ``(x0, y0, x1, y1)`` for one sample. With ``crop_px`` (the target's
        ``(oi, oj, th, tw)`` pixel offset+size) → the EXACT post-crop window; else the
        centered crop footprint (val); else the fetch window (no crop stage)."""
        hw = self.half_width_m
        if crop_px is not None and self.res is not None:
            oi, oj, th, tw = (int(v) for v in crop_px)  # row(Y) offset, col(X) offset, sizes
            return (
                cx - hw + oj * self.res,
                cy - hw + oi * self.res,
                cx - hw + (oj + tw) * self.res,
                cy - hw + (oi + th) * self.res,
            )
        if self.crop_half_m is not None:  # center crop (val): footprint centred on the centroid
            h = self.crop_half_m
            return cx - h, cy - h, cx + h, cy + h
        return cx - hw, cy - hw, cx + hw, cy + hw  # no crop stage: the fetch window

    def accumulate(self, centroids: np.ndarray | list | None, step: int, crop_px: np.ndarray | None = None) -> None:
        """Append exact post-crop boxes for this batch's projected ``centroids`` ``(N, 2)``
        (+ optional per-sample ``crop_px`` ``(N, 4)``) with their in-box kept-station counts.
        No-op when disabled, past ``stop_after``, or empty."""
        if not self.enabled or step > self.stop_after or centroids is None:
            return
        cs = np.asarray(centroids, dtype=float).reshape(-1, 2)
        cp = np.asarray(crop_px).reshape(-1, 4) if crop_px is not None else None
        for k, (cx, cy) in enumerate(cs):
            x0, y0, x1, y1 = self._bbox(cx, cy, cp[k] if cp is not None else None)
            n = int(self.subset.kept_indices_in_bbox(x0, y0, x1, y1).size)
            self._boxes.append((x0, y0, x1, y1, n))

    def n_boxes(self) -> int:
        return len(self._boxes)

    # -- output -------------------------------------------------------------

    def _ring_wgs84(self, x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
        """Projected bbox -> closed WGS84 ring (5 corners)."""
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        return [list(self._to_wgs84(x, y)) for x, y in corners]

    def _write_geojson(self) -> None:
        features = [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [self._ring_wgs84(x0, y0, x1, y1)]},
                "properties": {"n_stations": n},
            }
            for x0, y0, x1, y1, n in self._boxes
        ]
        blob = {
            "type": "FeatureCollection",
            "properties": {
                "region": self.region,
                "split": self.prefix,
                "half_width_m": self.half_width_m,
                "n_boxes": len(features),
            },
            "features": features,
        }
        self._geojson_path.write_text(json.dumps(blob))

    def render(self, step: int):
        """Write the cumulative GeoJSON and return a Matplotlib figure (region outline +
        post-crop boxes coloured by station count). ``None`` when disabled / past ``stop_after``
        / nothing accumulated. The figure plots at most ``max_windows`` boxes (strided), or every
        box when ``max_windows <= 0``; the GeoJSON keeps every box regardless."""
        if not self.enabled or step > self.stop_after or not self._boxes:
            return None
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection

        self._write_geojson()
        boxes = self._boxes
        stride = max(1, len(boxes) // self.max_windows) if self.max_windows > 0 else 1  # <=0 => draw all
        shown = boxes[::stride]
        polys = [self._ring_wgs84(x0, y0, x1, y1) for x0, y0, x1, y1, _ in shown]
        counts = np.array([n for *_, n in shown], dtype=float)

        fig, ax = plt.subplots(figsize=(10, 8))
        # The split's own ROI boundary, thin red. Interior rings too — a
        # checkerboard-style train region has HOLES at the held-out tiles,
        # which an exterior-only outline would silently hide.
        geoms = getattr(self._roi_wgs84, "geoms", [self._roi_wgs84])  # Polygon or MultiPolygon
        for g in geoms:
            for ring in (g.exterior, *g.interiors):
                xs, ys = ring.xy
                ax.plot(xs, ys, color="red", lw=0.6, zorder=3)
        pc = PolyCollection(polys, array=counts, cmap="viridis", alpha=0.35, edgecolors="none")
        ax.add_collection(pc)
        fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.04, label="stations in window")
        ax.set_xlabel("lon")
        ax.set_ylabel("lat")
        ax.set_aspect("equal", adjustable="datalim")
        ax.autoscale_view()
        total = sum(n for *_, n in boxes)
        ax.set_title(
            f"{self.region}/{self.prefix} sampling coverage @ step {step}\n"
            f"{len(boxes)} windows (showing {len(shown)}), Σstations-in-window={total}, "
            f"mean={total / max(1, len(boxes)):.1f}/window"
        )
        fig.tight_layout()
        return fig
