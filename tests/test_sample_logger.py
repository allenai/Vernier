"""Unit tests for the geographic sampling-coverage logger — no data mount: a fake
subset (projected coords + box ROI + bbox-count) drives the exact-box / GeoJSON / figure path."""

from __future__ import annotations

import json

import numpy as np
import shapely
from pyproj import CRS

from vernier.sample_logger import GeoSampleLogger


class _FakeSubset:
    """Just the attrs GeoSampleLogger reads: coords_proj, roi_polygon, bundle_crs, kept_indices_in_bbox."""

    def __init__(self, coords_proj, roi_polygon, crs):
        self.coords_proj = coords_proj
        self.roi_polygon = roi_polygon
        self.bundle_crs = crs

    def kept_indices_in_bbox(self, x0, y0, x1, y1):
        xs, ys = self.coords_proj[:, 0], self.coords_proj[:, 1]
        return np.where((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1))[0]


def _subset():
    coords = np.array([[0.0, 0.0], [500.0, 0.0], [5000.0, 5000.0]])  # EPSG:3857 metres
    roi = shapely.box(-2000.0, -2000.0, 8000.0, 8000.0)
    return _FakeSubset(coords, roi, CRS.from_epsg(3857))


def _logger(tmp_path, **kw):
    defaults = dict(  # noqa: C408
        out_dir=tmp_path,
        region="t",
        subset=_subset(),
        half_width_m=1000.0,
        target_grid_res_m=100.0,
        target_res_px=4,
        prefix="train",
        stop_after=100,
        rank=0,
    )
    return GeoSampleLogger(**{**defaults, **kw})


def test_bbox_exact_center_and_fetch(tmp_path):
    """_bbox: exact post-crop window from the crop offset; centered footprint (val); fetch window."""
    lg = _logger(tmp_path)
    # fetch origin = (cx-hw, cy-hw) = (-1000,-1000); offset (oi=8, oj=8), size 4 @100m -> [-200,200]^2
    assert lg._bbox(0.0, 0.0, (8, 8, 4, 4)) == (-200.0, -200.0, 200.0, 200.0)
    # no crop_px -> centered crop footprint (target_res_px=4 @100m -> half 200) -> [-200,200]^2
    assert lg._bbox(0.0, 0.0, None) == (-200.0, -200.0, 200.0, 200.0)
    # no crop stage at all (target_res_px=None) -> the fetch window [-1000,1000]^2
    lg2 = _logger(tmp_path, target_res_px=None)
    assert lg2._bbox(0.0, 0.0, None) == (-1000.0, -1000.0, 1000.0, 1000.0)


def test_geo_logger_exact_box_geojson_and_count(tmp_path):
    """An exact crop box counts only the stations inside THAT window; GeoJSON is a WGS84
    FeatureCollection with an n_stations property per box."""
    lg = _logger(tmp_path)
    lg.accumulate(np.array([[0.0, 0.0]]), step=0, crop_px=np.array([[8, 8, 4, 4]]))  # box [-200,200]^2
    assert lg.n_boxes() == 1
    fig = lg.render(5)
    assert fig is not None
    gj = json.loads((tmp_path / "sampled_coverage_train.geojson").read_text())
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == 1
    f = gj["features"][0]
    assert f["properties"]["n_stations"] == 1  # only station (0,0) in [-200,200]^2; (500,0) is outside
    assert f["geometry"]["type"] == "Polygon" and len(f["geometry"]["coordinates"][0]) == 5  # closed ring
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_geo_logger_count_widens_with_window(tmp_path):
    """The fetch window [-1000,1000]^2 captures both nearby stations (vs 1 for the small crop)."""
    lg = _logger(tmp_path, target_res_px=None, prefix="fetch")  # -> fetch-window boxes
    lg.accumulate(np.array([[0.0, 0.0]]), step=0)
    lg.render(1)
    gj = json.loads((tmp_path / "sampled_coverage_fetch.geojson").read_text())
    assert gj["features"][0]["properties"]["n_stations"] == 2  # (0,0) and (500,0)


def test_geo_logger_max_windows_strides_figure(tmp_path):
    """max_windows caps the boxes DRAWN (strided); the GeoJSON keeps every accumulated box."""
    lg = _logger(tmp_path, max_windows=2)
    for _ in range(10):
        lg.accumulate(np.array([[0.0, 0.0]]), step=0, crop_px=np.array([[8, 8, 4, 4]]))
    assert lg.n_boxes() == 10  # all kept
    fig = lg.render(1)
    polys = fig.axes[0].collections[0]  # the PolyCollection of drawn boxes
    assert len(polys.get_paths()) == 2  # stride = 10 // 2 = 5 -> boxes[::5] = 2 drawn
    import matplotlib.pyplot as plt

    plt.close(fig)
    # max_windows<=0 -> no cap: every accumulated box is drawn.
    lg0 = _logger(tmp_path, max_windows=0)
    for _ in range(10):
        lg0.accumulate(np.array([[0.0, 0.0]]), step=0, crop_px=np.array([[8, 8, 4, 4]]))
    fig0 = lg0.render(1)
    assert len(fig0.axes[0].collections[0].get_paths()) == 10  # all drawn
    plt.close(fig0)


def test_geo_logger_stop_after_and_rank(tmp_path):
    """Past stop_after → accumulate/render are no-ops; non-rank-0 is fully disabled."""
    lg = _logger(tmp_path, stop_after=10)
    lg.accumulate(np.array([[0.0, 0.0]]), step=20, crop_px=np.array([[8, 8, 4, 4]]))  # step > stop_after
    assert lg.n_boxes() == 0 and lg.render(20) is None

    lg2 = _logger(tmp_path, prefix="val", rank=1)
    lg2.accumulate(np.array([[0.0, 0.0]]), step=0)
    assert not lg2.enabled and lg2.n_boxes() == 0 and lg2.render(0) is None


def test_geo_logger_disabled_without_roi(tmp_path):
    """No polygon ROI (inline-bbox / gridded subset) → logger disabled, no-op."""
    s = _subset()
    s.roi_polygon = None
    lg = _logger(tmp_path, subset=s)
    assert not lg.enabled
    lg.accumulate(np.array([[0.0, 0.0]]), step=0)
    assert lg.n_boxes() == 0 and lg.render(0) is None
