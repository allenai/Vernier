"""Val-sample figures under ``hrrr_wind_frame: earth``: the quiver panels draw earth-relative
(u, v) as Lambert grid components, so the renderers rotate them earth->grid at the sample
centre first; and the surface-embedding panel is labelled by the store it serves
(AEF vs OlmoEarth). Synthetic arrays, no data store, no network."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

pytest.importorskip("cartopy")

from vernier.data.wind_frame import HRRR_ANGLE_PARAMS, grid_angle, rotate_earth_to_grid  # noqa: E402

UV_VARS = ["u10", "v10"]
SIDE_M = 25600.0


def _west_query():
    """A 25.6 km query centred near (-120 E, 37 N), where the grid->earth angle is ~ -14 deg."""
    from pyproj import Transformer

    from vernier.data.utils import HRRR_LCC_PROJ4

    cx, cy = Transformer.from_crs("EPSG:4326", HRRR_LCC_PROJ4, always_xy=True).transform(-120.0, 37.0)
    return (slice(cx - SIDE_M / 2, cx + SIDE_M / 2), slice(cy - SIDE_M / 2, cy + SIDE_M / 2), slice(None))


def _uv_sample():
    g = torch.Generator().manual_seed(2)
    return {
        "lr": torch.randn(2, 2, 9, 9, generator=g),
        "stations_x": torch.randn(2, 2, 64, 64, generator=g),
        "stations_mask": torch.rand(2, 2, 64, 64, generator=g) > 0.9,
        "surf": torch.randn(8, 1, 64, 64, generator=g),
    }


def _render(query, **kw):
    import matplotlib.pyplot as plt

    from vernier.data.utils import _render_sample

    figs = _render_sample(
        _uv_sample(),
        query,
        0,
        hrrr_vars=UV_VARS,
        station_vars=UV_VARS,
        aef_rgb_bands=[0, 1, 2],
        station_hillshade=False,
        frames=[0],
        generated=torch.randn(2, 2, 64, 64, generator=torch.Generator().manual_seed(5)),
        gen_vars=UV_VARS,
        return_figs=True,
        **kw,
    )
    assert figs is not None and len(figs) == 1
    fig = figs[0]
    plt.close(fig)
    return fig


def _quiver_uv(fig, title):
    (ax,) = [a for a in fig.axes if a.get_title() == title]
    (q,) = [c for c in ax.collections if c.__class__.__name__ == "Quiver"]
    return np.asarray(q.U), np.asarray(q.V)


def test_display_wind_angle_is_the_grid_angle_at_the_centre():
    from vernier.data.utils import display_wind_angle, lcc_to_lonlat

    assert display_wind_angle(0.0, 0.0, "grid") is None
    assert display_wind_angle(0.0, 0.0, "earth") == pytest.approx(0.0, abs=1e-9)  # on the LoV meridian
    q = _west_query()
    cx, cy = 0.5 * (q[0].start + q[0].stop), 0.5 * (q[1].start + q[1].stop)
    lon, _ = lcc_to_lonlat(cx, cy)
    want = float(grid_angle(lon, HRRR_ANGLE_PARAMS.lov, 38.5, 38.5))
    assert display_wind_angle(cx, cy, "earth") == pytest.approx(want, abs=1e-12)
    assert -16.0 < math.degrees(want) < -12.0  # California: ~ -14 deg
    with pytest.raises(ValueError):
        display_wind_angle(cx, cy, "sideways")


def test_sample_figure_rotates_earth_winds_for_the_quiver():
    """earth-mode arrows == grid-mode arrows rotated earth->grid by the centre angle; speeds equal."""
    from vernier.data.utils import display_wind_angle

    q = _west_query()
    cx, cy = 0.5 * (q[0].start + q[0].stop), 0.5 * (q[1].start + q[1].stop)
    a = display_wind_angle(cx, cy, "earth")
    assert a is not None
    grid = _render(q, wind_frame="grid")
    earth = _render(q, wind_frame="earth")
    for title in ("HRRR wind vector", "Station wind vector", "Generated wind vector"):
        ug, vg = _quiver_uv(grid, title)
        ue, ve = _quiver_uv(earth, title)
        ur, vr = rotate_earth_to_grid(ug, vg, math.cos(a), math.sin(a))  # unit arrows rotate like the field
        np.testing.assert_allclose(ue, ur, atol=1e-6)
        np.testing.assert_allclose(ve, vr, atol=1e-6)
        assert np.abs(np.hypot(ue, ve) - np.hypot(ug, vg)).max() < 1e-6
    # The rotation is real: at ~ -14 deg the arrows differ.
    ug, vg = _quiver_uv(grid, "HRRR wind vector")
    ue, ve = _quiver_uv(earth, "HRRR wind vector")
    assert np.abs(ue - ug).max() > 0.05


def test_grid_frame_is_the_identity_on_the_lov_meridian():
    q = (slice(-SIDE_M / 2, SIDE_M / 2), slice(-SIDE_M / 2, SIDE_M / 2), slice(None))
    ug, vg = _quiver_uv(_render(q, wind_frame="grid"), "HRRR wind vector")
    ue, ve = _quiver_uv(_render(q, wind_frame="earth"), "HRRR wind vector")
    np.testing.assert_allclose(ue, ug, atol=1e-9)
    np.testing.assert_allclose(ve, vg, atol=1e-9)


def test_embedding_panel_label():
    titles = {ax.get_title() for ax in _render(_west_query(), embed_label="OlmoEarth").axes}
    assert "OlmoEarth RGB (bands [0, 1, 2])" in titles
    titles = {ax.get_title() for ax in _render(_west_query()).axes}
    assert "AEF RGB (bands [0, 1, 2])" in titles


def test_sample_header_uses_the_displayed_crop_centroid():
    q = _west_query()  # raw query is near (37 N, 120 W)
    # The cropped view has a different centre: LCC origin = (38.5 N, 97.5 W).
    fig = _render(q, view_extent=(-7200, 7200, -7200, 7200), header="station example")
    title = fig._suptitle.get_text()
    assert "station example" in title
    assert "centroid (lat, lon) = (38.5000, -97.5000)" in title


def test_embedding_label_from_config():
    from omegaconf import OmegaConf

    from vernier.data.utils import embedding_label

    olmo = OmegaConf.create(
        {
            "dataset": {
                "datasets": {
                    "aef": {
                        "_target_": "vernier.data.dataset.AEFZarrDataset",
                        "name": "olmoearth_int8",
                        "path": "/x/conus_olmoearth_lcc_int8_v1016.zarr",
                    }
                }
            }
        }
    )
    aef = OmegaConf.create(
        {
            "dataset": {
                "datasets": {
                    "aef": {
                        "_target_": "vernier.data.dataset.AEFZarrDataset",
                        "name": "aef_int8",
                        "path": "/x/aef.zarr",
                    }
                }
            }
        }
    )
    assert embedding_label(olmo) == "OlmoEarth"
    assert embedding_label(aef) == "AEF"
    assert (
        embedding_label(
            OmegaConf.create(
                {"dataset": {"datasets": {"hrrr": {"_target_": "vernier.data.dataset.ForecastZarrDataset"}}}}
            )
        )
        == "AEF"
    )
    assert embedding_label(OmegaConf.create({})) == "AEF"
    assert (
        embedding_label({"dataset": {"datasets": {"aef": {"_target_": "x.AEFZarrDataset", "name": "olmoearth"}}}})
        == "OlmoEarth"
    )


def test_phys_figure_rotates_earth_winds_and_labels_the_embedding():
    import matplotlib.pyplot as plt

    from vernier.data.utils import display_wind_angle
    from vernier.phys_viz import INPUT, OUTPUT, render_phys_sample

    px = 32
    g = torch.Generator().manual_seed(0)
    f = torch.randn(2, px, px, generator=g)
    mask = torch.zeros(1, px, px, dtype=torch.bool)
    mask[:, ::7, ::7] = True
    fields = {
        "HRRR_fc": (f[:, ::8, ::8], INPUT, 0),
        "Stations": ((f, mask), OUTPUT, 1),
        "Generated": (f + 0.3, OUTPUT, 2),
    }
    view = (-2.05e6, -2.02e6, 1.0e5, 1.3e5)  # far west: angle ~ -20 deg
    from vernier.data.utils import lcc_to_lonlat

    lon, lat = lcc_to_lonlat(0.5 * (view[0] + view[1]), 0.5 * (view[2] + view[3]))
    a = display_wind_angle(0.5 * (view[0] + view[1]), 0.5 * (view[2] + view[3]), "earth")
    assert a is not None
    assert a < -0.2
    out = {}
    for frame in ("grid", "earth"):
        fig = render_phys_sample(
            fields=fields,
            stations=(f, mask),
            terrain=None,
            aef=torch.randn(32, px, px, generator=g),  # the panel shows bands 1, 4, 16
            var_names=["u10", "v10"],
            view_extent=view,
            struct_payload={},
            struct_bands=[(100.0, 400.0)],
            wind_frame=frame,
            embed_label="OlmoEarth",
            header="station example · lead +12h",
        )
        assert "station example · lead +12h" in fig._suptitle.get_text()
        assert f"centroid (lat, lon) = ({lat:.4f}, {lon:.4f})" in fig._suptitle.get_text()
        out[frame] = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
        assert "OlmoEarth (RGB)" in out[frame]
        plt.close(fig)
    ug, vg = _quiver_uv_ax(out["grid"]["HRRR_fc wind vector"])
    ue, ve = _quiver_uv_ax(out["earth"]["HRRR_fc wind vector"])
    ur, vr = rotate_earth_to_grid(ug, vg, math.cos(a), math.sin(a))
    np.testing.assert_allclose(ue, ur, atol=1e-6)
    np.testing.assert_allclose(ve, vr, atol=1e-6)


def _quiver_uv_ax(ax):
    (q,) = [c for c in ax.collections if c.__class__.__name__ == "Quiver"]
    return np.asarray(q.U), np.asarray(q.V)
