"""_render_sample terrain layouts: generated-terrain column (multi-target),
terrain in AEF's position (terrain conditioning, no AEF), and the legacy
AEF-only figure — synthetic arrays, no data store, no network (hillshade off)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("cartopy")

Q = (slice(0.0, 25600.0), slice(0.0, 25600.0), slice(None))
VARS = ["t2m", "td", "wind_speed"]


def _sample(with_aef=True):
    g = torch.Generator().manual_seed(0)
    s = {
        "lr": torch.randn(3, 2, 9, 9, generator=g),
        "stations_x": torch.randn(3, 2, 64, 64, generator=g),
        "stations_mask": torch.rand(3, 2, 64, 64, generator=g) > 0.9,
    }
    if with_aef:
        s["surf"] = torch.randn(8, 1, 64, 64, generator=g)
    return s


def _render(s, **kw):
    from vernier.data.utils import _render_sample

    figs = _render_sample(
        s,
        Q,
        0,
        hrrr_vars=VARS,
        station_vars=VARS,
        aef_rgb_bands=[0, 1, 2],
        station_hillshade=False,
        frames=[0],
        generated=torch.randn(3, 2, 64, 64),
        return_figs=True,
        **kw,
    )
    assert figs is not None and len(figs) == 1
    titles = {ax.get_title() for ax in figs[0].axes}
    import matplotlib.pyplot as plt

    plt.close(figs[0])
    return titles


TERR = torch.randn(4, 1, 64, 64) * 500 + 700  # physical-ish elevation + raw normals


def test_terrain_target_layout():
    """AEF + true terrain + generated terrain: terrain truth (elev + normals RGB)
    in the static row's last columns, generated terrain as two extra
    generated-row columns."""
    titles = _render(_sample(with_aef=True), terrain=TERR, gen_terrain=TERR + 50)
    assert {"Generated terrain elev (m)", "Generated terrain normals (RGB)"} <= titles
    assert {"Terrain elev (m)", "Terrain normals (RGB)"} <= titles
    assert any(t.startswith("AEF RGB") for t in titles)


def test_terrain_cond_layout():
    """No AEF: terrain truth (elev + normals RGB) takes AEF's row; no generated columns."""
    titles = _render(_sample(with_aef=False), terrain=TERR)
    assert {"Terrain elev (m)", "Terrain normals (RGB)"} <= titles
    assert "Generated terrain elev (m)" not in titles
    assert not any(t.startswith("AEF RGB") for t in titles)


def test_legacy_aef_only_layout():
    titles = _render(_sample(with_aef=True))
    assert any(t.startswith("AEF RGB") for t in titles)
    assert "Terrain elev (m)" not in titles


def test_generated_panels_show_per_sample_mse_mae():
    """Each generated weather panel gets a per-sample MSE/MAE annotation beneath it
    (one per variable, format 'MSE=a, MAE=b for stn' when there's no sims target)."""
    from vernier.data.utils import _render_sample

    figs = _render_sample(
        _sample(with_aef=True),
        Q,
        0,
        hrrr_vars=VARS,
        station_vars=VARS,
        aef_rgb_bands=[0, 1, 2],
        station_hillshade=False,
        frames=[0],
        generated=torch.randn(3, 2, 64, 64),
        return_figs=True,
    )
    assert figs is not None
    annots = [t.get_text() for ax in figs[0].axes for t in ax.texts if t.get_text().endswith("for stn")]
    assert len(annots) == len(VARS)  # one per generated variable
    assert all(a.startswith("MSE=") and "MAE=" in a for a in annots)
    import matplotlib.pyplot as plt

    plt.close(figs[0])


def test_terrain_clim_fixed_to_input():
    """The elevation color range anchors on the TRUE terrain ±10% — identical
    across renders regardless of how wild the generated field is."""
    from vernier.data.utils import _render_sample

    clims = []
    for gen_offset in (0.0, 1e4):  # second generation is far out of range
        figs = _render_sample(
            _sample(with_aef=True),
            Q,
            0,
            hrrr_vars=VARS,
            station_vars=VARS,
            aef_rgb_bands=[0, 1, 2],
            station_hillshade=False,
            frames=[0],
            generated=torch.randn(3, 2, 64, 64),
            terrain=TERR,
            gen_terrain=TERR + gen_offset,
            return_figs=True,
        )
        assert figs is not None
        (ax,) = [a for a in figs[0].axes if a.get_title() == "Generated terrain elev (m)"]
        clims.append(ax.images[0].get_clim())
        import matplotlib.pyplot as plt

        plt.close(figs[0])
    assert clims[0] == clims[1]
    lo, hi = float(TERR[0].min()), float(TERR[0].max())
    pad = 0.1 * (hi - lo)
    assert clims[0] == pytest.approx((lo - pad, hi + pad))


def test_terrain_without_normals_single_panel():
    """A < 4-channel static field draws elevation only (no normals column)."""
    titles = _render(_sample(with_aef=False), terrain=TERR[:1])
    assert "Terrain elev (m)" in titles
    assert "Terrain normals (RGB)" not in titles


def test_rapsd_off_by_default():
    """No RAPSD row unless the switch is on (backward-compatible default)."""
    titles = _render(_sample(with_aef=False), sims=torch.randn(1, 2, 64, 64), sims_vars=["wind_speed"])
    assert not any(t.startswith("RAPSD") for t in titles)


def test_rapsd_row_below_generated_and_dense_sim():
    """rapsd=True adds a log-log RAPSD panel below every generated var (with the dense
    sim overlaid for the sims var) and one below the dense (sims-only) target. Per
    variable, the generated + sims RAPSD panels share y-limits."""
    from vernier.data.utils import _render_sample

    sims = torch.randn(1, 2, 64, 64)  # dense wind_speed sim (C=1, T, H, W)
    figs = _render_sample(
        _sample(with_aef=False),
        Q,
        0,
        hrrr_vars=VARS,
        station_vars=VARS,
        aef_rgb_bands=[0, 1, 2],
        station_hillshade=False,
        frames=[0],
        generated=torch.randn(3, 2, 64, 64),
        gen_vars=VARS,
        sims=sims,
        sims_vars=["wind_speed"],
        rapsd=True,
        return_figs=True,
    )
    assert figs is not None
    fig = figs[0]
    titles = {ax.get_title() for ax in fig.axes}
    assert {"RAPSD t2m", "RAPSD td", "RAPSD wind_speed", "RAPSD sims wind_speed"} <= titles
    gen_ws = next(a for a in fig.axes if a.get_title() == "RAPSD wind_speed")
    sims_ws = next(a for a in fig.axes if a.get_title() == "RAPSD sims wind_speed")
    # log-log; the generated panel overlays the sim (2 data curves), the sims panel has 1
    # — plus 2 slope-reference guides (k^-5/3, k^-2) drawn in every RAPSD panel.
    assert gen_ws.get_xscale() == "log" and gen_ws.get_yscale() == "log"
    assert len(gen_ws.lines) == 2 + 2 and len(sims_ws.lines) == 1 + 2
    # Same variable → identical (shared) y-limits across its RAPSD panels.
    assert gen_ws.get_ylim() == sims_ws.get_ylim()
    # Physical-wavelength x-axis: inverted (synoptic left, fine right) + à-trous band-edge
    # guide lines (a vlines LineCollection — data curves stay in ax.lines).
    xl = gen_ws.get_xlim()
    assert xl[0] > xl[1]
    assert len(gen_ws.collections) >= 1
    # Per-sample phase/amplitude band-profile row (gen vs sims) below the RAPSD row.
    assert "bands wind_speed (gen vs sims)" in titles
    import matplotlib.pyplot as plt

    plt.close(fig)


# --------------------------------------------------------------------------- wind vector

UV_VARS = ["u10", "v10"]


def _uv_sample(with_aef=True):
    g = torch.Generator().manual_seed(2)
    s = {
        "lr": torch.randn(2, 2, 9, 9, generator=g),
        "stations_x": torch.randn(2, 2, 64, 64, generator=g),
        "stations_mask": torch.rand(2, 2, 64, 64, generator=g) > 0.9,
    }
    if with_aef:
        s["surf"] = torch.randn(8, 1, 64, 64, generator=g)
    return s


def _render_uv(s, **kw):
    from vernier.data.utils import _render_sample

    figs = _render_sample(
        s,
        Q,
        0,
        hrrr_vars=UV_VARS,
        station_vars=UV_VARS,
        aef_rgb_bands=[0, 1, 2],
        station_hillshade=False,
        frames=[0],
        generated=torch.randn(2, 2, 64, 64),
        gen_vars=UV_VARS,
        return_figs=True,
        **kw,
    )
    assert figs is not None and len(figs) == 1
    fig = figs[0]
    import matplotlib.pyplot as plt

    plt.close(fig)
    return fig


def test_no_wind_vector_without_both_uv():
    """No u10+v10 pair (the default t2m/td/wind_speed sample) → no vector panels."""
    titles = _render(_sample(with_aef=False))
    assert not any("wind vector" in t for t in titles)


def test_wind_vector_panels_for_primary_uv():
    """u10+v10 as primary vars → one quiver panel per row (HRRR/station/generated),
    right after the u10/v10 columns; a gray background and magma_r cmap."""
    fig = _render_uv(_uv_sample(with_aef=False))
    titles = {ax.get_title() for ax in fig.axes}
    assert {"HRRR wind vector", "Station wind vector", "Generated wind vector"} <= titles
    by_title = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
    for name in ("HRRR wind vector", "Station wind vector", "Generated wind vector"):
        ax = by_title[name]
        assert ax.get_facecolor()[:3] == pytest.approx((0.827, 0.827, 0.827), abs=1e-3)  # "lightgray"
        (q,) = [c for c in ax.collections if c.__class__.__name__ == "Quiver"]
        assert q.get_cmap().name == "magma_r"


def test_wind_vector_absent_without_gen_no_generated_row_panel():
    """Without a `generated` field, the shared uv column still renders HRRR + station
    but naturally has no 'Generated wind vector' panel."""
    from vernier.data.utils import _render_sample

    figs = _render_sample(
        _uv_sample(with_aef=False),
        Q,
        0,
        hrrr_vars=UV_VARS,
        station_vars=UV_VARS,
        aef_rgb_bands=[0, 1, 2],
        station_hillshade=False,
        frames=[0],
        return_figs=True,
    )
    assert figs is not None
    titles = {ax.get_title() for ax in figs[0].axes}
    assert {"HRRR wind vector", "Station wind vector"} <= titles
    assert "Generated wind vector" not in titles
    import matplotlib.pyplot as plt

    plt.close(figs[0])


def test_wind_vector_panel_for_dense_sims_uv():
    """A dense sims target that ALSO carries u10+v10 gets its own 'Sims wind vector'
    panel (in addition to the per-variable Sims u10/Sims v10 columns)."""
    sims = torch.randn(2, 2, 64, 64)
    fig = _render_uv(_uv_sample(with_aef=False), sims=sims, sims_vars=["u10", "v10"])
    titles = {ax.get_title() for ax in fig.axes}
    assert {"Sims u10", "Sims v10", "Sims wind vector"} <= titles
    assert {"HRRR wind vector", "Station wind vector", "Generated wind vector"} <= titles


def test_wind_vector_shares_color_scale_across_panels():
    """All wind-vector panels of one figure (HRRR/station/generated/sims) share the
    SAME 0..vmax color scale — magnitudes compare directly across rows."""
    sims = torch.randn(2, 2, 64, 64)
    fig = _render_uv(_uv_sample(with_aef=False), sims=sims, sims_vars=["u10", "v10"])
    by_title = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
    clims = set()
    for name in ("HRRR wind vector", "Station wind vector", "Generated wind vector", "Sims wind vector"):
        (q,) = [c for c in by_title[name].collections if c.__class__.__name__ == "Quiver"]
        clims.add(q.get_clim())
    assert len(clims) == 1  # identical (vmin, vmax) everywhere


def test_fm_ensemble_uses_member_zero_for_wind_color_scale():
    """Changing W&B's FM Example Index changes the field, not vector colors."""
    from vernier.data.utils import _render_sample

    sample = _uv_sample(with_aef=False)
    member0 = torch.ones(2, 2, 64, 64)
    member1 = torch.full((2, 2, 64, 64), 100.0)

    def render(generated):
        return _render_sample(
            sample,
            Q,
            0,
            generated=generated,
            hrrr_vars=UV_VARS,
            station_vars=UV_VARS,
            aef_rgb_bands=[0, 1, 2],
            station_hillshade=False,
            frames=[0],
            gen_vars=UV_VARS,
            return_figs=True,
            generated_scale_reference=member0,
        )

    figs0 = render(member0)
    figs1 = render(member1)
    assert figs0 is not None and figs1 is not None

    def _vector_clim(fig, title):
        ax = next(a for a in fig.axes if a.get_title() == title)
        return next(c for c in ax.collections if c.__class__.__name__ == "Quiver").get_clim()

    assert _vector_clim(figs0[0], "Generated wind vector") == _vector_clim(figs1[0], "Generated wind vector")
    import matplotlib.pyplot as plt

    plt.close(figs0[0])
    plt.close(figs1[0])


def test_wind_vector_arrows_are_unit_length_direction_only():
    """Arrow length encodes nothing (all unit vectors); only color varies with speed."""
    from vernier.data.utils import _render_sample

    figs = _render_sample(
        _uv_sample(with_aef=False),
        Q,
        0,
        hrrr_vars=UV_VARS,
        station_vars=UV_VARS,
        aef_rgb_bands=[0, 1, 2],
        station_hillshade=False,
        frames=[0],
        generated=torch.randn(2, 2, 64, 64),
        gen_vars=UV_VARS,
        return_figs=True,
    )
    assert figs is not None
    fig = figs[0]
    ax = next(a for a in fig.axes if a.get_title() == "HRRR wind vector")
    (q,) = [c for c in ax.collections if c.__class__.__name__ == "Quiver"]
    lengths = np.hypot(q.U, q.V)
    nz = lengths > 1e-8
    assert np.allclose(lengths[nz], 1.0, atol=1e-5)
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_terrain_truth_aligns_under_generated_columns_with_wind_vector():
    """Regression: inserting the wind-vector column must not break the existing
    'terrain truth sits directly under the generated-terrain columns' alignment."""
    from vernier.data.utils import _render_sample

    figs = _render_sample(
        _uv_sample(with_aef=True),
        Q,
        0,
        hrrr_vars=UV_VARS,
        station_vars=UV_VARS,
        aef_rgb_bands=[0, 1, 2],
        station_hillshade=False,
        frames=[0],
        generated=torch.randn(2, 2, 64, 64),
        gen_vars=UV_VARS,
        terrain=TERR,
        gen_terrain=TERR + 50,
        return_figs=True,
    )
    assert figs is not None
    fig = figs[0]
    by_title = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
    gen_x0 = by_title["Generated terrain elev (m)"].get_position().x0
    truth_x0 = by_title["Terrain elev (m)"].get_position().x0
    assert gen_x0 == pytest.approx(truth_x0)
    import matplotlib.pyplot as plt

    plt.close(fig)


# --------------------------------------------------------------------------- physics prior


def test_phys_prior_panel_rendered_like_sims():
    """An active physics prior (``prior``/``prior_vars``) adds per-variable 'Phys prior
    u10/v10' columns + a 'Phys prior wind vector' quiver, styled exactly like the
    WN/sims panel — appended AFTER the sims block, so both coexist."""
    sims = torch.randn(2, 2, 64, 64)
    prior = torch.randn(2, 2, 64, 64)
    fig = _render_uv(
        _uv_sample(with_aef=False), sims=sims, sims_vars=["u10", "v10"], prior=prior, prior_vars=["u10", "v10"]
    )
    titles = {ax.get_title() for ax in fig.axes}
    assert {"Phys prior u10", "Phys prior v10", "Phys prior wind vector"} <= titles
    # coexists with the WN/sims panel it mirrors
    assert {"Sims u10", "Sims v10", "Sims wind vector"} <= titles
    by_title = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
    # same viridis cmap as the sims panel (directly comparable)
    assert by_title["Phys prior u10"].images[0].get_cmap().name == by_title["Sims u10"].images[0].get_cmap().name
    (q,) = [c for c in by_title["Phys prior wind vector"].collections if c.__class__.__name__ == "Quiver"]
    assert q.get_cmap().name == "magma_r"


def test_phys_prior_wind_vector_shares_scale():
    """Every wind-vector panel — HRRR/station/generated/sims/prior — shares ONE
    0..vmax color scale so the prior's speeds compare directly to WindNinja's."""
    sims = torch.randn(2, 2, 64, 64)
    prior = torch.randn(2, 2, 64, 64)
    fig = _render_uv(
        _uv_sample(with_aef=False), sims=sims, sims_vars=["u10", "v10"], prior=prior, prior_vars=["u10", "v10"]
    )
    by_title = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
    clims = set()
    for name in (
        "HRRR wind vector",
        "Station wind vector",
        "Generated wind vector",
        "Sims wind vector",
        "Phys prior wind vector",
    ):
        (q,) = [c for c in by_title[name].collections if c.__class__.__name__ == "Quiver"]
        clims.add(q.get_clim())
    assert len(clims) == 1  # identical (vmin, vmax) everywhere


def test_phys_prior_shares_per_var_range_with_hrrr():
    """The 'Phys prior u10' scalar panel shares the wind var's vmin/vmax with the HRRR
    u10 panel (range = union of HRRR + sims + prior) — no independent rescale."""
    prior = torch.randn(2, 2, 64, 64)
    fig = _render_uv(_uv_sample(with_aef=False), prior=prior, prior_vars=["u10", "v10"])
    by_title = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
    assert by_title["Phys prior u10"].images[0].get_clim() == by_title["HRRR u10"].images[0].get_clim()


def test_no_phys_prior_panel_when_absent():
    """No ``prior`` arg → no phys-prior panel and no crash (recipes without a prior are
    unaffected)."""
    fig = _render_uv(_uv_sample(with_aef=False))
    titles = {ax.get_title() for ax in fig.axes}
    assert not any("Phys prior" in t for t in titles)
