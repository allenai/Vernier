"""Ensemble viz: at most VIZ_MAX_MEMBERS members drawn after the mean, and the mean figure's member-stdev row."""

import os

import numpy as np
import pytest
import torch

from vernier.phys_viz import derived_sample_fields
from vernier.val_viz import VIZ_MAX_MEMBERS, _viz_color_scales, _viz_draw_count, _viz_member_stdev

VARS = ["u10", "v10", "t2m", "td"]
K = 16
EXTENT = (-1.05e6, -1.02e6, 5e5, 5.3e5)


@pytest.mark.parametrize(("total", "drawn"), [(1, 1), (2, 2), (5, 5), (9, 9), (17, 9), (65, 9)])
def test_draw_count_caps_members_after_the_mean(total, drawn):
    assert VIZ_MAX_MEMBERS == 8
    assert _viz_draw_count(total) == drawn


def test_member_stdev_spans_all_members():
    g = torch.Generator().manual_seed(0)
    members = [torch.randn(4, 1, 8, 8, generator=g) for _ in range(K)]
    torch.testing.assert_close(_viz_member_stdev(members), torch.stack(members).std(dim=0))
    assert _viz_member_stdev(members[:1]) is None


@pytest.mark.parametrize("cap", [1, 8])
def test_shared_ranges_include_last_displayed_member_but_not_hidden_members(monkeypatch, cap):
    monkeypatch.setattr("vernier.val_viz.VIZ_MAX_MEMBERS", cap)
    base = torch.tensor([0.0, 0.0, 285.0, 280.0])[:, None, None].expand(4, 2, 2).clone()
    shown = base.clone()
    shown[0], shown[1], shown[2] = 30.0, -40.0, 310.0
    hidden = base.clone()
    hidden[0], hidden[1], hidden[2] = 3000.0, -4000.0, 1000.0
    station = base.clone()
    station[2, 0, 0] = 320.0
    station[2:, 1, 1] = -1e9  # unobserved station fill must not widen the range
    mask = torch.ones(1, 2, 2, dtype=torch.bool)
    mask[:, 1, 1] = False
    fields = [
        {"Generated": (m, 1, 2), "HRRR_an": (base, 1, 0), "Stations": ((station, mask), 1, 1)}
        for m in [base] * cap + [shown, hidden]
    ]
    expanded, names = derived_sample_fields(fields, VARS)
    scales = _viz_color_scales(expanded, terrain=None, var_names=names)
    assert scales == _viz_color_scales(expanded[:-1], terrain=None, var_names=names)
    assert scales.variable_ranges["u10"] == pytest.approx((-3.0, 33.0))
    assert scales.variable_ranges["v10"] == pytest.approx((-44.0, 4.0))
    assert scales.variable_ranges["t2m"] == pytest.approx((281.5, 323.5))
    assert scales.variable_ranges["wind_speed"] == pytest.approx((-5.0, 55.0))
    assert scales.wind_speed_max == pytest.approx(50.0)


def _ensemble(hw=16):
    g = torch.Generator().manual_seed(1)
    base = torch.stack(
        [
            torch.full((hw, hw), 2.0),
            torch.full((hw, hw), -1.0),
            torch.full((hw, hw), 285.0),
            torch.full((hw, hw), 280.0),
        ]
    )
    members = [
        base + torch.randn(4, hw, hw, generator=g) * torch.tensor([1.0, 0.5, 0.3, 0.2])[:, None, None] for _ in range(K)
    ]
    obs = base.clone()
    mask = torch.zeros(1, hw, hw, dtype=torch.bool)
    mask[0, 3, 3] = mask[0, 10, 12] = True
    ms = [torch.stack(members).mean(0), *members]
    original = [{"Stations": ((obs, mask), 1, 1), "Generated": (m, 1, 2), "HRRR_an": (base, 1, 0)} for m in ms]
    return derived_sample_fields(original, VARS)


def test_mean_figure_has_stdev_row_and_mean_titles(monkeypatch):
    pytest.importorskip("cartopy")
    import matplotlib.pyplot as plt

    import vernier.phys_viz as viz

    expanded, names = _ensemble()
    assert names == ["u10", "v10", "t2m", "td", "wind_speed"]
    spread = _viz_member_stdev([f["Generated"][0] for f in expanded[1:]])
    assert spread is not None and spread.shape[0] == len(names)
    # derived channel: the stdev of the members' own speeds, not hypot of the u/v stdevs
    speeds = torch.stack([f["Generated"][0][names.index("wind_speed")] for f in expanded[1:]])
    torch.testing.assert_close(spread[names.index("wind_speed")], speeds.std(dim=0))
    scales = _viz_color_scales(expanded, terrain=None, var_names=names)
    monkeypatch.setattr(viz, "add_boundaries", lambda ax: None)
    figs = []
    try:
        for i, fields in enumerate(expanded[: _viz_draw_count(len(expanded))]):
            figs.append(
                viz.render_phys_sample(
                    fields=fields,
                    stations=fields["Stations"][0],
                    var_names=names,
                    terrain=None,
                    aef=None,
                    color_scales=scales,
                    view_extent=EXTENT,
                    ensemble_spread=spread if i == 0 else None,
                )
            )
        assert len(figs) == 1 + VIZ_MAX_MEMBERS
        for fig in figs:
            assert {text.get_text() for text in fig.texts if text.get_rotation() == 90} == {"FIELDS", "RAPSD", "AUX"}
            assert (
                sum(np.unique(line.get_ydata()).size == 1 for line in fig.artists if isinstance(line, plt.Line2D)) == 2
            )
            assert "centroid (lat, lon)" in fig._suptitle.get_text()
        titles = {ax.get_title() for ax in figs[0].axes}
        assert {f"mean {v}" for v in names} <= titles
        assert {f"stdev {v}" for v in names} <= titles
        assert not any(t.startswith("Generated") for t in titles)
        for v in names:
            sd_ax = next(a for a in figs[0].axes if a.get_title() == f"stdev {v}")
            mean_ax = next(a for a in figs[0].axes if a.get_title() == f"mean {v}")
            np.testing.assert_allclose(sd_ax.images[0].get_array(), spread[names.index(v)].numpy(), rtol=1e-6)
            assert sd_ax.images[0].get_clim()[0] == 0.0
            assert sd_ax.images[0].get_cmap().name == "magma"
            # directly beneath the mean panel of the same variable
            pm, ps = mean_ax.get_position(), sd_ax.get_position()
            assert abs(pm.x0 - ps.x0) < 1e-6 and ps.y1 < pm.y0
            # nothing else sits between them
            between = [
                a
                for a in figs[0].axes
                if abs(a.get_position().x0 - pm.x0) < 1e-6 and ps.y1 < a.get_position().y0 < pm.y0
            ]
            assert between == []
        assert not any(a.get_title() == "stdev wind vector" for a in figs[0].axes)
        for fig in figs[1:]:
            member_titles = {ax.get_title() for ax in fig.axes}
            assert "Generated u10" in member_titles
            assert not any(t.startswith(("stdev", "mean ")) for t in member_titles)
        for fig in figs:
            for ax in fig.axes:
                if not ax.images or ax.get_title().startswith("stdev "):
                    continue
                vn = next((v for v in names if ax.get_title().endswith(" " + v)), None)
                if vn is not None:
                    lo, hi = ax.images[0].get_clim()
                    assert (lo, hi) == scales.variable_ranges[vn]
                    values = ax.images[0].get_array()
                    assert values.min() >= lo and values.max() <= hi
        out = os.environ.get("VERNIER_VIZCAP_DIR")
        if out:
            os.makedirs(out, exist_ok=True)
            figs[0].savefig(os.path.join(out, "mean_with_stdev.png"), dpi=60)
            figs[1].savefig(os.path.join(out, "member_1.png"), dpi=60)
    finally:
        for fig in figs:
            plt.close(fig)
