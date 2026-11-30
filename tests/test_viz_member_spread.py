"""Reuse the reference FGN mean/stdev layout for physical CorrDiff ensembles."""

import numpy as np
import pytest
import torch

from vernier.phys_viz import derived_sample_fields, phys_sample_color_scales
from vernier.val_viz import VIZ_MAX_MEMBERS, _prepend_viz_mean, _viz_draw_count, _viz_member_stdev


@pytest.mark.parametrize(("total", "drawn"), [(1, 1), (2, 2), (5, 5), (9, 9), (17, 9), (65, 9)])
def test_draw_count_caps_members_after_the_mean(total, drawn):
    assert VIZ_MAX_MEMBERS == 8
    assert _viz_draw_count(total) == drawn


def test_member_spread_uses_all_physical_members_and_sample_variance():
    members = [torch.full((4, 8, 8), float(i)) for i in range(64)]
    spread = _viz_member_stdev(members)
    torch.testing.assert_close(spread, torch.stack(members).std(dim=0, correction=1))
    assert _viz_member_stdev([]) is None
    assert _viz_member_stdev(members[:1]) is None


@pytest.mark.parametrize("variables", [["t2m", "td", "u10", "v10"], ["u10", "v10", "t2m", "td"]])
def test_mean_stdev_row_is_below_mean_with_member_speed_semantics(monkeypatch, tmp_path, variables):
    pytest.importorskip("cartopy")
    import matplotlib.pyplot as plt

    import vernier.phys_viz as viz

    values = [dict(t2m=280.0, td=275.0, u10=3.0, v10=4.0), dict(t2m=284.0, td=277.0, u10=-3.0, v10=-4.0)]
    members = [torch.tensor([member[v] for v in variables])[:, None, None].expand(4, 8, 8) for member in values]
    fields, names = derived_sample_fields(
        [{"Generated": (member, 1, 2)} for member in _prepend_viz_mean(members)], variables
    )
    spread = _viz_member_stdev([field["Generated"][0] for field in fields[1:]])
    assert spread is not None
    speed_index = names.index("wind_speed")
    # Opposing winds have identical member speeds, hence zero speed spread, while
    # the mean-vector speed is zero and both component spreads are positive.
    assert spread[speed_index].count_nonzero() == 0
    assert fields[0]["Generated"][0][speed_index].count_nonzero() == 0
    assert (spread[names.index("u10")] > 0).all()
    assert (spread[names.index("v10")] > 0).all()
    torch.testing.assert_close(spread[names.index("t2m")], torch.full((8, 8), 4 / 2**0.5))
    scales = phys_sample_color_scales(fields=fields[0], terrain=None, var_names=names)
    monkeypatch.setattr(viz, "add_boundaries", lambda ax: None)
    figures = []
    try:
        for index, field in enumerate(fields):
            figures.append(
                viz.render_phys_sample(
                    fields=field,
                    var_names=names,
                    terrain=None,
                    aef=None,
                    color_scales=scales,
                    view_extent=(-1.05e6, -1.02e6, 5e5, 5.3e5),
                    ensemble_spread=spread if index == 0 else None,
                )
            )
        mean_figure = figures[0]
        for variable in names:
            mean_axis = next(ax for ax in mean_figure.axes if ax.get_title() == f"mean {variable}")
            spread_axis = next(ax for ax in mean_figure.axes if ax.get_title() == f"stdev {variable}")
            np.testing.assert_allclose(spread_axis.images[0].get_array(), spread[names.index(variable)].numpy())
            assert spread_axis.images[0].get_clim()[0] == 0.0
            assert spread_axis.images[0].get_cmap().name == "magma"
            mean_pos, spread_pos = mean_axis.get_position(), spread_axis.get_position()
            assert mean_pos.x0 == pytest.approx(spread_pos.x0)
            assert spread_pos.y1 < mean_pos.y0
            assert not any(
                abs(ax.get_position().x0 - mean_pos.x0) < 1e-6 and spread_pos.y1 < ax.get_position().y0 < mean_pos.y0
                for ax in mean_figure.axes
            )
            unit = "K" if variable in ("t2m", "td") else "m/s"
            assert any(text.get_text().endswith(unit) for text in spread_axis.texts)
        assert not any(ax.get_title() == "stdev wind vector" for ax in mean_figure.axes)
        for member_figure in figures[1:]:
            assert any(ax.get_title() == "Generated u10" for ax in member_figure.axes)
            assert not any(ax.get_title().startswith(("stdev", "mean ")) for ax in member_figure.axes)
        mean_figure.savefig(tmp_path / "mean_with_stdev.png", dpi=30)
    finally:
        for figure in figures:
            plt.close(figure)
