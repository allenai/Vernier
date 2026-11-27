"""Focused regression tests for small fixes: the reference amp_ratio pooling, the thermo
figure's station MAE source, and the calibration paste's gamma_eff_max line."""

from __future__ import annotations

import importlib.util
import math
import pathlib

import pytest
import torch

from vernier.metrics import finalize_structure_metrics


def test_reference_amp_ratio_pools_obs_over_the_bands_the_reference_covers() -> None:
    # Two bands; the sim covers only the first and matches obs there exactly, so its amplitude
    # ratio is 1 (not sqrt(1 / 5) from dividing by the obs energy of a band it never saw).
    pre = "val/struct/u10"
    out = {
        f"{pre}/s_obs@a": 1.0,
        f"{pre}/s_obs@b": 4.0,
        f"{pre}/s_gen@a": 1.0,
        f"{pre}/s_gen@b": 4.0,
        f"{pre}/n_pairs@a": 1.0,
        f"{pre}/n_pairs@b": 1.0,
        f"{pre}/s_sim@a": 1.0,
        f"{pre}/s_hrrr@a": 0.25,
        f"{pre}/s_hrrr@b": 1.0,
    }
    finalize_structure_metrics(out)
    assert math.isclose(out[f"{pre}/amp_ratio"], 1.0)
    assert math.isclose(out[f"{pre}/amp_ratio_sim"], 1.0)
    assert math.isclose(out[f"{pre}/amp_ratio_hrrr"], 0.5)  # full coverage: unchanged
    assert f"{pre}/amp_ratio_prior" not in out


def test_thermo_block_station_mae_never_scores_against_the_wind_truth() -> None:
    # Thermo Stations without a mask (no thermo station truth to score): the thermo panels
    # must not print a "station MAE ... K" computed against the wind stations.
    pytest.importorskip("cartopy")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vernier.phys_viz import INPUT, OUTPUT, render_phys_sample

    px = 32
    g = torch.Generator().manual_seed(0)
    f = torch.randn(2, px, px, generator=g)
    mask = torch.zeros(1, px, px, dtype=torch.bool)
    mask[:, ::7, ::7] = True
    t = 280.0 + torch.randn(2, px, px, generator=g)
    truth = torch.cat([f, t])
    joint_mask = torch.cat([mask.expand_as(f), torch.zeros_like(t, dtype=torch.bool)])
    fields = {
        "HRRR_fc": (torch.cat([f[:, ::8, ::8], t[:, ::8, ::8]]), INPUT, 0),
        "Stations": ((truth, joint_mask), OUTPUT, 1),
        "Generated": (truth + 0.3, OUTPUT, 2),
    }
    fig = render_phys_sample(
        fields=fields,
        stations=(truth, joint_mask),
        terrain=None,
        aef=None,
        var_names=["u10", "v10", "t2m", "td"],
        view_extent=(-1.05e6, -1.02e6, 5.0e5, 5.3e5),
        struct_payload={},
        struct_bands=[(100.0, 400.0)],
    )
    texts = [tx.get_text() for ax in fig.axes for tx in ax.texts]
    plt.close(fig)
    assert any(s.startswith("station MAE") and s.endswith("m/s") for s in texts)  # wind still scored
    assert not any(s.startswith("station MAE") and s.endswith(" K") for s in texts)


def _calibrate_prior():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "calibrate_prior.py"
    spec = importlib.util.spec_from_file_location("calibrate_prior", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

