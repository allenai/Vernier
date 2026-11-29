"""Unit tests for the sparse-station structure-function diagnostic.

Covers ``station_structure_sums`` (per-pair second-order structure function +
correlation moments) and ``finalize_structure_metrics`` (per-band curve inputs +
the scale-aggregated per-variable headline scalars ``amp_ratio``/``corr``).
Pure-function, CPU-only, sub-second.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from vernier.metrics import finalize_structure_metrics, station_structure_sums

# 4 stations in a row (y=0, x=0..3) at 1 km spacing; one band spanning every pair.
RES_M = 1000.0
BANDS = [(500.0, 4000.0)]
TAG = "500_4000"


def _fields(u: list[float], v: list[float]) -> torch.Tensor:
    """(B=1, V=2, T=1, H=1, W=4) with channels [u10, v10]."""
    t = torch.tensor([u, v], dtype=torch.float32)  # (2, 4)
    return t.reshape(1, 2, 1, 1, 4)


def _pool(sums: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Mirror vernier.eval_metrics._combine_val_metrics: sums -> pooled means, surface n_pairs
    from the s_obs count, then finalize into curve inputs + headline scalars."""
    out = {k: num / cnt for k, (num, cnt) in sums.items() if cnt > 0}
    for k, (_num, cnt) in sums.items():
        if "/s_obs@" in k:
            out[k.replace("/s_obs@", "/n_pairs@")] = float(cnt)
    finalize_structure_metrics(out)
    return out


def _run(obs: torch.Tensor, gen: torch.Tensor, **kw: Any) -> dict[str, float]:
    mask = torch.ones_like(obs, dtype=torch.bool)
    sums = station_structure_sums(
        obs,
        mask,
        [[0], [1]],
        ["u10", "v10"],
        res_m=RES_M,
        bands=BANDS,
        gen=gen,
        **kw,
    )
    return _pool(sums)


def test_perfect_match_gives_unit_amp_and_corr() -> None:
    obs = _fields([1.0, 2.0, 4.0, 7.0], [0.0, 1.0, -1.0, 2.0])
    out = _run(obs, obs.clone())
    for v in ("u10", "v10"):
        assert math.isclose(out[f"val/struct/{v}/amp_ratio"], 1.0, rel_tol=1e-5)
        assert math.isclose(out[f"val/struct/{v}/corr"], 1.0, rel_tol=1e-5)
    assert "val/struct/wind/amp_ratio" not in out  # per-component only, no combined


def test_uniform_scaling_sets_amp_ratio_keeps_corr() -> None:
    obs = _fields([1.0, 2.0, 4.0, 7.0], [0.0, 1.0, -1.0, 2.0])
    gen = obs * 0.5  # every pair difference halved -> amplitude 0.5, pattern unchanged
    out = _run(obs, gen)
    for v in ("u10", "v10"):
        assert math.isclose(out[f"val/struct/{v}/amp_ratio"], 0.5, rel_tol=1e-5)
        assert math.isclose(out[f"val/struct/{v}/corr"], 1.0, rel_tol=1e-5)


def test_finalize_supports_ensemble_mean_namespace() -> None:
    obs = _fields([1.0, 2.0, 4.0, 7.0], [0.0, 1.0, -1.0, 2.0])
    sums = station_structure_sums(
        obs,
        torch.ones_like(obs, dtype=torch.bool),
        [[0]],
        ["u10"],
        res_m=RES_M,
        bands=BANDS,
        gen=obs.clone(),
    )
    renamed = {k.replace("val/struct/", "val_ens_mean/struct/"): v for k, v in sums.items()}
    from vernier.eval_metrics import _combine_val_metrics

    out = _combine_val_metrics(
        {},
        0,
        {
            "sums": {k: n for k, (n, c) in renamed.items()},
            "counts": {k: c for k, (n, c) in renamed.items()},
            "img": {},
        },
        1,
        False,
    )
    assert out[f"val_ens_mean/struct/u10/n_pairs@{TAG}"] == 6
    assert math.isclose(out[f"val_ens_mean/struct/u10/amp_ratio@{TAG}"], 1.0, rel_tol=1e-5)
    assert math.isclose(out[f"val_ens_mean/struct/u10/corr@{TAG}"], 1.0, rel_tol=1e-5)
    assert math.isclose(out["val_ens_mean/struct/u10/corr"], 1.0, rel_tol=1e-5)
    assert math.isclose(out["val_ens_mean/struct/u10/amp_ratio"], 1.0, rel_tol=1e-5)


def test_oversmoothed_gen_collapses_amp_ratio() -> None:
    obs = _fields([1.0, 2.0, 4.0, 7.0], [0.0, 1.0, -1.0, 2.0])
    gen = torch.zeros_like(obs)  # constant field -> no inter-station gradient
    out = _run(obs, gen)
    for v in ("u10", "v10"):
        assert out[f"val/struct/{v}/amp_ratio"] < 1e-4


def test_amp_ratio_is_per_component() -> None:
    # u10 matched exactly, v10 zeroed: the two components' amp_ratios are independent.
    obs = _fields([1.0, 2.0, 4.0, 7.0], [0.0, 1.0, -1.0, 2.0])
    gen = obs.clone()
    gen[:, 1] = 0.0  # zero the v channel
    out = _run(obs, gen)
    assert math.isclose(out["val/struct/u10/amp_ratio"], 1.0, rel_tol=1e-5)
    assert out["val/struct/v10/amp_ratio"] < 1e-4


def test_baselines_get_headline_corr_and_amp_scalars() -> None:
    # hrrr/sim baselines feed the figures per band and also get the same two headline
    # scalars as the model — corr_<ref> and amp_ratio_<ref> — so the model's pattern
    # and amplitude read against the forecast it corrects.
    obs = _fields([1.0, 2.0, 4.0, 7.0], [0.0, 1.0, -1.0, 2.0])
    gen = obs.clone()
    hrrr = obs * 0.3  # correlated baseline at 0.3x the amplitude
    sim = obs.clone()
    out = _run(obs, gen, hrrr=hrrr, sim=sim, sim_channels=[0, 1])
    for v in ("u10", "v10"):
        # per-band curve inputs still present (figures consume these)
        assert math.isclose(out[f"val/struct/{v}/corr_hrrr@{TAG}"], 1.0, rel_tol=1e-5)
        assert math.isclose(out[f"val/struct/{v}/corr_sim@{TAG}"], 1.0, rel_tol=1e-5)
        # and the aggregate baseline scalars are logged
        assert math.isclose(out[f"val/struct/{v}/corr_hrrr"], 1.0, rel_tol=1e-5)
        assert math.isclose(out[f"val/struct/{v}/amp_ratio_hrrr"], 0.3, rel_tol=1e-5)
        assert math.isclose(out[f"val/struct/{v}/corr_sim"], 1.0, rel_tol=1e-5)
        assert math.isclose(out[f"val/struct/{v}/amp_ratio_sim"], 1.0, rel_tol=1e-5)
        assert f"val/struct/{v}/amp_ratio_prior" not in out  # no prior field passed
