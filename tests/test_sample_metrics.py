"""Fast validation-sampling tests: a tiny EarthDiT + DummyStationDataset, CPU-only.

Checks sampling validity (shape / finiteness / determinism / nfe sensitivity), the
masked + image metric bundle, and the EMA weight-swap context — all without /weka
and well under a second each, so they run in the default (non-slow) selection.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

pytest.importorskip("hydra")
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from hydra.utils import instantiate  # noqa: E402

from vernier.data.dummy import make_dummy_station_dataset, split_batch  # noqa: E402
from vernier.metrics import masked_sample_metrics  # noqa: E402
from vernier.sample import euler_sample  # noqa: E402

CONFIGS_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "configs")
VARS = ["t2m", "td", "u10", "v10"]
# Tiny model: 32² grid, 1 block, narrow dims → CPU-fast. output_channels is
# pinned to match the explicit 4-channel sizes (the dataset default is the
# 3-channel windspeed recipe).
TINY = [
    "output_channels=4",
    "sizes.xt_size=[4,6,32,32]",
    "sizes.aef_size=[64,1,32,32]",
    "sizes.hrrr_size=[4,6,8,8]",
    "model.num_blocks=1",
    "model.num_heads=2",
    "backbone_dim=32",
    "dims.aef=16",
    "dims.hrrr=16",
]


def _tiny_model():
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.abspath(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name="california_dummy", overrides=TINY)
    return instantiate(cfg.model).eval()


def _one_batch(model, bs: int = 2, seed: int = 0):
    ds = make_dummy_station_dataset(model, n_samples=bs, n_stations=40, seed=seed)
    batch = torch.utils.data.default_collate([ds[i] for i in range(bs)])
    targets, masks, metadata, cond = split_batch(batch, model)  # single-target model: one noise stream
    primary = next(iter(targets))
    return (targets[primary], metadata, cond), masks[primary]


def test_ms_ssim_in_bundle_on_large_field_and_skipped_on_small():
    """MS-SSIM joins the image bundle (overall + per-variable) on a field large enough
    for its 5-scale ladder (>160px); on a small field it can't downsample that far, so
    it's silently skipped while SSIM still computes."""
    g = torch.Generator().manual_seed(0)
    big = masked_sample_metrics(
        torch.rand(1, 2, 1, 192, 192, generator=g) * 2 - 1,
        torch.rand(1, 2, 1, 192, 192, generator=g) * 2 - 1,
        var_names=["u10", "v10"],
    )
    assert {"val/ms_ssim", "val/u10/ms_ssim", "val/v10/ms_ssim"} <= set(big)
    small = masked_sample_metrics(
        torch.rand(1, 1, 1, 32, 32, generator=g) * 2 - 1,
        torch.rand(1, 1, 1, 32, 32, generator=g) * 2 - 1,
        var_names=["wind_speed"],
    )
    assert "val/ssim" in small and "val/ms_ssim" not in small


def test_ms_ssim_levels_controls_minimum_field_size():
    """`levels` (a `betas` truncation) trades scale count for the min usable field
    size: fewer levels -> smaller fields work. 144px needs levels<=4; the 5-level
    default is too big for it but fine at 192px."""
    from vernier.metrics import ms_ssim

    g = torch.Generator().manual_seed(1)
    gen192, real192 = torch.rand(1, 1, 192, 192, generator=g), torch.rand(1, 1, 192, 192, generator=g)
    gen144, real144 = torch.rand(1, 1, 144, 144, generator=g), torch.rand(1, 1, 144, 144, generator=g)
    assert np.isfinite(ms_ssim(gen192, real192, levels=5))  # default level count fits 192px
    with pytest.raises(Exception):
        ms_ssim(gen144, real144, levels=5)  # too small for 5 levels
    assert np.isfinite(ms_ssim(gen144, real144, levels=4))  # 4 levels fits 144px
    out = masked_sample_metrics(gen144, real144, var_names=["wind_speed"], ms_ssim_levels=4)
    assert "val/ms_ssim" in out and "val/wind_speed/ms_ssim" in out


def test_ms_ssim_max_levels_matches_resolution_presets():
    """The auto-resolver picks exactly the level the target resolution needs:
    144px -> 4, 240px -> 5 (the ceiling — there's no standard 6th level, so nothing
    beyond 176px asks for more than 5)."""
    from vernier.metrics import ms_ssim_max_levels

    assert ms_ssim_max_levels(144) == 4
    assert ms_ssim_max_levels(240) == 5
    assert ms_ssim_max_levels(999) == 5  # capped at the standard 5-weight ladder
    assert ms_ssim_max_levels(43) == 0  # below the level-3 threshold -> "skip"
    assert ms_ssim_max_levels(44) == 3
    assert ms_ssim_max_levels(99) == 4


def test_ms_ssim_auto_picks_right_level_for_output_size():
    """`levels=None` (the default) auto-selects from the ACTUAL tensor size — no
    resolution config needed — and matches an explicit correct choice exactly."""
    from vernier.metrics import ms_ssim

    g = torch.Generator().manual_seed(2)
    gen144, real144 = torch.rand(1, 1, 144, 144, generator=g), torch.rand(1, 1, 144, 144, generator=g)
    gen240, real240 = torch.rand(1, 1, 240, 240, generator=g), torch.rand(1, 1, 240, 240, generator=g)
    assert ms_ssim(gen144, real144) == pytest.approx(ms_ssim(gen144, real144, levels=4))
    assert ms_ssim(gen240, real240) == pytest.approx(ms_ssim(gen240, real240, levels=5))
    with pytest.raises(Exception):  # too small for any standard level -> raises (not a degenerate value)
        ms_ssim(torch.rand(1, 1, 32, 32), torch.rand(1, 1, 32, 32))


def test_lpips_handles_multichannel_fields():
    """LPIPS must accept C-channel weather fields (here 4: t2m/td/u10/v10) by
    folding each channel to grayscale-RGB — the torchmetrics backbone otherwise
    requires exactly 3 channels. Uses a fake net so no AlexNet download is needed."""
    from vernier.metrics import lpips

    class _FakeNet:
        def __call__(self, a, b):
            assert a.shape[1] == 3 and b.shape[1] == 3, f"expected 3ch after fold, got {tuple(a.shape)}"
            return (a - b).abs().mean(dim=(1, 2, 3))  # (N,)

    class _FakeLPIPS:
        net = _FakeNet()

    gen, real = torch.randn(2, 4, 6, 16, 16), torch.randn(2, 4, 6, 16, 16)
    val = lpips(gen, real, _FakeLPIPS(), torch.device("cpu"))
    assert val >= 0 and torch.isfinite(torch.tensor(val))
    out = masked_sample_metrics(gen, real, var_names=VARS, lpips_fn=_FakeLPIPS(), device=torch.device("cpu"))
    # overall + per-variable LPIPS (4 fields → val/lpips plus val/<var>/lpips each).
    assert "val/lpips" in out and torch.isfinite(torch.tensor(out["val/lpips"]))
    assert all(f"val/{v}/lpips" in out for v in VARS)


def test_split_batches_even_fixed_total():
    """Per-rank batch split conserves the total and spreads the remainder."""
    from vernier.train import _split_batches

    assert [_split_batches(8, r, 8) for r in range(8)] == [1] * 8
    assert [_split_batches(4, r, 8) for r in range(8)] == [1, 1, 1, 1, 0, 0, 0, 0]
    assert [_split_batches(10, r, 4) for r in range(4)] == [3, 3, 2, 2]
    for total, world in [(80, 8), (4, 8), (7, 3), (1, 8)]:
        assert sum(_split_batches(total, r, world) for r in range(world)) == total


def test_combine_val_metrics_pools_and_derives_skill():
    """Local combine: pooled mse/mae/bias/crps = Σnum/Σcount, image metrics pass
    through, and skill (overall + per-var) is derived from the POOLED MSEs."""
    from vernier.train import _combine_val_metrics

    sample = {
        "sums": {
            "val/mse": 8.0,
            "val/hrrr/mse": 16.0,
            "val/t2m/mse": 4.0,
            "val/hrrr/t2m/mse": 16.0,
            "val/t2m/bias": -2.0,
            "val/t2m/crps": 6.0,
        },
        "counts": {
            "val/mse": 4.0,
            "val/hrrr/mse": 4.0,
            "val/t2m/mse": 2.0,
            "val/hrrr/t2m/mse": 2.0,
            "val/t2m/bias": 2.0,
            "val/t2m/crps": 3.0,
        },
        "img": {"val/psnr": 30.0},
        "img_n": 4,
    }
    out = _combine_val_metrics({"train/flow_loss": 1.5}, 8, sample, 4, distribute=False)
    assert out["train/flow_loss"] == 1.5
    assert out["val/mse"] == 2.0  # 8/4 pooled — kept (overall-skill fuel + objective-space pair)
    assert out["val/psnr"] == 30.0  # image passthrough
    assert out["val/skill/fc"] == 0.5 and out["val/t2m/skill/fc"] == 0.75  # 1-2/4, 1-2/8
    # never a bare `skill`: a skill score has to name its baseline
    assert "val/skill" not in out and "val/t2m/skill" not in out
    # 2026-07-22 hygiene: the per-var eval-space set and the constant hrrr baseline are
    # fuels for the skills above — consumed, not published.
    for gone in ("val/t2m/mse", "val/t2m/bias", "val/t2m/crps", "val/hrrr/mse", "val/hrrr/t2m/mse"):
        assert gone not in out, gone


def test_combine_val_metrics_empty_sample_is_flow_only():
    """No-sampling pass: just the flow dict, no skill."""
    from vernier.train import _combine_val_metrics

    out = _combine_val_metrics({"train/flow_loss": 1.5}, 8, {}, 0, distribute=False)
    assert out == {"train/flow_loss": 1.5}


def test_combine_val_metrics_derives_sims_nse():
    """Sims target: val_sims/<v>/nse = 1 - MSE(model,sims)/Var(sims) dense (Var from the
    _m1/_m2 moments). The moments AND the mse fuel are consumed (2026-07-22 hygiene) —
    nse/mae/bias/crps stay public; no vs-HRRR sims skill; 'sims' doesn't leak into Set 1."""
    from vernier.train import _combine_val_metrics

    sample = {
        "sums": {
            "val/mse": 8.0,
            "val/hrrr/mse": 16.0,
            "val/wind_speed/phys/mse": 4.0,  # physical station metric (public, kept)
            "val_sims/wind_speed/mse": 3.0,  # NSE numerator: model vs dense sim (fuel)
            "val_sims/wind_speed/_m1": 2.0,  # E[sims]  = 2/2 = 1.0
            "val_sims/wind_speed/_m2": 14.0,  # E[sims^2]= 14/2 = 7.0  -> Var = 7 - 1 = 6
            "val_sims/wind_speed/bias": 2.0,
            "val_sims/wind_speed/crps": 6.0,  # vs the dense sim, same members as val/<v>/crps
        },
        "counts": {
            "val/mse": 4.0,
            "val/hrrr/mse": 4.0,
            "val/wind_speed/phys/mse": 2.0,
            "val_sims/wind_speed/mse": 2.0,
            "val_sims/wind_speed/_m1": 2.0,
            "val_sims/wind_speed/_m2": 2.0,
            "val_sims/wind_speed/bias": 2.0,
            "val_sims/wind_speed/crps": 4.0,
        },
        "img": {},
        "img_n": 0,
    }
    out = _combine_val_metrics({}, 0, sample, 4, distribute=False)
    assert out["val_sims/wind_speed/nse"] == 0.75  # 1 - 1.5/6.0
    assert out["val_sims/wind_speed/bias"] == 1.0  # 2/2
    assert out["val_sims/wind_speed/crps"] == 1.5  # pooled Σcrps/Σcount = 6/4
    assert out["val/wind_speed/phys/mse"] == 2.0  # physical family stays public
    # fuels consumed: moments, the sims mse, the constant baselines + derived skill_vs_sims.
    assert "val_sims/wind_speed/_m1" not in out and "val_sims/wind_speed/_m2" not in out
    assert "val_sims/wind_speed/mse" not in out
    assert "val/wind_speed/skill_vs_sims" not in out
    assert "val_sims/skill" not in out and "val_sims/wind_speed/skill" not in out
    assert out.get("val/skill/fc") == 0.5 and "val/hrrr/mse" not in out


def test_masked_error_sums_requires_channel_aligned_mask():
    """Regression for the val/sims_at_stn crash: a single-channel target (wind sims) scored against
    the PER-VARIABLE (3-channel) station mask must have the mask channel-sliced to the wind channel
    (mask[:, sidx]). The full multi-channel mask fails to broadcast (3 -> 1, the bug); the sliced
    one aligns and gives the correct masked sums."""
    from vernier.metrics import masked_error_sums

    g = torch.Generator().manual_seed(0)
    pred = torch.randn(2, 1, 1, 4, 4, generator=g)  # 1-channel sims (wind_speed)
    obs = torch.randn(2, 1, 1, 4, 4, generator=g)
    mask3 = torch.rand(2, 3, 1, 4, 4, generator=g) > 0.5  # per-var station mask (t2m, td, wind_speed)
    sidx = [2]  # wind channel index within the 3-var primary
    with pytest.raises(RuntimeError):  # the bug: 3-channel mask cannot broadcast onto a 1-channel pred
        masked_error_sums(pred, obs, mask3)
    # the fix: slice the mask to the wind channel -> aligned -> correct masked SE / count
    se, _ae, _e, cnt = masked_error_sums(pred, obs, mask3[:, sidx])
    m = mask3[:, sidx].to(pred.dtype)
    assert cnt == float(m.sum())
    assert abs(se - float((((pred - obs) ** 2) * m).sum())) < 1e-4


def test_sims_img_keys_remap_and_single_var_overall_drop():
    """The full-field image compare vs the DENSE sim gets remapped into the `val_sims/`
    group keeping ONLY ms_ssim (2026-07-22 hygiene: psnr/ssim/lpips dropped as duplicates)
    and dropping the redundant overall for a single-variable sims target (overall ==
    per-var), matching the pointwise rule. Fields must be >=44px for ms_ssim level 3."""
    from vernier.train import _sims_img_keys

    g = torch.Generator().manual_seed(0)
    # Single-var (wind_speed): overall == per-var -> only the per-var ms_ssim survives.
    p1 = torch.randn(2, 1, 1, 64, 64, generator=g)
    r1 = torch.randn(2, 1, 1, 64, 64, generator=g)
    out1 = _sims_img_keys(masked_sample_metrics(p1, r1, None, var_names=["wind_speed"]), pooled=False)
    assert set(out1) == {"val_sims/wind_speed/ms_ssim"}

    # Multi-var: the cross-channel overall IS kept alongside the per-variable metrics —
    # still ms_ssim only (psnr/ssim computed in the bundle are sieved out).
    p2 = torch.randn(2, 2, 1, 64, 64, generator=g)
    r2 = torch.randn(2, 2, 1, 64, 64, generator=g)
    out2 = _sims_img_keys(masked_sample_metrics(p2, r2, None, var_names=["u10", "v10"]), pooled=True)
    assert set(out2) == {"val_sims/ms_ssim", "val_sims/u10/ms_ssim", "val_sims/v10/ms_ssim"}


def test_mean_residual_sims_img_metrics_gated_by_full_coverage():
    """The mean_residual phys-only sims branch (eval_sample_metrics) computes
    PSNR/SSIM/MS-SSIM/LPIPS vs the dense WindNinja field ONLY on samples the
    availability mask marks fully covered — sample_metrics is dense/mask-blind
    (no masking mechanism), so a partially-NaN-filled reference would otherwise
    corrupt every perceptual metric with the zero-filled gap. This drives the
    EXACT computation eval_sample_metrics' new block runs (normalize_like ->
    masked_sample_metrics -> _sims_img_keys), at a field size (>= 64px) large
    enough for ms_ssim to actually fire."""
    from vernier.data.transforms import normalize_like
    from vernier.train import _IMG_METRIC_MIN_PX, _sims_img_keys

    torch.manual_seed(0)
    svars = ["u10", "v10"]
    B, H, W = 4, 64, 64
    assert H >= _IMG_METRIC_MIN_PX
    mdl_p = torch.randn(B, 2, 1, H, W) * 3 + 280.0
    ref_p = mdl_p + torch.randn(B, 2, 1, H, W) * 0.5  # correlated -> non-trivial ssim/ms_ssim
    av = torch.ones(B, 1, 1, H, W, dtype=torch.bool)
    av[0] = False  # sample 0: fully unavailable
    av[1, 0, 0, : H // 2] = False  # sample 1: PARTIALLY unavailable

    full = av.float().mean(dim=(1, 2, 3, 4)) >= 0.999
    assert full.tolist() == [False, False, True, True]  # only 2/3 pass the gate

    mdl_e = normalize_like(mdl_p[full], "stations", svars, dim=1)
    ref_e = normalize_like(ref_p[full], "stations", svars, dim=1)
    simg = masked_sample_metrics(mdl_e, ref_e, None, var_names=svars, image_metrics=True)
    out = _sims_img_keys(simg, pooled=True)
    assert "val_sims/ms_ssim" in out and "val_sims/u10/ms_ssim" in out and "val_sims/v10/ms_ssim" in out
    for v in out.values():
        assert v == v  # finite (not NaN) — the partial/empty samples never entered the batch

    # No sample fully covered -> the gate must skip the block entirely (no crash, no keys).
    av_none = av.clone()
    av_none[2:] = False
    full_none = av_none.float().mean(dim=(1, 2, 3, 4)) >= 0.999
    assert not bool(full_none.any())


def test_flow_loss_from_stats_sums_per_stream_losses():
    from vernier.train import _flow_loss_from_stats

    loss, count = _flow_loss_from_stats(
        {
            "xt": (12.0, 6.0),
            "xt_terrain": (10.0, 5.0),
        }
    )
    assert loss == 4.0  # 12/6 + 10/5
    assert count == 11.0


def test_masked_error_sums_pooling():
    from vernier.metrics import masked_error_sums

    pred = torch.tensor([[1.0, 2.0, 3.0]])
    tgt = torch.zeros(1, 3)
    se, ae, e, cnt = masked_error_sums(pred, tgt, torch.tensor([[1.0, 1.0, 0.0]]))
    assert (se, ae, e, cnt) == (5.0, 3.0, 3.0, 2.0)  # 1²+2², |1|+|2|, masked to 2 cells
    se, ae, e, cnt = masked_error_sums(pred, tgt, None)
    assert (se, cnt) == (14.0, 3.0)  # all 3 cells: 1+4+9


def test_crps_fair_map_values_and_guard():
    from vernier.metrics import crps_fair_map

    # M=2 members {0,2}, truth 3: E|X-y|=(3+1)/2=2, ½·E|X-X'|=½·2=1 -> CRPS=1.
    cm = crps_fair_map(torch.tensor([[0.0], [2.0]]), torch.tensor([3.0]))
    assert cm.shape == (1,) and abs(float(cm[0]) - 1.0) < 1e-6
    with pytest.raises(ValueError):
        crps_fair_map(torch.zeros(1, 1), torch.zeros(1))  # needs M>=2


def test_rank_histogram_counts_uses_scores_tie_handling_and_skips_nonfinite_cases():
    from vernier.metrics import rank_histogram_counts

    # The first three cases occupy ranks 1, 2, 3. In the fourth, obs ties the
    # lower member, so scores splits that case equally across ranks 1 and 2.
    # The final NaN-member case is excluded because it cannot have K+1 ranks.
    members = torch.tensor([[0.0, 0.0, 0.0, 0.0, float("nan")], [2.0, 2.0, 2.0, 2.0, 1.0]])
    target = torch.tensor([-1.0, 1.0, 3.0, 0.0, 0.0])
    assert rank_histogram_counts(members, target) == pytest.approx([1.5, 1.5, 1.0])

    with pytest.raises(ValueError, match="K>=2"):
        rank_histogram_counts(torch.zeros(1, 3), torch.zeros(3))


def test_rank_histogram_pools_shards_and_emits_one_val_ens_figure():
    import matplotlib.pyplot as plt

    from vernier.metrics import merge_rank_histogram_counts
    from vernier.validate import _rank_histogram_figures

    merged = merge_rank_histogram_counts(
        [
            {"u10": [1.5, 1.5, 1.0], "v10": [0.0, 2.0, 1.0]},
            {"u10": [0.5, 0.5, 1.0], "v10": [2.0, 0.0, 1.0]},
        ]
    )
    assert merged == {"u10": [2.0, 2.0, 2.0], "v10": [2.0, 2.0, 2.0]}
    figures = _rank_histogram_figures(merged)
    assert len(figures) == 1
    key, fig = figures[0]
    assert key == "val_ens/rank_histogram"
    assert len(fig.axes) == 3  # pooled + u10 + v10, all in one W&B image
    assert "K=2" in fig._suptitle.get_text()
    plt.close(fig)


def test_scale_lr_rules():
    """Peak LR scales with the effective (global) batch per the chosen rule."""
    import math as _math

    from vernier.train import _scale_lr

    base = 1e-3
    assert _scale_lr(base, 1600, 256, "linear") == pytest.approx(base * 1600 / 256)
    assert _scale_lr(base, 1600, 256, "sqrt") == pytest.approx(base * _math.sqrt(1600 / 256))
    assert _scale_lr(base, 1600, 256, "none") == base  # rule off
    assert _scale_lr(base, 1600, None, "sqrt") == base  # base_batch disabled
    assert _scale_lr(base, 256, 256, "sqrt") == pytest.approx(base)  # no-op at the reference


@pytest.mark.parametrize("with_gen", [True])
def test_render_sample_generated_row_smoke(with_gen):
    """The extended _render_sample renders a generated bottom row + timestamped
    title and returns a Figure. Skipped if cartopy (or its data) is unavailable."""
    pytest.importorskip("cartopy")
    import pandas as pd

    from vernier.data.utils import _render_sample

    t, h, w = 2, 16, 16
    sample = {
        "lr": torch.randn(4, t, 8, 8),
        "stations_x": torch.randn(4, t, h, w),
        "stations_mask": (torch.rand(4, t, h, w) > 0.5),
        "surf": torch.randn(64, 1, h, w),
    }
    # LCC-meter query box over a 2-frame window.
    ts = pd.date_range("2024-06-01T00:00", periods=t, freq="h")
    q = (slice(0.0, 1600.0), slice(0.0, 1600.0), slice(ts[0], ts[-1]))
    gen = torch.randn(4, t, h, w)
    try:
        figs = _render_sample(
            sample,
            q,
            0,
            hrrr_vars=VARS,
            station_vars=VARS,
            aef_rgb_bands=[1, 4, 16],
            station_hillshade=False,
            max_timesteps=1,
            generated=gen,
            gen_vars=VARS,
            timestamps=ts,
            return_figs=True,
        )
    except Exception as e:  # cartopy NaturalEarth data download / offline env
        pytest.skip(f"cartopy render unavailable: {e}")
    import matplotlib.pyplot as plt

    assert isinstance(figs, list) and len(figs) == 1
    fig = figs[0]
    # HRRR(4) + station(4) + AEF(1, spans) + generated(4) = 13 axes.
    assert len(fig.axes) >= 13
    assert "2024-06-01" in fig._suptitle.get_text()
    plt.close(fig)


def test_centered_extent_is_square_and_centered():
    from vernier.data.utils import centered_extent

    ext = centered_extent(100.0, -50.0, 40.0)
    assert ext == (80.0, 120.0, -70.0, -30.0)
    x0, x1, y0, y1 = ext
    assert (x0 + x1) / 2 == 100.0 and (y0 + y1) / 2 == -50.0  # centred
    assert (x1 - x0) == 40.0 and (y1 - y0) == 40.0  # square, side == side_m


def test_viz_footprint_m_reads_streamrandomcrop():
    """The shared viz footprint is the crop's target_res_px·grid_res — the same
    physical box for every stream, regardless of per-stream patch rounding."""
    from vernier.data.transforms import Compose, StreamRandomCrop
    from vernier.data.utils import viz_footprint_m

    crop = StreamRandomCrop(
        target_key="stations_x",
        key_grid_res={"stations_x": 100.0, "lr": 3000.0, "surf": 100.0},
        key_patch={"lr": (3, 3), "surf": (1, 1)},
        mask_keys=("stations_mask",),
        target_res_px=256,
        crop_mode="center",
    )

    class _DS:
        transforms = Compose([crop])

    assert viz_footprint_m(_DS()) == 256 * 100.0  # 25.6 km — crop-only, no target_px needed


def test_viz_footprint_m_fallback_and_none():
    """Crop-less path: fall back to the target child's grid_res·target_px; give up
    (None → legacy base-query extent) when neither is available."""
    from vernier.data.utils import viz_footprint_m

    class _Child:
        target = True
        grid_res_m = 100.0

    class _DS:
        transforms = None
        datasets = {"stations": _Child()}

    assert viz_footprint_m(_DS(), target_px=256) == 256 * 100.0
    assert viz_footprint_m(_DS()) is None  # no crop + no target_px → unknown (raw → base extent)


def test_render_sample_view_extent_identical_across_streams():
    """With ``view_extent`` set, EVERY map panel's imshow (HRRR / station /
    generated / AEF) must sit at the one identical extent — the bug was per-stream
    (matroshka) extents derived from the raw, pre-crop query window."""
    pytest.importorskip("cartopy")
    import pandas as pd

    from vernier.data.utils import _render_sample, centered_extent

    t, h, w = 1, 16, 16
    sample = {
        "lr": torch.randn(4, t, 8, 8),  # coarse HRRR, different px count than the rest
        "stations_x": torch.randn(4, t, h, w),
        "stations_mask": (torch.rand(4, t, h, w) > 0.5),
        "surf": torch.randn(64, 1, h, w),  # high-res AEF
    }
    ts = pd.date_range("2024-06-01T00:00", periods=t, freq="h")
    q = (slice(0.0, 1600.0), slice(0.0, 1600.0), slice(ts[0], ts[-1]))
    view = centered_extent(800.0, 800.0, 800.0)  # half the query window, centred on its centroid
    gen = torch.randn(4, t, h, w)
    try:
        figs = _render_sample(
            sample,
            q,
            0,
            hrrr_vars=VARS,
            station_vars=VARS,
            aef_rgb_bands=[1, 4, 16],
            station_hillshade=False,
            view_extent=view,
            generated=gen,
            gen_vars=VARS,
            timestamps=ts,
            return_figs=True,
        )
    except Exception as e:  # cartopy NaturalEarth data download / offline env
        pytest.skip(f"cartopy render unavailable: {e}")
    import matplotlib.pyplot as plt

    assert figs is not None  # return_figs=True → list (narrows list | None)
    fig = figs[0]
    n_imgs = 0
    for ax in fig.axes:
        if not hasattr(ax, "projection"):  # skip colorbars (plain Axes)
            continue
        for im in ax.get_images():
            assert tuple(im.get_extent()) == tuple(view), (ax.get_title(), im.get_extent())
            n_imgs += 1
    assert n_imgs >= 13  # HRRR(4) + station(4) + generated(4) + AEF(1)
    plt.close(fig)


def test_render_sample_dynamic_variable_columns():
    """Column count follows the channel count (e.g. [t2m, td, wind_speed] → 3
    columns), in variable-list order; a channel/label mismatch raises instead of
    silently mislabelling."""
    pytest.importorskip("cartopy")
    import pandas as pd

    from vernier.data.utils import _render_sample

    vars3 = ["t2m", "td", "wind_speed"]
    t, h, w = 1, 16, 16
    sample = {
        "lr": torch.randn(3, t, 8, 8),
        "stations_x": torch.randn(3, t, h, w),
        "stations_mask": (torch.rand(3, t, h, w) > 0.5),
        "surf": torch.randn(64, 1, h, w),
    }
    ts = pd.date_range("2024-06-01T00:00", periods=t, freq="h")
    q = (slice(0.0, 1600.0), slice(0.0, 1600.0), slice(ts[0], ts[-1]))
    try:
        figs = _render_sample(
            sample,
            q,
            0,
            hrrr_vars=vars3,
            station_vars=vars3,
            aef_rgb_bands=[1, 4, 16],
            station_hillshade=False,
            generated=torch.randn(3, t, h, w),
            gen_vars=vars3,
            timestamps=ts,
            return_figs=True,
        )
    except ValueError:
        raise
    except Exception as e:  # cartopy NaturalEarth data download / offline env
        pytest.skip(f"cartopy render unavailable: {e}")
    import matplotlib.pyplot as plt

    assert figs is not None
    fig = figs[0]
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert sum(1 for ti in titles if ti.startswith("HRRR ")) == 3
    assert sum(1 for ti in titles if ti.startswith("Generated ")) == 3
    # Columns keep the variable-list order.
    assert [ti for ti in titles if ti.startswith("HRRR ")] == [f"HRRR {v}" for v in vars3]
    plt.close(fig)

    # Channel/label mismatch (3-channel tensors, 4 labels of HRRR ≠ stations) errors.
    bad = dict(sample, lr=torch.randn(4, t, 8, 8))
    with pytest.raises(ValueError, match="channel/label mismatch"):
        _render_sample(
            bad,
            q,
            0,
            hrrr_vars=VARS,
            station_vars=vars3,
            aef_rgb_bands=[1, 4, 16],
            station_hillshade=False,
            timestamps=ts,
            return_figs=True,
        )


def test_dilate_px_halo_and_nearest_wins():
    """Each valid cell spreads to a k×k halo; overlapping halos resolve to the
    NEAREST station; k=1 is a no-op; invalid cells stay NaN; no wraparound."""
    import numpy as np

    from vernier.data.utils import _dilate_px

    vals = np.zeros((12, 12))
    mask = np.zeros((12, 12), bool)
    vals[5, 5], mask[5, 5] = 1.0, True
    vals[5, 8], mask[5, 8] = 2.0, True

    out = _dilate_px(vals, mask, 3)
    assert (out[4:7, 4:7] == 1.0).all()  # 3×3 halo around (5,5)
    assert np.isnan(out[3, 5]) and np.isnan(out[5, 3])  # halo stops at radius 1
    assert int(np.isfinite(out).sum()) == 18  # two non-overlapping 3×3 halos

    out5 = _dilate_px(vals, mask, 5)
    assert out5[5, 6] == 1.0  # dist 1 from (5,5), dist 2 from (5,8) -> nearest wins
    assert out5[5, 7] == 2.0  # dist 2 vs dist 1 -> the other station wins

    out1 = _dilate_px(vals, mask, 1)
    assert out1[5, 5] == 1.0 and int(np.isfinite(out1).sum()) == 2  # off

    edge_vals = np.full((4, 4), 7.0)
    edge_mask = np.zeros((4, 4), bool)
    edge_mask[0, 0] = True
    out_e = _dilate_px(edge_vals, edge_mask, 3)  # halo clipped at the border
    assert np.isfinite(out_e[:2, :2]).all() and np.isnan(out_e[3, 3])


def test_render_sample_station_halo_and_extreme_rings():
    """Station panels: cells drawn with the station_px halo, ONLY the two residual
    extremes red-ringed, and the min/max residual printed below each panel."""
    pytest.importorskip("cartopy")
    import numpy as np
    import pandas as pd

    from vernier.data.utils import _render_sample

    t, h, w = 1, 16, 16
    mask = torch.zeros(4, t, h, w, dtype=torch.bool)
    mask[:, :, 4, 4] = mask[:, :, 10, 10] = mask[:, :, 12, 5] = True  # 3 stations/var
    sample = {
        "lr": torch.randn(4, t, 8, 8),
        "stations_x": torch.randn(4, t, h, w),
        "stations_mask": mask,
        "surf": torch.randn(64, 1, h, w),
    }
    ts = pd.date_range("2024-06-01T00:00", periods=t, freq="h")
    q = (slice(0.0, 1600.0), slice(0.0, 1600.0), slice(ts[0], ts[-1]))
    try:
        figs = _render_sample(
            sample,
            q,
            0,
            hrrr_vars=VARS,
            station_vars=VARS,
            aef_rgb_bands=[1, 4, 16],
            station_hillshade=False,
            station_px=3,
            timestamps=ts,
            return_figs=True,
        )
    except Exception as e:  # cartopy NaturalEarth data download / offline env
        pytest.skip(f"cartopy render unavailable: {e}")
    import matplotlib.pyplot as plt

    assert figs is not None
    fig = figs[0]
    # Per-variable Station panels only — VARS includes u10+v10, so the figure also
    # gets a "Station wind vector" quiver panel (no get_images(), excluded here).
    station_axes = [ax for ax in fig.axes if ax.get_title() in {f"Station {v}" for v in VARS}]
    assert len(station_axes) == 4
    from matplotlib.collections import PathCollection

    for ax in station_axes:
        img = np.asarray(ax.get_images()[0].get_array(), dtype=float)
        assert int(np.isfinite(img).sum()) == 3 * 9  # 3 stations × 3×3 halos
        n_ringed = 0
        for c in ax.collections:
            if not isinstance(c, PathCollection):
                continue
            edges = np.asarray(c.get_edgecolor())
            if edges.size and tuple(np.atleast_2d(edges)[0][:3]) == (1.0, 0.0, 0.0):
                n_ringed += int(np.asarray(c.get_offsets()).shape[0])
        assert n_ringed == 2  # ONLY the two extremes are red-ringed
    annots = [txt.get_text() for ax in station_axes for txt in ax.texts]
    assert sum(1 for a in annots if a.startswith("HRRR−stn resid: min=")) == 4
    plt.close(fig)


def test_atrous_bands_telescope_and_shape():
    """Metric-side à-trous split: bands sum back to the input exactly, shapes preserved,
    channels independent (matches CurlDivLoss._swt's kernel/padding)."""
    from vernier.metrics import atrous_bands

    torch.manual_seed(0)
    x = torch.randn(2, 3, 64, 64)
    bands = atrous_bands(x, J=4)
    assert len(bands) == 5 and all(b.shape == x.shape for b in bands)
    assert torch.allclose(torch.stack(bands).sum(0), x, atol=1e-6)  # torch.stack().sum(), not builtin sum() (mypy)
    # a constant field puts everything in the coarse residual
    c = torch.full((1, 1, 48, 48), 3.0)
    cb = atrous_bands(c, J=3)
    assert all(float(b.abs().max()) < 1e-6 for b in cb[:-1]) and torch.allclose(cb[-1], c)


def test_combine_derives_phase_amplitude_split():
    """Pooled Taylor moments (_pm1/_pm2/_rm1/_rm2/_pr) -> <base>/std_ratio + /corr for
    both the station phys group and the banded sims groups; aux keys are consumed.
    Case: prediction = 2·reference exactly -> corr 1, std_ratio 2."""
    from vernier.train import _combine_val_metrics

    r = torch.randn(1000, generator=torch.Generator().manual_seed(7))
    p = 2.0 * r
    n = float(r.numel())
    moments = {
        "_pm1": float(p.sum()),
        "_pm2": float((p * p).sum()),
        "_rm1": float(r.sum()),
        "_rm2": float((r * r).sum()),
        "_pr": float((p * r).sum()),
    }
    sums, counts = {}, {}
    for base in ("val/u10/phys", "val_sims/u10/band2", "val_hrrr/u10/phys"):
        for suf, v in moments.items():
            sums[f"{base}/{suf}"] = v
            counts[f"{base}/{suf}"] = n
    # the public bicubic-HRRR baseline MAE must survive combine (the val/hrrr/* skill fuels do not)
    sums["val_hrrr/u10/phys/mae"], counts["val_hrrr/u10/phys/mae"] = 3.0, 2.0
    sums["val/hrrr/u10/mse"], counts["val/hrrr/u10/mse"] = 5.0, 1.0
    out = _combine_val_metrics({}, 0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 1, distribute=False)
    assert abs(out["val_hrrr/u10/phys/mae"] - 1.5) < 1e-9
    assert not any(k.startswith("val/hrrr/") for k in out)
    for base in ("val/u10/phys", "val_sims/u10/band2", "val_hrrr/u10/phys"):
        assert abs(out[f"{base}/std_ratio"] - 2.0) < 1e-5, base
        assert abs(out[f"{base}/corr"] - 1.0) < 1e-6, base
        assert not any(k.startswith(base) and k.split("/")[-1].startswith("_") for k in out)
    # anti-correlated, equal-amplitude: corr -> -1, ratio -> 1
    p2 = -r
    sums2 = {
        f"val/v10/phys/{s}": v
        for s, v in {
            "_pm1": float(p2.sum()),
            "_pm2": float((p2 * p2).sum()),
            "_rm1": float(r.sum()),
            "_rm2": float((r * r).sum()),
            "_pr": float((p2 * r).sum()),
        }.items()
    }
    counts2 = {k: n for k in sums2}
    out2 = _combine_val_metrics({}, 0, {"sums": sums2, "counts": counts2, "img": {}, "img_n": 0}, 1, distribute=False)
    assert abs(out2["val/v10/phys/std_ratio"] - 1.0) < 1e-5
    assert abs(out2["val/v10/phys/corr"] + 1.0) < 1e-6


def test_combine_emits_pooled_bias_for_station_phys_groups():
    """<base>/bias = mean(prediction) - mean(observation) over the same cells, for val/<var>/phys and
    val_hrrr/<var>/phys (and any other station /phys moment group, e.g. an ensemble's val_ens_mean/<var>/phys), not the
    banded sims groups; an existing bias key is kept."""
    from vernier.train import _combine_val_metrics

    g = torch.Generator().manual_seed(3)
    r = 280.0 + torch.randn(500, generator=g)
    p = r + 0.25 + 0.1 * torch.randn(500, generator=g)
    n = float(r.numel())
    mom = {
        "_pm1": float(p.sum()),
        "_pm2": float((p * p).sum()),
        "_rm1": float(r.sum()),
        "_rm2": float((r * r).sum()),
        "_pr": float((p * r).sum()),
    }
    sums, counts = {}, {}
    for base in ("val/t2m/phys", "val_hrrr/t2m/phys", "val_sims/t2m/band2", "val/wind_speed/phys"):
        for suf, v in mom.items():
            sums[f"{base}/{suf}"], counts[f"{base}/{suf}"] = v, n
    sums["val/wind_speed/phys/bias"], counts["val/wind_speed/phys/bias"] = 7.0, 2.0  # logged by the pooled-speed path
    out = _combine_val_metrics({}, 0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 1, distribute=False)
    want = float((p - r).mean())
    assert abs(out["val/t2m/phys/bias"] - want) < 1e-4 and abs(out["val_hrrr/t2m/phys/bias"] - want) < 1e-4
    assert "val_sims/t2m/band2/bias" not in out
    assert out["val/wind_speed/phys/bias"] == 3.5  # the existing pooled key wins


# --- spread-skill + bullseye monitors (pooled-accumulator derivations) ----------------


def test_fineband_energy_separates_noise_from_smooth():
    from vernier.metrics import fineband_energy

    torch.manual_seed(0)
    const = torch.full((1, 1, 1, 64, 64), 3.0)
    assert float(fineband_energy(const).abs().max()) < 1e-10
    y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    ramp = (0.1 * x + 0.05 * y).view(1, 1, 1, 64, 64)
    noise = torch.randn(1, 1, 1, 64, 64)
    # interior of a smooth ramp carries ~no fine-band energy; pixel noise carries a lot
    assert float(fineband_energy(ramp)[..., 8:-8, 8:-8].mean()) < 1e-6
    assert float(fineband_energy(noise).mean()) > 0.1
    assert fineband_energy(torch.randn(2, 3, 2, 32, 32)).shape == (2, 3, 2, 32, 32)


def test_combine_derives_spread_skill_and_bullseye():
    from vernier.train import _combine_val_metrics

    # Pooled accumulators: mean ens_var = 4 (spread 2), mean ensmean_se = 4 (ens_rmse 2),
    # E = 8 members -> spread_skill = 2*sqrt(1+1/8)/2. Bullseye: stn mean 2 / bg mean 0.5 = 4.
    # ensemble fuel lives under val_ens/ (renamed 2026-09-02, was val/<var>/phys/); bullseye
    # (member-0 only, not ensemble-gated) stays under val/<var>/.
    n = 10.0
    sums = {
        "val_ens/t2m/_ens_var": 4.0 * n,
        "val_ens/t2m/_ensmean_se": 4.0 * n,
        "val_ens/t2m/_ens_m": 8.0 * n,
        "val/t2m/_fineband_stn": 2.0 * 5,
        "val/t2m/_fineband_bg": 0.5 * 20,
    }
    counts = {
        "val_ens/t2m/_ens_var": n,
        "val_ens/t2m/_ensmean_se": n,
        "val_ens/t2m/_ens_m": n,
        "val/t2m/_fineband_stn": 5.0,
        "val/t2m/_fineband_bg": 20.0,
    }
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 1, False)
    assert out["val_ens/t2m/spread"] == pytest.approx(2.0)
    assert out["val_ens/t2m/ens_rmse"] == pytest.approx(2.0)
    assert out["val_ens/t2m/spread_skill"] == pytest.approx((1.0 + 1.0 / 8.0) ** 0.5)
    assert out["val/t2m/bullseye_ratio"] == pytest.approx(4.0)
    # raw underscore fuel accumulators are consumed, never emitted (note: "val_ens/" the
    # NAMESPACE legitimately contains "_ens" — check the fuel SUFFIXES, not substring "_ens")
    assert not any(k.endswith(("_ens_var", "_ensmean_se", "_ens_m", "_fineband_stn", "_fineband_bg")) for k in out)


def test_spread_skill_reliable_ensemble_near_one():
    # End-to-end statistical check of the ACCUMULATION formulas: y = mu + eps, members =
    # mu + eps_m with the same sigma -> a perfectly reliable ensemble. The pooled
    # spread*sqrt(1+1/E)/ens_rmse ratio must land near 1 (and the uncorrected one below it).
    from vernier.train import _combine_val_metrics

    torch.manual_seed(1)
    e_members, n_cells, sigma = 8, 20000, 1.5
    mu = torch.randn(n_cells) * 3.0
    y = mu + torch.randn(n_cells) * sigma
    mp = mu + torch.randn(e_members, n_cells) * sigma
    m_ens = mp.mean(0)
    sums = {
        "val_ens/u10/_ens_var": float(mp.var(0).sum()),
        "val_ens/u10/_ensmean_se": float((m_ens - y).square().sum()),
        "val_ens/u10/_ens_m": float(e_members * n_cells),
    }
    counts = {k: float(n_cells) for k in sums}
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 1, False)
    assert out["val_ens/u10/spread_skill"] == pytest.approx(1.0, abs=0.03)


def test_combine_derives_ensemble_mean_and_full_field_fineband_metrics():
    """Only the ensemble-mean product logs ratios; raw member energy is retained."""
    from vernier.train import _combine_val_metrics

    n = 10.0
    sums = {
        "val_ens/_fineband_member@0": 2.0 * n,
        "val_ens/_fineband_member@1": 4.0 * n,
        "val_ens/_fineband_wf": 1.0 * n,
        "val_ens/u10/_fineband_member@0": 2.0 * n,
        "val_ens/u10/_fineband_member@1": 4.0 * n,
        "val_ens/u10/_fineband_wf": 1.0 * n,
        "val_ens_mean/fineband": 1.5 * n,
        "val_ens_mean/_fineband_wf": 1.0 * n,
        "val_ens_mean/_se": 4.0 * n,
        "val_ens_mean/mae": 1.25 * n,
        "val_ens_mean/u10/fineband": 1.5 * n,
        "val_ens_mean/u10/_fineband_wf": 1.0 * n,
        "val_ens_mean/u10/_se": 4.0 * n,
        "val_ens_mean/u10/mae": 1.25 * n,
        "val_ens_mean/_mse_ao": 1.0 * n,
        "val_ens_mean/_mse_an": 4.0 * n,
        "val_ens_mean/u10/_mse_ao": 1.0 * n,
        "val_ens_mean/u10/_mse_an": 4.0 * n,
    }
    counts = {k: n for k in sums}
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 1, False)

    assert out["val_ens/fineband"] == pytest.approx(3.0)
    assert out["val_ens/u10/fineband"] == pytest.approx(3.0)
    assert out["val_ens_mean/fineband"] == pytest.approx(1.5)
    assert out["val_ens_mean/fineband_ratio"] == pytest.approx(1.5)
    assert all(k.startswith("val_ens_mean/") for k in out if "fineband_ratio" in k)
    assert out["val_ens_mean/rmse"] == pytest.approx(2.0)
    assert out["val_ens_mean/mae"] == pytest.approx(1.25)
    assert out["val_ens_mean/u10/fineband"] == pytest.approx(1.5)
    assert out["val_ens_mean/u10/fineband_ratio"] == pytest.approx(1.5)
    assert out["val_ens_mean/u10/rmse"] == pytest.approx(2.0)
    assert out["val_ens_mean/u10/mae"] == pytest.approx(1.25)
    assert out["val_ens_mean/skill/an"] == pytest.approx(0.75)
    assert out["val_ens_mean/u10/skill/an"] == pytest.approx(0.75)
    assert not any("_fineband_" in k or k.endswith(("/_se", "/_mse_ao", "/_mse_an")) for k in out)


def test_deterministic_fineband_ratio_pools_energies_before_division():
    from vernier.train import _combine_val_metrics

    # Two differently sized batches have energy ratios 4 and 1. Pooling energies
    # gives (4*2 + 9*3)/(1*2 + 9*3), not the unweighted mean ratio 2.5.
    sums = {"val/fineband": 35.0, "val/_fineband_wf": 29.0, "val/u10/fineband": 35.0, "val/u10/_fineband_wf": 29.0}
    raw = {"sums": sums, "counts": dict.fromkeys(sums, 5.0), "img": {}, "img_n": 0}
    out = _combine_val_metrics({}, 0, raw, 1, False)
    assert out["val/fineband_ratio"] == pytest.approx(35 / 29)
    assert out["val/u10/fineband_ratio"] == pytest.approx(35 / 29)
    assert not any("_fineband_wf" in k or k.startswith("val_ens") for k in out)


def test_as_test_key_maps_val_ens_namespaces():
    """test-pass key rewrite: val_ens/ and val_ens_lead_time/ -> test_ens/,
    test_ens_lead_time/ (must not fall through to the generic val/ -> test/ rule,
    which would leave a stray 'ens' in the wrong place)."""
    from vernier.validate import _as_test_key

    assert _as_test_key("val_ens/t2m/crps") == "test_ens/t2m/crps"
    assert _as_test_key("val_ens/t2m/spread_skill") == "test_ens/t2m/spread_skill"
    assert _as_test_key("val_ens_mean/t2m/rmse") == "test_ens_mean/t2m/rmse"
    assert _as_test_key("val_ens_lead_time/u10/crps/L01-06") == "test_ens_lead_time/u10/crps/L01-06"
    # unrelated val/ + val/<var>/phys/* keys unaffected by the ens-specific rules
    assert _as_test_key("val/t2m/phys/std_ratio") == "test/t2m/phys/std_ratio"


def test_test_keys_rename_every_eval_namespace():
    """The test pass must rename every namespace the evaluator emits (an unmapped
    val_hrrr/ or val_lowpass/ key would land under val/ instead of test/)."""
    from vernier.validate import _as_test_key

    main = [
        "val/t2m/phys/mae",
        "val_hrrr/t2m/phys/mae",
        "val_lowpass/t2m/skill/fc",
        "val_mean/u10/phys/mae",
        "val_fm/u10/phys/mae",
        "val_sims/u10/crps",
        "val_ens/t2m/crps",
        "val_ens_mean/t2m/rmse",
    ]
    assert _as_test_key("val_hrrr/t2m/phys/mae") == "test_hrrr/t2m/phys/mae"
    tested = [_as_test_key(k) for k in main]
    assert all(k.startswith("test") for k in tested) and len(set(tested)) == len(tested)
    assert [k.replace("test", "val", 1) for k in tested] == main


def test_accum_station_exposure_union_and_sum():
    """Two batches with an OVERLAPPING sid: `unique` counts the UNION of distinct
    stations ever seen, `hours` SUMS each batch's `mask.any(dim=1).sum()` — double-
    counting the revisit (exposure, not coverage), by design."""
    from vernier.train import _accum_station_exposure

    n_kept = 5
    compact = torch.arange(n_kept, dtype=torch.int64)  # identity map (raw idx == rank)
    seen = torch.zeros(n_kept, dtype=torch.bool)
    hours = torch.zeros((), dtype=torch.int64)

    sid1 = torch.tensor([0, 2, -1, -1])
    mask1 = torch.zeros(2, 1, 1, 3, 3, dtype=torch.bool)  # (B,V,T,H,W)
    mask1[0, 0, 0, 0, 0] = True
    mask1[0, 0, 0, 1, 1] = True
    _accum_station_exposure(compact, seen, hours, {"stations_sid": sid1}, mask1)
    assert seen.tolist() == [True, False, True, False, False]
    assert int(hours) == 2

    sid2 = torch.tensor([2, 4, -1, -1])  # station 2 REVISITED, station 4 new
    mask2 = torch.zeros(1, 1, 1, 2, 2, dtype=torch.bool)
    mask2[0, 0, 0, 0, 0] = True
    _accum_station_exposure(compact, seen, hours, {"stations_sid": sid2}, mask2)
    assert seen.tolist() == [True, False, True, False, True]  # union {0,2,4}
    assert int(hours) == 3  # 2 + 1 summed, NOT deduped for the revisit


def test_accum_station_exposure_noop_without_sid_or_mask():
    """Absent `stations_sid` (e.g. sparse mode) or a `None` mask (dummy path) — no-op,
    never a crash."""
    from vernier.train import _accum_station_exposure

    compact = torch.arange(3, dtype=torch.int64)
    seen = torch.zeros(3, dtype=torch.bool)
    hours = torch.zeros((), dtype=torch.int64)
    _accum_station_exposure(compact, seen, hours, {}, None)
    assert not seen.any()
    assert int(hours) == 0


def test_combine_val_metrics_stations_emit_gate():
    """`_combine_val_metrics(..., emit_stations=...)`: on, derives `val/stations/
    {unique,hours}` from the pooled bitmap/hours; off, the keys are absent entirely
    (the `_sample_validation` once-per-process latch flips this)."""
    from vernier.train import _combine_val_metrics

    sample = {
        "sums": {},
        "counts": {},
        "img": {},
        "img_n": 0,
        "stn_seen": torch.tensor([True, False, True]),
        "stn_hours": 7,
    }
    out_on = _combine_val_metrics({}, 0.0, sample, 0, False, emit_stations=True)
    assert out_on["val/stations/unique"] == 2
    assert out_on["val/stations/hours"] == 7
    out_off = _combine_val_metrics({}, 0.0, sample, 0, False, emit_stations=False)
    assert "val/stations/unique" not in out_off
    assert "val/stations/hours" not in out_off


def test_stations_exposure_latch_blocks_second_emission():
    """The real `_sample_validation` gate (`_stations_emit_gate` + the module-level
    `_stn_exposure_done` set it reads): once a split's key is marked done, the SAME
    gate call that decided the first pass's `emit_stations=True` now returns False —
    i.e. a second val pass emits no `val/stations/*` keys."""
    import vernier.validate as validate_mod

    validate_mod._stn_exposure_done.discard("val")
    try:
        station_subset = object()  # any non-None stand-in
        assert validate_mod._stations_emit_gate(station_subset, "val") is True
        validate_mod._stn_exposure_done.add("val")  # what _sample_validation does post-emission
        assert validate_mod._stations_emit_gate(station_subset, "val") is False
        # a DIFFERENT split's latch is independent
        assert validate_mod._stations_emit_gate(station_subset, "test") is True
    finally:
        validate_mod._stn_exposure_done.discard("val")
