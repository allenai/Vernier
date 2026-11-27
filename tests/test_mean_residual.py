"""Stage-2 forecast corrector (target_mode=mean_residual — wiki/corrdiff_fc.md):
frozen-μ composition (both ckpt training modes), in-step target formation + fill
dispatch, the exact eval roundtrip ŷ = μ + s⊙r̃, ckpt load/freeze, compat
validation, the μ config mutation, and the unified per-head metrics. CPU-only, no /weka."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from vernier.data.dummy import split_batch
from vernier.data.transforms import _upsample_hw, denormalize, normalize_like, residual_to_absolute
from vernier.mean_residual import (
    MU_STREAM,
    FrozenMeanRegressor,
    build_mu_spec,
    form_mean_residual_target,
    load_frozen_regressor,
    mean_residual_batch,
    validate_mu_compat,
)

VARS = ["t2m", "td", "u10", "v10"]
CONST = "const:t2m=4,td=5,u10=2.5,v10=2.5"
S = torch.tensor([4.0, 5.0, 2.5, 2.5]).view(1, -1, 1, 1, 1)


class _IC:
    """Minimal InputConfig stand-in (size + resolution)."""

    def __init__(self, size, resolution=(1, 1, 1)):
        self.size = list(size)
        self.resolution = list(resolution)


class _StubModel(torch.nn.Module):
    """Recorder regressor: emits a CONSTANT z-space R̂ and records its inputs."""

    def __init__(self, streams: dict[str, _IC], r_hat: float = 0.5, meta_keys=()):
        super().__init__()
        self.input_configs = streams
        embedders = [SimpleNamespace(keys=k, dim=4) for k in meta_keys]
        self.adaln_embedder = SimpleNamespace(embedder_list=embedders)
        self.r_hat = float(r_hat)
        self.seen: dict = {}

    def forward(self, x, t, metadata=None, **cond):
        self.seen = {"x": x, "t": t, "metadata": metadata, **cond}
        c = next(iter(self.input_configs.values())).size[0]
        return torch.full((x.shape[0], c, *x.shape[2:]), self.r_hat, dtype=torch.float32)


def _streams(hw=16, hc=4, c=4):
    return {
        "xt": _IC([c, 1, hw, hw]),
        "hrrr": _IC([c, 1, hc, hc], resolution=[1, hw // hc, hw // hc]),
    }


def _ckpt_cfg(target_mode="residual", **extra):
    return OmegaConf.create(
        {
            "target_mode": target_mode,
            "objective": "regression",
            "residual_mode": "nearest",
            "residual_stats_name": CONST,
            "dataset": {"datasets": {"stations": {"target": True, "variables": list(VARS)}}},
            **extra,
        }
    )


def _run_cfg(**extra):
    base = {
        "target_mode": "mean_residual",
        "residual_stats_name": CONST,
        "residual_unsup_fill": "zero",
        "dataset": {"datasets": {"stations": {"target": True, "variables": list(VARS)}}},
    }
    base.update(extra)
    return OmegaConf.create(base)


# ---------------------------------------------------------------------------
# Frozen-μ composition


def test_mu_abs_residual_ckpt_composes_forecast_plus_scaled_rhat():
    model = _StubModel(_streams(), r_hat=0.5)
    mu = FrozenMeanRegressor(model, _ckpt_cfg("residual"), torch.device("cpu"))
    hrrr_z = torch.randn(2, 4, 1, 4, 4)
    out = mu.mu_abs({}, {"hrrr": hrrr_z, "ignored_extra": torch.randn(2, 1)})
    bg_phys = denormalize(hrrr_z, "hrrr_an", VARS, dim=1)
    expected = _upsample_hw(bg_phys, (16, 16), "nearest") + S * 0.5  # const: mean 0, std=s
    assert torch.allclose(out, expected, atol=1e-5)
    # the recipe: primary xt carries the (upsampled) hrrr background, t == 0
    assert torch.equal(mu.model.seen["t"], torch.zeros(2))
    assert "ignored_extra" not in mu.model.seen  # non-μ streams filtered out


def test_mu_abs_absolute_ckpt_denormalizes_rhat():
    model = _StubModel(_streams(), r_hat=0.25)
    mu = FrozenMeanRegressor(model, _ckpt_cfg("absolute"), torch.device("cpu"))
    out = mu.mu_abs({}, {"hrrr": torch.randn(2, 4, 1, 4, 4)})
    expected = denormalize(torch.full((2, 4, 1, 16, 16), 0.25), "stations", VARS, dim=1)
    assert torch.allclose(out, expected, atol=1e-5)


def test_mu_abs_missing_cond_or_meta_raises():
    model = _StubModel(_streams(), meta_keys=("lead_hour",))
    mu = FrozenMeanRegressor(model, _ckpt_cfg("residual"), torch.device("cpu"))
    with pytest.raises(ValueError, match="conditioning streams"):
        mu.mu_abs({"lead_hour": torch.zeros(2)}, {})
    with pytest.raises(ValueError, match="metadata keys"):
        mu.mu_abs({}, {"hrrr": torch.randn(2, 4, 1, 4, 4)})


# ---------------------------------------------------------------------------
# Target formation + fill dispatch + roundtrip


def _formation_fixture(B=2, hw=16):
    obs = 280.0 + torch.randn(B, 4, 1, hw, hw) * 5
    mu_abs = 280.0 + torch.randn(B, 4, 1, hw, hw) * 5
    mask = torch.rand(B, 4, 1, hw, hw) < 0.05
    return obs, mu_abs, mask


def test_formation_zero_fill_matches_manual():
    obs, mu_abs, mask = _formation_fixture()
    x1 = form_mean_residual_target(obs, mu_abs, mask, resid_name=CONST, variables=VARS)
    manual = (obs - mu_abs) / S
    assert torch.allclose(x1[mask], manual[mask], atol=1e-6)  # exact obs residual at stations
    assert (x1[~mask] == 0).all()  # trust-μ fill elsewhere
    # NaN obs at a masked cell must not poison the target
    obs2 = obs.clone()
    obs2[0, 0, 0, 0, 0] = float("nan")
    mask2 = mask.clone()
    mask2[0, 0, 0, 0, 0] = True
    x1n = form_mean_residual_target(obs2, mu_abs, mask2, resid_name=CONST, variables=VARS)
    assert torch.isfinite(x1n).all()


def test_formation_roundtrip_recovers_obs_at_stations_mu_elsewhere():
    obs, mu_abs, mask = _formation_fixture()
    x1 = form_mean_residual_target(obs, mu_abs, mask, resid_name=CONST, variables=VARS)
    y = residual_to_absolute(x1, mu_abs, mode="nearest", variables=VARS, resid_name=CONST, hrrr_normalized=False, dim=1)
    assert torch.allclose(y[mask], obs[mask], atol=1e-4)  # ŷ == obs at station cells
    assert torch.allclose(y[~mask], mu_abs[~mask], atol=1e-4)  # ŷ == μ elsewhere (zero fill)


def test_formation_stn_kernel_fill_is_affine_equivariant():
    # z-space fill (the in-step implementation) == physical fill then z-score.
    obs, mu_abs, mask = _formation_fixture(B=1)
    x1 = form_mean_residual_target(obs, mu_abs, mask, resid_name=CONST, variables=VARS, unsup_fill="stn_kernel")
    from vernier.data.transforms import _kernel_obs_interp

    r_phys = obs - mu_abs
    fill_phys = _kernel_obs_interp(r_phys[0], mask[0], 0.005, 4) / S[0]
    assert torch.allclose(x1[0][~mask[0]], fill_phys[~mask[0]].float(), atol=1e-4)
    assert torch.allclose(x1[mask], ((obs - mu_abs) / S)[mask], atol=1e-5)  # stations kept exact


def test_formation_background_fills_raise():
    obs, mu_abs, mask = _formation_fixture()
    for spec in ("abs_nn", "normed_bicubic", "residual_kernel"):
        with pytest.raises(NotImplementedError):
            form_mean_residual_target(obs, mu_abs, mask, resid_name=CONST, variables=VARS, unsup_fill=spec)


# ---------------------------------------------------------------------------
# mean_residual_batch: in-place rewrite + μ stream injection


def test_mean_residual_batch_rewrites_target_and_injects_mu_stream():
    model = _StubModel(_streams(), r_hat=0.0)
    mu = FrozenMeanRegressor(model, _ckpt_cfg("residual"), torch.device("cpu"))
    spec = {
        "mu": mu,
        "variables": VARS,
        "resid_name": CONST,
        "abs_name": "stations",
        "unsup_fill": "zero",
        "enforce_stations": True,
        "kernel_bw": 0.005,
        "kernel_coarse": 4,
        "rbf_terrain_bw": 1.0,
        "rbf_jitter": 1e-6,
        "has_mu_stream": True,
    }
    obs = 280.0 + torch.randn(2, 4, 1, 16, 16)
    mask = torch.rand(2, 4, 1, 16, 16) < 0.1
    # 2026-07-22 merged contract: the loader ships obs z-scored by the CONST scales
    # (obs/s); mean_residual_batch denorms internally before forming r̃.
    targets = {"xt": normalize_like(obs, CONST, VARS, dim=1)}
    masks = {"xt": mask}
    cond = {"hrrr": torch.randn(2, 4, 1, 4, 4)}
    mu_abs = mean_residual_batch(spec, targets, masks, {}, cond)
    assert torch.allclose(targets["xt"][mask], ((obs - mu_abs) / S)[mask], atol=1e-5)
    assert MU_STREAM in cond
    assert torch.allclose(cond[MU_STREAM], normalize_like(mu_abs, "stations", VARS, dim=1), atol=1e-6)
    assert not mu_abs.requires_grad  # frozen forward — detached by construction


def test_split_batch_tolerates_runtime_mu_stream():
    run_model = _StubModel({**_streams(), MU_STREAM: _IC([4, 1, 16, 16])})
    batch = {
        "target": torch.randn(2, 4, 1, 16, 16),
        "mask": torch.rand(2, 4, 1, 16, 16) < 0.1,
        "hrrr": torch.randn(2, 4, 1, 4, 4),
    }
    targets, masks, metadata, cond = split_batch(batch, run_model)
    assert MU_STREAM not in cond  # injected later, not a KeyError


# ---------------------------------------------------------------------------
# Checkpoint load / freeze (real SongUNetFM rebuilt from a saved cfg)


def _tiny_unet_ckpt(tmp_path, target_mode="residual", objective="regression"):
    model_cfg = {
        "_target_": "vernier.models.unet.SongUNetFM",
        "inputs": {
            "xt": {"_target_": "vernier.models.earthdit.InputConfig", "size": [4, 1, 16, 16], "resolution": [1, 1, 1]},
            "hrrr": {"_target_": "vernier.models.earthdit.InputConfig", "size": [4, 1, 4, 4], "resolution": [1, 4, 4]},
        },
        "output_channels": 4,
        "model_channels": 8,
        "channel_mult": [1, 2],
        "num_res_blocks": 1,
        "num_heads": 2,
        "adaln_embedder": {
            "_target_": "vernier.models.embed.AdaLNEmbedder",
            "embedder_list": [{"_target_": "vernier.models.embed.TimestepEmbedder", "dim": 8}],
        },
    }
    cfg = OmegaConf.to_container(_ckpt_cfg(target_mode, model=model_cfg, objective=objective), resolve=True)
    from hydra.utils import instantiate

    m = instantiate(OmegaConf.create(model_cfg))
    sd = m.state_dict()
    ema = {k: v + 1.0 for k, v in sd.items() if v.dtype.is_floating_point}  # shifted -> detectable overlay
    path = tmp_path / "mu.pt"
    torch.save({"model": sd, "ema": ema, "cfg": cfg, "step": 7}, path)
    return path, sd, ema


def test_load_frozen_regressor_applies_ema_and_freezes(tmp_path):
    path, _sd, ema = _tiny_unet_ckpt(tmp_path)
    mu = load_frozen_regressor(path, torch.device("cpu"))
    assert not mu.model.training
    assert all(not p.requires_grad for p in mu.model.parameters())
    loaded = mu.model.state_dict()
    for k, v in ema.items():
        assert torch.allclose(loaded[k], v), f"EMA overlay not applied for {k}"
    assert mu.target_mode == "residual" and mu.variables == VARS


def test_load_frozen_regressor_warns_on_fm_objective(tmp_path):
    path, _, _ = _tiny_unet_ckpt(tmp_path, objective="fm")
    with pytest.warns(UserWarning, match="objective"):
        load_frozen_regressor(path, torch.device("cpu"))


def test_build_mu_spec_requires_ckpt_and_is_none_otherwise(tmp_path):
    run_model = _StubModel(_streams())
    assert build_mu_spec(OmegaConf.create({"target_mode": "residual"}), run_model, torch.device("cpu")) is None
    with pytest.raises(ValueError, match="mu_ckpt"):
        build_mu_spec(_run_cfg(), run_model, torch.device("cpu"))
    path, _, _ = _tiny_unet_ckpt(tmp_path)
    spec = build_mu_spec(_run_cfg(mu_ckpt=str(path)), run_model, torch.device("cpu"))
    assert spec is not None and spec["variables"] == VARS and spec["has_mu_stream"] is False


# ---------------------------------------------------------------------------
# Compat validation


def _mu_stub(streams=None, meta_keys=(), ckpt_cfg=None):
    model = _StubModel(streams or _streams(), meta_keys=meta_keys)
    return FrozenMeanRegressor(model, ckpt_cfg or _ckpt_cfg("residual"), torch.device("cpu"))


def test_validate_mu_compat_failure_modes():
    mu = _mu_stub()
    run_model = _StubModel(_streams())
    validate_mu_compat(mu, run_model, _run_cfg())  # happy path

    bad_vars = _run_cfg()
    bad_vars.dataset.datasets.stations.variables = ["t2m", "td", "wind_speed"]
    with pytest.raises(ValueError, match="variables"):
        validate_mu_compat(mu, run_model, bad_vars)

    with pytest.raises(ValueError, match="grid mismatch"):
        validate_mu_compat(mu, _StubModel(_streams(hw=32, hc=8)), _run_cfg())

    with pytest.raises(ValueError, match="conditioning stream"):
        validate_mu_compat(mu, _StubModel({"xt": _IC([4, 1, 16, 16])}), _run_cfg())

    mu_lead = _mu_stub(meta_keys=("lead_hour",))
    with pytest.raises(ValueError, match="metadata keys"):
        validate_mu_compat(mu_lead, run_model, _run_cfg())

    # forecast conditioner: the FM model itself must be lead-conditioned (a
    # lead-blind μ + lead-blind FM passes the metadata-subset check, so the
    # dedicated LeadHourEmbedder assertion is what catches it)
    fc_cfg = _run_cfg()
    fc_cfg.dataset.datasets["hrrr"] = {"_target_": "vernier.data.dataset.ForecastZarrDataset", "path": "/z/fc.zarr"}
    with pytest.raises(ValueError, match="LeadHourEmbedder"):
        validate_mu_compat(_mu_stub(), _StubModel(_streams()), fc_cfg)
    fm_lead = _StubModel(_streams(), meta_keys=("lead_hour",))
    mu_fc2 = _mu_stub(
        meta_keys=("lead_hour",),
        ckpt_cfg=_ckpt_cfg(
            "residual",
            dataset={
                "datasets": {"stations": {"target": True, "variables": list(VARS)}, "hrrr": {"path": "/z/fc.zarr"}}
            },
        ),
    )
    validate_mu_compat(mu_fc2, fm_lead, fc_cfg)  # ok: both lead-aware, same store

    with pytest.raises(ValueError, match="aug.flip"):
        validate_mu_compat(mu, run_model, _run_cfg(aug={"flip_h_p": 0.5}))
    with pytest.raises(ValueError, match="residual_unsup_fill"):
        validate_mu_compat(mu, run_model, _run_cfg(residual_unsup_fill="abs_nn"))


# ---------------------------------------------------------------------------
# Config mutation (_apply_mu_stream via load_cfg) — both bodies, idempotent


# ---------------------------------------------------------------------------
# Unified per-head namespace (2026-07-23): the frozen μ rides val_mean/*, not skill_mu


def test_combine_val_metrics_unified_no_skill_mu():
    """skill_mu and the val/mu/* baseline family are GONE (2026-07-23 unification):
    the frozen μ is scored through the SAME val_mean/* per-head fuels as the joint
    mean head. Stale val/mu/mu-lead inputs must not resurrect the old keys."""
    from vernier.train import _combine_val_metrics

    sums = {
        "val/mse": 2.0,
        "val/t2m/mse": 2.0,
        "val/t2m/mae": 1.0,
        "val/hrrr/mse": 8.0,
        "val/hrrr/t2m/mse": 8.0,
        # per-head fuels for the frozen-μ product (identical to the joint layout)
        "val_mean/t2m/phys/mae": 1.5,
        "val_mean/t2m/_mse": 4.0,
        "val_mean/t2m/_mse_fc": 8.0,
        "val_fm/t2m/phys/mae": 1.0,
        "val_fm/t2m/_mse": 2.0,
        "val_fm/t2m/_mse_fc": 8.0,
        "val_lead_time/t2m/mse/L01-06": 2.0,
        "val_lead_time/hrrr/t2m/mse/L01-06": 8.0,
    }
    counts = dict.fromkeys(sums, 1.0)
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 1, False)
    assert not any("skill_mu" in k for k in out)
    assert not any(k.startswith("val/mu/") for k in out)
    assert out["val/t2m/skill/fc"] == pytest.approx(0.75)  # vs the forecast, unchanged
    # the per-head breakout carries the μ product now (same derivation as joint)
    assert out["val_mean/t2m/skill/fc"] == pytest.approx(0.5)  # 1 - 4/8
    assert out["val_fm/t2m/skill/fc"] == pytest.approx(0.75)  # 1 - 2/8
    assert out["val_mean/t2m/phys/mae"] == pytest.approx(1.5)
    assert out["val_lead_time/t2m/skill_fc/L01-06"] == pytest.approx(0.75)
    assert "val/t2m/mse" not in out and "val/hrrr/mse" not in out  # fuels consumed


# ---------------------------------------------------------------------------
# Dedicated masters (2026-07-23): corrdiff* carry BOTH stages (mean_regressor* removed)

