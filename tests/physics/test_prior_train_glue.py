"""Train-glue tests for phys.target=prior: build_prior_spec resolves a real
config against the repo stats file; compute_prior_residual produces a model-z
residual target of the right shape from batch-shaped tensors. Skipped where the
training deps (omegaconf/pyproj/torchcfm/hydra) are absent — the pure-physics
tests in test_physics.py do not need them."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("omegaconf")
pytest.importorskip("pyproj")
pytest.importorskip("torchcfm")
pytest.importorskip("hydra")

from omegaconf import OmegaConf  # noqa: E402

from vernier.prior_spec import build_prior_spec, compute_prior_residual, prior_extra_dataset_keys  # noqa: E402


class _StubInput:
    def __init__(self, size):
        self.size = list(size)


class _StubModel:
    def __init__(self):
        self.input_configs = {
            "xt": _StubInput([2, 1, 64, 64]),
            "terrain": _StubInput([4, 1, 64, 64]),
            "hrrr": _StubInput([2, 1, 9, 9]),
        }

    class _Emb:
        embedder_list: list = []

    adaln_embedder = _Emb()
    frame_embedder = None


def _cfg(**over):
    base = {
        "target_mode": "residual",
        "residual_mode": "nearest",
        "residual_stats_name": "stations/residual/hrrr_an/nearest",
        "phys": {"weight": 1.5, "target": "prior"},
        "prior": {"H0": 1500.0, "proj3d_layers": 6, "proj3d_iters": 200},
        "dataset": {
            "datasets": {
                "hrrr": {"name": "hrrr_an", "data_vars": {"lr": ["u10", "v10"]}},
                "terrain": {
                    "name": "terrain",
                    "grid_res_m": 100.0,
                    "data_vars": {"terrain": ["elevation", "normal_e", "normal_n", "normal_up"]},
                },
            }
        },
    }
    base.update(over)
    return OmegaConf.create(base)


def _spec(cfg=None):
    return build_prior_spec(
        cfg or _cfg(), _StubModel(), {"xt": ["u10", "v10"]}, ["xt"], torch.device("cpu"), verbose=False
    )


class TestBuildPriorSpec:
    def test_resolves_real_stats_and_indices(self):
        spec = _spec()
        assert spec is not None
        assert spec["uv_idx"] == (0, 1) and spec["n_pred"] == 2 and spec["hrrr_uv"] == (0, 1)
        assert spec["dx"] == 100.0
        # isotropic wind z-score contract: zero mean, shared sigma (transforms._mean_std funnel)
        assert torch.allclose(spec["resid_mean"], torch.zeros_like(spec["resid_mean"]))
        assert spec["resid_std"][0, 0].item() == pytest.approx(spec["resid_std"][0, 1].item())
        assert spec["cfg"].H0 == 1500.0 and spec["cfg"].proj3d_layers == 6 and spec["cfg"].proj3d_iters == 200

    def test_inactive_without_prior_target(self):
        assert _spec(_cfg(phys={"weight": 1.5, "target": "sims"})) is None

    @pytest.mark.parametrize(
        "key, value",
        [
            ("projection", "mesh"),
            ("jh_enabled", False),
            ("rough_gamma", 0.0),
            ("stab_k", 0.0),
            ("momentum_scheme", "upwind"),
            ("proj3d_precond", "fastpoisson"),
            ("thermo.cold_pool_c", 0.0),
            ("thermo.coast_t", 0.0),
        ],
    )
    def test_keys_the_prior_does_not_have_are_refused(self, key, value):
        cfg = _cfg()
        OmegaConf.update(cfg, f"prior.{key}", value, force_add=True)
        with pytest.raises(ValueError, match="unknown config key"):
            _spec(cfg)

    def test_alpha_net_weights_load_the_learned_alpha(self, tmp_path):
        from vernier.physics.alpha_net import AlphaNet

        path = tmp_path / "alpha.pt"
        torch.save(AlphaNet(init_alpha=0.7).state_dict(), path)
        cfg = _cfg()
        cfg.prior.alpha_net_weights = str(path)
        spec = _spec(cfg)
        assert spec["cfg"].alpha_source == "learned" and isinstance(spec["cfg"].alpha_net, AlphaNet)
        assert not any(p.requires_grad for p in spec["cfg"].alpha_net.parameters())
        assert {"lat", "lon", "doy", "hour"} <= set(spec["extra_meta_keys"])


class TestPriorExtraDatasetKeys:
    """prior_extra_dataset_keys: the validator's prior-only child list."""

    def test_baseline_ships_nothing(self):
        assert prior_extra_dataset_keys(_cfg()) == ()

    def test_inactive_prior_returns_empty(self):
        assert prior_extra_dataset_keys(_cfg(phys={"weight": 1.5, "target": "sims"})) == ()


class TestComputePriorResidual:
    def test_shape_dtype_and_finiteness(self):
        spec = _spec()
        b, hw = 2, 64
        cond = {
            "terrain": torch.randn(b, 4, 1, hw, hw) * 0.1,
            "hrrr": torch.randn(b, 2, 1, 9, 9),
        }
        out = compute_prior_residual(spec, {}, cond)
        assert out.shape == (b, 2, 1, hw, hw) and out.dtype == torch.float32
        assert torch.isfinite(out).all()
        assert not out.requires_grad  # detached reference target

    def test_flat_world_with_a_uniform_background_gives_near_zero_residual(self):
        """Flat terrain and a CONSTANT background (divergence-free: the projection is the identity) ->
        the prior IS the upsampled background and the residual is ~0."""
        b, hw = 1, 64
        spec = _spec()
        terr = torch.zeros(b, 4, 1, hw, hw)
        terr[:, 0] = (0.0 - spec["elev_mean"]) / spec["elev_std"]  # physical 0 m in z-units
        const = torch.ones(b, 2, 1, 9, 9) * torch.tensor([2.0, -1.0]).view(1, 2, 1, 1, 1)
        assert compute_prior_residual(spec, {}, {"terrain": terr, "hrrr": const}).abs().max() < 5e-2


class TestHipassBands:
    """prior.hipass_bands: the j_hp COARSEST a-trous octaves are removed from the
    prior residual (compute_prior_residual) — HRRR owns its own scales, so the
    target keeps only sub-grid structure. 0 (default) must be byte-identical."""

    def _hill_inputs(self, spec, b=1, hw=64):
        batch: dict = {}
        y, x = torch.meshgrid(torch.arange(float(hw)), torch.arange(float(hw)), indexing="ij")
        hill = 500.0 * torch.exp(-((x - hw / 2).square() + (y - hw / 2).square()) / (2 * 8.0**2))
        terr = torch.zeros(b, 4, 1, hw, hw)
        terr[:, 0] = (hill - spec["elev_mean"]) / spec["elev_std"]
        cond = {"terrain": terr, "hrrr": torch.randn(b, 2, 1, 9, 9) * 0.3}
        return batch, cond

    def test_spec_carries_the_knob(self):
        assert _spec()["hipass_bands"] == 0  # default off
        cfg = _cfg()
        cfg.prior.hipass_bands = 1
        assert _spec(cfg)["hipass_bands"] == 1

    def test_zero_is_byte_identical(self):
        cfg = _cfg()
        cfg.prior.hipass_bands = 0
        spec0, spec_off = _spec(), _spec(cfg)
        torch.manual_seed(0)
        batch, cond = self._hill_inputs(spec0)
        r0 = compute_prior_residual(spec0, batch, cond)
        assert torch.equal(r0, compute_prior_residual(spec_off, batch, cond))

    def test_one_band_keeps_exactly_the_finest_octave(self):
        # r_hp = r - coarse_residual(J=1) == the finest detail band (the bands telescope)
        from vernier.metrics import atrous_bands

        cfg = _cfg()
        cfg.prior.hipass_bands = 1
        spec0, spec1 = _spec(), _spec(cfg)
        torch.manual_seed(0)
        batch, cond = self._hill_inputs(spec0)
        r0 = compute_prior_residual(spec0, batch, cond)
        r1 = compute_prior_residual(spec1, batch, cond)
        b, c, t, h, w = r0.shape
        fine = atrous_bands(r0.reshape(b * c * t, 1, h, w), 1)[0].reshape(r0.shape)
        assert torch.allclose(r1, fine, atol=1e-6)

    def test_constant_removed_fine_pattern_survives(self, monkeypatch):
        # A constant field is entirely coarse -> subtracted to ~0; a Nyquist checkerboard
        # is entirely finest-octave detail -> passes through untouched. The core is
        # patched: this pins the FILTER's semantics independent of the physics.
        import vernier.prior_spec as wt

        cfg = _cfg()
        cfg.prior.hipass_bands = 1
        spec = _spec(cfg)
        hw = 64
        const = torch.full((1, 2, 1, hw, hw), 3.0)
        yy, xx = torch.meshgrid(torch.arange(hw), torch.arange(hw), indexing="ij")
        checker = (((xx + yy) % 2).float() * 2.0 - 1.0).view(1, 1, 1, hw, hw).expand(1, 2, 1, hw, hw).contiguous()
        monkeypatch.setattr(wt, "prior_residual_core", lambda *a, **k: const.clone())
        assert compute_prior_residual(spec, {}, {}).abs().max() < 1e-5
        monkeypatch.setattr(wt, "prior_residual_core", lambda *a, **k: checker.clone())
        assert torch.allclose(compute_prior_residual(spec, {}, {}), checker, atol=1e-6)
        # tiny crops skip silently (fineband_energy-style guard): field unchanged, no error
        tiny = torch.full((1, 2, 1, 8, 8), 3.0)
        monkeypatch.setattr(wt, "prior_residual_core", lambda *a, **k: tiny.clone())
        assert torch.equal(compute_prior_residual(spec, {}, {}), tiny)

    def test_touches_wind_channels_only(self):
        # 4-channel [t2m, td, u10, v10] recipe: hipass must high-pass ONLY the wind slice
        # (spec["uv_idx"]), leaving the THERMO channels' coarse-lapse baseline intact.
        cfg = _cfg4()
        cfg.prior.hipass_bands = 1
        spec0, spec1 = _spec4(), _spec4(cfg)  # hipass OFF (baseline) vs ON
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        hill = 500.0 * torch.exp(-((x - 32).square() + (y - 32).square()) / (2 * 8.0**2))
        torch.manual_seed(0)
        batch: dict = {}
        terr = torch.zeros(2, 4, 1, 64, 64)
        terr[:, 0] = (hill - spec0["elev_mean"]) / spec0["elev_std"]
        cond = {"terrain": terr, "hrrr": torch.randn(2, 4, 1, 9, 9) * 0.3}
        r0 = compute_prior_residual(spec0, batch, cond)
        r1 = compute_prior_residual(spec1, batch, cond)
        for _var, ci in spec0["thermo_pred"].items():
            assert torch.allclose(r1[:, ci], r0[:, ci], atol=1e-6)  # thermo coarse-lapse untouched
        assert not torch.allclose(r1[:, list(spec0["uv_idx"])], r0[:, list(spec0["uv_idx"])])  # wind high-passed


class TestStructGain:
    """prior.struct_gain / prior.struct_gain_bands: amplify ONLY the struct_gain_bands
    FINEST a-trous octaves of the WIND residual (compute_prior_residual), leaving the
    coarse/mean band untouched — fine-scale amplitude for structural fidelity, invisible
    to the coarse band that carries station skill. 1.0 (default) must be byte-identical."""

    def _hill_inputs(self, spec, b=1, hw=64):
        batch: dict = {}
        y, x = torch.meshgrid(torch.arange(float(hw)), torch.arange(float(hw)), indexing="ij")
        hill = 500.0 * torch.exp(-((x - hw / 2).square() + (y - hw / 2).square()) / (2 * 8.0**2))
        terr = torch.zeros(b, 4, 1, hw, hw)
        terr[:, 0] = (hill - spec["elev_mean"]) / spec["elev_std"]
        cond = {"terrain": terr, "hrrr": torch.randn(b, 2, 1, 9, 9) * 0.3}
        return batch, cond

    def test_spec_carries_the_knobs(self):
        spec0 = _spec()
        assert spec0["struct_gain"] == 1.0 and spec0["struct_gain_bands"] == 2  # defaults
        cfg = _cfg()
        cfg.prior.struct_gain = 2.5
        cfg.prior.struct_gain_bands = 3
        spec = _spec(cfg)
        assert spec["struct_gain"] == 2.5 and spec["struct_gain_bands"] == 3

    def test_unit_gain_is_byte_identical(self):
        cfg = _cfg()
        cfg.prior.struct_gain = 1.0
        spec0, spec_off = _spec(), _spec(cfg)
        torch.manual_seed(0)
        batch, cond = self._hill_inputs(spec0)
        r0 = compute_prior_residual(spec0, batch, cond)
        assert torch.equal(r0, compute_prior_residual(spec_off, batch, cond))

    def test_raises_fine_band_energy_leaves_coarse(self):
        from vernier.metrics import atrous_bands, fineband_energy

        cfg = _cfg()
        cfg.prior.struct_gain = 2.0
        cfg.prior.struct_gain_bands = 2
        spec1, spec2 = _spec(), _spec(cfg)
        torch.manual_seed(0)
        batch, cond = self._hill_inputs(spec1)
        r1 = compute_prior_residual(spec1, batch, cond)
        r2 = compute_prior_residual(spec2, batch, cond)
        uv = list(spec1["uv_idx"])
        # fine-band energy of the wind channels strictly rises (2 finest octaves, gain 2)
        f1 = fineband_energy(r1[:, uv], n_oct=2).sum()
        f2 = fineband_energy(r2[:, uv], n_oct=2).sum()
        assert f2 > f1 * 1.5
        # coarse/mean band untouched: stripping the amplified fine content (sg * the 2 finest
        # octaves of r1) off r2 recovers r1's coarse a-trous residual byte-exactly — i.e.
        # r2 == r1_coarse + 2 * (b0 + b1), the reconstruction leaves the coarse band as-is.
        # (A re-decomposition of r2 would NOT match r1's coarse band, since à-trous is not
        # orthogonal and amplified fine energy leaks into the coarse residual — the invariant
        # lives in the reconstruction basis, not a fresh split.)
        b, c, t, h, w = r1[:, uv].shape
        bands = atrous_bands(r1[:, uv].reshape(b * c * t, 1, h, w), 2)  # fine->coarse of r1
        coarse = bands[-1]
        fine = bands[0] + bands[1]
        recovered_coarse = r2[:, uv].reshape(b * c * t, 1, h, w) - 2.0 * fine
        assert torch.allclose(recovered_coarse, coarse, atol=1e-5)

    def test_touches_wind_channels_only(self):
        # 4-channel [t2m, td, u10, v10] recipe: struct_gain scales the wind slice, thermo left.
        cfg = _cfg4()
        cfg.prior.struct_gain = 3.0
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        hill = 500.0 * torch.exp(-((x - 32).square() + (y - 32).square()) / (2 * 8.0**2))
        spec1, spec2 = _spec4(), _spec4(cfg)
        torch.manual_seed(0)
        batch: dict = {}
        terr = torch.zeros(2, 4, 1, 64, 64)
        terr[:, 0] = (hill - spec1["elev_mean"]) / spec1["elev_std"]
        cond = {"terrain": terr, "hrrr": torch.randn(2, 4, 1, 9, 9) * 0.3}
        r1 = compute_prior_residual(spec1, batch, cond)
        r2 = compute_prior_residual(spec2, batch, cond)
        for _var, ci in spec1["thermo_pred"].items():
            assert torch.allclose(r2[:, ci], r1[:, ci], atol=1e-6)  # thermo untouched
        assert not torch.allclose(r2[:, list(spec1["uv_idx"])], r1[:, list(spec1["uv_idx"])])  # wind changed


class _StubModel4(_StubModel):
    def __init__(self):
        super().__init__()
        self.input_configs = {
            "xt": _StubInput([4, 1, 64, 64]),
            "terrain": _StubInput([4, 1, 64, 64]),
            "hrrr": _StubInput([4, 1, 9, 9]),
        }


def _cfg4(**over):
    """4-channel [t2m, td, u10, v10] recipe (the prior_thermo_terrain shape)."""
    cfg = _cfg(**over)
    cfg.dataset.datasets.hrrr.data_vars = OmegaConf.create({"lr": ["t2m", "td", "u10", "v10"]})
    return cfg


def _spec4(cfg=None):
    return build_prior_spec(
        cfg or _cfg4(), _StubModel4(), {"xt": ["t2m", "td", "u10", "v10"]}, ["xt"], torch.device("cpu"), verbose=False
    )


class TestThermoPriorGlue:
    def test_spec_resolves_thermo_channels_and_stats(self):
        spec = _spec4()
        assert spec is not None
        assert spec["thermo_pred"] == {"t2m": 0, "td": 1} and spec["uv_idx"] == (2, 3)
        assert spec["thermo_bg"] == {"t2m": 0, "td": 1}
        assert set(spec["thermo_bg_stats"]) == {"t2m", "td"} and set(spec["thermo_resid_stats"]) == {"t2m", "td"}
        assert spec["tcfg"].gamma_t > 0 and spec["tcfg"].gamma_td > 0

    def test_wind_only_recipe_unchanged(self):
        spec = _spec()  # 2-channel recipe: thermo stays inert even with default gammas
        assert spec is not None and spec["thermo_pred"] == {}

    def test_thermo_off_when_gammas_zero(self):
        cfg = _cfg4()
        cfg.prior.thermo = OmegaConf.create({"gamma_t": 0.0, "gamma_td": 0.0})
        spec = _spec4(cfg)
        assert spec is not None and spec["thermo_pred"] == {}

    def test_gamma_td_up_reaches_tcfg(self):
        spec = _spec4()
        assert spec is not None and spec["tcfg"].gamma_td_up is None  # default: one td lapse
        cfg = _cfg4()
        cfg.prior.thermo = OmegaConf.create({"gamma_t": 0.0, "gamma_td": 0.0, "gamma_td_up": 0.0018})
        spec = _spec4(cfg)  # the split slope alone activates the thermo channels
        assert spec is not None and spec["thermo_pred"] == {"t2m": 0, "td": 1}
        assert spec["tcfg"].gamma_td_up == pytest.approx(0.0018)

    def test_missing_bg_var_errors(self):
        cfg = _cfg4()
        cfg.dataset.datasets.hrrr.data_vars = OmegaConf.create({"lr": ["t2m", "u10", "v10"]})  # td missing
        with pytest.raises(ValueError, match="td"):
            _spec4(cfg)

    def test_stab_knobs_require_thermo_child(self):
        cfg = _cfg4()
        cfg.prior.thermo = OmegaConf.create({"gamma_t": 0.0065, "gamma_t_stab": 0.003})
        with pytest.raises(ValueError, match="hrrr_thermo"):
            _spec4(cfg)

    def test_skin_t_only_child_sources_t2m_from_hrrr(self):
        # 4-channel recipe: hrrr carries t2m, so the thermo child is skin_t-ONLY (the
        # loader forbids one store feeding a var twice) and dtemp's t2m side comes from
        # the de-normalized hrrr conditioner (prior_thermo_terrain wiring).
        cfg = _cfg4()
        cfg.prior.thermo = OmegaConf.create({"gamma_t": 0.0065, "gamma_t_stab": 0.003})
        cfg.dataset.datasets["hrrr_thermo"] = OmegaConf.create(
            {"normalize": False, "grid_res_m": 3000.0, "data_vars": {"hrrr_thermo": ["skin_t"]}}
        )
        spec = _spec4(cfg)
        assert spec is not None and spec["thermo_idx"] == [-1, 0]
        hi, tm_m, tm_s = spec["dtemp_t2m_hrrr"]
        assert hi == 0 and tm_s > 0  # hrrr's t2m channel + its de-norm stats
        # residual core consumes the mixed-source dtemp (coarse skin_t child, fine hrrr t2m)
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        hill = 500.0 * torch.exp(-((x - 32).square() + (y - 32).square()) / (2 * 8.0**2))
        batch, cond = self._batch_cond(spec, elev=hill)
        batch["hrrr_thermo"] = torch.full((2, 1, 1, 9, 9), 280.0).half()  # coarse native skin_t
        out = compute_prior_residual(spec, batch, cond)
        assert out.shape == (2, 4, 1, 64, 64) and torch.isfinite(out).all()

    def test_hrrr_thermo_nan_hole_guard(self):
        # Coarse thermo extras ship zero-filled at holes with a companion finite mask. A garbage
        # skin_t at a masked cell would give a huge dtemp and saturate every dtemp-driven term;
        # prior_residual_core pins skin_t := t2m there so dtemp == 0 and the terms stay INERT.
        # Baseline: skin_t == t2m everywhere -> dtemp 0 -> gamma_t_stab inert.
        # Hole run: skin_t garbage at one coarse cell but masked out -> guard heals it -> IDENTICAL.
        cfg = _cfg4()
        cfg.prior.thermo = OmegaConf.create({"gamma_t": 0.0065, "gamma_t_stab": 0.004, "gamma_td": 0.0018})
        cfg.dataset.datasets["hrrr_thermo"] = OmegaConf.create(
            {"normalize": False, "grid_res_m": 3000.0, "data_vars": {"hrrr_thermo": ["t2m", "skin_t"]}}
        )
        spec = _spec4(cfg)
        assert spec is not None and spec["thermo_idx"] == [0, 1]
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        hill = 500.0 * torch.exp(-((x - 32).square() + (y - 32).square()) / (2 * 8.0**2))
        batch, cond = self._batch_cond(spec, elev=hill)
        thermo = torch.full((2, 2, 1, 9, 9), 285.0)  # t2m == skin_t everywhere -> dtemp 0
        batch["hrrr_thermo"] = thermo.clone().half()
        r_base = compute_prior_residual(spec, batch, cond)
        # Punch a hole: garbage skin_t at coarse cell (4,4), masked invalid on the skin_t channel.
        holed = thermo.clone()
        holed[:, 1, :, 4, 4] = 999.0  # absurd skin_t -> dtemp ~ +700 K without the guard
        mask = torch.ones(2, 2, 1, 9, 9, dtype=torch.bool)
        mask[:, 1, :, 4, 4] = False  # skin_t invalid there (companion finite mask)
        batch["hrrr_thermo"] = holed.half()
        batch["hrrr_thermo_mask"] = mask
        r_hole = compute_prior_residual(spec, batch, cond)
        assert torch.isfinite(r_hole).all()
        assert torch.equal(r_hole, r_base)  # garbage healed to dtemp=0 -> byte-identical

    def test_as_mean_activates_spec_under_target_zero(self):
        # prior.as_mean must build the spec even when phys.target != prior (the damping
        # arm runs target=zero) — the shift needs the prior every step regardless.
        cfg = _cfg4()
        cfg.phys = OmegaConf.create({"weight": 0.3, "target": "zero"})
        cfg.prior.as_mean = True
        spec = _spec4(cfg)
        assert spec is not None and spec["as_mean"] is True
        cfg2 = _cfg4()
        cfg2.phys = OmegaConf.create({"weight": 0.3, "target": "zero"})
        assert _spec4(cfg2) is None  # without the flag, target=zero builds no spec

    def test_as_mean_vars_subset_masks_the_shift(self):
        # Hybrid: prior.as_mean_vars=[t2m, td] shifts ONLY the thermo channels — the
        # shift field (compute_prior_shift) must be zero on u10/v10 and gain-free.
        from vernier.prior_spec import compute_prior_shift

        cfg = _cfg4()
        cfg.phys = OmegaConf.create({"weight": 1.5, "target": "prior"})
        cfg.prior.as_mean = True
        cfg.prior.as_mean_vars = ["t2m", "td"]
        cfg.prior.gain = 2.5  # matching over-drive — must NOT leak into the shift
        spec = _spec4(cfg)
        assert spec is not None and spec["as_mean_vars"] == ["t2m", "td"] and spec["as_mean_idx"] == [0, 1]
        assert spec["as_mean_chan"].flatten().tolist() == [1.0, 1.0, 0.0, 0.0]
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        hill = 500.0 * torch.exp(-((x - 32).square() + (y - 32).square()) / (2 * 8.0**2))
        batch, cond = self._batch_cond(spec, elev=hill)
        sh = compute_prior_shift(spec, batch, cond)
        assert torch.all(sh[:, 2:] == 0), "wind channels must not be shifted"
        r_nogain = compute_prior_residual(spec, batch, cond, apply_gain=False)
        assert torch.equal(sh[:, :2], r_nogain[:, :2]), "shift must be the gain-free residual"
        r_gain = compute_prior_residual(spec, batch, cond)
        assert not torch.allclose(r_gain[:, 2:], r_nogain[:, 2:]), "gain=2.5 must still drive the matching path"

    def test_as_mean_vars_unknown_var_errors(self):
        cfg = _cfg4()
        cfg.phys = OmegaConf.create({"weight": 0.3, "target": "zero"})
        cfg.prior.as_mean = True
        cfg.prior.as_mean_vars = ["ws"]
        with pytest.raises(ValueError, match="as_mean_vars"):
            _spec4(cfg)

    def test_skin_t_only_child_without_hrrr_t2m_errors(self):
        # wind-only recipe (hrrr = u10/v10): a skin_t-only child leaves dtemp with no t2m
        cfg = _cfg()
        cfg.prior.speed_k1 = 0.2
        cfg.dataset.datasets["hrrr_thermo"] = OmegaConf.create(
            {"normalize": False, "grid_res_m": 3000.0, "data_vars": {"hrrr_thermo": ["skin_t"]}}
        )
        with pytest.raises(ValueError, match="t2m"):
            _spec(cfg)

    def _batch_cond(self, spec, b=2, hw=64, elev=None):
        batch: dict = {}
        terr = torch.zeros(b, 4, 1, hw, hw)
        if elev is None:
            elev = torch.zeros(hw, hw)
        terr[:, 0] = (elev - spec["elev_mean"]) / spec["elev_std"]
        cond = {"terrain": terr, "hrrr": torch.randn(b, 4, 1, 9, 9) * 0.3}
        return batch, cond

    def test_residual_fills_thermo_channels(self):
        spec = _spec4()
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        hill = 500.0 * torch.exp(-((x - 32).square() + (y - 32).square()) / (2 * 8.0**2))
        batch, cond = self._batch_cond(spec, elev=hill)
        out = compute_prior_residual(spec, batch, cond)
        assert out.shape == (2, 4, 1, 64, 64) and torch.isfinite(out).all()
        assert out[:, 0].abs().max() > 0 and out[:, 1].abs().max() > 0  # lapse over real relief

    def test_flat_terrain_thermo_residual_is_zero(self):
        # flat world -> dh == 0 -> prior == interp -> ZERO z-residual: under the
        # no-mean-subtraction convention r = (prior - interp)/sigma, a do-nothing prior
        # exactly matches the r=0 baseline (prediction = interp + mu, the climatological
        # bias correction is credited to the prior, not double-subtracted).
        spec = _spec4()
        batch, cond = self._batch_cond(spec)
        # deterministic thermo background (z=0 -> climatological means, td safely below t2m)
        # so the saturation cap stays inert
        cond["hrrr"][:, :2] = 0.0
        out = compute_prior_residual(spec, batch, cond)
        for _var, ci in spec["thermo_pred"].items():
            assert out[:, ci].abs().max() < 1e-5

    def test_gain_scales_wind_channels_only(self):
        cfg = _cfg4()
        cfg.prior.gain = 2.0
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        hill = 500.0 * torch.exp(-((x - 32).square() + (y - 32).square()) / (2 * 8.0**2))
        spec1, spec2 = _spec4(), _spec4(cfg)
        torch.manual_seed(0)
        batch, cond = self._batch_cond(spec1, elev=hill)
        r1 = compute_prior_residual(spec1, batch, cond)
        r2 = compute_prior_residual(spec2, batch, cond)
        assert torch.allclose(r2[:, :2], r1[:, :2])  # thermo untouched
        assert torch.allclose(r2[:, 2:], r1[:, 2:] * 2.0, atol=1e-5)  # wind over-driven

    def test_thermo_gain_scales_the_zero_centered_residual(self):
        # prior.thermo.gain over-drives the thermo residual (zero-centered under the
        # no-mean convention, so a raw scale IS a structure scale), wind untouched.
        cfg = _cfg4()
        cfg.prior.thermo = OmegaConf.create({"gamma_t": 0.0065, "gamma_td": 0.0018, "gain": 2.0})
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        hill = 500.0 * torch.exp(-((x - 32).square() + (y - 32).square()) / (2 * 8.0**2))
        spec1, spec2 = _spec4(), _spec4(cfg)
        assert spec2["thermo_gain"] == 2.0
        batch, cond = self._batch_cond(spec1, elev=hill)
        cond["hrrr"][:, :2] = 0.0  # keep the td cap inert so the scaling law is exact
        r1 = compute_prior_residual(spec1, batch, cond)
        r2 = compute_prior_residual(spec2, batch, cond)
        assert torch.allclose(r2[:, 2:], r1[:, 2:], atol=1e-6)  # wind untouched
        for _var, ci in spec1["thermo_pred"].items():
            assert torch.allclose(r2[:, ci], r1[:, ci] * 2.0, atol=1e-5)


class TestConditionerDtemp:
    """dtemp = skin_t − t2m read off the model's own conditioner streams: the thermo prior's
    stability knobs need no hrrr_thermo child when the hrrr / hrrr_cond children carry t2m + skin_t."""

    @staticmethod
    def _cfg4(**over):
        cfg = _cfg(**over)
        cfg.dataset.datasets.hrrr.data_vars.lr = ["t2m", "td", "u10", "v10"]
        cfg.dataset.datasets["hrrr_cond"] = {
            "name": "hrrr_an",
            "data_vars": {"hrrr_cond": ["cloud_cover", "skin_t", "sp"]},
        }
        cfg.prior.thermo = {"gamma_t": 0.004, "gamma_td": 0.0035, "gamma_t_stab": 0.005}
        return cfg

    @staticmethod
    def _model4():
        m = _StubModel()
        m.input_configs = {
            "xt": _StubInput([4, 1, 64, 64]),
            "terrain": _StubInput([4, 1, 64, 64]),
            "hrrr": _StubInput([4, 1, 9, 9]),
            "hrrr_cond": _StubInput([3, 1, 9, 9]),
        }
        return m

    def _spec4(self, cfg):
        return build_prior_spec(
            cfg, self._model4(), {"xt": ["t2m", "td", "u10", "v10"]}, ["xt"], torch.device("cpu"), verbose=False
        )

    def test_source_is_found_by_name_on_either_stream(self):
        from vernier.prior_spec import conditioner_dtemp_source

        src = conditioner_dtemp_source(self._cfg4())
        assert src == {"t2m": ("hrrr", 0, "hrrr_an"), "skin_t": ("hrrr_cond", 1, "hrrr_an")}
        assert conditioner_dtemp_source(_cfg()) is None  # wind-only: no t2m, no skin_t

    def test_spec_reads_dtemp_off_the_conditioner_when_no_thermo_child(self):
        cfg = self._cfg4()
        spec = self._spec4(cfg)
        assert spec["thermo_key"] is None and spec["dtemp_t2m_hrrr"] is None
        dc = spec["dtemp_cond"]
        assert dc["t2m"][:2] == ("hrrr", 0) and dc["skin_t"][:2] == ("hrrr_cond", 1)
        assert all(s > 0 for _, _, _m, s in dc.values())
        assert "hrrr_thermo" not in prior_extra_dataset_keys(cfg)  # the gate mirrors the spec

    def test_conditioner_dtemp_wins_over_a_composed_thermo_child(self):
        # prior_extra_dataset_keys does not ship the child when the conditioner supplies dtemp, so
        # the spec must not read it either (it would be a missing batch key: dtemp silently off)
        cfg = self._cfg4()
        cfg.dataset.datasets["hrrr_thermo"] = {"normalize": False, "data_vars": {"hrrr_thermo": ["skin_t"]}}
        spec = self._spec4(cfg)
        assert spec["thermo_key"] is None and spec["dtemp_cond"] is not None
        assert "hrrr_thermo" not in prior_extra_dataset_keys(cfg)

    @pytest.mark.parametrize("thermo_stab", [True, False])
    def test_speed_factor_reads_dtemp_off_the_conditioner(self, thermo_stab):
        """prior.speed_k1 (bulk speed factor) takes dtemp like the thermo knobs: off the conditioner
        streams, no hrrr_thermo child."""
        cfg = self._cfg4()
        if not thermo_stab:
            cfg.prior.thermo = {"gamma_t": 0.004, "gamma_td": 0.0035, "gamma_t_stab": 0.0}
        cfg.prior.speed_k0 = -0.1
        cfg.prior.speed_k1 = 0.2
        spec = self._spec4(cfg)
        assert spec["thermo_key"] is None and spec["dtemp_cond"] is not None
        assert spec["cfg"].speed_k1 == pytest.approx(0.2) and spec["cfg"].speed_k0 == pytest.approx(-0.1)
        assert "hrrr_thermo" not in prior_extra_dataset_keys(cfg)

    def test_prior_physics_inputs_denormalizes_dtemp_from_the_streams(self):
        from vernier.data.transforms import _mean_std
        from vernier.prior_spec import prior_physics_inputs

        cfg = self._cfg4()
        spec = self._spec4(cfg)
        b, hw = 2, 64
        g = torch.Generator().manual_seed(0)
        hrrr = torch.randn(b, 4, 1, 9, 9, generator=g)
        hrrr_cond = torch.randn(b, 3, 1, 9, 9, generator=g)
        hrrr_cond[1, 1] = -50.0  # a zero-filled hole after normalization would sit far below 100 K
        cond = {
            "terrain": torch.cat(
                [300 + 50 * torch.rand(b, 1, 1, hw, hw, generator=g), torch.zeros(b, 3, 1, hw, hw)], 1
            ),
            "hrrr": hrrr,
            "hrrr_cond": hrrr_cond,
        }
        pin = prior_physics_inputs(spec, {}, cond, spec["cfg"])
        (tm,), (ts,) = _mean_std("hrrr_an", ["t2m"])
        (sm,), (ss,) = _mean_std("hrrr_an", ["skin_t"])
        assert torch.allclose(pin["t2m"], hrrr[:, 0] * ts + tm)
        assert torch.allclose(pin["skin_t"][0], hrrr_cond[0, 1] * ss + sm)
        assert torch.equal(pin["skin_t"][1], pin["t2m"][1])  # hole guard: dtemp = 0 where skin_t is a fill
