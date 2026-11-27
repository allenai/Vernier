"""The physics-mean recipe's train-side glue: Hydra composition, startup validation, and
end-to-end behavior through a REAL backbone (wiki/physics/head/wind_head.md).

The physics contract is pinned by tests/physics/test_wind_head.py; the solver-mode
registry by tests/test_solver_modes.py. Here we check that the phys_mean master composes
into the intended recipe, that every invalid combination — including the removed 2026-08
head-experiment knobs — fails EARLY with a specific message, and that
``predict_phys_head`` delivers the detached mean plus a trainable residual on both
backbones.

Everything runs on CPU with tiny synthetic tensors — no weka, no GPU.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from hydra.utils import instantiate

from vernier.phys_head import build_phys_head_spec, predict_phys_head
from vernier.physics import WindPriorConfig, solver_knobs
from vernier.train import load_cfg

PX, HRRR_PX, B = 32, 4, 2


# ---------------------------------------------------------------------------
# Hydra composition + invalid-combination validation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# synthetic batch fixtures (no data, no GPU)
# ---------------------------------------------------------------------------


def _fake_prior_spec(px: int = PX, hrrr_px: int = HRRR_PX, solver: str = "mass") -> dict:
    """The subset of build_prior_spec's output the recipe reads, with unit stats so the
    de-normalized physical fields are exactly the tensors we hand in."""
    cfg = WindPriorConfig(
        projection="mesh",
        jh_enabled=False,
        proj3d_layers=4,
        proj3d_iters=25,
        proj3d_tol=1e-4,
        h_b=219.7,
        H0=3544.0,
        rough_gamma=0.9334,
        proj3d_alpha=0.2983,
        **solver_knobs(solver),
    )
    one = torch.ones(1, 2, 1, 1, 1)
    return {
        "cfg": cfg,
        "dx": 100.0,
        "upsample_mode": "bicubic",
        "elev_idx": 0,
        "elev_mean": 0.0,
        "elev_std": 1.0,
        "hrrr_uv": (0, 1),
        "hrrr_mean": torch.zeros(1, 2, 1, 1, 1),
        "hrrr_std": one,
        "rough_key": "roughness",
        "rough_idx": (0, 1, 2),
        "uv_idx": (0, 1),
        "n_pred": 2,
        "resid_mean": torch.zeros(1, 2, 1, 1, 1),  # zero-mean: scale-only decode
        "resid_std": 1.5 * one,
    }


def _fake_inputs(model, px: int = PX, hrrr_px: int = HRRR_PX, b: int = B):
    g = torch.Generator().manual_seed(0)
    cond = {
        "terrain": torch.cat(
            [300.0 + 400.0 * torch.rand(b, 1, 1, px, px, generator=g), torch.zeros(b, 3, 1, px, px)], dim=1
        ),
        "hrrr": torch.randn(b, 2, 1, hrrr_px, hrrr_px, generator=g),
        "rough": torch.randn(b, 3, 1, px, px, generator=g),
        "hrrr_cond": torch.randn(b, 6, 1, hrrr_px, hrrr_px, generator=g),
        "aef": torch.randn(b, 64, 1, px, px, generator=g),
    }
    cond = {k: v for k, v in cond.items() if k in model.input_configs}
    batch = {
        "roughness": torch.stack(
            [
                0.03 + 0.3 * torch.rand(b, 1, px, px, generator=g),
                torch.zeros(b, 1, px, px),
                0.05 + 0.1 * torch.rand(b, 1, px, px, generator=g),
            ],
            dim=1,
        )
    }
    meta = {k: torch.full((b,), v) for k, v in (("lat", 40.0), ("lon", -105.0), ("doy", 180.0), ("hour", 12.0))}
    meta["lead_hour"] = torch.full((b,), 6.0)
    targets = {"xt": torch.zeros(b, 2, 1, px, px)}
    tgt = torch.randn(b, 2, 1, px, px, generator=g)
    mask = torch.zeros(b, 1, 1, px, px, dtype=torch.bool)
    mask[:, :, :, ::7, ::7] = True  # a sparse station scatter
    return cond, batch, meta, targets, tgt, mask


def _perturb(model, scale: float = 0.02):
    """Move the model OFF its zero-init output head.

    ``zero_init_output=true`` makes the delivered field exactly the mean at step 0
    (which is the point — see test_physics_mean_delivers_the_mean_plus_residual). But it
    also makes every squared-error gradient vanish identically at init, so a gradient
    test run on a fresh model would pass while exercising almost nothing. Perturbing the
    weights puts the model in the state training actually spends its life in."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))
    return model


def _model_and_spec(size: str, solver: str = "mass", extra: tuple = ()):
    cfg = load_cfg(
        [
            *extra,
            f"model/size={size}",
            f"phys_head.solver={solver}",
            # keep the CPU test session eager: compile is covered by its own test, and
            # wrapping the kernels here would slow every later test in the process
            "phys_head.compile_solver=false",
            f"sizes.xt_size=[2,1,{PX},{PX}]",
            f"sizes.terrain_size=[4,1,{PX},{PX}]",
            f"sizes.rough_size=[3,1,{PX},{PX}]",
            f"sizes.hrrr_size=[2,1,{HRRR_PX},{HRRR_PX}]",
            f"sizes.hrrr_cond_size=[6,1,{HRRR_PX},{HRRR_PX}]",
            "backbone_dim=32",
            "num_blocks=2",
            "num_heads=2",
        ],
        config_name="phys_mean",
    )
    model = instantiate(cfg.model)
    spec = build_phys_head_spec(cfg, _fake_prior_spec(solver=solver), model)
    return model, spec


# ---------------------------------------------------------------------------
# the physics_mean contract: detached mean + trainable residual
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# the optional loss terms (default OFF — but they must WORK when turned on)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# model-visible input toggles (rough / aef / aux; terrain non-droppable)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# conditioner=hrrr_an mode: store dedup + skill-key tagging + solver_iters
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# conditioner=hrrr_fc mode: the forecast-background physics mean (phys_mean_fc)
# ---------------------------------------------------------------------------


def test_fc_leak_guard_treats_null_as_off():
    """An explicit ``null`` on an analysis-store knob counts as off; a non-off value is still caught."""
    from omegaconf import OmegaConf

    from vernier.phys_head import _ANALYSIS_THERMO_KNOBS, _require_forecast_safe_prior

    prior: dict = {"thermo": {}}
    for dotted in _ANALYSIS_THERMO_KNOBS:
        node = prior["thermo"] if dotted.startswith("thermo.") else prior
        node[dotted.split(".")[-1]] = None
    _require_forecast_safe_prior(OmegaConf.create({"prior": prior}))
    prior["stab_k"] = 0.3
    with pytest.raises(ValueError, match=r"prior\.stab_k=0\.3"):
        _require_forecast_safe_prior(OmegaConf.create({"prior": prior}))


def test_skill_keys_follow_the_conditioner_tag():
    """_combine_val_metrics(cond_tag='an') logs the hrrr-background skill as skill/an
    (and <tag>-physics) so analysis-conditioned runs line up with forecast runs'
    skill/an; the default stays skill/fc."""
    from vernier.train import _combine_val_metrics

    sums = {"val/mse": 1.0, "val/hrrr/mse": 4.0, "val/u10/mse": 1.0, "val/hrrr/u10/mse": 2.0, "val/prior/mse": 2.0}
    sample = {"sums": sums, "counts": {k: 1.0 for k in sums}, "img": {}, "img_n": 0}
    out_fc = _combine_val_metrics({}, 0.0, dict(sample), 0, False)
    assert out_fc["val/skill/fc"] == 0.75 and "val/skill/fc-physics" in out_fc and "val/skill/an" not in out_fc
    out_an = _combine_val_metrics({}, 0.0, dict(sample), 0, False, cond_tag="an")
    assert out_an["val/skill/an"] == 0.75 and out_an["val/u10/skill/an"] == 0.5
    assert "val/skill/an-physics" in out_an and "val/skill/fc" not in out_an


# ---------------------------------------------------------------------------
# sample viz (vernier/phys_viz.py) — the three-conceptual-row figure
# ---------------------------------------------------------------------------


def test_phys_figure_rejects_a_mis_shaped_field():
    pytest.importorskip("cartopy")
    from vernier.phys_viz import render_phys_sample

    with pytest.raises(ValueError, match=r"must be \(C, H, W\)"):
        render_phys_sample(
            fields={"Bad": (torch.zeros(2, 1, PX, PX), 0, 0)},
            terrain=None,
            aef=None,
            var_names=["u10", "v10"],
            view_extent=(-1.05e6, -1.02e6, 5.0e5, 5.3e5),
        )


def test_phys_figure_takes_an_aef_panel():
    """AEF is (C, H, W) here too — the frame axis is dropped by the caller, and a 4-D
    field is rejected rather than silently mis-rendered as an RGB composite."""
    pytest.importorskip("cartopy")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vernier.phys_viz import render_phys_sample

    common: dict[str, Any] = dict(
        fields={"HRRR_fc": (torch.zeros(2, PX, PX), 0, 0)},
        var_names=["u10", "v10"],
        view_extent=(-1.05e6, -1.02e6, 5.0e5, 5.3e5),
    )
    fig = render_phys_sample(terrain=torch.rand(4, PX, PX), aef=torch.rand(20, PX, PX), **common)
    plt.close(fig)
    with pytest.raises(ValueError, match=r"aef must be \(C, H, W\)"):
        render_phys_sample(terrain=None, aef=torch.rand(20, 1, PX, PX), **common)


def test_phys_ensemble_reuses_member_zero_color_scales():
    """Changing W&B's ensemble Example Index must not rescale any field panel."""
    pytest.importorskip("cartopy")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vernier.phys_viz import INPUT, OUTPUT, phys_sample_color_scales, render_phys_sample

    background = torch.stack(
        [torch.linspace(-2.0, 2.0, PX * PX).reshape(PX, PX), torch.linspace(-1.0, 3.0, PX * PX).reshape(PX, PX)]
    )
    member0 = background + 0.5
    member1 = background * 20.0  # would force very different limits if independently scaled
    fields0 = {"HRRR_an": (background, INPUT, 0), "Generated": (member0, OUTPUT, 0)}
    fields1 = {"HRRR_an": (background, INPUT, 0), "Generated": (member1, OUTPUT, 0)}
    terrain = torch.stack([torch.linspace(0.0, 1000.0, PX * PX).reshape(PX, PX)] * 4)
    scales = phys_sample_color_scales(fields=fields0, terrain=terrain, var_names=["u10", "v10"])
    assert (
        scales.variable_ranges
        != phys_sample_color_scales(fields=fields1, terrain=terrain, var_names=["u10", "v10"]).variable_ranges
    )

    common: dict[str, Any] = dict(
        terrain=terrain,
        aef=None,
        var_names=["u10", "v10"],
        view_extent=(-1.05e6, -1.02e6, 5.0e5, 5.3e5),
        color_scales=scales,
    )
    fig0 = render_phys_sample(fields=fields0, **common)
    fig1 = render_phys_sample(fields=fields1, **common)

    def _field_clims(fig):
        return {
            ax.get_title(): ax.images[0].get_clim()
            for ax in fig.axes
            if ax.images and ax.get_title().endswith((" u10", " v10"))
        }

    def _vector_clims(fig):
        return {
            ax.get_title(): next(c for c in ax.collections if c.__class__.__name__ == "Quiver").get_clim()
            for ax in fig.axes
            if ax.get_title().endswith(" wind vector")
        }

    assert _field_clims(fig0) == _field_clims(fig1)
    assert _vector_clims(fig0) == _vector_clims(fig1)
    assert set(_field_clims(fig0)) == {"HRRR_an u10", "HRRR_an v10", "Generated u10", "Generated v10"}
    plt.close(fig0)
    plt.close(fig1)


def test_phys_figure_collapses_unused_cells():
    """2026-08-26: absent panels REMOVE their cells — empty conceptual columns vanish
    and sub-rows compact — so a minimal (no-phys) run renders a tight grid, not a grid
    of placeholders."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vernier.phys_viz import INPUT, OUTPUT, render_phys_sample

    g = torch.Generator().manual_seed(0)
    f = torch.randn(2, PX, PX, generator=g)
    mask = torch.zeros(1, PX, PX, dtype=torch.bool)
    mask[:, ::7, ::7] = True
    fields = {
        "HRRR_an": (torch.randn(2, HRRR_PX, HRRR_PX, generator=g), INPUT, 0),
        "Stations": ((f, mask), OUTPUT, 1),
        "Generated": (f + 0.1, OUTPUT, 2),
    }
    fig = render_phys_sample(
        fields=fields,
        stations=(f, mask),
        terrain=None,
        aef=None,
        var_names=["u10", "v10"],
        view_extent=(-1.05e6, -1.02e6, 5.0e5, 5.3e5),
        struct_payload={},
        struct_bands=[(100.0, 400.0)],
    )
    titles = {ax.get_title() for ax in fig.axes if ax.get_title()}
    assert any(t.startswith("Generated") for t in titles) and any(t.startswith("HRRR_an") for t in titles)
    # SIM column absent, INPUT has 1 sub-row, OUTPUT has 2 -> no placeholder dashes drawn
    assert not any("—" in (t.get_text() or "") for ax in fig.axes for t in ax.texts)
    plt.close(fig)


# ---------------------------------------------------------------------------
# objective=fm: flow matching around the mean (2026-08-31)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4-var recipe (phys_mean_fc_4vars): wind through the solver, thermo around the
# interpolated background (mean_z == 0 on those channels)
# ---------------------------------------------------------------------------


def _fake_prior_spec_4vars(solver: str = "mass", thermo: bool = True) -> dict:
    """build_prior_spec's shape for [t2m, td, u10, v10]: wind at channels (2, 3), resid_mean/std
    for the wind pair only. ``thermo=True`` adds the thermo prior block (unit hrrr stats, 4 K /
    5 K sigmas); ``False`` = thermo prior inactive."""
    from vernier.physics import ThermoPriorConfig

    spec = _fake_prior_spec(solver=solver)
    spec.update({"uv_idx": (2, 3), "n_pred": 4, "hrrr_uv": (2, 3)})
    if thermo:
        spec.update(
            {
                "thermo_pred": {"t2m": 0, "td": 1},
                "thermo_bg": {"t2m": 0, "td": 1},
                "thermo_bg_stats": {"t2m": (0.0, 1.0), "td": (0.0, 1.0)},
                "thermo_resid_stats": {"t2m": (0.0, 4.0), "td": (0.0, 5.0)},
                "tcfg": ThermoPriorConfig(gamma_t=0.003981, gamma_td=0.003476),
            }
        )
    return spec


def _fake_inputs_4vars(model, px: int = PX, hrrr_px: int = HRRR_PX, b: int = B):
    cond, batch, meta, targets, _tgt, mask = _fake_inputs(model, px, hrrr_px, b)
    g = torch.Generator().manual_seed(2)
    cond["hrrr"] = torch.randn(b, 4, 1, hrrr_px, hrrr_px, generator=g)
    if "hrrr_cond" in cond:  # hrrr_cond_vars shrinks to 4 once t2m/td move to the primary
        cond["hrrr_cond"] = torch.randn(b, 4, 1, hrrr_px, hrrr_px, generator=g)
    targets = {"xt": torch.zeros(b, 4, 1, px, px)}
    tgt = torch.randn(b, 4, 1, px, px, generator=g)
    return cond, batch, meta, targets, tgt, mask


def _model_and_spec_4vars(size: str, thermo: bool = True):
    cfg = load_cfg(
        [
            f"model/size={size}",
            "phys_head.solver=mass",
            "phys_head.compile_solver=false",
            f"sizes.xt_size=[4,1,{PX},{PX}]",
            f"sizes.terrain_size=[4,1,{PX},{PX}]",
            f"sizes.hrrr_size=[4,1,{HRRR_PX},{HRRR_PX}]",
            f"sizes.hrrr_cond_size=[4,1,{HRRR_PX},{HRRR_PX}]",
            f"sizes.aef_size=[64,1,{PX},{PX}]",
            "backbone_dim=32",
            "num_blocks=2",
            "num_heads=2",
        ],
        config_name="phys_mean_fc_4vars",
    )
    model = instantiate(cfg.model)
    spec = build_phys_head_spec(cfg, _fake_prior_spec_4vars(thermo=thermo), model)
    assert spec["uv_idx"] == (2, 3) and spec["n_pred"] == 4
    return model, spec


def test_phys_figure_4vars_inline_in_either_channel_order():
    """4-var recipes: ONE fields block — every cell is u10 | v10 | wind_speed | quiver, then
    t2m | td on the right — laid out by NAME, so the extra-vars order [t2m, td, u10, v10] and
    the temperature_mode order [u10, v10, t2m, td] render the same panels in the same places."""
    pytest.importorskip("cartopy")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vernier.phys_viz import INPUT, OUTPUT, derived_sample_fields, render_phys_sample

    g = torch.Generator().manual_seed(4)
    uv = torch.randn(2, PX, PX, generator=g)
    t = 280.0 + 5.0 * torch.randn(2, PX, PX, generator=g)
    mask = torch.zeros(1, PX, PX, dtype=torch.bool)
    mask[:, ::7, ::7] = True

    def render(order):
        by = {"u10": uv[0], "v10": uv[1], "t2m": t[0], "td": t[1]}

        def field(shift=0.0):
            return torch.stack([by[v] + shift for v in order])

        fields = {
            "HRRR_fc": (field()[:, ::8, ::8], INPUT, 0),
            "Forecast physics": (field(-0.5), INPUT, 1),  # wind solve + thermo lapse prior
            "Stations": ((field(), mask), OUTPUT, 1),
            "Generated": (field(0.1), OUTPUT, 2),
        }
        (fields,), names = derived_sample_fields([fields], order)
        fig = render_phys_sample(
            fields=fields,
            stations=fields["Stations"][0],
            terrain=None,
            aef=None,
            var_names=names,
            view_extent=(-1.05e6, -1.02e6, 5.0e5, 5.3e5),
            struct_payload={},
            struct_bands=[(100.0, 400.0)],
        )
        pos = {ax.get_title(): ax.get_position().bounds for ax in fig.axes if ax.get_title()}
        labels = {tx.get_text() for tx in fig.texts}
        plt.close(fig)
        return pos, labels

    pos, labels = render(["t2m", "td", "u10", "v10"])
    for name in ("Generated t2m", "Forecast physics td", "Generated u10", "Generated wind_speed"):
        assert name in pos
    # same row, temperatures RIGHT of the wind cell's quiver
    assert abs(pos["Generated t2m"][1] - pos["Generated u10"][1]) < 1e-6
    assert pos["Generated t2m"][0] > pos["Generated wind vector"][0] > pos["Generated u10"][0]
    assert "FIELDS" in labels and not any(lab.startswith("FIELDS (") for lab in labels)
    pos2, _ = render(["u10", "v10", "t2m", "td"])
    assert pos2 == pos  # channel order is invisible to the layout


def test_phys_figure_rejects_mis_shaped_fields():
    import matplotlib

    matplotlib.use("Agg")
    from vernier.phys_viz import INPUT, OUTPUT, render_phys_sample

    f = torch.randn(2, PX, PX)
    mask = torch.zeros(1, PX, PX, dtype=torch.bool)
    fields = {"Stations": ((f, mask), OUTPUT, 1), "Generated": (f, OUTPUT, 2), "HRRR_fc": (f[0], INPUT, 0)}
    with pytest.raises(ValueError, match=r"must be \(C, H, W\)"):
        render_phys_sample(
            fields=fields,
            stations=(f, mask),
            terrain=None,
            aef=None,
            var_names=["u10", "v10"],
            view_extent=(-1.05e6, -1.02e6, 5.0e5, 5.3e5),
        )


# ---------------------------------------------------------------------------
# 5-var recipe (phys_mean_fc_4vars_ecostress): + the skin_t aux channel around a zero mean
# ---------------------------------------------------------------------------


def _fake_prior_spec_5vars(solver: str = "mass") -> dict:
    spec = _fake_prior_spec_4vars(solver=solver, thermo=True)
    spec.update({"n_pred": 5})  # [t2m, td, u10, v10, skin_t]: wind (2, 3), thermo {0, 1}, skin_t 4 = no prior
    return spec


def _fake_inputs_5vars(model, px: int = PX, hrrr_px: int = HRRR_PX, b: int = B):
    cond, batch, meta, targets, _tgt, mask = _fake_inputs_4vars(model, px, hrrr_px, b)
    g = torch.Generator().manual_seed(5)
    cond["hrrr"] = torch.randn(b, 5, 1, hrrr_px, hrrr_px, generator=g)
    if "hrrr_cond" in cond:
        cond["hrrr_cond"] = torch.randn(b, 3, 1, hrrr_px, hrrr_px, generator=g)
    targets = {"xt": torch.zeros(b, 5, 1, px, px)}
    tgt = torch.randn(b, 5, 1, px, px, generator=g)
    return cond, batch, meta, targets, tgt, mask


def test_phys_figure_takes_an_observation_cell():
    """The ECOSTRESS observation sits in the SIMULATION / OBSERVATION column, drawn only on the
    scalar it exists for (skin_t), sharing WindNinja's row — WindNinja keeps its wind cells and
    draws no temperatures; an all-NaN observation still draws (the empty box)."""
    pytest.importorskip("cartopy")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vernier.phys_viz import INPUT, OUTPUT, SIM, derived_sample_fields, render_phys_sample

    names = ["t2m", "td", "u10", "v10", "skin_t"]
    g = torch.Generator().manual_seed(6)
    f = torch.cat([280.0 + 5.0 * torch.randn(2, PX, PX, generator=g), torch.randn(2, PX, PX, generator=g)])
    f = torch.cat([f, 290.0 + torch.randn(1, PX, PX, generator=g)])
    mask = torch.zeros(1, PX, PX, dtype=torch.bool)
    mask[:, ::7, ::7] = True

    def render(obs):
        fields = {
            "HRRR_fc": (f[:, ::8, ::8], INPUT, 0),
            "Stations": ((f, mask), OUTPUT, 1),
            "Generated": (f + 0.1, OUTPUT, 2),
            "WindNinja": (f[2:4] - 0.1, SIM, 1),  # wind-only reference, padded by name
            "ECOSTRESS": (obs, SIM, 1, [names.index("skin_t")]),
        }
        (fields,), viz = derived_sample_fields([fields], names)
        stations = fields["Stations"][0]
        assert isinstance(stations, tuple)
        fig = render_phys_sample(
            fields=fields,
            stations=stations,
            terrain=None,
            aef=None,
            var_names=viz,
            view_extent=(-1.05e6, -1.02e6, 5.0e5, 5.3e5),
            struct_payload={},
            struct_bands=[(100.0, 400.0)],
        )
        titled = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
        texts = {tx.get_text() for tx in fig.texts}
        plt.close(fig)
        return titled, texts

    obs = torch.full((5, PX, PX), float("nan"))
    obs[4, : PX // 2] = 300.0  # an overpass covering half the crop, skin_t only
    titled, texts = render(obs)
    assert "ECOSTRESS skin_t" in titled and "Generated skin_t" in titled and "HRRR_fc skin_t" in titled
    assert not any(k.startswith("ECOSTRESS ") and k != "ECOSTRESS skin_t" for k in titled)
    assert "WindNinja u10" in titled and "WindNinja wind vector" in titled
    assert "WindNinja t2m" not in titled and "WindNinja skin_t" not in titled
    assert abs(titled["ECOSTRESS skin_t"].get_position().y0 - titled["WindNinja u10"].get_position().y0) < 1e-6
    assert titled["ECOSTRESS skin_t"].get_position().x0 > titled["WindNinja wind vector"].get_position().x0
    assert "SIMULATION / OBSERVATION" in texts
    # the empty box: an all-NaN observation renders without error
    titled, _ = render(torch.full((5, PX, PX), float("nan")))
    assert "ECOSTRESS skin_t" in titled


def test_thermo_prior_phys_is_background_plus_sigma_residual_in_var_order():
    """thermo_prior_phys = background + sigma * r on the thermo channels, in var_names order
    whatever the prior's channel order; None without a thermo prior."""
    from vernier.data.transforms import denormalize
    from vernier.train import thermo_prior_phys

    names = ["t2m", "td", "u10", "v10"]
    g = torch.Generator().manual_seed(0)
    hrrr = torch.randn(4, 1, 8, 8, generator=g)
    pres = torch.zeros(4, 1, 8, 8)
    pres[1] = 0.5  # the prior's td channel sits at index 1 ...
    pres[0] = -0.25  # ... and t2m at index 0
    kw = dict(mode="nearest", resid_name="const:t2m=4,td=5,u10=2.5,v10=2.5", hrrr_name="hrrr_an")
    out = thermo_prior_phys(pres, hrrr, names, {"td": 1, "t2m": 0}, **kw)
    bg = denormalize(hrrr[:2], "hrrr_an", ["t2m", "td"], dim=0)
    assert out is not None and tuple(out.shape) == (2, 1, 8, 8)
    assert torch.allclose(out[0], bg[0] + 4.0 * -0.25, atol=1e-4)  # t2m: sigma 4 K
    assert torch.allclose(out[1], bg[1] + 5.0 * 0.5, atol=1e-4)  # td: sigma 5 K
    assert thermo_prior_phys(pres, hrrr, names, {}, **kw) is None


# Default thermo pins (fit with prior.thermo.gamma_eff_max = 0.0098); the septpins / julypins
# recipes carry the other two sets.
DEFAULT_PINS = {"gamma_t": 0.00269, "gamma_td": 0.00426, "gamma_t_stab": 0.00875, "cold_pool_c": 0.00863}
SEPT_PINS = {"gamma_t": 0.00306, "gamma_td": 0.00426, "gamma_t_stab": 0.00812, "cold_pool_c": 0.00863}
JULY_PINS = {"gamma_t": 0.003981, "gamma_td": 0.003476, "gamma_t_stab": 0.0, "cold_pool_c": 0.0}


def _flat_cfg(name: str) -> dict:
    from omegaconf import OmegaConf

    out: dict = {}

    def rec(x, p=""):
        if isinstance(x, dict):
            for k, v in x.items():
                rec(v, f"{p}.{k}" if p else str(k))
        else:
            out[p] = x

    rec(OmegaConf.to_container(load_cfg(["data=dummy"], config_name=name), resolve=True))
    return out


def _pins(flat: dict) -> dict:
    return {k: flat[f"prior.thermo.{k}"] for k in DEFAULT_PINS}


GEOMETRY_KEYS = ("target_res_px", "hrrr_res_px", "half_width_m", "batch_size", "val.batch_size", "test.batch_size")


def _geom(flat: dict) -> tuple:
    return tuple(flat[k] for k in GEOMETRY_KEYS)


# ---------------------------------------------------------------------------
# roughness-free prior (owner 2026-11-24: the materialized release ships no roughness)
# ---------------------------------------------------------------------------


def test_uses_roughness_flags_every_roughness_consumer():
    """WindPriorConfig.uses_roughness: off only for a python-float rough_gamma == 0 with vegetation shear, the MO
    column and momentum drag off (the released models' priors)."""
    import dataclasses

    base = dataclasses.replace(_fake_prior_spec()["cfg"], rough_gamma=0.0)
    assert not base.uses_roughness()
    assert dataclasses.replace(base, rough_gamma=0.9334).uses_roughness()
    assert dataclasses.replace(base, rough_gamma=torch.tensor(0.0)).uses_roughness()  # calibration keeps it live
    assert dataclasses.replace(base, veg_shear_c=0.1).uses_roughness()
    assert dataclasses.replace(base, momentum_drag=1.0).uses_roughness()
    assert dataclasses.replace(base, mo_init=True).uses_roughness()

