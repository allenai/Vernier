"""prior.momentum_drag_layers (2026-10-21 audit fix): in the LAYERED momentum loop the 10 m surface-drag sink must act on
the surface layer only ('surface': layers centred within momentum_drag_h above ground, layer 0 always), not on every
sigma layer of the ~500 m column ('all', the legacy behaviour, kept as the default for reproducibility)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

import vernier.physics.prior as prior_mod
from vernier.physics import WindPriorConfig, compute_wind_prior
from vernier.physics.prior_pins import solver_knobs
from vernier.physics.projection3d import _sigma_geometry
from vernier.physics.projection3d import advect_step as _ADVECT

H, DX = 40, 100.0


def _cfg(**kw) -> WindPriorConfig:
    base = WindPriorConfig(projection="mesh", jh_enabled=False, proj3d_layers=16, proj3d_vgrowth=1.3, H0=530.0,
                           proj3d_iters=300, proj3d_tol=1e-6, **solver_knobs("lfsmom6"))  # fmt: skip
    return dataclasses.replace(base, **kw)


def _spy_run(monkeypatch, cfg):
    seen: dict = {}

    def spy(u3, v3, *a, **k):
        out = _ADVECT(u3, v3, *a, **k)  # always the real step (no spy-of-a-spy across calls)
        seen["speed"] = torch.hypot(*out).detach()
        seen["drag"] = k.get("drag")
        return out

    monkeypatch.setattr(prior_mod, "advect_step", spy)
    ele = torch.full((1, 1, H, H), 500.0)
    z = torch.full_like(ele, 0.03)
    u = torch.full((1, 1, H, H), 6.0)
    compute_wind_prior(u, torch.zeros_like(u), ele, z, torch.zeros_like(z), z, (H, H), DX, cfg, upsample_mode="bicubic")
    return seen


def _agl(cfg) -> torch.Tensor:
    _ds, _se, sc = _sigma_geometry(int(cfg.proj3d_layers), cfg.proj3d_vgrowth, torch.device("cpu"), torch.float32)
    return sc * float(cfg.H0)  # flat terrain: the column depth is H0


def test_default_is_the_legacy_all_layers_drag(monkeypatch):
    cfg = _cfg()
    assert cfg.momentum_drag_layers == "all"
    seen = _spy_run(monkeypatch, cfg)
    drag = torch.broadcast_to(seen["drag"], seen["speed"].shape)
    assert bool((drag[0, :, H // 2, H // 2] > 0).all())  # every layer gets the surface sink (the audited behaviour)


def test_surface_mode_drags_only_the_surface_layer(monkeypatch):
    cfg = _cfg(momentum_drag_layers="surface")
    seen = _spy_run(monkeypatch, cfg)
    agl = _agl(cfg)
    on = seen["drag"][0, :, H // 2, H // 2] > 0
    expect = (agl <= float(cfg.momentum_drag_h)) | (torch.arange(len(agl)) == 0)
    assert torch.equal(on, expect) and 1 <= int(on.sum()) < len(agl)
    # the free column keeps its speed; the surface layers slow (flat terrain, uniform z0)
    ref = _spy_run(monkeypatch, _cfg(momentum_drag=0.0))
    ratio = seen["speed"][0, :, 8:-8, 8:-8].mean((-1, -2)) / ref["speed"][0, :, 8:-8, 8:-8].mean((-1, -2))
    assert float(ratio[~expect].min()) > 0.999 and float(ratio[expect].max()) < 0.95


def test_all_mode_slows_the_whole_column(monkeypatch):
    seen = _spy_run(monkeypatch, _cfg(momentum_drag_layers="all"))
    ref = _spy_run(monkeypatch, _cfg(momentum_drag=0.0))
    ratio = seen["speed"][0, :, 8:-8, 8:-8].mean((-1, -2)) / ref["speed"][0, :, 8:-8, 8:-8].mean((-1, -2))
    assert float(ratio.max()) < 0.95  # the top of the column decelerates like the surface: the bug the fix removes


def test_invalid_value_is_refused():
    with pytest.raises(ValueError, match="momentum_drag_layers"):
        _cfg(momentum_drag_layers="top")
