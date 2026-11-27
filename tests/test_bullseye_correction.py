"""val/<var>/bullseye_ratio scores the model's OWN correction map (2026-10-14).

Phys-head runs deliver final_z = base_z (the physics prior) + delta_z; the burn-in monitor
must pool delta_z only, so the prior's terrain-locked fine-band energy cannot dilute it.
The old definition (the delivered prediction) survives as ``*_total``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import vernier.train as train
from tests.test_sample_metrics import _tiny_model
from vernier.data.dummy import make_dummy_station_dataset, split_batch
from vernier.metrics import fineband_energy
from vernier.phys_head import phys_head_sampler


def _batch(model):
    ds = make_dummy_station_dataset(model, n_samples=2, n_stations=40, seed=0)
    return torch.utils.data.default_collate([ds[i] for i in range(2)])


def _pools(fe: torch.Tensor, mask: torch.Tensor, i: int) -> tuple[float, float]:
    mi = mask[:, i].bool()
    stn = float(fe[:, i][mi].sum()) / float(mi.sum())
    bg = (float(fe[:, i].sum()) - float(fe[:, i][mi].sum())) / (float(mi.numel()) - float(mi.sum()))
    return stn, bg


def _run_phys_head(monkeypatch, prior: torch.Tensor, corr: torch.Tensor):
    """eval_sample_metrics with a stand-in phys-head sampler delivering prior + corr."""
    model = _tiny_model()
    batch = _batch(model)

    def fake_sampler(spec, batch, *, corrections_out=None, **_kw):
        def _sample(m, x0, **_k):
            primary = next(iter(x0))
            if corrections_out is not None:
                corrections_out.clear()
                corrections_out[primary] = corr.clone()
            return {primary: prior + corr}

        return _sample

    monkeypatch.setattr(train, "phys_head_sampler", fake_sampler)
    ph_spec = {"objective": "regression", "head": SimpleNamespace(resid_std=(1.0, 1.0), solver_mode=None)}
    acc = train.eval_sample_metrics(
        model,
        iter([batch]),
        torch.device("cpu"),
        nfe=1,
        max_batches=1,
        image_metrics=False,
        target_mode="residual",
        regression=True,
        ph_spec=ph_spec,
    )
    _, masks, _, _ = split_batch(batch, model)
    mask = next(iter(masks.values()))
    out = train._combine_val_metrics({}, 0.0, acc, 1, False)
    return acc, out, mask


def _shape(model):
    batch = _batch(model)
    targets, _, _, _ = split_batch(batch, model)
    return next(iter(targets.values())).shape


def test_phys_head_sampler_reports_delta_z(monkeypatch):
    """The real sampler fills corrections_out with delta_z, shaped like the prediction."""
    import vernier.phys_head as ph

    final = torch.full((2, 2, 1, 4, 4), 7.0)
    delta = torch.full((2, 2, 1, 4, 4), 0.5)
    monkeypatch.setattr(
        ph,
        "predict_phys_head",
        lambda *a, **k: {"final_z": final, "finals": {"xt": final}, "delta_z": delta, "corrections": {"xt": delta}},
    )
    sink: dict = {}
    got = phys_head_sampler({"primary": "xt"}, {}, corrections_out=sink)(None, {"xt": torch.zeros_like(final)})
    torch.testing.assert_close(got["xt"], final)
    torch.testing.assert_close(sink["xt"], delta)
    # without a sink nothing changes and nothing is reported
    got2 = phys_head_sampler({"primary": "xt"}, {})(None, {"xt": torch.zeros_like(final)})
    torch.testing.assert_close(got2["xt"], final)
