"""Focused regression tests for the pre-merge review fixes in vernier/train.py."""

from __future__ import annotations

import ast
import inspect
import textwrap
import warnings

import pytest
import torch

pytest.importorskip("omegaconf")
pytest.importorskip("hydra")

import vernier.train as train  # noqa: E402
import vernier.eval_metrics as eval_metrics
import vernier.prior_spec as prior_spec


def _stub_eval(monkeypatch, n_bg_channels: int, n_batches: int = 2):
    """One-variable (u10) regression eval whose background stream has ``n_bg_channels``."""
    g = torch.Generator().manual_seed(5)
    batches = []
    for _ in range(n_batches):
        y = torch.randn(2, 1, 1, 8, 8, generator=g)
        batches.append(
            {
                "target": y,
                "mask": torch.rand(y.shape, generator=g) > 0.5,
                "bg": torch.randn(2, n_bg_channels, 1, 8, 8, generator=g),
                "pred": y + 0.1 * torch.randn(y.shape, generator=g),
            }
        )
    supplied: list = []

    def split(batch, _model):
        supplied.append(batch["pred"])
        return {"xt": batch["target"]}, {"xt": batch["mask"]}, {}, {"hrrr": batch["bg"]}

    def predict(_model, _inputs, **_kw):
        return {"xt": supplied[-1]}

    monkeypatch.setattr(eval_metrics, "split_batch", split)
    monkeypatch.setattr(eval_metrics, "regress_predict", predict)
    kwargs = dict(nfe=1, var_names=["u10"], regression=True)
    return torch.nn.Identity(), batches, kwargs


def test_val_hrrr_warns_once_on_background_channel_mismatch(monkeypatch):
    model, batches, kwargs = _stub_eval(monkeypatch, n_bg_channels=2)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = eval_metrics.eval_sample_metrics(model, batches, "cpu", **kwargs)
    hits = [w for w in rec if "val_hrrr/* skipped" in str(w.message)]
    assert len(hits) == 1  # once per pass, not once per batch
    assert not any(k.startswith("val_hrrr/") for k in out["sums"])


def test_val_hrrr_scored_without_warning_when_channels_match(monkeypatch):
    model, batches, kwargs = _stub_eval(monkeypatch, n_bg_channels=1)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = eval_metrics.eval_sample_metrics(model, batches, "cpu", **kwargs)
    assert not [w for w in rec if "val_hrrr/* skipped" in str(w.message)]
    assert out["counts"]["val_hrrr/u10/phys/mse"] > 0


def test_conditioner_dtemp_pins_zero_filled_cells():
    """Conditioner holes are zero-filled after normalization (z == 0 -> the variable's mean,
    not ~0 K); dtemp must be exactly 0 there, and untouched elsewhere."""
    from tests.physics.test_prior_train_glue import TestConditionerDtemp
    from vernier.data.transforms import _mean_std

    helper = TestConditionerDtemp()
    spec = helper._spec4(helper._cfg4())
    b, hw = 2, 64
    g = torch.Generator().manual_seed(1)
    hrrr = torch.randn(b, 4, 1, 9, 9, generator=g)
    hrrr_cond = torch.randn(b, 3, 1, 9, 9, generator=g)
    hrrr_cond[0, 1, :, 2, 3] = 0.0  # skin_t hole
    hrrr[1, 0, :, 4, 5] = 0.0  # t2m hole
    cond = {
        "terrain": torch.cat([300 + 50 * torch.rand(b, 1, 1, hw, hw, generator=g), torch.zeros(b, 3, 1, hw, hw)], 1),
        "hrrr": hrrr,
        "hrrr_cond": hrrr_cond,
    }
    batch = {"roughness": torch.rand(b, 3, 1, hw, hw) * 0.5 + 0.01}
    pin = prior_spec.prior_physics_inputs(spec, batch, cond, spec["cfg"])
    t2m, skin_t = pin["t2m"], pin["skin_t"]
    assert torch.equal(skin_t[0, :, 2, 3], t2m[0, :, 2, 3])
    assert torch.equal(skin_t[1, :, 4, 5], t2m[1, :, 4, 5])
    (sm,), (ss,) = _mean_std("hrrr_an", ["skin_t"])
    keep = torch.ones_like(skin_t, dtype=torch.bool)
    keep[0, :, 2, 3] = keep[1, :, 4, 5] = False
    assert torch.allclose(skin_t[keep], (hrrr_cond[:, 1] * ss + sm)[keep])


def _run_train_loop() -> ast.For:
    tree = ast.parse(textwrap.dedent(inspect.getsource(train.run)))
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and "_timed_batches" in ast.unparse(node.iter):
            return node
    raise AssertionError("train loop over _timed_batches not found")


def test_data_wait_all_reduce_runs_after_the_fast_forward():
    """The skip_batches fast-forward must issue no collective: ranks that skip a different
    number of batches (or leave the epoch early) would otherwise pair/hang on it."""
    body = _run_train_loop().body
    src = [ast.unparse(s) for s in body]
    i_skip = next(i for i, s in enumerate(src) if s.startswith("if skip_batches > 0"))
    i_reduce = next(i for i, s in enumerate(src) if "all_reduce" in s)
    assert i_skip < i_reduce
    assert "all_reduce" not in "\n".join(src[:i_skip])


def test_train_stream_seed_zero_is_not_treated_as_unset():
    src = inspect.getsource(train.run)
    assert 'cfg.get("train_stream_seed") or' not in src
    assert 'cfg.get("train_stream_seed") is None' in src
