"""Validation fES and globally pooled rank-histogram miscalibration, CPU only."""

import numpy as np
import pytest
import torch

import vernier.train as train
import vernier.validate as validate
from tests.test_fgn_energy_score import _reference
from vernier.data.transforms import _mean_std, residual_to_absolute
from vernier.ddp import EMA
from vernier.metrics import merge_rank_histogram_counts, rank_histogram_counts, rank_histogram_mcb


def test_mcb_uniform_concentrated_and_count_scale_invariance():
    assert rank_histogram_mcb({"u10": [3, 3, 3]}) == {"val_ens/u10/mcb": 0.0, "val_ens/mcb": 0.0}
    for k in (2, 4, 32):
        counts = [10.0] + [0.0] * k
        value = rank_histogram_mcb({"u10": counts})["val_ens/mcb"]
        assert value == pytest.approx(2 * k / (k + 1))
        assert rank_histogram_mcb({"u10": [v * 7 for v in counts]})["val_ens/mcb"] == pytest.approx(value)
    assert rank_histogram_mcb({}) == rank_histogram_mcb({"u10": [0, 0, 0]}) == {}


def test_mcb_uses_fractional_scores_ties_and_pooled_not_mean_variable_histogram():
    rh = rank_histogram_counts(torch.tensor([[0.0], [0.0]]), torch.tensor([0.0]))
    assert rank_histogram_mcb({"u10": rh})["val_ens/mcb"] == pytest.approx(0.0)
    hist = {"u10": [9, 0, 0], "v10": [0, 3, 0], "wind_speed": [0, 0, 6], "empty": [0, 0, 0]}
    metrics = rank_histogram_mcb(hist)
    # Case-weighted all-variable panel = [9,3,6]/18, not equal-variable averaging.
    assert metrics["val_ens/mcb"] == pytest.approx(1 / 3)
    assert metrics["val_ens/wind_speed/mcb"] == pytest.approx(4 / 3)
    assert "val_ens/empty/mcb" not in metrics
    assert metrics["val_ens/mcb"] != pytest.approx(np.mean([metrics[f"val_ens/{v}/mcb"] for v in hist if v != "empty"]))


def test_mcb_normalizes_only_after_merging_unequal_shards():
    shards = [{"u10": [3, 0, 0]}, {"u10": [0, 3, 3]}, {}]
    assert rank_histogram_mcb(merge_rank_histogram_counts(shards))["val_ens/mcb"] == 0.0
    assert all(rank_histogram_mcb(s)["val_ens/mcb"] > 0 for s in shards[:2])


@pytest.mark.parametrize("values", [[1, 2], [], [[1, 2, 3]], [1, -1, 2], [1, np.nan, 2], [1, np.inf, 2]])
def test_mcb_rejects_invalid_histograms(values):
    with pytest.raises(ValueError, match="MCB requires"):
        rank_histogram_mcb({"u10": values})


def test_mcb_rejects_mixed_ensemble_sizes():
    with pytest.raises(ValueError, match="one ensemble size"):
        rank_histogram_mcb({"u10": [1, 1, 1], "v10": [1, 1, 1, 1, 1]})


def _forecast_fixture(monkeypatch, k, kind="fgn"):
    """Stub only prediction/batch routing; keep all metric and unit funnels real."""
    generator = torch.Generator().manual_seed(919)
    x = torch.randn(k, 3, 2, 2, 8, 8, generator=generator)
    y = torch.randn(3, 2, 2, 8, 8, generator=generator)
    bg = torch.ones_like(y) * 1.5  # nonzero physical background after denormalization
    mask = torch.rand(y.shape, generator=generator) > 0.8
    mask[0, :, 0] = False  # variable patch-time counts, plus fully empty groups
    mask[2] = False

    class FGNForecast(torch.nn.Identity):
        fgn_rank = 3

    model = FGNForecast() if kind == "fgn" else torch.nn.Identity()
    calls = []
    supplied = []

    def split(batch, _model):
        supplied.append(batch["members"])
        return {"xt": batch["target"]}, {"xt": batch["mask"]}, {}, {"hrrr": batch["bg"]}

    def predict(_model, _inputs, **kwargs):
        calls.append(1)
        members = supplied[-1]
        return {"xt": members if kind == "fgn" else members.flatten(0, 1) if kind == "fm" else members[0]}

    monkeypatch.setattr(train, "split_batch", split)
    monkeypatch.setattr(train, "regress_predict", predict)
    monkeypatch.setattr(train, "euler_sample", predict)
    batch = {"target": y, "mask": mask, "bg": bg, "members": x}
    return model, batch, calls

