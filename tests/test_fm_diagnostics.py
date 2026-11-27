from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from vernier.fm_diagnostics import collect_fm_diagnostics, finish_fm_diagnostics


def _rank_inputs(rank):
    # Channel 0 has one observation on rank 0 and three on rank 1. Channel 1
    # has no observations anywhere, despite NaN/Inf values outside its mask.
    shape = (1, 2, 1, 1, 3)
    endpoint = torch.tensor([[1, float("nan"), float("inf")], [float("nan"), 0, 0]]).reshape(shape)
    prediction = torch.tensor([[2, float("nan"), float("inf")], [float("nan"), 0, 0]]).reshape(shape)
    velocity = torch.zeros(shape)
    mask = torch.tensor([[True, False, False], [False, False, False]]).reshape(shape)
    conditioning = {"aef": torch.tensor([[-2.0, float("nan")]]), "pmean": torch.tensor([[3.0]])}
    if rank:
        endpoint[0, 0] = torch.tensor([3.0, 5.0, 7.0])
        prediction[0, 0] = torch.tensor([4.0, 6.0, 8.0])
        mask[0, 0] = True
        conditioning = {"aef": torch.tensor([[4.0, float("inf")]]), "pmean": torch.tensor([[-5.0]])}
    return ({"xt": endpoint}, {"xt": velocity}, {"xt": prediction}, {"xt": mask}, conditioning, {"xt": ["t2m", "td"]})


def test_global_counts_extrema_and_off_mask_nonfinite(monkeypatch):
    local = collect_fm_diagnostics(*_rank_inputs(0), chunk_elements=2)
    remote = collect_fm_diagnostics(*_rank_inputs(1), chunk_elements=2)
    operations = []

    def all_reduce(tensor, op):
        operations.append(op)
        if op == torch.distributed.ReduceOp.SUM:
            tensor.add_(remote.sums)
        elif op == torch.distributed.ReduceOp.MAX:
            tensor.copy_(torch.maximum(tensor, remote.maxima))
        else:
            raise AssertionError(op)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    result = finish_fm_diagnostics(local, distributed=True)
    assert operations == [torch.distributed.ReduceOp.SUM, torch.distributed.ReduceOp.MAX]
    assert result["fm_diag/xt/t2m/station_count"] == 4
    assert result["fm_diag/xt/t2m/velocity_mse"] == 30  # Not the mean of rank means (4 + 116/3)/2.
    assert result["fm_diag/xt/t2m/endpoint_rms"] == pytest.approx(math.sqrt(21))
    assert result["fm_diag/xt/t2m/prediction_absmax"] == 8
    assert result["fm_diag/xt/t2m/velocity_nonfinite_count"] == 0
    assert result["fm_diag/xt/td/station_count"] == 0
    assert result["fm_diag/xt/td/velocity_mse"] == 0
    assert result["fm_diag/xt/td/endpoint_nonfinite_count"] == 0
    assert all(math.isfinite(v) for v in result.values())
    assert result["fm_diag/cond/aef/rms"] == pytest.approx(math.sqrt(10))
    assert result["fm_diag/cond/aef/nonfinite_count"] == 2
    assert result["fm_diag/cond/aef/min"] == -2
    assert result["fm_diag/cond/aef/max"] == 4
    assert result["fm_diag/cond/pmean/absmax"] == 5


def test_observed_nonfinite_counts_and_single_channel_mask_broadcast():
    x = torch.tensor([[[1.0, float("inf")], [2.0, 3.0]]])
    prediction = torch.tensor([[[2.0, 3.0], [float("nan"), 5.0]]])
    result = finish_fm_diagnostics(
        collect_fm_diagnostics(
            {"xt": x}, {"xt": x}, {"xt": prediction}, {"xt": torch.ones(1, 1, 2, dtype=torch.bool)}, {}, {}
        )
    )
    assert result["fm_diag/xt/ch0/station_count"] == 2
    assert result["fm_diag/xt/ch0/endpoint_nonfinite_count"] == 1
    assert result["fm_diag/xt/ch0/velocity_nonfinite_count"] == 1
    assert result["fm_diag/xt/ch0/velocity_mse"] == 1
    assert result["fm_diag/xt/ch1/prediction_nonfinite_count"] == 1
    assert result["fm_diag/xt/ch1/velocity_mse"] == 4


def test_chunking_and_noncontiguous_inputs_are_equivalent():
    inputs = _rank_inputs(1)
    inputs[4]["aef"] = torch.arange(96.0).reshape(2, 4, 3, 4).transpose(-1, -2)
    small = finish_fm_diagnostics(collect_fm_diagnostics(*inputs, chunk_elements=3))
    large = finish_fm_diagnostics(collect_fm_diagnostics(*inputs, chunk_elements=1000))
    assert small == large


def test_diagnostics_do_not_change_values_rng_or_gradients():
    model = torch.nn.Linear(3, 2)
    reference = copy.deepcopy(model)
    x = torch.arange(12.0).reshape(4, 3) / 5
    endpoint = torch.arange(8.0).reshape(4, 2) / 7
    velocity = endpoint - 0.5
    prediction = model(x)
    loss = (prediction - velocity).square().mean()
    loss.backward()
    reference_loss = (reference(x) - velocity).square().mean()
    reference_loss.backward()
    rng = torch.random.get_rng_state().clone()
    prediction_before = prediction.detach().clone()
    moments = collect_fm_diagnostics(
        {"xt": endpoint}, {"xt": velocity}, {"xt": prediction}, {"xt": None}, {"aef": x}, {}
    )
    result = finish_fm_diagnostics(moments)
    assert result["fm_diag/xt/ch0/velocity_mse"] >= 0
    assert not moments.sums.requires_grad and not moments.maxima.requires_grad
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(prediction.detach(), prediction_before)
    assert torch.equal(loss, reference_loss)
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        assert actual.grad is not None and expected.grad is not None
        assert torch.equal(actual.grad, expected.grad)


def test_non_reporting_rank_still_reduces(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op: calls.append((tensor.shape, op)))
    assert finish_fm_diagnostics(collect_fm_diagnostics(*_rank_inputs(0)), distributed=True, report=False) == {}
    assert len(calls) == 2


def test_shape_mismatch_is_loud():
    inputs = _rank_inputs(0)
    inputs[2]["xt"] = inputs[2]["xt"][:, :1]
    with pytest.raises(ValueError, match="shape mismatch"):
        collect_fm_diagnostics(*inputs)


def _gloo_worker(rank, rendezvous, output_dir):
    torch.distributed.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        result = finish_fm_diagnostics(collect_fm_diagnostics(*_rank_inputs(rank)), distributed=True)
        Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_real_two_rank_count_pooling(tmp_path):
    torch.multiprocessing.spawn(_gloo_worker, args=(str(tmp_path / "rendezvous"), str(tmp_path)), nprocs=2, join=True)
    rank0 = json.loads((tmp_path / "rank0.json").read_text())
    rank1 = json.loads((tmp_path / "rank1.json").read_text())
    assert rank0 == rank1
    assert rank0["fm_diag/xt/t2m/velocity_mse"] == 30
    assert rank0["fm_diag/xt/t2m/station_count"] == 4
    assert rank0["fm_diag/xt/td/station_count"] == 0
    assert rank0["fm_diag/cond/aef/nonfinite_count"] == 2
    assert rank0["fm_diag/cond/aef/min"] == -2
    assert rank0["fm_diag/cond/pmean/absmax"] == 5
