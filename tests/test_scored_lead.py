"""Lead-time buckets pool on the SCORED (ref_frame) frame's lead, not the window's first.

A T=3 window [L, L+1, L+2] with ref_frame=last scores lead L+2; the model's AdaLN
``lead_hour`` input keeps following ``lead_hour_frame`` (start = L). T=1 is unchanged.
"""

from __future__ import annotations

import torch

import vernier.eval_metrics as eval_metrics
from tests.test_sample_metrics import _tiny_model
from vernier.data.dummy import make_dummy_station_dataset
from vernier.data.fm_loader import SCORED_LEAD_KEY, ship_meta


def test_t3_window_ref_last_ships_lead_plus_two():
    meta = {"lead_hour": torch.tensor([5.0, 6.0, 7.0]), "hour": torch.tensor([10.0, 11.0, 12.0])}
    out = ship_meta(meta, ["hour", "lead_hour"], ref_frame="last", lead_frame="start")
    assert float(out["lead_hour"]) == 5.0  # model input: unchanged (window start)
    assert float(out[SCORED_LEAD_KEY]) == 7.0  # scored frame = last = lead + 2
    assert float(out["hour"]) == 12.0
    # the unset ref_frame defaults to last, as val.min_scored_lead does
    assert float(ship_meta(meta, ["lead_hour"], None, "start")[SCORED_LEAD_KEY]) == 7.0
    assert float(ship_meta(meta, ["lead_hour"], "first", "start")[SCORED_LEAD_KEY]) == 5.0


def test_t1_window_unchanged():
    for lead in (torch.tensor([5.0]), torch.tensor(5.0), 5.0):
        out = ship_meta({"lead_hour": lead}, ["lead_hour"], ref_frame="last", lead_frame="start")
        assert float(out["lead_hour"]) == float(out[SCORED_LEAD_KEY]) == 5.0


def test_no_lead_key_without_a_lead_embedder():
    assert SCORED_LEAD_KEY not in ship_meta({"hour": torch.tensor([3.0])}, ["hour"])


def test_scored_lead_prefers_the_scored_key_and_falls_back():
    meta = {"lead_hour": torch.tensor([5.0, 6.0])}
    got = eval_metrics._scored_lead({SCORED_LEAD_KEY: torch.tensor([7.0, 8.0])}, meta)
    assert got is not None and torch.equal(got, torch.tensor([7.0, 8.0]))
    fallback = eval_metrics._scored_lead({}, meta)  # older loaders / dummy data
    assert fallback is not None and torch.equal(fallback, meta["lead_hour"])
    assert eval_metrics._scored_lead({}, {}) is None


def _lead_keys(batch_extra: dict) -> set[str]:
    model = _tiny_model()
    ds = make_dummy_station_dataset(model, n_samples=2, n_stations=40, seed=0)
    batch = torch.utils.data.default_collate([ds[i] for i in range(2)])
    batch.update(batch_extra)
    acc = eval_metrics.eval_sample_metrics(
        model, iter([batch]), torch.device("cpu"), nfe=2, max_batches=1, lead_time=True
    )
    return {k.rsplit("/", 1)[-1] for k in acc["sums"] if k.startswith("val_lead_time/")}
