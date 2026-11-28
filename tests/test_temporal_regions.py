"""Temporal regions (one footprint, splits separated in time) must serve train, val AND test."""

from __future__ import annotations


from vernier.train import refuse_split_mixed_temporal_region

RECIPE = "phys_mean_fc_4vars_covhead_d"


def test_eval_only_temporal_region_is_allowed():
    """Unset splits are ignored: an eval-only `val=wc_temporal` trains nothing, so there is no leak."""
    refuse_split_mixed_temporal_region({"train": None, "val": "wc_temporal", "test": None})
    refuse_split_mixed_temporal_region({"train": None, "val": "wc_temporal", "test": "wc_temporal"})
