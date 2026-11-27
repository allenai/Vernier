"""trainer.repro_dump_steps record + comparison tool on synthetic batches."""

from __future__ import annotations

import json
import subprocess
import sys

import torch

from vernier.train import _repro_record


def test_record_sorts_by_index_and_fingerprints_each_sample(tmp_path):
    m = torch.nn.Linear(2, 2)
    x = torch.arange(12.0).reshape(3, 4)
    out = torch.randn(2, 3, 5)  # (K, B, ...) ensemble output: batch on dim 1
    rec = _repro_record(4, torch.tensor([9, 2, 5]), {"in/a": x, "out/0": out}, torch.tensor(0.5), 1.25, m, False)
    assert rec is not None and [s["idx"] for s in rec["samples"]] == [2, 5, 9]
    assert rec["samples"][2]["in/a"] == (float(x[0].sum()), float(x[0].square().sum()))  # idx 9 = row 0
    assert "out/0" in rec["samples"][0] and rec["loss"] == 0.5 and rec["grad_norm"] == 1.25

