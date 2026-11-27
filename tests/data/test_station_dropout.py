"""StationDropout draws one uniform per (H, W) cell: decisions are T-invariant and reproducible."""

from __future__ import annotations

import torch

from vernier.data.transforms import StationDropout


def _run(mask, seed, p=0.5, min_keep=1):
    g = torch.Generator().manual_seed(seed)
    out = StationDropout(mask_key="m", p=p, min_keep=min_keep, generator=g)({"m": mask.clone()})["m"]
    return out.reshape(-1, *mask.shape[-2:]).any(0)  # kept cells


def test_dropout_is_cell_keyed_across_window_lengths():
    """A 3-frame mask observes a superset of the 1-frame mask's cells; with the same generator
    seed every shared cell gets the same keep/drop decision (min_keep=0 so the floor never binds)."""
    torch.manual_seed(0)
    m3 = (torch.rand(2, 3, 16, 16) < 0.3).float()
    m1 = m3[:, -1:].clone()
    for seed in range(20):
        k3, k1 = _run(m3, seed, min_keep=0), _run(m1, seed, min_keep=0)
        shared = m1.reshape(-1, 16, 16).any(0)
        assert torch.equal(k3[shared], k1[shared])


def test_dropout_reproducible_and_respects_min_keep():
    m = torch.zeros(1, 1, 8, 8)
    m[..., :2, :] = 1.0  # 16 station cells
    assert torch.equal(_run(m, 3, p=0.6), _run(m, 3, p=0.6))
    assert not torch.equal(_run(m, 3, p=0.6), _run(m, 4, p=0.6))
    assert int(_run(m, 1, p=0.999, min_keep=5).sum()) == 5
