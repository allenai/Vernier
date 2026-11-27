"""val.coarsen_m: the average-to-coarse-cells + bicubic-back smoothing used by the spatial smoothing sensitivity rescore
(paper supplement "Does 100 m detail matter?")."""

from typing import Any

import torch

from vernier.train import coarsen_bicubic_hw


def test_affine_back_mapping_reproduces_the_smoothed_physical_field():
    t = torch.randn(1, 2, 1, 50, 50)
    bg = torch.randn(1, 2, 1, 50, 50)

    def to_phys(z):
        return 3.0 * z + bg

    p0 = to_phys(t)
    a = to_phys(t + 1.0) - p0
    ps = coarsen_bicubic_hw(p0, 5)
    t2 = t + (ps - p0) / a
    assert torch.allclose(to_phys(t2), ps, atol=1e-5)


def test_coarsen_bicubic_keeps_block_means_and_constants():
    x = torch.full((1, 2, 1, 144, 144), 3.0)
    assert torch.allclose(coarsen_bicubic_hw(x, 10), x, atol=1e-5)
    n = torch.randn(1, 1, 1, 144, 144)
    y = coarsen_bicubic_hw(n, 10)
    assert y.shape == n.shape
    assert float(y.std()) < 0.3 * float(n.std())  # sub-1 km noise removed
    ramp = torch.arange(150, dtype=torch.float32).view(1, 1, 1, 1, 150).expand(1, 1, 1, 150, 150).contiguous()
    r = coarsen_bicubic_hw(ramp, 10)
    # a linear field survives average + bicubic up to the Keys (a = -0.75) kernel's wiggle: < 5% of one block's span
    assert float((r - ramp)[..., 20:130, 20:130].abs().max()) < 0.05 * 10
    for b in (5, 20, 30):
        assert coarsen_bicubic_hw(n, b).shape == n.shape


def _bg_batches():
    """Two dummy station batches (2 and 1 samples) with distinct sample indices and distinct exact backgrounds (bg_lift)."""
    from tests.test_sample_metrics import _tiny_model
    from vernier.data.dummy import make_dummy_station_dataset, split_batch

    model = _tiny_model()
    ds = make_dummy_station_dataset(model, n_samples=3, n_stations=40, seed=0)
    out = []
    for i, sel in enumerate(([0, 1], [2])):
        b = torch.utils.data.default_collate([ds[j] for j in sel])
        x = next(iter(split_batch(b, model)[0].values()))  # the primary target (B, C, T, H, W)
        gen = torch.Generator().manual_seed(10 + i)
        b["bg_lift"] = 280.0 + 5.0 * torch.randn(x.shape[0], 4, *x.shape[2:], generator=gen)
        b["idx"] = torch.tensor(sel)
        out.append(b)
    return model, out

