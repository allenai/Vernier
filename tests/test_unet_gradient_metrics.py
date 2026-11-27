"""UNet gradient telemetry measures the actual output head without changing gradients."""

import pytest
import torch

from tests.test_earthdit import _make_2stream
from tests.test_pixel_perturbation import _model as _fgn_model
from vernier.models.embed import AdaLNEmbedder, TimestepEmbedder
from vernier.models.unet import SongUNet, SongUNetFM
from vernier.operational_metrics import gradient_sectors, sector_norms
from vernier.phys_head import fine_head_params


@pytest.mark.parametrize("head", ["fine", "cells"])
def test_unet_head_gradient_matches_direct_backward_and_is_not_double_counted(head):
    model = SongUNetFM(
        inputs={
            "xt": {"size": [4, 1, 16, 16], "resolution": [1, 100, 100]},
            "hrrr": {"size": [4, 1, 2, 2], "resolution": [1, 800, 800]},
        },
        output_channels=4,
        adaln_embedder=AdaLNEmbedder([TimestepEmbedder(dim=16)], dim=16),
        model_channels=8,
        channel_mult=(1, 2),
        num_res_blocks=1,
        num_heads=2,
        head=head,
        px_per_cell=8,
    )
    output_head = model.unet.conv_out if head == "fine" else model.cell_head
    xt, hrrr = torch.randn(2, 4, 1, 16, 16), torch.randn(2, 4, 1, 2, 2)
    t = torch.tensor([0.2, 0.8])
    side = 16 if head == "fine" else 2
    target = torch.randn(2, 4, 1, side, side)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    # Move the zero-initialized output head once, so the second backward also
    # exercises backbone gradients and the sector decomposition.
    (model(xt, t, hrrr=hrrr) - target).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    (model(xt, t, hrrr=hrrr) - target).square().mean().backward()

    expected_ids = {id(p) for p in output_head.parameters()}
    reported = fine_head_params(model)
    assert {id(p) for p in reported} == expected_ids
    assert len(reported) == len(expected_ids)
    head_grads: list[torch.Tensor] = []
    for param in output_head.parameters():
        assert param.grad is not None
        head_grads.append(param.grad)
    reported_grads: list[torch.Tensor] = []
    for param in reported:
        assert param.grad is not None
        reported_grads.append(param.grad)
    direct_norm = torch.linalg.vector_norm(torch.cat([grad.flatten() for grad in head_grads]))
    head_norm = sum((float(grad.square().sum()) for grad in reported_grads), 0.0) ** 0.5
    assert head_norm > 0
    assert head_norm == pytest.approx(float(direct_norm), rel=1e-6)

    groups = gradient_sectors(model)
    assert {id(p) for p in groups["output"]} == expected_ids
    flat_ids = [id(p) for params in groups.values() for p in params]
    assert len(flat_ids) == len(set(flat_ids)) == len(list(model.parameters()))
    before = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    rng = torch.get_rng_state().clone()
    norms = sector_norms(groups)
    assert norms["train/grad_sector/output"] == pytest.approx(head_norm, rel=1e-6)
    assert norms["train/grad_sector/backbone"] > 0
    assert torch.equal(rng, torch.get_rng_state())
    for old, param in zip(before, model.parameters(), strict=True):
        if old is None:
            assert param.grad is None
        else:
            assert param.grad is not None
            assert torch.equal(old, param.grad)


def test_bare_unet_output_head_remains_supported():
    model = SongUNet(model_channels=8, channel_mult=(1, 2), num_res_blocks=1, num_heads=2)
    expected = {id(p) for p in model.conv_out.parameters()}
    assert {id(p) for p in fine_head_params(model)} == expected
    assert {id(p) for p in gradient_sectors(model)["output"]} == expected
    assert fine_head_params(torch.nn.Linear(2, 2)) == []


@pytest.mark.parametrize("fgn", [False, True])
def test_earthdit_and_fgn_output_heads_keep_their_existing_membership(fgn):
    model = _fgn_model(noise_mode="spatial", fgn={"pert": "both"}) if fgn else _make_2stream()
    expected_modules = [model.final_norms[0], model.final_modulations[0], model.unpatchify_modules[0]]
    if fgn:
        expected_modules.append(model.pixel_decoder.head)
    expected_ids = {id(p) for module in expected_modules for p in module.parameters()}
    reported = fine_head_params(model)
    assert {id(p) for p in reported} == expected_ids
    assert len(reported) == len(expected_ids)
    groups = gradient_sectors(model)
    output_ids = {id(p) for p in groups["output"]}
    assert expected_ids <= output_ids
    if fgn:
        assert groups["noise_modulation"]
