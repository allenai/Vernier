"""Raw-channel surface fusion, ensemble routing, and default compatibility."""

from copy import deepcopy

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import nn

from vernier.models.earthdit import EarthDiT
from vernier.models.fgn import FGNEarthDiT
from vernier.train import load_cfg


def _kwargs():
    return dict(
        inputs={
            "xt": dict(size=[2, 2, 8, 8], resolution=[1, 1, 1]),
            "terrain": dict(size=[3, 1, 8, 8], resolution=[1, 1, 1]),
            "aef": dict(size=[5, 1, 8, 8], resolution=[1, 1, 1]),
        },
        nodes={
            "p_xt": dict(type="patchify", inputs=["xt"], dim=16, patch=[1, 2, 2]),
            "p_terrain": dict(type="patchify", inputs=["terrain"], dim=16, patch=[1, 2, 2], conv_type="2d"),
            "p_aef": dict(type="patchify", inputs=["aef"], dim=16, patch=[1, 2, 2], conv_type="2d"),
        },
        streams=["p_xt", "p_terrain", "p_aef"],
        outputs=[dict(stream_idx=0, out_channels=2)],
        num_blocks=2,
        num_heads=2,
        pos_embed_type="sincos",
        zero_init_output=False,
    )


def _inputs():
    return (
        torch.randn(1, 2, 2, 8, 8),
        torch.zeros(1),
        dict(
            terrain=torch.randn(1, 3, 1, 8, 8, requires_grad=True), aef=torch.randn(1, 5, 1, 8, 8, requires_grad=True)
        ),
    )


@pytest.mark.parametrize("injection", ["addition", "spatial_adaln"])
@pytest.mark.parametrize("members", [2, 4])
def test_single_raw_conv_conditions_members_and_backpropagates(injection, members):
    torch.manual_seed(2)
    kwargs = _kwargs()
    original = deepcopy(kwargs)
    model = FGNEarthDiT(
        **kwargs,
        fuse_terrain_aef=True,
        fgn=dict(rank=3, mode="spatial", injection=injection, surface_inputs=["terrain", "aef"]),
    )
    assert kwargs == original  # Constructor must not mutate saved graph config.
    conv = model.node_modules["p_terrain"]
    assert isinstance(conv, nn.Conv2d) and conv.in_channels == 8
    assert "p_aef" not in model.node_modules
    assert model.stream_names == ["p_xt", "p_terrain"]
    assert model.node_infos["p_terrain"].static
    assert model._fgn_surface_nodes == ("p_terrain",)
    assert model.surface_fusion.in_features == 16
    seen = []
    hook = conv.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    xt, t, cond = _inputs()
    out = model(xt, t, **cond, num_members=members)
    hook.remove()
    assert len(seen) == 1  # Shared patchifier runs at B, before K replication.
    assert torch.equal(seen[0], torch.cat([cond["terrain"], cond["aef"]], dim=1).squeeze(2))
    assert out.shape == (members, 1, 2, 2, 8, 8)
    assert torch.isfinite(out).all() and not torch.equal(out[0], out[1])
    out.square().mean().backward()
    for value in (
        cond["terrain"],
        cond["aef"],
        conv.weight,
        model.surface_fusion.weight,
        model.latent_projection.weight,
    ):
        assert value.grad is not None and torch.isfinite(value.grad).all()
        assert value.grad.abs().sum() > 0
    assert conv.weight.grad is not None
    assert conv.weight.grad[:, :3].abs().sum() > 0
    assert conv.weight.grad[:, 3:].abs().sum() > 0


def test_default_off_has_identical_parameters_and_outputs():
    torch.manual_seed(7)
    implicit = EarthDiT(**_kwargs())
    torch.manual_seed(7)
    explicit = EarthDiT(**_kwargs(), fuse_terrain_aef=False)
    assert implicit.state_dict().keys() == explicit.state_dict().keys()
    assert all(torch.equal(value, explicit.state_dict()[key]) for key, value in implicit.state_dict().items())
    xt, t, cond = _inputs()
    assert torch.equal(implicit(xt, t, **cond), explicit(xt, t, **cond))


def test_output_index_remaps_when_removed_stream_precedes_output():
    kwargs = _kwargs()
    kwargs["streams"] = ["p_aef", "p_terrain", "p_xt"]
    kwargs["outputs"] = [dict(stream_idx=2, out_channels=2)]
    model = EarthDiT(**kwargs, fuse_terrain_aef=True)
    assert model.stream_names == ["p_terrain", "p_xt"]
    assert model.output_defs == [dict(stream_idx=1, out_channels=2)]


@pytest.mark.parametrize(
    "change,match",
    [
        ("missing", "enabled static"),
        ("time", "enabled static"),
        ("dim", "matching surface"),
        ("patch", "matching surface"),
        ("size", "spatial"),
        ("resolution", "resolution"),
        ("conv", "conv_type"),
        ("bottleneck", "bottleneck_dim"),
        ("output", "conditioning surfaces"),
        ("downstream", "downstream"),
    ],
)
def test_incompatible_fusion_fails_during_construction(change, match):
    kwargs = _kwargs()
    if change == "missing":
        del kwargs["inputs"]["aef"]
    elif change == "time":
        kwargs["inputs"]["aef"]["size"][1] = 2
    elif change == "dim":
        kwargs["nodes"]["p_aef"]["dim"] = 8
    elif change == "patch":
        kwargs["nodes"]["p_aef"]["patch"] = [1, 4, 4]
    elif change == "size":
        kwargs["inputs"]["aef"]["size"][2] = 16
    elif change == "resolution":
        kwargs["inputs"]["aef"]["resolution"][2] = 2
    elif change == "conv":
        kwargs["nodes"]["p_aef"]["conv_type"] = "3d"
    elif change == "bottleneck":
        kwargs["bottleneck_dim"] = 8
    elif change == "output":
        kwargs["outputs"][0]["stream_idx"] = 2
    else:
        kwargs["nodes"]["fuse"] = dict(type="mlp", inputs=["p_aef"], dim=16)
    with pytest.raises(ValueError, match=match):
        EarthDiT(**kwargs, fuse_terrain_aef=True)


def test_spatial_fgn_requires_both_inputs_of_shared_patchifier():
    with pytest.raises(ValueError, match="include all inputs"):
        FGNEarthDiT(**_kwargs(), fuse_terrain_aef=True, fgn=dict(rank=3, mode="spatial", surface_inputs=["terrain"]))


@pytest.mark.parametrize("pert", ["backbone", "pix", "both"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_fused_surface_supports_pixel_decoder_noise_paths(pert, checkpointing):
    model = FGNEarthDiT(
        **_kwargs(),
        fuse_terrain_aef=True,
        pixel_decoder=dict(
            embed_dim=8,
            depth=4,
            num_heads=2,
            attn_kernel=3,
            na_backend="dense",
            adaln_mode="bilinear_dw",
            activation_checkpointing=checkpointing,
        ),
        fgn=dict(rank=3, mode="spatial", injection="spatial_adaln", surface_inputs=["terrain", "aef"], pert=pert),
    )
    xt, t, cond = _inputs()
    batches = []
    hook = model.blocks[0].register_forward_pre_hook(lambda module, args: batches.append(args[0][0].shape[0]))
    output = model(xt, t, **cond, num_members=4)
    hook.remove()
    assert batches == [1 if pert == "pix" else 4]
    assert model._fgn_surface_nodes == ("p_terrain",)
    assert model.surface_fusion.in_features == 16
    assert model.surface_fusion.out_features == (8 if pert == "pix" else 16)
    assert output.shape == (4, 1, 2, 2, 8, 8)
    assert not torch.equal(output[0], output[1])
    output.square().mean().backward()
    for value in (cond["terrain"], cond["aef"], model.surface_fusion.weight, model.latent_projection.weight):
        assert value.grad is not None and torch.isfinite(value.grad).all() and value.grad.norm() > 0
