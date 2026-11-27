"""SpAdaLN modulated by the initial HRRR-forecast embedding (fgn.surface_source=hrrr)."""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import open_dict

from tests.test_simple_stage2 import STAGE2, TINY, _pair
from vernier.ddp import EMA
from vernier.forecast_oneshot import load_oneshot_weights
from vernier.models.earthdit import InputConfig
from vernier.models.fgn import FGNEarthDiT
from vernier.train import load_cfg

OMIT = object()


def _model(source="hrrr", *, frames=1, hrrr_frames=None, injection="addition", input_dropout=None, **fgn_extra):
    """xt 8x8 (patch 2 -> 4x4 tokens); hrrr 2x2 cells of 4 px tile the same footprint (registered)."""
    hrrr_frames = frames if hrrr_frames is None else hrrr_frames
    fgn = {"mode": "spatial", "rank": 3, "surface_inputs": ["terrain"], "injection": injection, **fgn_extra}
    if source is not OMIT:
        fgn["surface_source"] = source
    return FGNEarthDiT(
        inputs={
            "xt": InputConfig([2, frames, 8, 8], [1, 1, 1]),
            "terrain": InputConfig([3, 1, 8, 8], [1, 1, 1]),
            "hrrr": InputConfig([4, hrrr_frames, 2, 2], [1, 4, 4]),
            "hrrr_cond": InputConfig([2, hrrr_frames, 2, 2], [1, 4, 4]),
        },
        nodes={
            "p_xt": {"type": "patchify", "inputs": ["xt"], "dim": 16, "patch": [1, 2, 2]},
            "p_terrain": {"type": "patchify", "inputs": ["terrain"], "dim": 12, "patch": [1, 2, 2], "conv_type": "2d"},
            "p_hrrr": {"type": "patchify", "inputs": ["hrrr"], "dim": 8, "patch": [1, 1, 1]},
            "p_cond": {"type": "patchify", "inputs": ["hrrr_cond"], "dim": 4, "patch": [1, 1, 1]},
        },
        streams=["p_xt", "p_terrain", "p_hrrr", "p_cond"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=2,
        num_heads=2,
        pos_embed_type="sincos",
        zero_init_output=False,
        input_dropout=input_dropout,
        fgn=fgn,
    )


def _inputs(model, batch=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    data = {name: torch.randn(batch, *cfg.size, generator=g) for name, cfg in model.input_configs.items()}
    return data.pop("xt"), torch.zeros(batch), data


def _lift(field, height, width, size=(4, 4)):
    """(B, T, h*w, D) coarse field -> (B, T*H*W, D) bicubic (align_corners=False) on the token grid."""
    b, t, _, d = field.shape
    grid = field.reshape(b * t, height, width, d).permute(0, 3, 1, 2)
    lifted = F.interpolate(grid, size=size, mode="bicubic", align_corners=False)
    return lifted.permute(0, 2, 3, 1).reshape(b, t * size[0] * size[1], d)


def test_noise_is_lifted_fused_hrrr_forecast_times_projected_latent():
    model = _model()
    assert model.fgn_surface_source == "hrrr" and model.fgn_surface_inputs == ("hrrr",)
    assert model.surface_fusion.in_features == 8  # the hrrr patch embedding only: no terrain, no hrrr_cond
    xt, t, data = _inputs(model, batch=1)
    state = model.encode_tokens(xt, t, **data)
    z = torch.randn(2, 1, model.fgn_rank)
    ensemble = model._ensemble_state(state, 2, z)
    fused = model.surface_fusion(state.node_outputs["p_hrrr"]).unsqueeze(1)  # (B, 1, 2*2, D)
    expected = _lift(fused, 2, 2).unsqueeze(0) * model.latent_projection(z).unsqueeze(2)
    baseline = state.stream_tokens[0].repeat(2, 1, 1).reshape_as(ensemble.stream_tokens[0])
    torch.testing.assert_close(ensemble.stream_tokens[0] - baseline, expected.flatten(0, 1), atol=1e-6, rtol=1e-5)


def test_fusing_on_the_coarse_grid_equals_lifting_the_embeddings_first():
    model = _model()
    xt, t, data = _inputs(model)
    state = model.encode_tokens(xt, t, **data)
    tokens = state.node_outputs["p_hrrr"].unsqueeze(1)
    lift_first = model.surface_fusion(_lift(tokens, 2, 2))
    torch.testing.assert_close(model._spatial_surface(state, model.surface_fusion), lift_first, atol=1e-6, rtol=1e-5)


def test_modulation_follows_the_forecast_only_and_trains():
    model = _model(injection="spatial_adaln")
    xt, t, data = _inputs(model)
    surface = model._spatial_surface(model.encode_tokens(xt, t, **data), model.surface_fusion)
    for name in ("terrain", "hrrr_cond"):
        other = dict(data, **{name: data[name] + 1.0})
        torch.testing.assert_close(
            model._spatial_surface(model.encode_tokens(xt, t, **other), model.surface_fusion), surface
        )
    windier = dict(data, hrrr=data["hrrr"] * 2.0)
    assert not torch.allclose(
        model._spatial_surface(model.encode_tokens(xt, t, **windier), model.surface_fusion), surface
    )
    out = model(xt, t, **data, num_members=2, z=torch.randn(2, xt.shape[0], 3))
    assert out.shape == (2, 2, 2, 1, 8, 8)
    out.square().mean().backward()
    assert model.surface_fusion.weight.grad is not None and model.surface_fusion.weight.grad.abs().sum() > 0
    hrrr_patch = next(p for n, p in model.node_modules["p_hrrr"].named_parameters() if n.endswith("weight"))
    assert hrrr_patch.grad is not None and hrrr_patch.grad.abs().sum() > 0


def test_frames_pair_one_to_one_or_concatenate_for_a_single_primary_frame():
    paired = _model(frames=2)
    xt, t, data = _inputs(paired)
    state = paired.encode_tokens(xt, t, **data)
    fused = paired.surface_fusion(state.node_outputs["p_hrrr"]).reshape(2, 2, 4, -1)  # frame by frame
    torch.testing.assert_close(
        paired._spatial_surface(state, paired.surface_fusion), _lift(fused, 2, 2), atol=1e-6, rtol=1e-5
    )

    concat = _model(frames=1, hrrr_frames=3)
    assert concat.surface_fusion.in_features == 3 * 8
    xt, t, data = _inputs(concat)
    state = concat.encode_tokens(xt, t, **data)
    tokens = state.node_outputs["p_hrrr"].reshape(2, 3, 4, 8).permute(0, 2, 1, 3).reshape(2, 1, 4, 24)
    torch.testing.assert_close(
        concat._spatial_surface(state, concat.surface_fusion),
        _lift(concat.surface_fusion(tokens), 2, 2),
        atol=1e-6,
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="hrrr token frames"):
        _model(frames=2, hrrr_frames=3)


@pytest.mark.parametrize("source", [OMIT, None, "static"])
def test_static_default_is_unchanged(source):
    torch.manual_seed(7)
    legacy = _model(OMIT)
    torch.manual_seed(7)
    current = _model(source)
    assert current.fgn_surface_source == "static" and current.surface_fusion.in_features == 12
    assert legacy.state_dict().keys() == current.state_dict().keys()
    assert all(torch.equal(a, b) for a, b in zip(legacy.state_dict().values(), current.state_dict().values()))
    xt, t, data = _inputs(legacy)
    z = torch.randn(2, xt.shape[0], 3)
    assert torch.equal(legacy(xt, t, **data, num_members=2, z=z), current(xt, t, **data, num_members=2, z=z))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"source": "aux"}, "surface_source must be"),
        ({"mode": "fgn"}, "requires mode=spatial"),
        ({"pert": "both"}, "pert=backbone"),
        ({"input_dropout": {"hrrr": 0.2}}, "unmasked"),
    ],
)
def test_unsupported_hrrr_settings_fail_loudly(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _model(**kwargs)


def test_hrrr_source_needs_the_hrrr_forecast_input():
    with pytest.raises(ValueError, match="hrrr"):
        FGNEarthDiT(
            inputs={"xt": InputConfig([2, 1, 8, 8], [1, 1, 1]), "terrain": InputConfig([3, 1, 8, 8], [1, 1, 1])},
            nodes={
                "p_xt": {"type": "patchify", "inputs": ["xt"], "dim": 16, "patch": [1, 2, 2]},
                "p_terrain": {
                    "type": "patchify",
                    "inputs": ["terrain"],
                    "dim": 12,
                    "patch": [1, 2, 2],
                    "conv_type": "2d",
                },
            },
            streams=["p_xt", "p_terrain"],
            outputs=[{"stream_idx": 0, "out_channels": 2}],
            num_blocks=1,
            num_heads=2,
            pos_embed_type="sincos",
            fgn={"mode": "spatial", "rank": 3, "surface_inputs": ["terrain"], "surface_source": "hrrr"},
        )


@pytest.mark.parametrize("frames", [1, 2])
def test_static_hrrr_adds_w_static_on_the_static_field_to_the_lifted_w_hrrr_field(frames):
    model = _model("static_hrrr", frames=frames)
    assert model.fgn_surface_inputs == ("terrain", "hrrr") and model._fgn_surface_nodes == ("p_terrain", "p_hrrr")
    assert model.surface_fusion.in_features == 8 and model.surface_fusion.bias is not None  # W_hrrr, the one bias
    assert model.surface_fusion_static.in_features == 12 and model.surface_fusion_static.bias is None  # W_static
    xt, t, data = _inputs(model)
    state = model.encode_tokens(xt, t, **data)
    static = model.surface_fusion_static(state.node_outputs["p_terrain"]).unsqueeze(1)  # same field at every time
    lifted = _lift(state.node_outputs["p_hrrr"].reshape(2, frames, 4, 8), 2, 2).reshape(2, frames, 16, 8)
    expected = (model.surface_fusion(lifted) + static).reshape(2, frames * 16, -1)
    torch.testing.assert_close(model._spatial_surface(state, model.surface_fusion), expected, atol=1e-6, rtol=1e-5)


def test_static_hrrr_layers_start_at_their_own_fan_in_scale():
    torch.manual_seed(0)
    model = _model("static_hrrr")
    for layer, fan_in in ((model.surface_fusion_static, 12), (model.surface_fusion, 8)):
        bound = 1 / fan_in**0.5  # nn.Linear's default kaiming-uniform bound
        assert layer.weight.abs().max() <= bound and layer.weight.abs().max() > 0.8 * bound


def test_static_hrrr_follows_terrain_and_forecast_not_the_aux_stream_and_trains():
    model = _model("static_hrrr", injection="spatial_adaln")
    xt, t, data = _inputs(model)
    surface = model._spatial_surface(model.encode_tokens(xt, t, **data), model.surface_fusion)
    aux = dict(data, hrrr_cond=data["hrrr_cond"] + 1.0)
    torch.testing.assert_close(model._spatial_surface(model.encode_tokens(xt, t, **aux), model.surface_fusion), surface)
    for name in ("terrain", "hrrr"):
        moved = dict(data, **{name: data[name] * 2.0})
        assert not torch.allclose(
            model._spatial_surface(model.encode_tokens(xt, t, **moved), model.surface_fusion), surface
        )
    out = model(xt, t, **data, num_members=2, z=torch.randn(2, xt.shape[0], 3))
    out.square().mean().backward()
    for layer in (model.surface_fusion_static, model.surface_fusion):
        assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
    for node in ("p_terrain", "p_hrrr"):
        weight = next(p for n, p in model.node_modules[node].named_parameters() if n.endswith("weight"))
        assert weight.grad is not None and weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "fgn"}, "requires mode=spatial"),
        ({"pert": "both"}, "pert=backbone"),
        ({"surface_inputs": []}, "at least one static model input"),
    ],
)
def test_unsupported_static_hrrr_settings_fail_loudly(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _model("static_hrrr", **kwargs)

