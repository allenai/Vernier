"""Weather-conditioned noise: SpAdaLN modulated by the initial HRRR-forecast embedding (fgn.surface_source=hrrr)."""

import pytest
import torch
import torch.nn.functional as F

from vernier.models.ms_encoder import InputConfig
from vernier.models.fgn import FGNMSEncoder


def _model(source="hrrr", *, frames=1, hrrr_frames=None, input_dropout=None, **fgn_extra):
    """xt 8x8 (patch 2 -> 4x4 tokens); hrrr 2x2 cells of 4 px tile the same footprint (registered)."""
    hrrr_frames = frames if hrrr_frames is None else hrrr_frames
    fgn = {"mode": "spatial", "rank": 3, "injection": "spatial_adaln", "surface_source": source, **fgn_extra}
    return FGNMSEncoder(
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
    assert model.fgn_surface_source == "hrrr"
    assert model.surface_fusion.in_features == 8  # the hrrr patch embedding only: no terrain, no hrrr_cond
    xt, t, data = _inputs(model, batch=1)
    state = model.encode_tokens(xt, t, **data)
    z = torch.randn(2, 1, model.fgn_rank)
    fused = model.surface_fusion(state.node_outputs["p_hrrr"]).unsqueeze(1)  # (B, 1, 2*2, D)
    expected = _lift(fused, 2, 2).unsqueeze(0) * model.latent_projection(z).unsqueeze(2)
    torch.testing.assert_close(model._noise_condition(state, z), expected.flatten(0, 1), atol=1e-6, rtol=1e-5)


def test_fusing_on_the_coarse_grid_equals_lifting_the_embeddings_first():
    model = _model()
    xt, t, data = _inputs(model)
    state = model.encode_tokens(xt, t, **data)
    tokens = state.node_outputs["p_hrrr"].unsqueeze(1)
    lift_first = model.surface_fusion(_lift(tokens, 2, 2))
    torch.testing.assert_close(model._weather_surface(state), lift_first, atol=1e-6, rtol=1e-5)


def test_modulation_follows_the_forecast_only_and_trains():
    model = _model()
    xt, t, data = _inputs(model)
    surface = model._weather_surface(model.encode_tokens(xt, t, **data))
    for name in ("terrain", "hrrr_cond"):
        other = dict(data, **{name: data[name] + 1.0})
        torch.testing.assert_close(model._weather_surface(model.encode_tokens(xt, t, **other)), surface)
    windier = dict(data, hrrr=data["hrrr"] * 2.0)
    assert not torch.allclose(model._weather_surface(model.encode_tokens(xt, t, **windier)), surface)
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
    torch.testing.assert_close(paired._weather_surface(state), _lift(fused, 2, 2), atol=1e-6, rtol=1e-5)

    concat = _model(frames=1, hrrr_frames=3)
    assert concat.surface_fusion.in_features == 3 * 8
    xt, t, data = _inputs(concat)
    state = concat.encode_tokens(xt, t, **data)
    tokens = state.node_outputs["p_hrrr"].reshape(2, 3, 4, 8).permute(0, 2, 1, 3).reshape(2, 1, 4, 24)
    torch.testing.assert_close(
        concat._weather_surface(state), _lift(concat.surface_fusion(tokens), 2, 2), atol=1e-6, rtol=1e-5
    )
    with pytest.raises(ValueError, match="hrrr token frames"):
        _model(frames=2, hrrr_frames=3)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"source": "aux"}, "surface_source"),
        ({"source": "static"}, "surface_source"),
        ({"source": None}, "surface_source"),
        ({"mode": "fgn"}, "surface_source"),
        ({"pert": "both"}, "fgn.pert"),
        ({"injection": "addition"}, "fgn.injection"),
        ({"surface_norm": "rms"}, "fgn.surface_norm"),
        ({"branch_depth": 1}, "fgn.branch_depth"),
        ({"global_adaln_inputs": ["hrrr"]}, "fgn.global_adaln_inputs"),
        ({"pyramid": {"enabled": True}}, "fgn.pyramid"),
        ({"deterministic": True}, "fgn.deterministic"),
        ({"noise_enabled": False}, "fgn.noise_enabled"),
        ({"input_dropout": {"hrrr": 0.2}}, "input_dropout"),
    ],
)
def test_unsupported_settings_fail_loudly(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _model(**kwargs)


def test_hrrr_source_needs_the_hrrr_forecast_input():
    with pytest.raises(ValueError, match="hrrr"):
        FGNMSEncoder(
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
            fgn={"mode": "spatial", "rank": 3, "surface_source": "hrrr"},
        )
