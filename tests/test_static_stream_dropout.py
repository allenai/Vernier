"""Opt-in FFN dropout on dedicated terrain/AEF streams preserves WN3 semantics."""

from copy import deepcopy

import pytest
import torch

from vernier.models.ms_encoder import AdaLNModulation, MSEncoder, InputConfig
from vernier.models.fgn import FGNMSEncoder
from vernier.models.member_dropout import indexed_member_context


def model_args():
    inputs = {
        name: InputConfig([channels, 1, 6, 6], [1, 1, 1])
        for name, channels in {"xt": 2, "terrain": 3, "aef": 4, "hrrr": 2, "hrrr_cond": 2}.items()
    }
    return dict(
        inputs=inputs,
        nodes={
            name + "_patch": {
                "type": "patchify",
                "inputs": [name],
                "dim": 8,
                "patch": [1, 2, 2],
                **({"conv_type": "2d"} if name in ("terrain", "aef") else {}),
            }
            for name in inputs
        },
        streams=[name + "_patch" for name in inputs],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=3,
        num_heads=2,
        zero_init_output=False,
    )


def make_model(*, streams=("xt", "aef", "terrain")):
    model = FGNMSEncoder(
        **model_args(),
        fgn={
            "mode": "spatial",
            "surface_source": "hrrr",
            "injection": "spatial_adaln",
            "rank": 3,
            "dropout": {"p": 0.1, "train": "shared", "eval": "independent", "streams": list(streams)},
        },
    )
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, AdaLNModulation):
                module.linear.bias.fill_(0.1)
    return model


def inputs():
    xt = torch.randn(2, 2, 1, 6, 6)
    extras = {
        name: torch.randn(2, c, 1, 6, 6) for name, c in {"terrain": 3, "aef": 4, "hrrr": 2, "hrrr_cond": 2}.items()
    }
    return xt, extras, torch.randn(3, 2, 3), indexed_member_context([23, 99], 42, 3, "cpu")


@pytest.mark.parametrize("training", [True, False])
def test_static_masks_are_active_shared_only_in_training_and_distinct_per_site(training):
    model = make_model().train(training)
    _, _, _, ctx = inputs()
    masks = []
    for block in model.blocks:
        for name, ffn in zip(model.input_configs, block.ffns, strict=True):
            h = torch.ones(6, 9, 32)
            out = ffn.drop(h, ctx)
            if name not in {"xt", "aef", "terrain"}:
                assert out is h
                continue
            assert ffn.drop.config.p == 0.1
            assert out.unique().tolist() == pytest.approx([0, 1 / 0.9])
            members = out.reshape(3, 2, 9, 32)
            assert torch.equal(members[0], members[1]) == training
            masks.append(out)
    assert len(masks) == 9
    assert all(not torch.equal(a, b) for i, a in enumerate(masks) for b in masks[i + 1 :])


def test_static_dropout_backward_and_indexed_member_chunk_equivalence():
    model = make_model().eval()
    xt, extras, z, ctx = inputs()
    full = model(xt, torch.zeros(2), **extras, z=z, num_members=3, dropout_context=ctx)
    chunks = [
        model(xt, torch.zeros(2), **extras, z=z[k : k + 1], num_members=1, dropout_context=ctx.member_block(k, 1))
        for k in range(3)
    ]
    torch.testing.assert_close(full, torch.cat(chunks), rtol=3e-5, atol=2e-6)
    assert not torch.equal(full[0], full[1])
    full.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # Static FFNs in earlier blocks influence xt through the next joint attention.
    for index in (0, 1, 2):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.blocks[0].ffns[index].parameters())


def test_expanding_stream_selection_preserves_weights_inputs_and_noise_conditioning():
    old = make_model(streams=("xt",)).eval()
    new = deepcopy(old)
    keys = set(old.state_dict())
    new.configure_dropout({"p": 0.1, "train": "shared", "eval": "independent", "streams": ["xt", "aef", "terrain"]})
    new.load_state_dict(old.state_dict(), strict=True)
    assert set(new.state_dict()) == keys
    xt, extras, z, ctx = inputs()
    states = [m.encode_tokens(xt, torch.zeros(2), **extras) for m in (old, new)]
    for a, b in zip(states[0].stream_tokens, states[1].stream_tokens, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    a, b = [m._noise_condition(s, z) for m, s in zip((old, new), states, strict=True)]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    off = indexed_member_context([23, 99], 42, 3, "cpu", policy="off")
    torch.testing.assert_close(
        old(xt, torch.zeros(2), **extras, z=z, num_members=3, dropout_context=off),
        new(xt, torch.zeros(2), **extras, z=z, num_members=3, dropout_context=off),
        rtol=0,
        atol=0,
    )
    assert not torch.equal(
        old(xt, torch.zeros(2), **extras, z=z, num_members=3, dropout_context=ctx),
        new(xt, torch.zeros(2), **extras, z=z, num_members=3, dropout_context=ctx),
    )


def test_disabled_static_stream_is_rejected():
    args = model_args()
    args["streams"].remove("aef_patch")
    with pytest.raises(ValueError, match="one enabled dedicated stream"):
        MSEncoder(**args, dropout={"p": 0.1, "streams": ["aef"]})


def test_all_selected_streams_compile_with_finite_backward():
    model = make_model().train()
    xt, extras, z, ctx = inputs()
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    out = compiled(xt, torch.zeros(2), **extras, z=z, num_members=3, dropout_context=ctx)
    out.square().mean().backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
