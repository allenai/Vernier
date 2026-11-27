"""Surface normalization location, member coherence, and mixed precision."""

from copy import deepcopy

import pytest
import torch

from tests.test_fgn import _inputs, _model
from tests.test_pixel_perturbation import _inputs as pixel_inputs
from tests.test_pixel_perturbation import _model as pixel_model
from vernier.train import load_cfg


def test_surface_normalization_precedes_noise_and_preserves_its_amplitude():
    model = _model(mode="spatial", injection="spatial_adaln")
    keys = set(model.state_dict())
    model.fgn_surface_norm = "rms"
    xt, t, terrain, rough = _inputs()
    state = model.encode_tokens(xt, t, terrain=terrain, rough=rough)
    fused = model.surface_fusion(torch.cat([state.node_outputs[n] for n in model._fgn_surface_nodes], dim=-1))
    normalized = model._normalize_surface(fused)
    torch.testing.assert_close(normalized.square().mean(-1), torch.ones_like(normalized[..., 0]), atol=2e-4, rtol=0)
    z = torch.randn(2, xt.shape[0], model.fgn_rank)
    actual = model._ensemble_state(state, 2, z).spatial_condition
    expected = (
        normalized.repeat(1, model.stream_infos[0].grid_shape[0], 1)[None] * model.latent_projection(z)[:, :, None]
    ).flatten(0, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(model._ensemble_state(state, 2, 2 * z).spatial_condition, 2 * actual, rtol=0, atol=0)
    assert set(model.state_dict()) == keys
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    y = model._normalize_surface(x)
    reference = torch.nn.functional.rms_norm(x.float(), (16,), eps=1e-6).to(x.dtype)
    torch.testing.assert_close(y, reference, rtol=0, atol=0)
    assert y.dtype == x.dtype
    y.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert not model._normalize_surface(torch.zeros_like(x)).any()
    model.fgn_surface_norm = None
    assert model._normalize_surface(x) is x


@pytest.mark.parametrize("pert", ["backbone", "pix", "both"])
def test_all_perturbation_paths_with_qk_rms_and_pixel_checkpointing(pert):
    model = pixel_model(
        noise_mode="spatial",
        checkpointing=True,
        qk_norm=True,
        qk_norm_type="rms",
        fgn={"pert": pert, "branch_depth": 0 if pert == "pix" else 1, "surface_norm": "rms"},
    )
    for block in model.pixel_decoder.blocks:
        block.attn.q_norm = torch.nn.RMSNorm(4, eps=1e-6)
        block.attn.k_norm = torch.nn.RMSNorm(4, eps=1e-6)
    seen = []
    hook = model.pixel_decoder.register_forward_pre_hook(
        lambda _m, _args, kwargs: seen.append(kwargs.get("noise_surface")), with_kwargs=True
    )
    xt, terrain, z = pixel_inputs(members=2)
    y = model(xt, torch.zeros(2), terrain=terrain, num_members=2, z=z)
    hook.remove()
    if pert != "backbone":
        assert seen[0] is not None
        torch.testing.assert_close(seen[0].square().mean(-1), torch.ones_like(seen[0][..., 0]), atol=2e-4, rtol=0)
    reference = deepcopy(model)
    reference.pixel_decoder.activation_checkpointing = False
    expected = reference(xt, torch.zeros(2), terrain=terrain, num_members=2, z=z)
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    y.square().mean().backward()
    expected.square().mean().backward()
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


@pytest.mark.parametrize("mode,norm", [("fgn", "rms"), ("spatial", "layer")])
def test_invalid_surface_norm_is_rejected(mode, norm):
    with pytest.raises(ValueError, match="surface_norm"):
        pixel_model(noise_mode=mode, fgn={"surface_norm": norm})

