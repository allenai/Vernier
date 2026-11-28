"""``fgn.noise_enabled: false``: an ensemble whose members differ through member dropout alone
(the "MC dropout only" row of the probabilistic ablations)."""

import pytest
import torch

from tests.test_fgn_surface_hrrr import _inputs, _model
from vernier.fgn_mode import model_ensemble_enabled, model_noise_enabled
from vernier.models.fgn import is_fgn_noise_key
from vernier.models.member_dropout import indexed_member_context

DROPOUT = {"p": 0.5, "train": "independent", "eval": "independent"}


def _open_gates(model):
    """Random weights everywhere, so the feed-forward branches reach the output."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    return model


def test_noise_off_builds_no_noise_path():
    model = _model(noise_enabled=False, dropout=DROPOUT)
    assert model_ensemble_enabled(model) and not model_noise_enabled(model)
    assert not hasattr(model, "fgn_rank")
    assert not any(is_fgn_noise_key(key) for key in model.state_dict())
    with_noise = _model(dropout=DROPOUT)
    assert model_noise_enabled(with_noise)
    assert {k for k in with_noise.state_dict() if not is_fgn_noise_key(k)} == set(model.state_dict())


@pytest.mark.parametrize("training", [True, False])
def test_members_differ_through_dropout_alone(training):
    model = _open_gates(_model(noise_enabled=False, dropout=DROPOUT)).train(training)
    xt, t, data = _inputs(model)
    context = indexed_member_context([0, 1], 7, 3, xt.device)
    rng = torch.random.get_rng_state()
    out = model(xt, t, num_members=3, dropout_context=context, **data)
    assert torch.equal(rng, torch.random.get_rng_state())  # no latent is drawn
    assert out.shape == (3, 2, 2, 1, 8, 8)
    assert not torch.allclose(out[0], out[1]) and not torch.allclose(out[1], out[2])
    torch.testing.assert_close(model(xt, t, num_members=3, dropout_context=context, **data), out)


def test_without_dropout_the_members_are_equal():
    model = _open_gates(_model(noise_enabled=False)).eval()
    xt, t, data = _inputs(model)
    out = model(xt, t, num_members=2, **data)
    torch.testing.assert_close(out[0], out[1])


def test_explicit_latents_are_refused():
    model = _model(noise_enabled=False, dropout=DROPOUT)
    xt, t, data = _inputs(model)
    with pytest.raises(ValueError, match="noise_enabled"):
        model(xt, t, num_members=2, z=torch.zeros(2, 2, 3), **data)
