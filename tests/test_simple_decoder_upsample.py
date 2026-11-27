"""SimpleCovariateDecoder.upsample: the learned token->pixel heads (pixel-shuffle / conv-upsample) start at zero, vary
inside a token cell (bicubic cannot), keep the routes separate, and train."""

from __future__ import annotations

import pytest
import torch

from vernier.models.simple_decoder import SimpleCovariateDecoder

DIM, OUT, P, NT, CH = 32, 4, 8, 12, 16
INPUTS = {"terrain": list(range(0, 4)), "aef": list(range(4, 12)), "xt": list(range(12, 16))}
MODES = ["pixel-shuffle", "conv-upsample"]


def _dec(mode: str, **kw) -> SimpleCovariateDecoder:
    torch.manual_seed(0)
    return SimpleCovariateDecoder(DIM, OUT, P, INPUTS, hidden=16, k=4, bands=5, smooth_px=0, upsample=mode, **kw).eval()


def _io():
    torch.manual_seed(1)
    return torch.randn(2, DIM, 1, NT, NT), torch.randn(2, CH, 1, NT * P, NT * P)


@pytest.mark.parametrize("mode", MODES)
def test_starts_at_exactly_zero_and_has_no_bicubic_heads(mode):
    tok, skip = _io()
    d = _dec(mode)
    assert d(tok, skip).abs().max() == 0
    assert d.head_c is None and not len(d.head_a) and len(d.output_heads()) == 1 + 3 * 5


@pytest.mark.parametrize("mode", MODES)
def test_c_varies_inside_a_token_cell(mode):
    """A constant token field gives a constant bicubic map; the learned heads can still vary C within an 8x8 cell."""
    tok, skip = _io()
    d = _dec(mode)
    for m in (*d.upsampler.modules(), d.sub_c):
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.normal_(m.weight, std=0.5)
    c = d.components(tok.mean(dim=(-2, -1), keepdim=True).expand_as(tok), skip)["c"]
    cell = c[..., :P, :P]
    assert (cell - cell.mean(dim=(-2, -1), keepdim=True)).abs().max() > 1e-4


def test_learned_upsamplers_refuse_blur():
    with pytest.raises(ValueError, match="smooth_px=0"):
        SimpleCovariateDecoder(DIM, OUT, P, INPUTS, hidden=16, k=4, smooth_px=4.0, upsample="pixel-shuffle")


@pytest.mark.parametrize("mode", MODES)
def test_routes_stay_separate_and_it_trains(mode):
    tok, skip = _io()
    d = _dec(mode)
    for m in d.output_heads():
        torch.nn.init.normal_(m.weight, std=0.5)
    skip2 = skip.clone()
    skip2[:, 4:12] += torch.randn_like(skip2[:, 4:12])
    a, b = d.components(tok, skip), d.components(tok, skip2)
    assert torch.equal(a["terrain"], b["terrain"]) and torch.equal(a["xt"], b["xt"]) and torch.equal(a["c"], b["c"])
    assert not torch.allclose(a["aef"], b["aef"])
    d.train()
    d(tok.requires_grad_(), skip).square().mean().backward()
    assert all(p.grad is not None for n, p in d.named_parameters() if n.startswith(("sub_", "upsampler")))
