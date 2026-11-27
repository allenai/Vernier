"""conv_decoder.terms (which terms reach the output; ("c",) = the linear + bicubic head, phys_mean_fc_4vars_s2_linear):
the default sums every term, the C-only output is the C term and trains only C, and invalid term lists are refused."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from vernier.models.covariate_decoder import CovariateDecoder

DIM, OUT, PATCH, NH = 32, 4, 8, 3
STATIC, PRIOR = list(range(6)), list(range(6, 10))  # statics: 2 "terrain" + 4 "embedding" channels
EMB = [2, 3, 4, 5]  # positions of the "embedding" within the statics


def _dec(**kw: Any) -> CovariateDecoder:
    base: dict[str, Any] = dict(
        hidden=16, k=4, smooth_px=0.0, static_bands=1, use_gain=False, psi_prior_bands=True, psi_k=4,
        psi_band_sigmas=(), psi_use_static=False, token_context=False, token_proj=False,
    )  # fmt: skip
    base.update(kw)
    return CovariateDecoder(DIM, OUT, PATCH, STATIC, PRIOR, **base)


def _inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, DIM, 1, NH, NH, generator=g), torch.randn(2, 10, 1, NH * PATCH, NH * PATCH, generator=g)


def _perturb(m: torch.nn.Module, seed: int = 1) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))


def test_default_terms_sum_every_term():
    d = _dec()
    _perturb(d)
    tokens, skip = _inputs()
    comp = d.components(tokens, skip)
    want = (comp["c"] + comp["aphi"] + comp["bpsi"]).reshape(2, 1, OUT, NH * PATCH, NH * PATCH).permute(0, 2, 1, 3, 4)
    assert torch.allclose(d(tokens, skip), want, atol=1e-6)


def test_c_only_output_is_the_c_term_and_trains_only_c():
    d = _dec(terms=("c",))
    _perturb(d)
    tokens, skip = _inputs()
    out = d(tokens, skip)
    comp = d.components(tokens, skip)
    want = comp["c"].reshape(2, 1, OUT, NH * PATCH, NH * PATCH).permute(0, 2, 1, 3, 4)
    assert torch.allclose(out, want, atol=1e-6)
    d.zero_grad()
    d(tokens, skip).square().mean().backward()
    assert d.head_c is not None and d.head_c.weight.grad is not None and float(d.head_c.weight.grad.abs().sum()) > 0
    for h in (d.head_a, d.head_b):
        assert h is not None and (h.weight.grad is None or float(h.weight.grad.abs().sum()) == 0.0)


@pytest.mark.parametrize("bad", [(), ("aphi",), ("c", "nope")])
def test_terms_refusals(bad):
    with pytest.raises(ValueError, match="terms"):
        _dec(terms=bad)
