"""The simple covariate decoder: token_proj=False (heads read the tokens directly) and phi_groups (one phi basis
per static input, each with its own A). Zero start, the split's per-group terms sum to the A·φ term, a split basis
only sees its own channels, gradients flow, and refusals (the S2 recipe itself: tests/test_s2_recipe.py)."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from vernier.models.covariate_decoder import CovariateDecoder

DIM, OUT, PATCH, NH = 32, 4, 8, 3
STATIC, PRIOR = list(range(6)), list(range(6, 10))  # statics: 2 "terrain" + 4 "embedding" channels


def _dec(**kw: Any) -> CovariateDecoder:
    base: dict[str, Any] = dict(
        hidden=16,
        k=4,
        smooth_px=0.0,
        static_bands=1,
        use_gain=False,
        psi_prior_bands=True,
        psi_k=4,
        psi_band_sigmas=(),
        psi_use_static=False,
        token_context=False,
        token_proj=False,
    )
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


def test_heads_read_tokens_directly():
    d = _dec()
    assert d.proj is None and d.down is None and d.up_ctx is None
    assert d.head_c is not None and d.head_a is not None and d.head_b is not None
    assert d.head_c.in_channels == DIM and d.head_a.in_channels == DIM and d.head_b.in_channels == DIM
    tokens, skip = _inputs()
    out = d(tokens, skip)
    assert out.shape == (2, OUT, 1, NH * PATCH, NH * PATCH) and float(out.abs().max()) == 0.0


def test_phi_groups_terms_sum_and_isolate():
    d = _dec(phi_groups=[[0, 1], [2, 3, 4, 5]], phi_group_names=["terrain", "aef"])
    assert d.k == 8 and d.k_group == 4 and len(d.phi_split) == 2 and d.phi is None
    assert d.head_a is not None and d.head_a.out_channels == OUT * 8
    _perturb(d)
    tokens, skip = _inputs(2)
    comp = d.components(tokens, skip)
    assert torch.allclose(comp["aphi_terrain"] + comp["aphi_aef"], comp["aphi"], atol=1e-5)
    skip2 = skip.clone()
    skip2[:, 2:6] += 1.0  # change only the "embedding" channels
    comp2 = d.components(tokens, skip2)
    assert torch.allclose(comp2["aphi_terrain"], comp["aphi_terrain"])  # the terrain basis never sees them
    assert not torch.allclose(comp2["aphi_aef"], comp["aphi_aef"])
    d.eval()
    d(tokens, skip)
    assert {"aphi_terrain_rms", "aphi_aef_rms", "bpsi_rms"} <= set(d.film_stats)


def test_gradients_flow():
    d = _dec(phi_groups=[[0, 1], [2, 3, 4, 5]], phi_group_names=["terrain", "aef"])
    _perturb(d)
    tokens, skip = _inputs(4)
    d(tokens, skip).square().mean().backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in d.parameters())


def test_refusals():
    with pytest.raises(ValueError, match="token_proj"):
        _dec(token_context=True)
    with pytest.raises(ValueError, match="static_bands=1"):
        _dec(phi_groups=[[0, 1], [2, 3, 4, 5]], phi_group_names=["terrain", "aef"], static_bands=5)
    with pytest.raises(ValueError, match="partition"):
        _dec(phi_groups=[[0, 1], [2, 3]])
    with pytest.raises(ValueError, match="name every"):
        _dec(phi_groups=[[0, 1], [2, 3, 4, 5]], phi_group_names=["terrain"])


def test_defaults_unchanged():
    d = CovariateDecoder(DIM, OUT, PATCH, STATIC, PRIOR, hidden=16, k=4)
    assert d.proj is not None and d.phi is not None and not d.phi_groups and d.k == 4
