"""SimpleCovariateDecoder: zero start, one basis per input (no cross-input mixing below token scale), per-input
fine-octave cut, terms sum to the output, and the recipe-D arm builds it."""

from __future__ import annotations

from typing import cast

import torch

from vernier.models.simple_decoder import SimpleCovariateDecoder

DIM, OUT, P, NT = 32, 4, 8, 12  # 12x12 tokens -> 96x96 px
INPUTS = {"terrain": list(range(0, 4)), "aef": list(range(4, 12)), "xt": list(range(12, 16))}
CH = 16


def _dec(**kw) -> SimpleCovariateDecoder:
    torch.manual_seed(0)
    d = SimpleCovariateDecoder(DIM, OUT, P, INPUTS, hidden=16, k=4, bands=5, **kw).eval()
    return d


def _randomise(d: SimpleCovariateDecoder) -> None:
    for m in d.output_heads():
        torch.nn.init.normal_(m.weight, std=0.5)


def test_starts_at_exactly_zero():
    d = _dec()
    out = d(torch.randn(2, DIM, 1, NT, NT), torch.randn(2, CH, 1, NT * P, NT * P))
    assert out.shape == (2, OUT, 1, NT * P, NT * P) and out.abs().max() == 0


def test_each_input_has_its_own_route():
    """Perturbing the embedding channels changes only the embedding term; the terrain and prior terms are exact."""
    d = _dec()
    _randomise(d)
    tok = torch.randn(2, DIM, 1, NT, NT)
    skip = torch.randn(2, CH, 1, NT * P, NT * P)
    skip2 = skip.clone()
    skip2[:, 4:12] += torch.randn_like(skip2[:, 4:12])
    a, b = d.components(tok, skip), d.components(tok, skip2)
    assert torch.equal(a["terrain"], b["terrain"]) and torch.equal(a["xt"], b["xt"]) and torch.equal(a["c"], b["c"])
    assert not torch.allclose(a["aef"], b["aef"])


def test_terms_sum_to_the_output_and_bands_telescope():
    d = _dec()
    _randomise(d)
    tok, skip = torch.randn(2, DIM, 1, NT, NT), torch.randn(2, CH, 1, NT * P, NT * P)
    comp = d.components(tok, skip)
    out = d(tok, skip)[:, :, 0]
    assert torch.allclose(comp["c"] + comp["terrain"] + comp["aef"] + comp["xt"], out, atol=1e-5)
    assert torch.allclose(
        sum((comp[f"aef_band_{i}"] for i in range(5)), torch.zeros_like(comp["aef"])), comp["aef"], atol=1e-5
    )
    assert set(d.film_stats) >= {"c_rms", "aphi_rms", "aef_rms", "aef_band_0_rms", "xt_band_4_rms"}


def test_fine_off_cuts_only_that_inputs_finest_octaves():
    d = _dec(fine_off={"aef": 2})
    _randomise(d)
    tok, skip = torch.randn(2, DIM, 1, NT, NT), torch.randn(2, CH, 1, NT * P, NT * P)
    comp = d.components(tok, skip)
    assert "aef_band_0" not in comp and "aef_band_1" not in comp and "aef_band_2" in comp
    assert "terrain_band_0" in comp and comp["terrain_band_0"].abs().max() > 0


def test_fine_detail_follows_a_static_edge_of_that_input_only():
    """A sharp terrain edge at column 48 puts fine energy in the terrain term there, none in the embedding term."""
    d = _dec()
    _randomise(d)
    basis = cast(torch.nn.Sequential, d.basis["terrain"])
    torch.nn.init.normal_(cast(torch.nn.Conv2d, basis[0]).weight, std=1.0)
    skip = torch.zeros(2, CH, 1, NT * P, NT * P)
    skip[:, :4, :, :, 48:] = 1.0
    with torch.no_grad():
        comp = d.components(torch.randn(2, DIM, 1, NT, NT), skip)
    fine = comp["terrain_band_0"][..., 16:-16, :].pow(2).mean(dim=(0, 1, 2))
    assert float(fine[46:50].mean()) > 8 * float(torch.cat([fine[16:40], fine[56:80]]).mean())
    assert float(comp["aef_band_0"].abs().max()) < 1e-5  # a uniform embedding has no fine band

