"""The covariate decoder's two per-pixel routes: one phi basis per static skip input, psi from the prior alone."""

from __future__ import annotations

import torch

from vernier.models.covariate_decoder import CovariateDecoder


def _dec() -> CovariateDecoder:
    torch.manual_seed(0)
    d = CovariateDecoder(8, 2, 4, {"terrain": [0], "embedding": [1, 2]}, [3, 4], k=4).eval()
    with torch.no_grad():
        for h in d.output_heads():  # un-zero the heads so the terms are non-trivial
            h.weight.normal_(0, 0.1)
    return d


def test_psi_reads_the_prior_alone_and_phi_the_static_inputs():
    d = _dec()
    assert d.psi[0].in_channels == 2
    assert [b[0].in_channels for b in d.phi_split] == [1, 2] and d.head_a.out_channels == 2 * 2 * 4
    tokens, skip = torch.randn(2, 8, 1, 3, 3), torch.randn(2, 5, 1, 12, 12)
    comp = d.components(tokens, skip)
    moved = skip.clone()
    moved[:, 1:3] += 1.0  # the embedding channels
    other = d.components(tokens, moved)
    assert torch.equal(other["bpsi"], comp["bpsi"]) and torch.equal(other["c"], comp["c"])
    assert torch.equal(other["aphi_terrain"], comp["aphi_terrain"])
    assert not torch.allclose(other["aphi_embedding"], comp["aphi_embedding"])
    torch.testing.assert_close(comp["aphi"], comp["aphi_terrain"] + comp["aphi_embedding"], atol=1e-6, rtol=1e-5)


def test_coefficient_maps_reach_the_output_through_bicubic_upsampling_only():
    d = _dec()
    tokens, skip = torch.randn(2, 8, 1, 3, 3), torch.randn(2, 5, 1, 12, 12)
    want = torch.nn.functional.interpolate(d.head_c(tokens[:, :, 0]), size=(12, 12), mode="bicubic")
    assert torch.equal(d.components(tokens, skip)["c"], want)
