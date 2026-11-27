"""SimpleCovariateDecoder ctx sources + per-route k, the EarthDiT hand-off of the static streams' final tokens,
and the trunk probe (scripts/trunk_probe.py) on a real small checkpoint."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.test_noprior_inputs import HRRR_PX, PX, _fake_inputs_4vars, _fake_prior_spec_4vars, _perturb
from vernier.models.simple_decoder import SimpleCovariateDecoder
from vernier.phys_head import build_phys_head_spec, predict_phys_head
from vernier.train import load_cfg

DIM, OUT, P, NT, CH = 32, 4, 8, 12, 16
INPUTS = {"terrain": list(range(0, 4)), "aef": list(range(4, 12)), "xt": list(range(12, 16))}


def _dec(**kw) -> SimpleCovariateDecoder:
    torch.manual_seed(0)
    d = SimpleCovariateDecoder(DIM, OUT, P, INPUTS, hidden=16, bands=5, **kw).eval()
    for m in d.output_heads():
        torch.nn.init.normal_(m.weight, std=0.5)
    return d


def test_per_route_k_sizes_the_bases_and_heads():
    d = _dec(k={"terrain": 4, "aef": 16, "xt": 4})
    assert d.k == {"terrain": 4, "aef": 16, "xt": 4}
    assert d.head_a["aef"].out_channels == 5 * OUT * 16 and d.head_a["terrain"].out_channels == 5 * OUT * 4
    out = d(torch.randn(2, DIM, 1, NT, NT), torch.randn(2, CH, 1, NT * P, NT * P))
    assert out.shape == (2, OUT, 1, NT * P, NT * P) and torch.isfinite(out).all()
    with pytest.raises(ValueError, match="k must be"):
        _dec(k={"bogus": 8})


def test_ctx_sources_feed_only_their_head():
    d = _dec(k=4, ctx={"terrain": ["xt", "terrain"], "c": ["xt"]}, ctx_dims={"terrain": 8})
    assert d.sources == {"terrain": ("xt", "terrain"), "aef": ("xt",), "xt": ("xt",), "c": ("xt",)}
    assert "xt+terrain" in d.ctx_blocks and d.required_ctx == ["terrain"]
    tok, skip = torch.randn(2, DIM, 1, NT, NT), torch.randn(2, CH, 1, NT * P, NT * P)
    ctx = {"terrain": torch.randn(2, 8, 1, NT, NT)}
    a = d.components(tok, skip, ctx)
    b = d.components(tok, skip, {"terrain": ctx["terrain"] + torch.randn_like(ctx["terrain"])})
    assert not torch.allclose(a["terrain"], b["terrain"])
    assert torch.equal(a["aef"], b["aef"]) and torch.equal(a["xt"], b["xt"]) and torch.equal(a["c"], b["c"])
    with pytest.raises(ValueError, match="ctx tokens"):
        d(tok, skip)  # the terrain tokens are required
    with pytest.raises(ValueError, match="ctx: heads"):
        _dec(ctx={"terrain": ["xt", "nope"]}, ctx_dims={"terrain": 8})
    # default = every head from xt alone, ctx ignored, original module names kept
    d0 = _dec()
    assert d0.required_ctx == [] and len(d0.ctx_blocks) == 0 and hasattr(d0, "proj")
    assert torch.equal(d0(tok, skip), d0(tok, skip, ctx))


SMALL = [
    "model/size=S8",
    "phys_head.compile_solver=false",
    f"sizes.xt_size=[4,1,{PX},{PX}]",
    f"sizes.terrain_size=[4,1,{PX},{PX}]",
    f"sizes.hrrr_size=[4,1,{HRRR_PX},{HRRR_PX}]",
    f"sizes.hrrr_cond_size=[4,1,{HRRR_PX},{HRRR_PX}]",
    f"sizes.aef_size=[64,1,{PX},{PX}]",
    "backbone_dim=32",
    "num_blocks=2",
    "num_heads=2",
]


def _small_simple_model(overrides: list[str]):
    cfg = load_cfg(
        [
            "model/size=S8",
            "phys_head.compile_solver=false",
            f"sizes.xt_size=[4,1,{PX},{PX}]",
            f"sizes.terrain_size=[4,1,{PX},{PX}]",
            f"sizes.hrrr_size=[4,1,{HRRR_PX},{HRRR_PX}]",
            f"sizes.hrrr_cond_size=[4,1,{HRRR_PX},{HRRR_PX}]",
            f"sizes.aef_size=[64,1,{PX},{PX}]",
            "backbone_dim=32",
            "num_blocks=2",
            "num_heads=2",
            *overrides,
        ],
        config_name="phys_mean_fc_4vars_covhead_d_simple",
    )
    from hydra.utils import instantiate

    model = instantiate(cfg.model)
    spec = build_phys_head_spec(cfg, _fake_prior_spec_4vars(solver="mass"), model)
    return cfg, model, spec

