"""Multi-checkpoint offline ensembles (val.rescore_ensemble, vernier.models.checkpoint_ensemble): member block c of a
K-member ensemble comes from checkpoint c, with every member's GLOBAL latent z and indexed dropout / decoder-mask
seeds, so C copies of one checkpoint reproduce its own K-member ensemble.

"Reproduce" is exact for everything that DEFINES a member (z, dropout and decoder-mask seeds: compared bit for bit
below). The outputs agree to float32 matmul rounding only: a block forward multiplies K/C*B rows where the single
ensemble multiplies K*B, and matmul kernels are not batch-size invariant: the SAME member of the SAME model already
differs by ~1e-6 relative between a K=1 and a K=2 forward (first divergence: the latent_projection Linear, with
bit-identical inputs). Changing val.batch_size moves the bits the same way."""

import copy
import functools
from pathlib import Path

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tests.test_decoder_pixel_mask import DEC
from tests.test_simple_stage2 import _pair
from vernier.ddp import EMA
from vernier.fgn_mode import evaluation_dropout_context, model_ensemble_enabled, model_noise_enabled
from vernier.models.checkpoint_ensemble import CheckpointEnsemble, ensemble_shadow, member_block_size
from vernier.models.member_dropout import indexed_member_context
from vernier.train import _indexed_fgn_latents, ema_weights
from vernier.validate import ensemble_member_cfg, rescore_ensemble_paths

SEED = 1234
IDX = torch.tensor([7, 11])  # global val-sample indices of the batch


@functools.cache
def _model_cfg():
    _, cfg = _pair("WN3", s2_extra=DEC)
    return cfg


def _model(seed: int = 0) -> torch.nn.Module:
    """A tiny WN3 stage-2 model (FGN latent + independent eval dropout + per-member decoder pixel mask) with
    non-trivial weights: the zero-init output head would otherwise make every member exactly 0."""
    torch.manual_seed(seed)
    model = instantiate(_model_cfg().model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model.eval()


def _inputs(model, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    data = {n: torch.randn(2, *map(int, ic.size), generator=g) for n, ic in model.input_configs.items()}
    meta = {
        "hour": torch.tensor([10.0, 16.0]),
        "lat": torch.tensor([40.0, 42.0]),
        "doy": torch.tensor([150.0, 180.0]),
        "lead_hour": torch.tensor([6.0, 12.0]),
    }
    return data.pop("xt"), meta, data


def _eval_draws(model, K: int):
    """The eval path's per-batch member definition (vernier.train.eval_sample_metrics): indexed latents + context."""
    z = _indexed_fgn_latents(IDX, SEED, model.fgn_rank, K, "cpu") if model_noise_enabled(model) else None
    ctx = evaluation_dropout_context(model, IDX, SEED, K, "cpu")
    assert ctx is not None and ctx.seeds is not None  # WN3: indexed independent eval dropout is live
    return z, ctx


@torch.no_grad()
def _members(model, K: int, *, z=None, ctx=None) -> torch.Tensor:
    """The eval path's model call (eval_sample_metrics -> predict_phys_head -> forward_noised): K members, one call."""
    xt, meta, data = _inputs(model)
    if z is None and ctx is None:
        z, ctx = _eval_draws(model, K)
    return model(xt, torch.zeros(2), metadata=meta, num_members=K, z=z, dropout_context=ctx, **data)


def _record_calls(model) -> list[dict]:
    calls: list[dict] = []
    model.register_forward_pre_hook(lambda _m, _a, kw: calls.append(dict(kw)), with_kwargs=True)
    return calls


def _assert_matmul_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Equal up to float32 matmul row-count rounding (module docstring); a wrong latent / seed moves O(1)."""
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5 * float(expected.abs().max()))


def _far(a: torch.Tensor, b: torch.Tensor) -> bool:
    return float((a - b).abs().max()) > 1e-2 * float(b.abs().max())


def _model_with(seed: int, **fgn) -> torch.nn.Module:
    """``_model`` built with some ``fgn.*`` settings changed (another noise architecture of the same backbone)."""
    cfg = copy.deepcopy(_model_cfg())
    for k, v in fgn.items():
        OmegaConf.update(cfg, f"fgn.{k}", v, force_add=True)
    torch.manual_seed(seed)
    model = instantiate(cfg.model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model.eval()


def test_member_cfg_takes_the_checkpoint_runs_own_fgn(tmp_path):
    base = OmegaConf.create(
        {
            "run_name": "a",
            "prior": {"h_b": 1.0},
            "fgn": {"mode": "spatial", "surface_source": "hrrr", "rank": 32},
            "model": {"fgn": {"mode": "${fgn.mode}", "surface_source": "${oc.select:fgn.surface_source,null}"}},
        }
    )
    run, other = tmp_path / "run", tmp_path / "other"
    run.mkdir(), other.mkdir()
    OmegaConf.save(base, run / "cfg.yaml")
    ckpt = other / "final.pt"
    assert ensemble_member_cfg(run, base, ckpt) is None  # no cfg.yaml beside the checkpoint: build from cfg
    spoke = copy.deepcopy(base)
    spoke.run_name, spoke.fgn.mode, spoke.fgn.surface_source, spoke.seed = "b", "fgn", None, 43
    OmegaConf.save(spoke, other / "cfg.yaml")
    out = ensemble_member_cfg(run, base, ckpt)
    assert out is not None and out.model.fgn.mode == "fgn" and out.model.fgn.surface_source is None
    assert base.fgn.mode == "spatial" and out.prior.h_b == 1.0 and out.run_name == "a"  # cfg itself untouched
    same = copy.deepcopy(base)
    same.run_name, same.seed = "c", 43
    OmegaConf.save(same, other / "cfg.yaml")
    assert ensemble_member_cfg(run, base, ckpt) is None  # a second seed: same architecture
    bad = copy.deepcopy(spoke)
    bad.prior.h_b = 2.0
    OmegaConf.save(bad, other / "cfg.yaml")
    with pytest.raises(ValueError, match="prior.h_b"):
        ensemble_member_cfg(run, base, ckpt)
