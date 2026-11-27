"""Per-member decoder noise field (`model.decoder_noise`, 2026-10-29): a raw iid N(0, 1) route into the simple decoder,
one field per ensemble member, unit variance per à-trous band, zero-init gains (step 0 = the checkpoint)."""

import pytest
import torch
from hydra.utils import instantiate

from tests.test_offline_ensemble import IDX, SEED, _inputs
from tests.test_simple_stage2 import _pair
from vernier.ddp import EMA
from vernier.fgn_mode import evaluation_dropout_context, model_noise_enabled
from vernier.forecast_oneshot import _decoder_noise_key, load_oneshot_weights
from vernier.metrics import atrous_bands
from vernier.models.member_dropout import MemberContext, indexed_member_context
from vernier.models.simple_decoder import SimpleCovariateDecoder
from vernier.train import _indexed_fgn_latents

NOISE = ["+model.decoder_noise.channels=4"]


def _gain(key: str) -> bool:
    """The noise route's zero-init gain head (bicubic upsample)."""
    return ".head_a.noise." in key


def _model(s2_extra=NOISE, seed: int = 0, perturb: bool = True):
    _, cfg = _pair("WN3", s2_extra=s2_extra)
    torch.manual_seed(seed)
    model = instantiate(cfg.model)
    if perturb:  # non-trivial weights (the zero-init heads would make every term exactly 0), noise gains excepted
        with torch.no_grad():
            for k, p in model.named_parameters():
                if not _gain(k):
                    p.add_(torch.randn_like(p) * 0.05)
    return model.eval()


@torch.no_grad()
def _members(model, K: int = 4) -> torch.Tensor:
    xt, meta, data = _inputs(model)
    z = _indexed_fgn_latents(IDX, SEED, model.fgn_rank, K, "cpu") if model_noise_enabled(model) else None
    ctx = evaluation_dropout_context(model, IDX, SEED, K, "cpu")
    return model(xt, torch.zeros(2), metadata=meta, num_members=K, z=z, dropout_context=ctx, **data)


def _noise_route(model) -> SimpleCovariateDecoder:
    dec = model.conv_decoders[0]
    assert isinstance(dec, SimpleCovariateDecoder) and "noise" in dec.names and "noise" in dec.raw
    return dec


@pytest.mark.parametrize(
    "bad",
    [
        ["+model.decoder_noise.channels=-1"],
        ["+model.decoder_noise.channels=4", "+model.decoder_noise.scale=2"],
    ],
)
def test_bad_settings_are_rejected(bad):
    with pytest.raises(Exception):
        _model(s2_extra=bad, perturb=False)


# --- iid per member in BOTH training and evaluation (Ando, 2026-10-29): never shared, never switched off ----------


def _same_sample_rows_differ(field: torch.Tensor, K: int, B: int) -> None:
    """Member-major rows (K*B): for every sample b, all K members' fields are nonzero and pairwise different
    (and close to uncorrelated)."""
    f = field.reshape(K, B, -1)
    for b in range(B):
        rows = f[:, b]
        assert bool((rows.abs().sum(1) > 0).all())
        corr = torch.corrcoef(rows).fill_diagonal_(0)
        assert corr.abs().max() < 0.2, corr

