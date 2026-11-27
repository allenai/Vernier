"""Independent per-member decoder masking (`model.decoder_pixel_mask`, 2026-10-28): the decoder's AEF skip stops
inheriting the encoder's input mask and gets its own draw per ensemble member, in training and evaluation."""

import pytest
import torch
from hydra.utils import instantiate

from tests.test_simple_stage2 import _pair
from vernier.ddp import EMA
from vernier.forecast_oneshot import load_oneshot_weights
from vernier.models.earthdit import _decoder_keep_mask
from vernier.models.member_dropout import MemberContext, indexed_member_context

DEC = ["+model.decoder_pixel_mask.aef=0.3", "+model.decoder_pixel_mask_block.aef=[2,4]"]
ENC = ["+model.input_pixel_mask.aef=0.9", "+model.input_pixel_mask_block.aef=[2]", "+model.input_dropout.aef=0.3"]


@pytest.mark.parametrize("sizes", [[1], [2, 4]])
def test_keep_mask_fraction_and_blocks(sizes):
    keys = torch.randint(0, 2**32, (256,), dtype=torch.int64)
    keep = _decoder_keep_mask(keys, 144, 144, 0.15, sizes)
    assert abs(1 - keep.float().mean().item() - 0.15) < 0.01
    for row in keep[:16]:
        s = next(s for s in sizes if torch.equal(row, row[::s, ::s].repeat_interleave(s, 0).repeat_interleave(s, 1)))
        assert s in sizes  # every row is constant on aligned s x s blocks of one listed size
    torch.testing.assert_close(_decoder_keep_mask(keys.flip(0), 144, 144, 0.15, sizes), keep.flip(0))


def _model(det_extra=(), s2_extra=DEC):
    _, cfg = _pair("WN3", det_extra=det_extra, s2_extra=s2_extra)
    return instantiate(cfg.model)


def _member_rows(K=3, B=2, C=4, H=24, W=24):
    base = torch.randn(B, C, 1, H, W)
    return base, base.repeat(K, 1, 1, 1, 1)


@pytest.mark.parametrize(
    "bad",
    [
        ["+model.decoder_pixel_mask.hrrr=0.1"],
        ["+model.decoder_pixel_mask.aef=1.0"],
        ["+model.decoder_pixel_mask_block.aef=[2]"],
        [*DEC, "+model.decoder_pixel_mask_fill_px=4"],
    ],
)
def test_bad_settings_are_rejected(bad):
    with pytest.raises(Exception):
        _model(s2_extra=bad)
