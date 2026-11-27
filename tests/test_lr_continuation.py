"""A resumed continuation keeps its phase origin and global training counters."""

import math

import pytest

from vernier.ddp import cosine_with_warmup
from vernier.train import load_cfg


def test_half_peak_restart_and_requeue_follow_one_continuous_schedule():
    peak = 1e-4 * math.sqrt(1120 / 256)

    def lr(step: int) -> float:
        return cosine_with_warmup(step, warmup=250, total=10000, base_lr=peak, start_step=5000)

    assert lr(5000) == pytest.approx(peak / 250)
    assert lr(5249) == pytest.approx(peak)
    assert lr(5250) == pytest.approx(peak)
    assert lr(7625) == pytest.approx(peak / 2)
    assert lr(10000) == pytest.approx(0)
    uninterrupted = [lr(s) for s in range(5000, 10000)]
    resumed = [lr(s) for s in range(5000, 5321)]
    resumed += [lr(s) for s in range(5321, 10000)]
    assert resumed == uninterrupted
    assert resumed[321] > resumed[0]  # Requeue did not restart warmup.


@pytest.mark.parametrize("origin", [-1, 10000, 10001, 5000.5, True])
def test_invalid_phase_origin_is_rejected(origin):
    with pytest.raises(ValueError, match="start_step"):
        cosine_with_warmup(5000, 250, 10000, 1e-4, start_step=origin)


def test_missing_continuation_checkpoint_is_rejected():
    with pytest.raises(ValueError, match="checkpoint step"):
        cosine_with_warmup(0, 250, 10000, 1e-4, start_step=5000)

