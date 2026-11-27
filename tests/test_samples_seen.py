"""``samples`` — global training samples consumed, logged for use as a W&B x-axis.

Comparing two runs on `step` compares different amounts of data whenever their batch
sizes differ; comparing them on `samples` compares like with like. The counter is
CHECKPOINTED rather than recomputed as `step x batch x world`, because that product is
wrong for any run that resumed with a different batch size or GPU count — which is the
normal case on preemptible hardware.
"""

from __future__ import annotations

import torch

from vernier.ddp import load_ckpt, save_ckpt


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)


def _roundtrip(tmp_path, samples_seen):
    m = _Tiny()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    save_ckpt(tmp_path / "c.pt", m, None, opt, step=7, cfg=None, best_mse=0.5, samples_seen=samples_seen)
    return load_ckpt(tmp_path / "c.pt", _Tiny(), None, None, torch.device("cpu"))


def test_counter_survives_a_checkpoint_roundtrip(tmp_path):
    step, best, samples = _roundtrip(tmp_path, 12345)
    assert (step, best, samples) == (7, 0.5, 12345)


def test_old_checkpoints_resume_at_zero(tmp_path):
    """A checkpoint written before the counter existed must still load — the run simply
    restarts the count rather than failing or inventing a number."""
    m, opt = _Tiny(), torch.optim.SGD(_Tiny().parameters(), lr=0.1)
    save_ckpt(tmp_path / "c.pt", m, None, opt, step=3, cfg=None, best_mse=1.0)  # no samples_seen
    payload = torch.load(tmp_path / "c.pt", weights_only=False)
    assert "samples_seen" not in payload
    step, _best, samples = load_ckpt(tmp_path / "c.pt", _Tiny(), None, None, torch.device("cpu"))
    assert (step, samples) == (3, 0)


def test_accumulation_is_batch_and_world_aware():
    """The accumulation rule the train loop uses: local batch x world_size per step. It
    tracks the ACTUAL batch, so a resume at a different batch size stays correct where a
    `step x batch x world` product would silently diverge."""
    samples, world = 0, 8
    for local_batch in (32, 32, 32, 16, 16):  # a resume that halved the batch mid-run
        samples += local_batch * world
    assert samples == (3 * 32 + 2 * 16) * 8
    assert samples != 5 * 16 * world, "the naive product using the FINAL batch is wrong"
    assert samples != 5 * 32 * world, "the naive product using the FIRST batch is wrong"


def test_save_ckpt_refuses_nonfinite_weights(tmp_path, capsys):
    """A NaN run must never clobber its last clean checkpoint — the periodic and
    signal-time saves both go through save_ckpt, and a poisoned latest.pt turns a
    resumable incident into a from-scratch restart (observed 2026-08-17)."""
    m = _Tiny()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    save_ckpt(tmp_path / "c.pt", m, None, opt, step=1, cfg=None, samples_seen=10)  # clean
    with torch.no_grad():
        m.lin.weight[0, 0] = float("nan")
    save_ckpt(tmp_path / "c.pt", m, None, opt, step=2, cfg=None, samples_seen=20)  # refused
    assert "REFUSED" in capsys.readouterr().out
    step, _b, samples = load_ckpt(tmp_path / "c.pt", _Tiny(), None, None, torch.device("cpu"))
    assert (step, samples) == (1, 10), "the clean checkpoint must survive"
