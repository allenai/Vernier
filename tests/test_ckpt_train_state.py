"""The run-wide resume state (global sample index, grad-skip baseline/counter) travels in the
checkpoint, so every rank — including ranks added on a resume with more GPUs — resumes the same
index, consistent with the weights."""

from __future__ import annotations

import torch

from vernier.ddp import read_ckpt_train_state, save_ckpt


def _model():
    torch.manual_seed(0)
    return torch.nn.Linear(3, 2)


def test_train_state_round_trip(tmp_path):
    m = _model()
    opt = torch.optim.Adam(m.parameters())
    state = {"data_index": 123456, "grad_norm_ema": 0.731, "skipped_steps": 4}
    save_ckpt(tmp_path / "ckpt_0000100.pt", m, None, opt, 100, train_state=state)
    assert read_ckpt_train_state(tmp_path / "ckpt_0000100.pt") == state
    assert read_ckpt_train_state(tmp_path / "latest.pt") == state  # through the resume alias


def test_legacy_checkpoint_has_no_train_state(tmp_path):
    m = _model()
    save_ckpt(tmp_path / "old.pt", m, None, torch.optim.Adam(m.parameters()), 5)
    assert read_ckpt_train_state(tmp_path / "old.pt") == {}
    assert read_ckpt_train_state(None) == {}


def test_refused_nan_save_keeps_the_previous_state(tmp_path):
    m = _model()
    opt = torch.optim.Adam(m.parameters())
    save_ckpt(tmp_path / "ephemeral.pt", m, None, opt, 10, train_state={"data_index": 10})
    with torch.no_grad():
        m.weight.fill_(float("nan"))
    save_ckpt(tmp_path / "ephemeral.pt", m, None, opt, 20, train_state={"data_index": 20})  # refused
    assert read_ckpt_train_state(tmp_path / "ephemeral.pt") == {"data_index": 10}


def test_apply_determinism_switch():
    from omegaconf import OmegaConf

    from vernier.ddp import apply_determinism

    prev_flag = torch.are_deterministic_algorithms_enabled()
    try:
        assert apply_determinism(OmegaConf.create({"trainer": {"deterministic": False}})) is False
        assert torch.get_float32_matmul_precision() == "high"
        assert apply_determinism(OmegaConf.create({"trainer": {"deterministic": True}})) is True
        assert torch.get_float32_matmul_precision() == "highest"
        assert torch.are_deterministic_algorithms_enabled() and torch.backends.cudnn.deterministic
    finally:
        torch.use_deterministic_algorithms(prev_flag)
        torch.backends.cudnn.deterministic = False
        torch.set_float32_matmul_precision("highest")
