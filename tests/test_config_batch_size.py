"""Every training config takes its per-GPU batch size from the top-level ``batch_size``, so one override changes it."""

from __future__ import annotations

from pathlib import Path

import pytest

from vernier.train import CONFIG_DIR, load_cfg

ROOT = Path(CONFIG_DIR)
CONFIGS = sorted(
    p.relative_to(ROOT).with_suffix("").as_posix()
    for p in ROOT.rglob("*.yaml")
    if p.parent == ROOT or p.parent.name in ("ablations", "baselines")
)


@pytest.mark.parametrize("name", CONFIGS)
def test_batch_size_override_reaches_the_trainer(name: str):
    assert load_cfg(["batch_size=7"], name).trainer.batch_size == 7


@pytest.mark.parametrize("name", [n for n in CONFIGS if "/" not in n])
def test_reference_configs_keep_the_papers_global_batch_on_8_gpus(name: str):
    """8 x 280 for Vernier-Det and 8 x 140 for Vernier-Prob (docs/running.md)."""
    assert load_cfg([], name).trainer.batch_size == (280 if "_det" in name else 140)
