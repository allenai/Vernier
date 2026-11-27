"""``val_schedule`` — piecewise validation cadence.

Dense early (the model moves fastest, and a divergence or NaN is caught while its
checkpoint history is still short), sparse late (each pass costs the same but informs
less). ``[[500, 100], [2000, 200], [null, 500]]`` reads: every 100 steps through 500,
every 200 through 2000, every 500 thereafter.
"""

from __future__ import annotations

from omegaconf import OmegaConf

from vernier.train import load_cfg, val_due, val_enabled


def _cfg(**kw):
    return OmegaConf.create({"val_every": 200, "val_schedule": None, **kw})


def test_flat_fallback_matches_old_behaviour():
    c = _cfg()
    assert [s for s in range(1, 1001) if val_due(s, c)] == [200, 400, 600, 800, 1000]
    assert val_enabled(c)
    assert not val_enabled(_cfg(val_every=0))


def test_piecewise_schedule():
    c = _cfg(val_schedule=[[500, 100], [2000, 200], [None, 500]])
    due = [s for s in range(1, 3001) if val_due(s, c)]
    assert due == [100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2500, 3000]
    assert val_enabled(c)
    # the schedule wins over val_every entirely, including over val_every=0
    assert [s for s in range(1, 601) if val_due(s, _cfg(val_every=0, val_schedule=[[None, 300]]))] == [300, 600]


def test_rung_boundaries_are_inclusive():
    """`until` is inclusive: step 500 belongs to the every-100 rung, 2000 to every-200."""
    c = _cfg(val_schedule=[[500, 100], [2000, 200], [None, 500]])
    assert val_due(500, c) and val_due(2000, c)
    assert not val_due(2100, c) and val_due(2500, c)  # >2000 -> every 500


def test_standalone_validator_follows_the_inline_val_schedule(tmp_path):
    """A SEPARATE validator job must reproduce the INLINE cadence, not validate every
    checkpoint the trainer happens to write (2026-09-01: the FM arms ran a standalone
    validator at the trainer's uniform save_every=200, over-sampling late and
    under-sampling early vs the regression runs' val_schedule)."""
    from omegaconf import OmegaConf

    from vernier.train import val_due
    from vernier.validate import _discover

    cfg = OmegaConf.create({"val_schedule": [[500, 100], [2000, 200], [None, 500]], "val_every": 200})
    max_steps = 3000
    # checkpoints as a val_due-aligned trainer writes them (the paired train.py change)
    steps = [s for s in range(100, max_steps + 1, 100) if val_due(s, cfg)]
    for s in steps:
        (tmp_path / f"ckpt_{s:07d}.pt").touch()
    (tmp_path / "ephemeral.pt").touch()  # must stay ignored
    (tmp_path / "final.pt").touch()

    got = sorted(_discover(tmp_path, validated=set(), max_steps=max_steps, cfg=cfg))
    assert got == sorted(set(steps) | {max_steps})
    # every returned step is one the inline path would have validated
    assert all(val_due(s, cfg) or s == max_steps for s in got)
    # dense early, sparse late — the whole point of the schedule
    assert 100 in got and 300 in got and 2500 in got
    assert 2200 not in got and 2400 not in got

    # off-schedule checkpoints (e.g. a plain save_every=200 trainer) are skipped,
    # and the FINAL model is scored regardless of where the last rung lands
    for s in (2200, 2400):
        (tmp_path / f"ckpt_{s:07d}.pt").touch()
    got2 = sorted(_discover(tmp_path, validated=set(), max_steps=max_steps, cfg=cfg))
    assert 2200 not in got2 and 2400 not in got2 and max_steps in got2
    # without a cfg the legacy behavior (validate everything) is unchanged
    got3 = sorted(_discover(tmp_path, validated=set(), max_steps=max_steps))
    assert 2200 in got3 and 2400 in got3


def test_ddp_timeout_honors_the_env_var(monkeypatch):
    """WWM_DDP_TIMEOUT_MIN must actually reach init_process_group. Every launch command
    in the 2026-08 campaign passed it while ddp.py hardcoded 30 min, so both FM trainers
    were killed by the NCCL watchdog when weka contention stretched a step past 30 min
    (2026-09-01)."""
    from vernier.ddp import ddp_timeout_min

    monkeypatch.delenv("WWM_DDP_TIMEOUT_MIN", raising=False)
    assert ddp_timeout_min() == 30  # default unchanged
    monkeypatch.setenv("WWM_DDP_TIMEOUT_MIN", "120")
    assert ddp_timeout_min() == 120
    for bad in ("", "abc", "0", "-5"):  # never shrink below the default on junk
        monkeypatch.setenv("WWM_DDP_TIMEOUT_MIN", bad)
        assert ddp_timeout_min() == 30, bad
