"""The released-checkpoint table and the loader's file resolution (no real checkpoint needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from vernier import weights

ROOT = Path(__file__).resolve().parents[1]


def test_table_names_configs_and_digests():
    base = {"vernier-det-ops", "vernier-prob-hrrr-ops", "vernier-prob-global-ops"}
    assert set(weights.RELEASED) == base | {f"{n}-tau35" for n in base}
    for name, r in weights.RELEASED.items():
        assert r.name == name
        assert r.dataset == "operational"
        assert (ROOT / "configs" / f"{r.config.split()[0]}.yaml").is_file(), r.config
        assert len(r.sha256) == 64 and int(r.sha256, 16) >= 0
        assert r.size_bytes > 0 and r.step in (4000, 10000)


def test_checkpoint_file_resolution(tmp_path, monkeypatch):
    folder = tmp_path / "vernier-det-ops"
    folder.mkdir()
    (folder / "final.pt").write_bytes(b"x")
    assert weights.checkpoint_file(folder) == folder / "final.pt"
    assert weights.checkpoint_file(folder / "final.pt") == folder / "final.pt"
    assert weights.checkpoint_file("vernier-det-ops", root=tmp_path) == folder / "final.pt"
    monkeypatch.setenv("VERNIER_WEIGHTS", str(tmp_path))
    assert weights.checkpoint_file("vernier-det-ops") == folder / "final.pt"
    monkeypatch.delenv("VERNIER_WEIGHTS")
    with pytest.raises(FileNotFoundError, match="VERNIER_WEIGHTS"):
        weights.checkpoint_file("vernier-det-ops")
    with pytest.raises(FileNotFoundError):
        weights.checkpoint_file(tmp_path / "missing")


def test_check_reports_a_wrong_file(tmp_path, capsys):
    folder = tmp_path / "vernier-det-ops"
    folder.mkdir()
    (folder / "final.pt").write_bytes(b"not a checkpoint")
    assert weights.check(tmp_path) == 1
    assert "FAIL vernier-det-ops: ValueError: size" in capsys.readouterr().out
