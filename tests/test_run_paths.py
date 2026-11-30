"""The training command: required data and output paths, optional W&B project (vernier.train)."""

from __future__ import annotations

from pathlib import Path

import pytest

from vernier import train
from vernier.train import _parse_argv, check_run_paths, check_wandb_login, flag_overrides, load_cfg


def test_flags_become_overrides_and_a_later_key_value_wins():
    name, overrides = _parse_argv(["vernier_det", "--data", "/d/store.zarr", "--out=/runs", "run_name=x"])
    assert name == "vernier_det"
    assert overrides == ['release.path="/d/store.zarr"', 'log_dir="/runs"', "run_name=x"]
    cfg = load_cfg([*overrides, "log_dir=/other"], config_name=name)
    assert cfg.release.path == "/d/store.zarr" and cfg.log_dir == "/other" and cfg.logger.mode == "text"


def test_a_path_with_spaces_commas_and_equals_is_taken_whole():
    path = "/data/my store, v=1/vernier.zarr"
    _, overrides = _parse_argv(["vernier_det", "--data", path, "--out", "/r"])
    assert load_cfg(overrides, config_name="vernier_det").release.path == path


def test_wandb_project_turns_wandb_on():
    _, overrides = _parse_argv(["vernier_det", "--wandb-project", "my-project"])
    cfg = load_cfg(overrides, config_name="vernier_det")
    assert cfg.logger.mode == "wandb" and cfg.logger.project == "my-project"


@pytest.mark.parametrize("argv", [["--data"], ["--data", "--out", "/r"], ["--date", "/d"], ["--help"]])
def test_bad_flags_stop_with_the_usage(argv):
    with pytest.raises(SystemExit, match="Usage: python -m vernier.train"):
        flag_overrides(argv, ("--data", "--out", "--wandb-project"), train._USAGE)


def test_both_paths_are_required_and_have_no_default(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("VERNIER_RELEASE", raising=False)
    monkeypatch.delenv("VERNIER_RUNS", raising=False)
    with pytest.raises(SystemExit) as err:
        check_run_paths(load_cfg([], config_name="vernier_det"))
    assert "--data" in str(err.value) and "--out" in str(err.value) and "VERNIER_RUNS" in str(err.value)
    with pytest.raises(SystemExit, match="--out"):
        check_run_paths(load_cfg([f"release.path={tmp_path}"], config_name="vernier_det"))
    with pytest.raises(SystemExit, match="does not exist"):
        check_run_paths(load_cfg(["release.path=/no/such/store", "log_dir=/r"], config_name="vernier_det"))
    check_run_paths(load_cfg([f"release.path={tmp_path}", "log_dir=/r"], config_name="vernier_det"))
    check_run_paths(load_cfg([f"release.path={tmp_path}", "load_dir=/r/run_1"], config_name="vernier_det"))  # a resume


def test_the_environment_is_the_fallback(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("VERNIER_RELEASE", str(tmp_path))
    monkeypatch.setenv("VERNIER_RUNS", "/from/env")
    cfg = load_cfg([], config_name="vernier_prob_weather")
    check_run_paths(cfg)
    assert cfg.release.path == str(tmp_path) and cfg.log_dir == "/from/env"
    assert (
        load_cfg(_parse_argv(["vernier_det", "--out", "/from/flag"])[1], config_name="vernier_det").log_dir
        == "/from/flag"
    )


def test_wandb_needs_a_login_only_when_it_is_on(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "netrc"))  # no such file: nobody has logged in
    check_wandb_login(load_cfg([], config_name="vernier_det"))  # W&B is off by default
    on = load_cfg(["logger.mode=wandb"], config_name="vernier_det")
    with pytest.raises(SystemExit, match="no login was found"):
        check_wandb_login(on)
    check_wandb_login(load_cfg(["logger.mode=wandb", "logger.wandb_mode=offline"], config_name="vernier_det"))
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    check_wandb_login(on)
    monkeypatch.delenv("WANDB_API_KEY")
    (tmp_path / "netrc").write_text("machine api.wandb.ai login user password " + "y" * 40 + "\n")
    (tmp_path / "netrc").chmod(0o600)
    check_wandb_login(on)


def test_the_prior_weights_are_found_from_any_working_directory(monkeypatch, tmp_path: Path):
    from vernier.prior_spec import load_alpha_net

    cfg = load_cfg([], config_name="vernier_det")
    monkeypatch.chdir(tmp_path)
    net = load_alpha_net(str(cfg.prior.alpha_net_weights), cfg.prior)
    assert sum(p.numel() for p in net.parameters()) > 0
