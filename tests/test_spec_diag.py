"""val.spec_diag: EO-imprint R^2 and band powers on synthetic tiles (vernier/spec_diag.py)."""

import math
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from vernier import spec_diag
from vernier.spec_diag import BANDS_M, IMPRINT_BAND_M, spectral_sums, tile_labels

N, H = 6, 144


def _smooth_noise(g: torch.Generator, n: int, c: int, scale: float) -> torch.Tensor:
    x = torch.randn(n, c, H, H, generator=g)
    k = torch.fft.fftfreq(H)[:, None] ** 2 + torch.fft.rfftfreq(H)[None, :] ** 2
    filt = (k.sqrt() + 1e-3) ** (-scale)
    return torch.fft.irfft2(torch.fft.rfft2(x) * filt, s=(H, H))


def _setup(imprint: float):
    g = torch.Generator().manual_seed(0)
    latent = _smooth_noise(g, N, 3, 0.5)  # field-like structure, 3 independent patterns
    eo = torch.einsum("nlhw,lc->nchw", latent, torch.randn(3, 16, generator=g))  # 16-channel embedding of rank 3
    prior = _smooth_noise(g, N, 4, 1.5)  # smooth physics prior: u10 v10 t2m td
    prior = prior / prior.std(dim=(-2, -1), keepdim=True)
    eo_sig = latent[:, :1] / latent[:, :1].std(dim=(-2, -1), keepdim=True)
    gen = prior + imprint * eo_sig + 0.05 * torch.randn(N, 4, H, H, generator=g)
    elev = torch.zeros(N, H, H)
    elev[:2] += 400 * torch.linspace(0, 1, H)[None, None, :]  # two mountain tiles, four flat
    nlcd = torch.full((N, H, H), 82)
    return gen, prior, eo, elev, nlcd


def test_imprint_r2_tracks_injected_eo_signal():
    tag = f"{int(BANDS_M[2][0])}_{int(BANDS_M[2][1])}"
    vs = ["u10", "v10", "t2m", "td"]
    gen, prior, eo, elev, nlcd = _setup(1.0)
    hi = spectral_sums(gen, prior, eo, elev, nlcd, vs)
    gen, prior, eo, elev, nlcd = _setup(0.0)
    lo = spectral_sums(gen, prior, eo, elev, nlcd, vs)
    m = lambda d, k: d[k][0] / d[k][1]  # noqa: E731
    key = f"val_specdiag/all/all/t2m/r2eo_diff@{tag}"
    assert m(hi, key) > 0.8  # gen - prior is the embedding's leading PC: nearly all explained
    assert abs(m(lo, key)) < 0.1  # gen - prior is white noise: chance-corrected R^2 ~ 0
    assert abs(m(hi, f"val_specdiag/all/all/t2m/r2eo_prior@{tag}")) < 0.15  # the prior itself is not EO-locked
    assert f"val_specdiag/all/all/ws/lp_gen@{tag}" in hi  # derived wind speed


def test_groups_and_tile_shares():
    gen, prior, eo, elev, nlcd = _setup(0.5)
    labs = tile_labels(elev, nlcd)
    assert labs["relief"] == ["mountain", "mountain", "flat", "flat", "flat", "flat"]
    assert set(labs["landcover"]) == {"crops"} and labs["relief_x_landcover"][2] == "flat_crops"
    out = spectral_sums(gen, prior, eo, elev, nlcd, ["u10", "v10", "t2m", "td"])
    s, c = out["val_specdiag/relief/flat/frac_tiles"]
    assert (s, c) == (4.0, 6.0)
    assert "val_specdiag/relief_x_landcover/mountain_crops/u10/lp_diff@2000_7200" in out


def test_no_prior_no_eo_still_runs():
    gen, _, _, elev, _ = _setup(0.0)
    out = spectral_sums(gen, None, None, elev, None, ["u10", "v10", "t2m", "td"])
    assert any(k.endswith("lp_gen@700_2000") for k in out) and not any("r2eo" in k or "_diff@" in k for k in out)


def test_rank_deficient_regressors_do_not_crash():
    """A tile whose embedding is constant (rank-deficient PCs) or whose terrain is flat must give R^2 ~ 0, not raise."""
    gen, prior, eo, elev, nlcd = _setup(0.5)
    eo[0] = 1.0  # constant embedding on tile 0
    out = spectral_sums(gen, prior, eo, elev, nlcd, ["u10", "v10", "t2m", "td"])
    s, c = out["val_specdiag/all/all/t2m/r2ter_gen@700_2000"]
    assert c == 6.0 and s == s  # finite, every tile pooled


def test_zero_power_tiles_are_skipped_not_scored_as_perfect():
    """A tile whose band holds no power (gen == prior exactly for `diff`, or an all-NaN field filled with its mean)
    has nothing to explain: it drops out of the R^2 / log-power pools instead of counting as R^2 = 1."""
    gen, prior, eo, elev, nlcd = _setup(0.5)
    key = "val_specdiag/all/all/t2m/r2eo_diff@100_800"
    full = spectral_sums(gen, prior, eo, elev, nlcd, ["u10", "v10", "t2m", "td"])
    gen[0] = prior[0]
    gen[1, 2] = float("nan")
    out = spectral_sums(gen, prior, eo, elev, nlcd, ["u10", "v10", "t2m", "td"])
    assert full[key][1] == N and out[key][1] == N - 2
    assert out["val_specdiag/all/all/t2m/lp_gen@100_800"][1] == N - 1  # the NaN tile only
    assert out["val_specdiag/all/all/u10/r2eo_diff@100_800"][1] == N - 1  # u10 of tile 1 is still scored


def test_ensemble_imprint_scores_mean_field_preserves_member_diagnostics():
    gen, prior, eo, elev, nlcd = _setup(1.0)
    # Opposite EO perturbations cancel in the mean; member 0 is strongly imprinted.
    members = torch.stack([gen, 2 * prior - gen])
    mean = members.mean(0)
    names = ["u10", "v10", "t2m", "td"]
    baseline = spectral_sums(gen, prior, eo, elev, nlcd, names)
    actual = spectral_sums(gen, prior, eo, elev, nlcd, names, ensemble_mean=mean)
    expected = spectral_sums(mean, None, eo, elev, nlcd, names)
    added = {k: v for k, v in actual.items() if k.startswith("val_ens_mean/")}
    assert added
    assert {k: v for k, v in actual.items() if k not in added} == baseline
    assert added == {
        k.replace("val_specdiag/", "val_ens_mean/specdiag/", 1): v for k, v in expected.items() if "/r2eo_gen@" in k
    }
    for band in ("100_800", "200_800"):
        key = f"all/all/t2m/r2eo_gen@{band}"
        member_s, member_n = baseline["val_specdiag/" + key]
        mean_s, mean_n = added["val_ens_mean/specdiag/" + key]
        assert member_s / member_n > mean_s / mean_n + 0.3
    # ws is derived from the mean u/v, not the average of member speeds.
    wrong_speed = torch.hypot(members[:, :, 0], members[:, :, 1]).mean(0).unsqueeze(1)
    wrong = spectral_sums(wrong_speed, None, eo, elev, nlcd, ["ws"])
    speed_key = "all/all/ws/r2eo_gen@100_800"
    assert added["val_ens_mean/specdiag/" + speed_key][0] != pytest.approx(
        wrong["val_specdiag/" + speed_key][0], abs=1e-3
    )


@pytest.mark.parametrize("kind,k", [("fgn", 4), ("fm", 4), ("deterministic", 4), ("fgn", 1)])
def test_eval_routes_only_probabilistic_mean_to_imprint(monkeypatch, kind, k):
    import vernier.spec_diag as sd
    import vernier.train as train
    from tests.test_ensemble_score_metrics import _forecast_fixture
    from vernier.data.transforms import denormalize
    from vernier.validate import _as_test_key

    model, batch, calls = _forecast_fixture(monkeypatch, k, kind)
    if kind == "fgn" and k == 1:
        # The fixture's multi-member stub always returns a leading K dimension;
        # actual FGN single-member inference returns the ordinary field shape.
        def single_member(*args, **kwargs):
            calls.append(1)
            return {"xt": batch["members"][0]}

        monkeypatch.setattr(train, "regress_predict", single_member)
    batch["terrain"] = torch.randn(3, 1, 1, 8, 8, generator=torch.Generator().manual_seed(5))
    batch["aef"] = batch["terrain"].clone()
    monkeypatch.setattr(train, "_elev_m", lambda t, spec: t[:, 0])
    seen = []
    original = sd.spectral_sums

    def capture(*args, **kwargs):
        seen.append(kwargs["ensemble_mean"])
        return original(*args, **kwargs)

    monkeypatch.setattr(sd, "spectral_sums", capture)
    raw = train.eval_sample_metrics(
        model,
        [batch],
        "cpu",
        nfe=1,
        var_names=["u10", "v10"],
        image_metrics=False,
        regression=kind != "fm",
        crps_members=k,
        spec_diag=True,
        terrain_strat={},
        target_abs_stats_name="hrrr_an",
    )
    assert len(calls) == len(seen) == 1
    added = {key for key in raw["sums"] if key.startswith("val_ens_mean/specdiag/")}
    if kind == "deterministic" or k == 1:
        assert seen == [None] and not added
    else:
        expected = denormalize(batch["members"].mean(0), variables=["u10", "v10"], name="hrrr_an", dim=1)
        torch.testing.assert_close(seen[0], expected[:, :, -1])
        assert added and all("/r2eo_gen@" in key for key in added)
        final = train._combine_val_metrics({}, 0, raw, 0, False)
        assert added.issubset(final)
        assert all(_as_test_key(key).startswith("test_ens_mean/specdiag/") for key in added)


@pytest.mark.parametrize("case", ["no_eo", "zero_power"])
def test_undefined_ensemble_imprint_is_omitted(case):
    gen, prior, eo, elev, nlcd = _setup(0.5)
    mean = torch.zeros_like(gen) if case == "zero_power" else gen
    out = spectral_sums(
        gen,
        prior,
        None if case == "no_eo" else eo,
        elev,
        nlcd,
        ["u10", "v10", "t2m", "td"],
        ensemble_mean=mean,
    )
    assert not any(k.startswith("val_ens_mean/") for k in out)


def _regression_case(n_tiles: int = 3, n: int = 400, p: int = 4):
    g = torch.Generator().manual_seed(1)
    X = torch.complex(torch.randn(n_tiles, n, p, generator=g), torch.randn(n_tiles, n, p, generator=g))
    beta = torch.complex(torch.randn(n_tiles, p, 1, generator=g), torch.zeros(n_tiles, p, 1))
    y = (X @ beta).squeeze(-1) + 0.1 * torch.complex(torch.randn(n_tiles, n, generator=g), torch.zeros(n_tiles, n))
    return y, X


def test_r2_singular_system_gives_nan_for_that_tile_only(monkeypatch):
    """cuSOLVER raised 'input matrix is singular' (batch element 72 of the AlphaEarth eval, 2026-11-04). The solve must
    never raise: the failed tile gets NaN (dropped from the pool), the others keep their R^2."""
    y, X = _regression_case()
    ref = spec_diag._r2(y, X)
    real_solve_ex = torch.linalg.solve_ex

    def failing_solve_ex(A, B, **kw):  # what cuSOLVER reports for a singular element: info > 0
        out, info = real_solve_ex(A, B, **kw)
        info = info.clone()
        info[1] = 3
        return out, info

    monkeypatch.setattr(spec_diag.torch.linalg, "solve_ex", failing_solve_ex)
    got = spec_diag._r2(y, X)
    assert math.isnan(float(got[1]))
    assert torch.allclose(got[[0, 2]], ref[[0, 2]]) and bool(torch.isfinite(ref).all())


def test_r2_non_finite_regressors_give_nan_not_an_error():
    """NaN regressors for one tile (e.g. principal components of an embedding with no data): NaN for that tile."""
    y, X = _regression_case()
    X[0, :, 1] = float("nan")
    got = spec_diag._r2(y, X)
    assert math.isnan(float(got[0])) and bool(torch.isfinite(got[1:]).all())


@pytest.mark.parametrize("fill", [float("nan"), 0.0])
def test_embedding_tile_without_data_drops_out_of_the_imprint_pool(fill):
    """A whole embedding tile with no data (NaN, or zeros after NoData handling) must not raise; the other tiles are
    still scored and the pooled imprint stays finite."""
    gen, prior, eo, elev, nlcd = _setup(0.5)
    eo[0] = fill
    out = spectral_sums(gen, prior, eo, elev, nlcd, ["u10", "v10", "t2m", "td"])
    s, c = out["val_specdiag/all/all/u10/r2eo_gen@100_800"]
    assert N - 1 <= c <= N and s == s

