"""RBF / kriging station fill (``residual_unsup_fill=resid_rbf[_cov|_drift]``).

RBF interpolation == simple kriging: exact at the stations, and the prior mean (0) takes over in
the gaps (``none``/``cov``), or the terrain trend does (``drift``). All four terrain channels are
covariates; here we exercise the math on toy grids.
"""

from __future__ import annotations

import torch

from vernier.data.transforms import _rbf_krige_fill

V, T, H, W = 1, 1, 32, 32
# >= Ct+2 = 6 stations so the 4-covariate drift fit is well posed; all far from the (31,0) probe.
STATIONS = [(5, 5, 2.0), (20, 25, -1.5), (10, 18, 0.7), (26, 8, 1.1), (15, 3, -0.4), (3, 28, 1.4), (28, 20, -0.9)]


def _planted():
    vals = torch.zeros(V, T, H, W)
    mask = torch.zeros(V, T, H, W, dtype=torch.bool)
    for y, x, val in STATIONS:
        vals[0, 0, y, x] = val
        mask[0, 0, y, x] = True
    return vals, mask


def test_exact_at_stations_and_decays_to_zero():
    vals, mask = _planted()
    out = _rbf_krige_fill(vals, mask, bw_frac=0.05, mode="none", jitter=1e-8, coarse=1)
    for y, x, val in STATIONS:
        assert abs(out[0, 0, y, x].item() - val) < 1e-3  # RBF is exact at the data points
    assert abs(out[0, 0, 31, 0].item()) < 0.05  # far corner -> prior mean 0


def test_cov_mode_exact_and_finite():
    vals, mask = _planted()
    terr = torch.randn(4, H, W)  # 4 covariates (elevation + 3 normals stand-in)
    out = _rbf_krige_fill(vals, mask, terrain=terr, bw_frac=0.05, mode="cov", terrain_bw=2.0, jitter=1e-8, coarse=1)
    assert torch.isfinite(out).all()
    for y, x, val in STATIONS:
        assert abs(out[0, 0, y, x].item() - val) < 1e-2  # still interpolates the data
    assert abs(out[0, 0, 31, 0].item()) < 0.1  # covariance kernel still -> 0 far from any station


def test_drift_reverts_to_terrain_trend():
    """A residual that is exactly linear in terrain: drift kriging recovers the trend in the gaps."""
    terr = torch.zeros(4, H, W)
    terr[0] = torch.linspace(0.0, 1.0, W).view(1, W).expand(H, W)  # elevation = x-ramp
    truth = 1.0 + 3.0 * terr[0]  # the field is an affine function of elevation
    vals = torch.zeros(V, T, H, W)
    mask = torch.zeros(V, T, H, W, dtype=torch.bool)
    for y, x, _ in STATIONS:
        vals[0, 0, y, x] = truth[y, x]
        mask[0, 0, y, x] = True
    out = _rbf_krige_fill(vals, mask, terrain=terr, bw_frac=0.05, mode="drift", jitter=1e-8, coarse=1)
    far = (31, 0)  # far from every station -> kriged residual ~0 -> field == terrain trend
    assert abs(out[0, 0, far[0], far[1]].item() - float(truth[far[0], far[1]])) < 0.1


def test_drift_high_jitter_shrinks_to_residual_zero():
    """Cranking rbf_jitter shrinks BOTH the kriged anomaly and the terrain trend, so drift smooths
    toward the residual-zero prior (not toward the terrain trend, as it does at low jitter)."""
    terr = torch.zeros(4, H, W)
    terr[0] = torch.linspace(0.0, 1.0, W).view(1, W).expand(H, W)
    truth = 1.0 + 3.0 * terr[0]
    vals = torch.zeros(V, T, H, W)
    mask = torch.zeros(V, T, H, W, dtype=torch.bool)
    for y, x, _ in STATIONS:
        vals[0, 0, y, x] = truth[y, x]
        mask[0, 0, y, x] = True
    far = (31, 0)
    lo = _rbf_krige_fill(vals, mask, terrain=terr, bw_frac=0.05, mode="drift", jitter=1e-8, coarse=1)
    hi = _rbf_krige_fill(vals, mask, terrain=terr, bw_frac=0.05, mode="drift", jitter=1e6, coarse=1)
    assert abs(lo[0, 0, far[0], far[1]].item() - float(truth[far[0], far[1]])) < 0.1  # low jitter -> trend (~1.0)
    assert abs(hi[0, 0, far[0], far[1]].item()) < 0.05  # high jitter -> residual-zero (not the trend)


def test_no_stations_returns_zero():
    out = _rbf_krige_fill(torch.zeros(V, T, H, W), torch.zeros(V, T, H, W, dtype=torch.bool))
    assert out.abs().max() == 0.0


def test_coarse_eval_runs_and_is_smooth():
    vals, mask = _planted()
    out = _rbf_krige_fill(vals, mask, bw_frac=0.1, mode="none", coarse=4)
    assert out.shape == (V, T, H, W) and torch.isfinite(out).all()


def test_residualtransform_resid_rbf_cov_end_to_end():
    """ResidualTransform wires resid_rbf_cov: parse -> terrain fetch -> RBF fill; stations keep the
    real residual, the gap gets the kriged fill (and reads the 4-channel `terrain` stream)."""
    from vernier.data.transforms import ResidualTransform

    Vc, Hc, Wc = 2, 32, 32
    tgt = torch.zeros(Vc, 1, Hc, Wc)
    mask = torch.zeros(Vc, 1, Hc, Wc, dtype=torch.bool)
    for y, x, _ in STATIONS:
        tgt[:, 0, y, x] = 1.5
        mask[:, 0, y, x] = True
    sample = {
        "tgt": tgt,
        "lr": torch.zeros(Vc, 1, 8, 8),  # coarse HRRR -> upsampled background 0 -> residual == obs
        "m": mask,
        "terrain": torch.randn(4, 1, Hc, Wc),  # 4 elevation channels (Ct, T, H, W)
    }
    rt = ResidualTransform(
        target_key="tgt",
        hrrr_key="lr",
        mask_key="m",
        masked_fill="resid_rbf_cov",
        terrain_key="terrain",
        kernel_bw=0.05,
        kernel_coarse=1,
        rbf_terrain_bw=2.0,
    )
    out = rt(sample)["tgt"]
    assert torch.isfinite(out).all()
    assert abs(out[0, 0, 5, 5].item() - 1.5) < 1e-4  # station cell kept exact (obs - 0)
    assert abs(out[0, 0, 31, 0].item()) < 0.2  # off-station gap -> decays toward 0
