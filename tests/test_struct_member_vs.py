"""val.struct_members: per-member R_all (mean / std over members) and the ensemble variogram score, CPU only."""

import itertools
import math

import pytest
import torch

from vernier.metrics import (
    R_ALL_BANDS_M,
    R_ALL_BUCKETS,
    finalize_member_structure_metrics,
    finalize_structure_metrics,
    station_band_pairs,
    station_structure_member_sums,
    station_structure_sums,
)
from vernier.validate import _as_test_key

RES_M = 100.0
BANDS = [(float(lo), float(hi)) for lo, hi in R_ALL_BANDS_M]
GROUPS, NAMES = [[0], [1], [2]], ["u10", "v10", "t2m"]


def _fields(k: int = 4, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    b, c, t, h, w = 2, 3, 2, 144, 144
    obs = torch.randn(b, c, t, h, w, generator=g)
    # members share a smooth signal with obs plus member noise, so the correlations are well away from 0
    members = [0.7 * obs + 0.5 * torch.randn(b, c, t, h, w, generator=g) for _ in range(k)]
    mask = torch.rand(b, c, t, h, w, generator=g) < 0.004
    return obs, mask, members


def _pooled(sums: dict[str, tuple[float, float]]) -> dict[str, float]:
    # the val accumulators' Σnum / Σcount, as after cross-rank pooling
    return {key: num / cnt for key, (num, cnt) in sums.items() if cnt > 0}


def _member_out(obs, mask, members) -> dict[str, float]:
    out = _pooled(
        station_structure_member_sums(obs, mask, GROUPS, NAMES, res_m=RES_M, bands=BANDS, members=iter(members))
    )
    finalize_member_structure_metrics(out)
    return out


def _single_r_all(obs, mask, gen) -> dict[str, float]:
    out = _pooled(station_structure_sums(obs, mask, GROUPS, NAMES, res_m=RES_M, bands=BANDS, gen=gen))
    finalize_structure_metrics(out)
    return {gn: out[f"val/struct/{gn}/r_all"] for gn in NAMES}


def test_every_bucket_has_pairs():
    obs, mask, _ = _fields()
    idx = mask[:, 0].reshape(-1, 144, 144).nonzero(as_tuple=False)
    seen = {bi for _sl, bi, _ii, _jj in station_band_pairs(idx, RES_M, R_ALL_BANDS_M)}
    assert seen == set(range(len(R_ALL_BUCKETS)))


def test_member_r_all_matches_single_member_struct():
    obs, mask, members = _fields(k=4)
    out = _member_out(obs, mask, members)
    singles = [_single_r_all(obs, mask, m) for m in members]
    for gn in NAMES:
        per = [s[gn] for s in singles]
        mu = sum(per) / len(per)
        sd = math.sqrt(sum((r - mu) ** 2 for r in per) / (len(per) - 1))
        assert out[f"val_ens_member/struct/{gn}/r_all_mean"] == pytest.approx(mu, abs=1e-6)
        assert out[f"val_ens_member/struct/{gn}/r_all_std"] == pytest.approx(sd, abs=1e-6)
    assert out["val_ens_member/struct/uv/r_all_mean"] == pytest.approx(
        (out["val_ens_member/struct/u10/r_all_mean"] + out["val_ens_member/struct/v10/r_all_mean"]) / 2
    )
    # the per-member moments are consumed
    assert not [k for k in out if "/m0_" in k or "/mem_e" in k]


def test_member_r_sub_is_the_mean_of_each_members_r_sub():
    """The paper's Member R_pair: each member's R_sub (bands below 3 km), averaged over the members."""
    obs, mask, members = _fields(k=4)
    out = _member_out(obs, mask, members)
    for gn in NAMES:
        per = []
        for m in members:
            single = _pooled(station_structure_sums(obs, mask, GROUPS, NAMES, res_m=RES_M, bands=BANDS, gen=m))
            finalize_structure_metrics(single)
            per.append(single[f"val/struct/{gn}/r_sub"])
        assert out[f"val_ens_member/struct/{gn}/r_sub_mean"] == pytest.approx(sum(per) / len(per), abs=1e-6)
        assert out[f"val_ens_member/struct/{gn}/r_sub_mean"] != pytest.approx(
            out[f"val_ens_member/struct/{gn}/r_all_mean"], abs=1e-6
        )


def test_variogram_score_matches_brute_force():
    obs, mask, members = _fields(k=3, seed=1)
    out = _member_out(obs, mask, members)
    b, _c, t, h, w = obs.shape
    lo_hi = [(float(lo), float(hi)) for lo, hi in R_ALL_BANDS_M]
    for ci, gn in enumerate(NAMES):
        sums = [0.0] * len(lo_hi)
        cnts = [0] * len(lo_hi)
        m2 = mask[:, ci].reshape(b * t, h, w)
        o2 = obs[:, ci].reshape(b * t, h, w)
        x2 = [m[:, ci].reshape(b * t, h, w) for m in members]
        for s in range(b * t):
            cells = m2[s].nonzero().tolist()
            for (y1, x1), (y2, x2_) in itertools.combinations(cells, 2):
                d = math.hypot(y1 - y2, x1 - x2_) * RES_M
                for bi, (lo, hi) in enumerate(lo_hi):
                    if lo <= d < hi:
                        yo = abs(float(o2[s, y1, x1] - o2[s, y2, x2_])) ** 0.5
                        ym = sum(abs(float(x[s, y1, x1] - x[s, y2, x2_])) ** 0.5 for x in x2) / len(x2)
                        sums[bi] += (yo - ym) ** 2
                        cnts[bi] += 1
        bands = [sums[i] / cnts[i] for i in range(len(lo_hi))]
        for tag, ref in zip(R_ALL_BUCKETS, bands):
            assert out[f"val_ens_member/struct/{gn}/vs@{tag}"] == pytest.approx(ref, rel=1e-5)
        assert out[f"val_ens_member/struct/{gn}/vs"] == pytest.approx(sum(bands) / len(bands), rel=1e-5)


def test_independent_noise_members_score_worse():
    # members = truth + independent per-station noise lose single-member R_all and VS against members = truth + a
    # spatially constant offset, though the marginal spread is the same
    g = torch.Generator().manual_seed(2)
    obs, mask, _ = _fields(k=1, seed=2)
    iid = [obs + torch.randn(obs.shape, generator=g) for _ in range(8)]
    coherent = [obs + torch.randn(obs.shape[:2] + (obs.shape[2], 1, 1), generator=g) for _ in range(8)]
    a, c = _member_out(obs, mask, iid), _member_out(obs, mask, coherent)
    for gn in NAMES:
        assert a[f"val_ens_member/struct/{gn}/r_all_mean"] < c[f"val_ens_member/struct/{gn}/r_all_mean"]
        assert a[f"val_ens_member/struct/{gn}/vs"] > c[f"val_ens_member/struct/{gn}/vs"]


def test_test_key_rewrite():
    assert _as_test_key("val_ens_member/struct/t2m/r_all_mean") == "test_ens_member/struct/t2m/r_all_mean"
    assert _as_test_key("val_ens/t2m/energy_none") == "test_ens/t2m/energy_none"
