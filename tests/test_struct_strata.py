"""val.struct_strata: station-pair struct moments pooled per stratum (station_structure_sums strata=)."""

import math

import torch

from vernier.metrics import finalize_structure_metrics, station_structure_sums


def _pooled(sums: dict[str, tuple[float, float]]) -> dict[str, float]:
    return {k: num / cnt for k, (num, cnt) in sums.items() if cnt > 0}


def _setup(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    b, t, h, w = 2, 1, 32, 32
    obs = torch.randn(b, 2, t, h, w, generator=g)
    gen = obs + 0.7 * torch.randn(b, 2, t, h, w, generator=g)
    mask = torch.rand(b, 2, t, h, w, generator=g) < 0.08
    mask[:, 1] = mask[:, 0]
    return obs, gen, mask


def test_single_stratum_reproduces_the_global_moments():
    obs, gen, mask = _setup()
    ids = torch.zeros(obs.shape[0], 1, *obs.shape[2:], dtype=torch.long)  # every cell in stratum 0
    kw = dict(res_m=100.0, bands=[(0.0, 1000.0), (1000.0, 3000.0)], gen=gen)
    ref = station_structure_sums(obs, mask, [[0, 1]], ["wind"], **kw)
    got = station_structure_sums(obs, mask, [[0, 1]], ["wind"], **kw, strata=[("fam", ["all"], ids)])
    for k, (num, cnt) in ref.items():
        sk = k.replace("val/struct/", "val_struct_strata/fam/all/struct/", 1)
        assert math.isclose(got[sk][0], num, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(got[sk][1], cnt, rel_tol=1e-6)
    out = _pooled(got)
    finalize_structure_metrics(out)
    assert any(k.startswith("val_struct_strata/fam/all/struct/wind/corr") for k in out)


def test_pair_counts_toward_either_endpoint_stratum_once():
    # two stations 500 m apart, one in stratum 0 and one in stratum 1, plus a third in stratum 1
    b, t, h, w = 1, 1, 16, 16
    obs = torch.zeros(b, 1, t, h, w)
    mask = torch.zeros(b, 1, t, h, w, dtype=torch.bool)
    ids = torch.full((b, 1, t, h, w), -1, dtype=torch.long)
    for (y, x), s, v in [((2, 2), 0, 1.0), ((2, 7), 1, 2.0), ((7, 7), 1, 4.0)]:
        mask[0, 0, 0, y, x] = True
        ids[0, 0, 0, y, x] = s
        obs[0, 0, 0, y, x] = v
    sums = station_structure_sums(
        obs, mask, [[0]], ["t2m"], res_m=100.0, bands=[(0.0, 1000.0)], gen=obs, strata=[("f", ["a", "b"], ids)]
    )
    # pairs within 1 km: (0,1) 500 m, (1,2) 500 m, (0,2) ~707 m -> all 3 pairs
    assert sums["val/struct/t2m/s_obs@0_1000"][1] == 3.0
    # stratum a touches pairs (0,1) and (0,2); stratum b touches all three (pair (1,2) counted once)
    assert sums["val_struct_strata/f/a/struct/t2m/s_obs@0_1000"][1] == 2.0
    assert sums["val_struct_strata/f/b/struct/t2m/s_obs@0_1000"][1] == 3.0
    # S_obs numerators: (1-2)^2 + (1-4)^2 = 10 for a; + (2-4)^2 = 14 for b
    assert sums["val_struct_strata/f/a/struct/t2m/s_obs@0_1000"][0] == 10.0
    assert sums["val_struct_strata/f/b/struct/t2m/s_obs@0_1000"][0] == 14.0


def test_no_strata_leaves_the_output_unchanged():
    obs, gen, mask = _setup(1)
    kw = dict(res_m=100.0, bands=[(0.0, 2000.0)], gen=gen)
    a = station_structure_sums(obs, mask, [[0, 1]], ["wind"], **kw)
    c = station_structure_sums(obs, mask, [[0, 1]], ["wind"], **kw, strata=None)
    assert a == c and not any(k.startswith("val_struct_strata/") for k in a)


def test_combine_keeps_headline_struct_per_stratum_and_drops_band_keys():
    from vernier.eval_metrics import _combine_val_metrics

    obs, gen, mask = _setup(2)
    ids = (torch.arange(obs.shape[-1]).view(1, 1, 1, 1, -1).expand(obs.shape[0], 1, *obs.shape[2:]) // 16).long()
    ss = station_structure_sums(
        obs,
        mask,
        [[0, 1]],
        ["wind"],
        res_m=100.0,
        bands=[(0.0, 1000.0), (1000.0, 3000.0)],
        gen=gen,
        hrrr=torch.zeros_like(obs),
        strata=[("terrain_dh", ["low", "high"], ids)],
    )
    sums = {k: v[0] for k, v in ss.items()}
    counts = {k: v[1] for k, v in ss.items()}
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0, "meta": {}}, 0, False)
    for lab in ("low", "high"):
        pre = f"val_struct_strata/terrain_dh/{lab}/struct/wind"
        assert -1.0 <= out[f"{pre}/corr"] <= 1.0 and out[f"{pre}/corr"] > 0.3
        assert out[f"{pre}/amp_ratio"] > 1.0  # gen = obs + noise
        assert out[f"{pre}/n_pairs"] > 0
    assert not [k for k in out if k.startswith("val_struct_strata/") and "@" in k]
