"""Band utility: actual station error ablations, band ordering, and global pooling."""

import pytest
import torch

from vernier.derived_metrics import derived_metric_sums
from vernier.metrics import CurlDivLoss, atrous_band_gain_sums, atrous_bands
from vernier.train import _combine_val_metrics


def finalize(*shards):
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}
    for shard in shards:
        for key, (num, count) in shard.items():
            sums[key] = sums.get(key, 0.0) + num
            counts[key] = counts.get(key, 0.0) + count
    return _combine_val_metrics({}, 0, {"sums": sums, "counts": counts, "img": {}}, 1, False)


@pytest.mark.parametrize("octaves", [4, 5])
def test_band_gain_filter_ladder_matches_curldiv(octaves):
    field = torch.randn(2, 1, 72, 72, generator=torch.Generator().manual_seed(4))
    cd = CurlDivLoss(band_weights=[1] * (octaves + 1))
    metric_bands = atrous_bands(field, octaves)[::-1]
    cd_bands = cd._swt(field)[::-1]
    for metric_band, cd_band in zip(metric_bands, cd_bands, strict=True):
        torch.testing.assert_close(metric_band, cd_band, rtol=0, atol=0)


def test_b0_only_curldiv_and_legacy_band_preservation():
    wind = torch.randn(2, 2, 1, 144, 144, generator=torch.Generator().manual_seed(7), requires_grad=True)
    op = CurlDivLoss(band_weights=[1, 0, 0, 0, 0, 0])
    div, curl = op._grad_ops(wind)
    old, new = atrous_bands(div, 4)[::-1], atrous_bands(div, 5)[::-1]
    torch.testing.assert_close(new[0] + new[1], old[0])
    for a, b in zip(old[1:], new[2:], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    bands: dict[str, torch.Tensor] = {}
    loss = op(wind, bands_out=bands)
    expected = (new[0].square() + atrous_bands(curl, 5)[-1].square()).flatten(1).mean(1)
    torch.testing.assert_close(loss, expected)
    assert list(bands) == [f"band{j}" for j in range(6)]
    torch.testing.assert_close(loss, bands["band0"])
    loss.sum().backward()
    assert wind.grad is not None and torch.isfinite(wind.grad).all() and wind.grad.abs().sum() > 0


@pytest.mark.parametrize("truth,background,expected", [(5.0, 6.0, 21.0), (0.0, 1.0, -9.0)])
def test_band_gain_constant_level_is_only_in_coarseband(truth, background, expected):
    pred = torch.full((1, 1, 1, 144, 144), 3.0)
    target, ref = torch.full_like(pred, truth), torch.full_like(pred, background)
    mask = torch.zeros_like(pred, dtype=torch.bool)
    mask[..., 2, 3] = True
    out = finalize(atrous_band_gain_sums(pred, target, ref, mask, ["u10"]))
    assert out["val/coarseband_gain"] == pytest.approx(expected)
    assert out["val/u10/coarseband_gain"] == pytest.approx(expected)
    assert out["val/band_gain_semantics_version"] == 2
    for j in range(6):
        assert out[f"val/u10/b{j}_gain"] == pytest.approx(0.0, abs=1e-12)
    assert not any("/_" in key for key in out)


def test_band_gain_matches_explicit_ablations_after_unequal_shard_pooling():
    g = torch.Generator().manual_seed(8)
    pred = torch.randn(3, 2, 1, 144, 144, generator=g) + 2
    target = torch.randn(pred.shape, generator=g)
    ref = torch.randn(pred.shape, generator=g) * torch.tensor([1.0, 3.0, 7.0]).view(3, 1, 1, 1, 1)
    mask = torch.zeros_like(pred, dtype=torch.bool)
    mask[0, ..., 1, 1] = True
    mask[1, ..., ::7, ::7] = True
    mask[2, ..., ::3, ::3] = True
    target[~mask] = float("nan")
    target[0, 0, ..., 1, 1] = float("nan")
    ref[1, 1, ..., 7, 7] = float("nan")
    names = ["u10", "v10"]
    shards = [
        atrous_band_gain_sums(pred[i : i + 1], target[i : i + 1], ref[i : i + 1], mask[i : i + 1], names)
        for i in range(3)
    ]
    out = finalize(*shards)
    valid = mask & torch.isfinite(target) & torch.isfinite(ref)
    bands = atrous_bands(pred.reshape(6, 1, 144, 144), 6)[::-1]
    for band_name, band in zip(["coarseband", *(f"b{j}" for j in range(6))], bands, strict=True):
        removed = pred - band.reshape_as(pred)
        for i, name in enumerate(names):
            m = valid[:, i]
            p, q, y, r = (x[:, i][m].double() for x in (pred, removed, target, ref))
            expected = ((q - y).square().sum() - (p - y).square().sum()) / (r - y).square().sum()
            assert out[f"val/{name}/{band_name}_gain"] == pytest.approx(float(expected), abs=2e-7)
        p, q, y, r = (x[valid].double() for x in (pred, removed, target, ref))
        expected = ((q - y).square().sum() - (p - y).square().sum()) / (r - y).square().sum()
        assert out[f"val/{band_name}_gain"] == pytest.approx(float(expected), abs=2e-7)
    assert not any("/_" in key for key in out)


def test_band_gain_undefined_cases_omit_metrics():
    pred = torch.ones(1, 1, 1, 144, 144)
    target = pred * 2
    empty = torch.zeros_like(pred, dtype=torch.bool)
    assert not finalize(atrous_band_gain_sums(pred, target, target + 1, empty, ["u10"]))
    assert not finalize(atrous_band_gain_sums(pred, target, target, None, ["u10"]))
    small = pred[..., :128, :128]
    assert not atrous_band_gain_sums(small, small, small, None, ["u10"])
    pred[..., 0, 0] = float("nan")
    assert not finalize(atrous_band_gain_sums(pred, target, target + 1, None, ["u10"]))


def test_derived_band_gain_filters_dense_scalar_speed():
    g = torch.Generator().manual_seed(9)
    pred = torch.randn(1, 2, 1, 144, 144, generator=g) + 3
    target = pred * 0.8
    background = target * 1.5
    mask = torch.zeros_like(pred, dtype=torch.bool)
    mask[..., ::5, ::5] = True
    raw, _ = derived_metric_sums([pred], target, mask, ["u10", "v10"], background=background, deterministic=True)
    out = finalize(raw)
    speed, obs, ref = (x.square().sum(1, keepdim=True).sqrt() for x in (pred, target, background))
    valid = mask.all(1, keepdim=True)
    bands = atrous_bands(speed.reshape(1, 1, 144, 144), 6)[::-1]
    for name, band in zip(["coarseband", *(f"b{j}" for j in range(6))], bands, strict=True):
        p, q, y, r = (x[valid].double() for x in (speed, speed - band.unsqueeze(2), obs, ref))
        expected = ((q - y).square().sum() - (p - y).square().sum()) / (r - y).square().sum()
        assert out[f"val/wind_speed/{name}_gain"] == pytest.approx(float(expected), abs=2e-6)
    assert "val/b1_gain" not in out  # derived speed never changes the base-variable aggregate
    assert not any("/_" in key for key in out)


def test_fixed_ladder_splits_old_b0_and_preserves_all_detail_bands():
    pred = torch.randn(1, 1, 144, 144, generator=torch.Generator().manual_seed(10))
    old = atrous_bands(pred, 5)
    new = atrous_bands(pred, 6)
    for before, after in zip(old[:-1], new[:-2], strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    torch.testing.assert_close(new[-2] + new[-1], old[-1])
    torch.testing.assert_close(sum(new), pred, rtol=1e-5, atol=1e-6)


def test_detail_gains_are_invariant_to_evaluation_origin():
    g = torch.Generator().manual_seed(11)
    pred = torch.randn(1, 1, 1, 144, 144, generator=g)
    target = pred * 0.8
    ref = target + 1
    original = finalize(atrous_band_gain_sums(pred, target, ref, None, ["t2m"]))
    shifted = finalize(atrous_band_gain_sums(pred + 10, target + 10, ref + 10, None, ["t2m"]))
    for j in range(6):
        assert shifted[f"val/t2m/b{j}_gain"] == pytest.approx(original[f"val/t2m/b{j}_gain"], abs=2e-7)
    assert shifted["val/t2m/coarseband_gain"] != pytest.approx(original["val/t2m/coarseband_gain"])


def test_ensemble_mean_speed_band_gains_distinguish_both_products():
    g = torch.Generator().manual_seed(15)
    member = torch.randn(1, 2, 1, 144, 144, generator=g) + 3
    other = -member + 1
    obs, background = member * 0.6, member * 0.8
    mask = torch.zeros_like(member, dtype=torch.bool)
    mask[..., ::7, ::7] = True
    raw, _ = derived_metric_sums([member, other], obs, mask, ["u10", "v10"], background=background)
    out = finalize(raw)

    def speed(x):
        return x.square().sum(1, keepdim=True).sqrt()

    expected = finalize(
        atrous_band_gain_sums(
            speed((member + other) / 2),
            speed(obs),
            speed(background),
            mask.all(1, keepdim=True),
            ["wind_speed"],
            pooled=False,
            prefix="val_ens_mean",
        )
    )
    wrong = finalize(
        atrous_band_gain_sums(
            (speed(member) + speed(other)) / 2,
            speed(obs),
            speed(background),
            mask.all(1, keepdim=True),
            ["wind_speed"],
            pooled=False,
            prefix="val_ens_mean",
        )
    )
    for band in ["coarseband", *(f"b{j}" for j in range(6))]:
        key = f"val_ens_mean/wind_speed/{band}_gain"
        assert out[key] == pytest.approx(expected[key], abs=1e-7)
        assert out[f"val_ens_mean/wind_speed_mean_members/{band}_gain"] == pytest.approx(wrong[key], rel=1e-6, abs=1e-7)
    assert out["val_ens_mean/band_gain_semantics_version"] == 2
    assert out["val_ens_mean/wind_speed/coarseband_gain"] != pytest.approx(
        wrong["val_ens_mean/wind_speed/coarseband_gain"]
    )
    assert not any("/_" in key for key in out)
