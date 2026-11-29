"""val.station_export: station cells of a batch (vernier.eval_metrics.station_export_points / _gather) and the pair-difference
RMSE key of vernier.metrics.finalize_structure_metrics."""

import math

import torch

from vernier.metrics import finalize_structure_metrics, station_structure_sums
from vernier.eval_metrics import station_export_gather, station_export_points


def test_points_keep_scored_station_cells_only():
    b, c, t, h, w = 2, 4, 1, 5, 5
    mask = torch.zeros(b, c, t, h, w, dtype=torch.bool)
    mask[0, :, 0, 1, 2] = True  # station 7
    mask[1, 2, 0, 3, 3] = True  # station 9: only t2m valid
    sid = torch.tensor([[7, 8, -1], [9, 11, -1]])
    yx = torch.tensor([[[1, 2], [4, 4], [0, 0]], [[3, 3], [9, 9], [0, 0]]])  # 8: no valid obs; 11: outside the tile
    idx = torch.tensor([100, 200])
    pts = station_export_points(sid, yx, idx, mask)
    assert pts is not None
    assert pts["sid"].tolist() == [7, 9] and pts["idx"].tolist() == [100, 200]
    assert pts["y"].tolist() == [1, 3] and pts["x"].tolist() == [2, 3] and pts["t"].tolist() == [0, 0]
    field = torch.arange(b * c * t * h * w, dtype=torch.float32).reshape(b, c, t, h, w)
    vals = station_export_gather(field, pts)
    assert vals.shape == (2, c)
    assert torch.equal(vals[1], field[1, :, 0, 3, 3])


def test_points_none_without_stations():
    mask = torch.ones(1, 4, 1, 3, 3, dtype=torch.bool)
    assert (
        station_export_points(torch.full((1, 2), -1), torch.zeros(1, 2, 2, dtype=torch.long), torch.tensor([0]), mask)
        is None
    )


def test_pair_rmse_matches_direct_computation():
    torch.manual_seed(0)
    b, h, w = 3, 12, 12
    obs = torch.randn(b, 1, 1, h, w)
    gen = obs + 0.3 * torch.randn(b, 1, 1, h, w)
    mask = torch.rand(b, 1, 1, h, w) < 0.4
    bands = [(100.0, 600.0), (600.0, 2000.0)]
    sums = station_structure_sums(obs, mask, [[0]], ["t2m"], res_m=100.0, bands=bands, gen=gen)
    out = {k: num / cnt for k, (num, cnt) in sums.items()}
    finalize_structure_metrics(out)
    # direct: every same-sample pair in the band, (dgen - dobs)^2 averaged
    num = den = 0.0
    for bi in range(b):
        ys, xs = mask[bi, 0, 0].nonzero(as_tuple=True)
        for i in range(len(ys)):
            for j in range(i + 1, len(ys)):
                d = 100.0 * math.hypot(float(ys[i] - ys[j]), float(xs[i] - xs[j]))
                if 100.0 <= d < 600.0:
                    dg = float(gen[bi, 0, 0, ys[i], xs[i]] - gen[bi, 0, 0, ys[j], xs[j]])
                    do = float(obs[bi, 0, 0, ys[i], xs[i]] - obs[bi, 0, 0, ys[j], xs[j]])
                    num += (dg - do) ** 2
                    den += 1
    assert den > 0
    assert math.isclose(out["val/struct/t2m/pair_rmse@100_600"], math.sqrt(num / den), rel_tol=1e-4)
