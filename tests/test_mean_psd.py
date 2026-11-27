"""val.mean_psd: the ring PSD estimator, the accumulator / merge / save round trip and the cross-run check."""

import math

import numpy as np
import torch

from vernier.mean_psd import MIN_WINDOW_PX, MeanPSD, compare_common, load, merge, ring_psd, save

H = 144


def test_white_noise_is_flat_at_variance_per_cell():
    g = torch.Generator().manual_seed(0)
    sigma = 2.0
    x = sigma * torch.randn(64, H, H, generator=g)
    lam, psd, windowed = ring_psd(x, 100.0)
    assert windowed and lam.shape == (H // 2,) and lam[0] == H * 100.0 and lam[-1] == 200.0
    mean = psd.mean(0).numpy()
    level = sigma**2 / (H * H)  # Parseval: variance spread evenly over the H*H Fourier cells
    assert abs(np.median(mean) / level - 1) < 0.05
    assert mean.max() / mean.min() < 1.4  # flat (ring 1 holds only ~6 cells, hence the slack)


def test_sinusoid_peaks_at_its_wavelength():
    k = 8  # cycles per tile -> 144 * 100 / 8 = 1800 m
    xx = torch.arange(H).float()[None, :].expand(H, H)
    x = torch.sin(2 * math.pi * k * xx / H)[None]
    lam, psd, _ = ring_psd(x, 100.0)
    assert lam[int(psd[0].argmax())] == H * 100.0 / k


def test_coarse_patch_is_unwindowed_and_stops_at_its_nyquist():
    x = torch.randn(3, 6, 6)
    lam, psd, windowed = ring_psd(x, 3000.0)
    assert not windowed and 6 < MIN_WINDOW_PX
    assert lam.tolist() == [18000.0, 9000.0, 6000.0] and psd.shape == (3, 3)
    assert torch.isfinite(psd).all()


def test_accumulate_merge_save_load_round_trip(tmp_path):
    g = torch.Generator().manual_seed(1)
    names = ["u10", "v10", "t2m"]
    a, b = MeanPSD(), MeanPSD()
    fa, fb = torch.randn(4, 3, H, H, generator=g), torch.randn(2, 3, H, H, generator=g)
    a.add("model", fa, names, 100.0)
    b.add("model", fb, names, 100.0)
    a.add("hrrr_fc", torch.randn(4, 3, 6, 6, generator=g), names, 3000.0)
    both = MeanPSD()
    both.add("model", torch.cat([fa, fb]), names, 100.0)
    st = merge([a.state(), b.state()])
    assert st["n"] == {"model": 6, "hrrr_fc": 4}
    assert set(st["sum"]["model"]) == {"u10", "v10", "t2m", "ws"}  # ws derived from u10/v10
    np.testing.assert_allclose(st["sum"]["model"]["ws"], both.state()["sum"]["model"]["ws"], rtol=1e-10)
    p = tmp_path / "mean_psd_x.npz"
    save(p, st, {"split": "test", "seed": 1234})
    r = load(p)
    assert r["meta"]["split"] == "test" and r["meta"]["curves"]["hrrr_fc"]["window"] == "none"
    assert r["n"]["model"] == 6 and r["lam"]["hrrr_fc"][-1] == 6000.0
    np.testing.assert_allclose(r["psd"]["model"]["u10"], st["sum"]["model"]["u10"] / 6)
    # across-tile std of the per-tile spectra: positive for noise tiles, 0 when every tile is identical
    assert (r["psd_std"]["model"]["u10"] > 0).all()
    same = MeanPSD()
    same.add("model", fa[:1].expand(3, -1, -1, -1), names, 100.0)
    save(p, merge([same.state()]), {})
    # (E[p^2] - E[p]^2 in float64 leaves ~sqrt(eps) * mean of cancellation noise, far below any real spread)
    assert np.abs(load(p)["psd_std"]["model"]["u10"]).max() < 1e-6 * r["psd"]["model"]["u10"].max()


def test_compare_common_flags_a_changed_hrrr_curve():
    g = torch.Generator().manual_seed(2)
    names = ["u10", "v10"]
    hr = torch.randn(4, 2, 6, 6, generator=g)
    runs = []
    for i in range(3):
        acc = MeanPSD()
        acc.add("model", torch.randn(4, 2, H, H, generator=g), names, 100.0)
        acc.add("hrrr_fc", hr if i < 2 else hr * 1.1, names, 3000.0)
        st = acc.state()
        runs.append(
            {
                "lam": st["lam"],
                "n": st["n"],
                "psd": {c: {v: s / st["n"][c] for v, s in d.items()} for c, d in st["sum"].items()},
            }
        )
    same = compare_common(runs[0], runs[1])
    assert {c for c, _, _ in same} == {"hrrr_fc"} and max(d for _, _, d in same) < 1e-12
    diff = compare_common(runs[0], runs[2])
    assert all(d > 0.1 for _, _, d in diff)  # 1.1x field -> 1.21x power on every bin


def test_figure_redraws_a_differing_prior_in_the_run_colour(tmp_path):
    from vernier.mean_psd import figure

    g = torch.Generator().manual_seed(3)
    names = ["u10", "v10"]
    prior = torch.randn(4, 2, H, H, generator=g)
    hr = torch.randn(4, 2, 6, 6, generator=g)
    paths = []
    for i, scale in enumerate((1.0, 1.0, 1.5)):
        acc = MeanPSD()
        acc.add("model", torch.randn(4, 2, H, H, generator=g), names, 100.0)
        acc.add("prior", prior * scale, names, 100.0)
        acc.add("hrrr_fc", hr, names, 3000.0)
        paths.append(tmp_path / f"mean_psd_{i}.npz")
        save(paths[-1], merge([acc.state()]), {"split": "val", "run_name": f"r{i}"})
    runs = {f"r{i}": load(p) for i, p in enumerate(paths)}
    fig, rows = figure(runs, vars_=("u10", "ws"))
    labels = [line.get_label() for line in fig.axes[0].get_lines()]
    # three model curves, the shared prior once, the hrrr curve once, and r2's 1.5x prior again under its own label
    expect = ["generated field (r0)", "prior", "hrrr", "generated field (r1)", "generated field (r2)", "prior (r2)"]
    assert labels == expect
    # ONE legend for the figure (no per-panel legends), each label once
    assert [ax.get_legend() for ax in fig.axes] == [None, None] and len(fig.legends) == 1
    assert [t.get_text() for t in fig.legends[0].get_texts()] == expect
    assert len(fig.axes) == 2 and {c for _, c, _, _, _ in rows} == {"model", "prior", "hrrr_fc"}
    fig.savefig(tmp_path / "mean_psd.png")
    assert (tmp_path / "mean_psd.png").stat().st_size > 0
    # a single run needs no run label
    fig1, _ = figure({"r0": runs["r0"]}, vars_=("u10",))
    assert [t.get_text() for t in fig1.legends[0].get_texts()] == ["generated field", "prior", "hrrr"]


def test_window_origins_grid_and_whole_domain():
    from vernier.mean_psd import cut, inscribed_square, window_origins

    mask = torch.ones(40, 52, dtype=torch.bool)
    mask[:3] = False  # a 3 px dead strip on top (outside the cell polygon)
    mask[20:, 48:] = False  # and a notch at the lower right
    # tile grid: 16 px windows at (0, 0), (0, 16), (0, 32), (16, 0), ... minus any touching the strip / the notch
    origins, side = window_origins(mask, 16)
    assert side == 16 and origins == [(16, 0), (16, 16), (16, 32)]
    # whole domain: the largest square inside the mask, 37 px tall (rows 3..39), placed left of the notch
    origins, side = window_origins(mask, 0)
    assert side == 37 and origins == [(3, 0)]
    assert inscribed_square(mask) == (3, 0, 37)
    field = torch.arange(2 * 40 * 52, dtype=torch.float32).reshape(2, 40, 52)
    win = cut(field, origins, side)
    assert win.shape == (1, 2, 37, 37) and torch.equal(win[0], field[:, 3:40, 0:37])
    assert cut(field, [], 16).shape == (0, 2, 16, 16)
    assert window_origins(torch.zeros(8, 8, dtype=torch.bool), 0) == ([], 0)
