"""JOINT mean-corrector + residual FM (wiki/joint.md): directed noise isolation,
the clean mean head, per-stream t-neutral AdaLN, the μ/r̃ algebra, and the
euler_sample clean-output harvest. Tiny 3-stream toy model (xt noisy + terrain +
hrrr clean, mean head on hrrr)."""

from __future__ import annotations

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask

from vernier.data.dummy import split_batch
from vernier.data.transforms import mean_correct, mean_residualize, residual_to_absolute
from vernier.models.earthdit import EarthDiT, InputConfig, JointAttention, flex_sdpa, sdpa
from vernier.sample import euler_sample, mean_predict

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
B = 2
D = 32
NUM_HEADS = 2
NUM_BLOCKS = 2

PE_MODES = ["sincos", "alibi_phys", "rope_phys2d_1d"]


def _make_joint(pos_embed_type="sincos", **kw):
    """xt (noisy, 8², fine) + terrain (clean, 8², fine) + hrrr (clean, 4², coarse);
    FM head on xt, CLEAN mean head on hrrr, directed noise isolation on."""
    kw.setdefault("noise_isolation", True)
    kw.setdefault(
        "outputs",
        [{"stream_idx": 0, "out_channels": 2}, {"stream_idx": 2, "out_channels": 2, "clean": True}],
    )
    return EarthDiT(
        inputs={
            "xt": InputConfig([2, 1, 8, 8], [1, 1, 1]),
            "terrain": InputConfig([1, 1, 8, 8], [1, 1, 1]),
            "hrrr": InputConfig([2, 1, 4, 4], [1, 2, 2]),
        },
        nodes={
            "p0": {"type": "patchify", "inputs": ["xt"], "dim": D, "patch": [1, 2, 2]},
            "p1": {"type": "patchify", "inputs": ["terrain"], "dim": D, "patch": [1, 2, 2]},
            "p2": {"type": "patchify", "inputs": ["hrrr"], "dim": D, "patch": [1, 1, 1]},
        },
        streams=["p0", "p1", "p2"],
        pos_embed_type=pos_embed_type,
        num_blocks=NUM_BLOCKS,
        num_heads=NUM_HEADS,
        **kw,
    ).to(DEVICE)


def _randomize(model):
    """Open the adaLN-zero gates + heads so any isolation leak would show."""
    g = torch.Generator(device="cpu").manual_seed(0)
    for m in model.modules():
        if hasattr(m, "linear") and isinstance(getattr(m, "linear"), torch.nn.Linear):
            m.linear.weight.data.normal_(std=0.02, generator=g)
    for head in model.unpatchify_modules:
        head.weight.data.normal_(std=0.02, generator=g)
    return model


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "xt": torch.randn(B, 2, 1, 8, 8, generator=g).to(DEVICE),
        "terrain": torch.randn(B, 1, 1, 8, 8, generator=g).to(DEVICE),
        "hrrr": torch.randn(B, 2, 1, 4, 4, generator=g).to(DEVICE),
    }


# ---------------------------------------------------------------------------
# Isolation: the mean head must be invariant to xt, t, and the noise seed
# ---------------------------------------------------------------------------


class TestNoiseIsolation:
    @pytest.mark.parametrize("pe", PE_MODES)
    def test_mean_invariant_to_noise_and_t(self, pe):
        model = _randomize(_make_joint(pe))
        d = _inputs()
        outs_a = model(d["xt"], torch.zeros(B, device=DEVICE), terrain=d["terrain"], hrrr=d["hrrr"])
        d2 = _inputs(seed=1)  # different xt AND different t — same clean streams
        outs_b = model(d2["xt"], torch.full((B,), 0.7, device=DEVICE), terrain=d["terrain"], hrrr=d["hrrr"])
        assert torch.allclose(outs_a[1], outs_b[1], atol=1e-5), "mean head leaked xt/t"
        assert not torch.allclose(outs_a[0], outs_b[0], atol=1e-5), "FM head should depend on xt/t"

    def test_mean_head_reads_conditioning(self):
        model = _randomize(_make_joint())
        d = _inputs()
        t = torch.zeros(B, device=DEVICE)
        outs_a = model(d["xt"], t, terrain=d["terrain"], hrrr=d["hrrr"])
        outs_b = model(d["xt"], t, terrain=d["terrain"], hrrr=d["hrrr"] + 1.0)
        assert not torch.allclose(outs_a[1], outs_b[1], atol=1e-6), "mean head must see the forecast stream"
        assert not torch.allclose(outs_a[0], outs_b[0], atol=1e-6), "FM head must see clean K/V"

    def test_backend_logged_once(self, capsys):
        """The active isolation-attention backend is announced explicitly (rank-0,
        one line, first forward only) — the 'is flex in use?' signal."""
        model = _make_joint()
        d = _inputs()
        t = torch.zeros(B, device=DEVICE)
        model(d["xt"], t, terrain=d["terrain"], hrrr=d["hrrr"])
        model(d["xt"], t, terrain=d["terrain"], hrrr=d["hrrr"])  # second forward: no repeat
        out = capsys.readouterr().out
        assert out.count("[earthdit] noise_isolation attention:") == 1
        expected = "flex_attention BlockMask" if DEVICE.type == "cuda" else "dense SDPA mask"
        assert expected in out

    def test_no_t_leak_via_final_layer(self):
        """Blocks gated shut (init) + non-zero final modulation: t must still not
        reach the CLEAN head's FinalLayer (it reads the t-neutral cond)."""
        model = _make_joint()
        for fm in model.final_modulations:
            torch.nn.init.normal_(fm.linear.weight, std=0.02)
        for head in model.unpatchify_modules:
            torch.nn.init.normal_(head.weight, std=0.02)
        d = _inputs()
        outs_a = model(d["xt"], torch.zeros(B, device=DEVICE), terrain=d["terrain"], hrrr=d["hrrr"])
        outs_b = model(d["xt"], torch.ones(B, device=DEVICE), terrain=d["terrain"], hrrr=d["hrrr"])
        assert torch.allclose(outs_a[1], outs_b[1], atol=1e-6)
        assert not torch.allclose(outs_a[0], outs_b[0], atol=1e-6)


# ---------------------------------------------------------------------------
# Attention-level directed mask + flex/SDPA parity
# ---------------------------------------------------------------------------


class TestDirectedMask:
    def _attn_setup(self, seed=0):
        torch.manual_seed(seed)
        attn = JointAttention((D, D, D), NUM_HEADS)
        inputs = tuple(torch.randn(B, n, D) for n in (16, 8, 4))
        flags = torch.cat([torch.ones(16), torch.zeros(8), torch.zeros(4)]).bool()  # stream 0 noisy
        dense = (flags[:, None] | ~flags[None, :])[None, None]
        return attn, inputs, flags, dense

    def test_directed_mask_isolates_clean_streams(self):
        attn, inputs, _flags, dense = self._attn_setup()
        out_a = attn(inputs, directed=dense)
        noisy2 = (inputs[0] + torch.randn_like(inputs[0]), inputs[1], inputs[2])
        out_b = attn(noisy2, directed=dense)
        assert torch.allclose(out_a[1], out_b[1], atol=1e-6), "clean stream read noisy keys"
        assert torch.allclose(out_a[2], out_b[2], atol=1e-6)
        assert not torch.allclose(out_a[0], out_b[0], atol=1e-6)
        # ... while clean-token changes must reach the noisy stream (K/V path)
        clean2 = (inputs[0], inputs[1] + 1.0, inputs[2])
        out_c = attn(clean2, directed=dense)
        assert not torch.allclose(out_a[0], out_c[0], atol=1e-6)

    @torch.no_grad()  # eager CPU flex has no backward — parity is forward-only here
    def test_flex_sdpa_parity(self):
        attn, inputs, flags, dense = self._attn_setup()

        def mask_mod(b, h, q, kv):
            return flags[q] | ~flags[kv]

        n = int(flags.numel())
        bm = create_block_mask(mask_mod, None, None, n, n, device="cpu")
        out_dense = attn(inputs, directed=dense)
        out_flex = attn(inputs, directed=bm)
        for a, b in zip(out_dense, out_flex):
            assert torch.allclose(a, b, atol=1e-5)

    def test_flex_sdpa_with_alibi_bias_parity(self):
        """score_mod (additive bias) path ≡ SDPA bias+mask path."""
        torch.manual_seed(1)
        n = 12
        q = torch.randn(B, NUM_HEADS, n, 8)
        k = torch.randn(B, NUM_HEADS, n, 8)
        v = torch.randn(B, NUM_HEADS, n, 8)
        bias = torch.randn(1, NUM_HEADS, n, n)
        flags = torch.cat([torch.ones(8), torch.zeros(4)]).bool()
        keep = (flags[:, None] | ~flags[None, :])[None, None]
        bm = create_block_mask(lambda b, h, qi, ki: flags[qi] | ~flags[ki], None, None, n, n, device="cpu")
        dense_add = torch.zeros(1, 1, n, n).masked_fill(~keep, float("-inf"))
        out_sdpa = sdpa(q, k, v, attn_bias=bias + dense_add)
        out_flex = flex_sdpa(q, k, v, bm, attn_bias=bias)
        assert torch.allclose(out_sdpa, out_flex, atol=1e-5)


# ---------------------------------------------------------------------------
# Gradient routing
# ---------------------------------------------------------------------------


class TestGradRouting:
    def test_residual_loss_routing(self):
        """FM loss: no grad into the mean head; grad DOES reach the hrrr stream's
        K/V projections (joint representation learning through cross-stream keys)."""
        model = _randomize(_make_joint())
        d = _inputs()
        outs = model(d["xt"], torch.rand(B, device=DEVICE), terrain=d["terrain"], hrrr=d["hrrr"])
        outs[0].sum().backward()
        assert model.unpatchify_modules[1].weight.grad is None
        assert model.final_modulations[1].linear.weight.grad is None
        hrrr_qkv = model.blocks[0].attn.to_qkv[2]
        assert hrrr_qkv.weight.grad is not None and hrrr_qkv.weight.grad.abs().sum() > 0

    def test_stn_mean_loss_routing_through_upsample(self):
        """target=stations: the station pull ‖obs − U(μ̂)‖² (live Δ̂ → mean_correct →
        mean_residualize's differentiable bicubic U → masked MSE vs 0) reaches the
        MEAN head through U; the FM head stays grad-free."""
        from vernier.metrics import masked_mse

        model = _randomize(_make_joint())
        d = _inputs()
        outs = model(d["xt"], torch.rand(B, device=DEVICE), terrain=d["terrain"], hrrr=d["hrrr"])
        delta_hat = outs[1].float()  # LIVE mean head, coarse (B,2,1,4,4)
        mu_phys, _ = mean_correct(
            delta_hat,
            d["hrrr"],
            variables=["u10", "v10"],
            an_resid_name="const:u10=2,v10=2",
            hrrr_name="const:u10=3,v10=3",
        )
        obs_z = torch.randn(B, 2, 1, 8, 8, device=DEVICE)  # fine target grid
        mask = torch.rand(B, 1, 1, 8, 8, device=DEVICE) > 0.5
        mask[0, 0, 0, 0, 0] = True  # ≥1 valid cell
        r_live = mean_residualize(
            obs_z, mask, mu_phys, variables=["u10", "v10"], resid_name="const:u10=4,v10=4", mode="bicubic"
        )
        assert r_live.requires_grad, "the station pull must be NON-detached (it is the mean head's loss)"
        masked_mse(r_live, torch.zeros_like(r_live), mask).backward()
        head = model.unpatchify_modules[1]
        assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0, (
            "no gradient reached the mean head through the bicubic U"
        )
        assert model.unpatchify_modules[0].weight.grad is None  # FM head untouched
        hrrr_qkv = model.blocks[0].attn.to_qkv[2]  # clean-trunk params train too
        assert hrrr_qkv.weight.grad is not None and hrrr_qkv.weight.grad.abs().sum() > 0

    def test_analysis_loss_routing(self):
        """Mean-head loss: no grad into the FM head or the xt patchify (the clean
        subgraph never reads the noisy stream); grad reaches the hrrr side."""
        model = _randomize(_make_joint())
        d = _inputs()
        xt = d["xt"].requires_grad_(True)
        outs = model(xt, torch.rand(B, device=DEVICE), terrain=d["terrain"], hrrr=d["hrrr"])
        outs[1].sum().backward()
        assert model.unpatchify_modules[0].weight.grad is None
        assert xt.grad is None or xt.grad.abs().sum() == 0
        for p in model.node_modules["p0"].parameters():
            assert p.grad is None or p.grad.abs().sum() == 0
        head = model.unpatchify_modules[1]
        assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Constructor contracts + trainer plumbing
# ---------------------------------------------------------------------------


class TestContracts:
    def test_clean_requires_isolation(self):
        with pytest.raises(AssertionError, match="noise_isolation"):
            _make_joint(noise_isolation=False)

    def test_isolation_requires_joint_space_time(self):
        with pytest.raises(AssertionError, match="joint_space_time"):
            _make_joint(attention_type="divided_space_time")

    def test_isolation_rejects_attn_drop(self):
        with pytest.raises(AssertionError, match="dropout"):
            _make_joint(attn_drop=0.1)

    def test_clean_must_trail_and_not_be_primary(self):
        with pytest.raises(AssertionError, match="primary"):
            _make_joint(
                outputs=[{"stream_idx": 0, "out_channels": 2, "clean": True}, {"stream_idx": 2, "out_channels": 2}]
            )

    def test_cross_rejects_clean(self):
        with pytest.raises(AssertionError):
            _make_joint(conditionals_attention="cross")

    def test_noise_stream_names_and_split_batch(self):
        model = _make_joint()
        assert model.noise_stream_names == ["xt"]
        assert model.n_noise_outputs == 1
        d = _inputs()
        batch = {
            "target": d["xt"],
            "mask": torch.ones(B, 1, 1, 8, 8, dtype=torch.bool, device=DEVICE),
            "terrain": d["terrain"],
            "hrrr": d["hrrr"],
            "analysis_sup_target": torch.randn(B, 2, 1, 4, 4, device=DEVICE),  # not a model input
        }
        targets, masks, _meta, cond = split_batch(batch, model)
        assert list(targets) == ["xt"] and set(cond) == {"terrain", "hrrr"}


# ---------------------------------------------------------------------------
# μ / r̃ algebra (const scales end-to-end, no stats.json)
# ---------------------------------------------------------------------------


class TestMeanAlgebra:
    VARS = ["u10", "v10"]
    AN = "const:u10=2,v10=2"  # Δ z-space (s_an = 2)
    R = "const:u10=4,v10=4"  # residual z-space (s_r = 4)
    BG = "const:u10=3,v10=3"  # background z-space (s_bg = 3)

    def test_mean_correct_and_residualize(self):
        torch.manual_seed(0)
        hrrr_z = torch.randn(B, 2, 1, 4, 4)
        delta = torch.randn(B, 2, 1, 4, 4)
        mu_phys, mu_z = mean_correct(delta, hrrr_z, variables=self.VARS, an_resid_name=self.AN, hrrr_name=self.BG)
        assert torch.allclose(mu_phys, 3 * hrrr_z + 2 * delta, atol=1e-5)
        assert torch.allclose(mu_z, mu_phys / 3, atol=1e-5)

        obs_phys = torch.randn(B, 2, 1, 8, 8)
        mask = torch.rand(B, 1, 1, 8, 8) > 0.7
        r = mean_residualize(obs_phys / 4, mask, mu_phys, variables=self.VARS, resid_name=self.R, mode="nearest")
        up = torch.nn.functional.interpolate(mu_phys.reshape(-1, 1, 4, 4), size=(8, 8), mode="nearest").reshape(
            B, 2, 1, 8, 8
        )
        expect = (obs_phys - up) / 4
        m = mask.expand_as(r)
        assert torch.allclose(r[m], expect[m], atol=1e-5)
        assert torch.all(r[~m] == 0), "off-station fill must be residual 0 (trust μ)"
        # round trip through the standard funnel: r̃ + U(μ) == obs at station cells
        back = residual_to_absolute(
            r, mu_z, mode="nearest", variables=self.VARS, resid_name=self.R, hrrr_name=self.BG, dim=1
        )
        assert torch.allclose(back[m], obs_phys[m], atol=1e-4)

    def test_mean_correct_lifts_coarse_delta_to_fine_hrrr(self):
        """mean_grid=fine: a COARSE Δ (e.g. the true an−fc reconstruction target)
        against a FINE upsample_hrrr conditioner — Δ is lifted with `mode` first."""
        hrrr_fine = torch.randn(B, 2, 1, 8, 8)
        delta_coarse = torch.randn(B, 2, 1, 4, 4)
        mu_phys, _ = mean_correct(
            delta_coarse, hrrr_fine, variables=self.VARS, an_resid_name=self.AN, hrrr_name=self.BG, mode="nearest"
        )
        up = torch.nn.functional.interpolate(delta_coarse.reshape(-1, 1, 4, 4), size=(8, 8), mode="nearest").reshape(
            B, 2, 1, 8, 8
        )
        assert torch.allclose(mu_phys, 3 * hrrr_fine + 2 * up, atol=1e-5)

    def test_zero_delta_reproduces_forecast_residual(self):
        """Δ̄=0 (zero-init head / baseline=forecast) ⇒ r̃ ≡ today's obs − U(fc) target."""
        hrrr_z = torch.randn(B, 2, 1, 4, 4)
        obs_phys = torch.randn(B, 2, 1, 8, 8)
        mask = torch.rand(B, 1, 1, 8, 8) > 0.5
        mu_phys, _ = mean_correct(0.0, hrrr_z, variables=self.VARS, an_resid_name=self.AN, hrrr_name=self.BG)
        assert torch.allclose(mu_phys, 3 * hrrr_z)
        r = mean_residualize(obs_phys / 4, mask, mu_phys, variables=self.VARS, resid_name=self.R, mode="nearest")
        up = torch.nn.functional.interpolate((3 * hrrr_z).reshape(-1, 1, 4, 4), size=(8, 8), mode="nearest").reshape(
            B, 2, 1, 8, 8
        )
        m = mask.expand_as(r)
        assert torch.allclose(r[m], ((obs_phys - up) / 4)[m], atol=1e-5)


# ---------------------------------------------------------------------------
# Sampling: harvest + reproducibility
# ---------------------------------------------------------------------------


class TestSampling:
    def test_euler_harvest_and_seed_invariance(self):
        model = _randomize(_make_joint())
        d = _inputs()
        conds = {"terrain": d["terrain"], "hrrr": d["hrrr"]}
        torch.manual_seed(0)
        h1: list[torch.Tensor] = []
        s1 = euler_sample(
            model, torch.randn(B, 2, 1, 8, 8, device=DEVICE), cond_streams=conds, nfe=4, progress=False, clean_out=h1
        )
        torch.manual_seed(0)
        h1b: list[torch.Tensor] = []
        s1b = euler_sample(
            model, torch.randn(B, 2, 1, 8, 8, device=DEVICE), cond_streams=conds, nfe=4, progress=False, clean_out=h1b
        )
        torch.manual_seed(7)
        h2: list[torch.Tensor] = []
        s2 = euler_sample(
            model, torch.randn(B, 2, 1, 8, 8, device=DEVICE), cond_streams=conds, nfe=4, progress=False, clean_out=h2
        )
        assert len(h1) == 1 and h1[0].shape == (B, 2, 1, 4, 4)
        assert torch.equal(s1, s1b), "same seed must reproduce the sample bit-exactly"
        assert not torch.allclose(s1, s2, atol=1e-5), "different seeds must vary the residual"
        assert torch.allclose(h1[0], h2[0], atol=1e-5), "the deterministic mean must be seed-independent"

    def test_mean_predict_matches_harvest(self):
        model = _randomize(_make_joint())
        d = _inputs()
        conds = {"terrain": d["terrain"], "hrrr": d["hrrr"]}
        h: list[torch.Tensor] = []
        euler_sample(model, d["xt"], cond_streams=conds, nfe=2, progress=False, clean_out=h)
        mp = mean_predict(model, torch.randn_like(d["xt"]), cond_streams=conds)
        assert torch.allclose(h[0], mp, atol=1e-5)


# ---------------------------------------------------------------------------
# Config surgery (_apply_joint_mean via the joint master)
# ---------------------------------------------------------------------------


class TestHeadBreakoutMetrics:
    def test_combine_derives_per_head_skills(self):
        """val_mean/val_fm: per-var skill vs the forecast AND analysis baselines
        (fuels consumed; only phys/mae stays public), a single cross-variable MEAN
        summary val_{mean,fm}/skill/{fc,an}, overall val/skill/{fc,an}, and
        diag/an_missing_frac as a fraction."""
        from vernier.train import _combine_val_metrics

        sums = {
            # val_mean: u10 mse 2 vs fc 4 (skill/fc .5); an-masked mse 2 vs an 8 (skill/an .75)
            "val_mean/u10/phys/mae": 3.0,
            "val_mean/u10/_mse": 4.0,
            "val_mean/u10/_mse_fc": 8.0,
            "val_mean/u10/_mse_ao": 2.0,
            "val_mean/u10/_mse_an": 8.0,
            # second var: skill/fc = 1 - 1/2 = .5, skill/an = 1 - 1/4 = .75
            "val_mean/v10/phys/mae": 1.0,
            "val_mean/v10/_mse": 1.0,
            "val_mean/v10/_mse_fc": 2.0,
            "val_mean/v10/_mse_ao": 1.0,
            "val_mean/v10/_mse_an": 4.0,
            # val_fm: skill/fc = 1 - 1/4 = .75, skill/an = 1 - 1/2 = .5
            "val_fm/u10/phys/mae": 1.0,
            "val_fm/u10/_mse": 1.0,
            "val_fm/u10/_mse_fc": 4.0,
            "val_fm/u10/_mse_ao": 1.0,
            "val_fm/u10/_mse_an": 2.0,
            "diag/an_missing_frac": 3.0,
            # overall dual skill: pooled val/mse vs the two baselines
            "val/mse": 1.0,
            "val/hrrr/mse": 2.0,
            "val/an_ref/mse": 4.0,
            "val/an_ref/u10/mse": 4.0,
            "val/u10/mse": 1.0,
            "val/hrrr/u10/mse": 2.0,
        }
        counts = {k: 1.0 for k in sums}
        counts["val_mean/u10/_mse"] = counts["val_mean/u10/_mse_fc"] = 2.0
        counts["val_mean/u10/_mse_ao"] = counts["val_mean/u10/_mse_an"] = 1.0
        counts["diag/an_missing_frac"] = 1000.0
        out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 1, False)
        assert out["val_mean/u10/phys/mae"] == 3.0  # mae stays public
        assert out["val_mean/u10/skill/fc"] == pytest.approx(0.5)
        assert out["val_mean/u10/skill/an"] == pytest.approx(0.75)
        assert out["val_fm/u10/skill/fc"] == pytest.approx(0.75)
        assert out["val_fm/u10/skill/an"] == pytest.approx(0.5)
        # cross-variable MEAN summaries (u10 .5 + v10 .5 → .5; an: .75/.75 → .75)
        assert out["val_mean/skill/fc"] == pytest.approx(0.5)
        assert out["val_mean/skill/an"] == pytest.approx(0.75)
        assert out["val_fm/skill/fc"] == pytest.approx(0.75)
        assert not any("_mse" in k for k in out), "fuels must be consumed"
        assert not any(k.endswith("/phys/mse") or k.endswith("/phys/bias") for k in out if k.startswith("val_"))
        assert out["diag/an_missing_frac"] == pytest.approx(0.003)
        # overall + per-var dual skills present; plain skills replaced; an_ref consumed
        assert out["val/skill/fc"] == pytest.approx(0.5)
        assert out["val/skill/an"] == pytest.approx(0.75)
        assert out["val/u10/skill/an"] == pytest.approx(0.75)
        assert "val/skill" not in out and not any(k.startswith("val/an_ref/") for k in out)


class TestSimsMuRebase:
    def test_rebase_algebra(self):
        """δ_sim = y_sim − U(μ̄): the rebased sims residual equals the direct
        computation, and non-sim channels are untouched."""
        from vernier.train import sims_mu_rebase

        torch.manual_seed(0)
        s_an, s_r = 2.0, 4.0
        spec = {
            "variables": ["t2m", "td", "u10", "v10"],
            "an_resid_name": "const:t2m=2,td=2,u10=2,v10=2",
            "resid_name": "const:t2m=4,td=4,u10=4,v10=4",
            "residual_mode": "nearest",
        }
        idx = (2, 3)  # u10, v10 channels
        y_sim = torch.randn(B, 2, 1, 8, 8)  # physical sims wind
        u_fc = torch.randn(B, 2, 1, 4, 4)  # physical forecast wind, coarse
        delta0 = torch.randn(B, 4, 1, 4, 4)  # Δ̄ in the an z-space (all 4 vars)
        up = lambda t: torch.nn.functional.interpolate(  # noqa: E731
            t.reshape(-1, 1, 4, 4), size=(8, 8), mode="nearest"
        ).reshape(B, 2, 1, 8, 8)
        r_sim = torch.zeros(B, 4, 1, 8, 8)
        r_sim[:, idx] = (y_sim - up(u_fc)) / s_r  # loader-shipped: fc-based, model z
        out = sims_mu_rebase(r_sim, delta0, idx, spec)
        mu_wind = u_fc + s_an * delta0[:, idx]  # μ̄ = fc + s_an·Δ̄ on the wind channels
        expect = (y_sim - up(mu_wind)) / s_r
        assert torch.allclose(out[:, idx], expect, atol=1e-5)
        assert torch.all(out[:, :2] == r_sim[:, :2]), "non-sim channels must be untouched"
        # Δ̄ = 0 ⇒ identity (baseline=forecast / zero-init continuity)
        out0 = sims_mu_rebase(r_sim, torch.zeros_like(delta0), idx, spec)
        assert torch.allclose(out0, r_sim, atol=1e-6)
        # texture_gain consistency: shipped r_sim carries g·(y−U(fc))/s (to_model_z),
        # so the rebase must yield g·(y−U(μ̄))/s — the correction scales by g too.
        g = 2.5
        out_g = sims_mu_rebase(g * r_sim, delta0, idx, spec, gain=g)
        assert torch.allclose(out_g[:, idx], g * expect, atol=1e-4)
