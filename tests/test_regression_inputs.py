"""objective=regression xt recipe (vernier/sample.py:regression_inputs).

All-zero xt deadlocks MSEncoder (adaLN-Zero gates x zero-init head x sample-
independent PE-only tokens -> no gradient can open the conditioning path); the
primary stream must carry the upsampled `hrrr` background instead. These tests
pin the helper's contract and the gradient-level characterization of the bug.
"""

import torch
import torch.nn.functional as F

from vernier.models.ms_encoder import MSEncoder, InputConfig
from vernier.sample import regress_predict, regression_inputs

B = 4


def _model(**kw):
    torch.manual_seed(0)
    return MSEncoder(
        inputs={
            "noise": InputConfig([2, 1, 8, 8], [1, 1, 1]),
            "hrrr": InputConfig([2, 1, 4, 4], [1, 2, 2]),
        },
        nodes={
            "patchify_0": {"type": "patchify", "inputs": ["noise"], "dim": 32, "patch": [1, 2, 2]},
            "patchify_1": {"type": "patchify", "inputs": ["hrrr"], "dim": 32, "patch": [1, 1, 1]},
        },
        streams=["patchify_0", "patchify_1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        num_blocks=1,
        num_heads=4,
        **kw,
    )


def _like():
    return {"x": torch.randn(B, 2, 1, 8, 8), "aux": torch.randn(B, 1, 1, 8, 8)}


class TestRegressionInputs:
    def test_primary_gets_upsampled_background_rest_zero(self):
        like = _like()
        bg = torch.randn(B, 2, 1, 4, 4)
        xts = regression_inputs({"hrrr": bg, "terrain": torch.randn(B, 3, 1, 8, 8)}, like)
        want = F.interpolate(bg[:, :, 0], size=(8, 8), mode="bicubic", align_corners=False).unsqueeze(2)
        assert torch.allclose(xts["x"], want)
        assert xts["aux"].abs().max() == 0
        assert xts["x"].dtype == like["x"].dtype

    def test_same_resolution_passthrough(self):
        like = {"x": torch.randn(B, 2, 1, 8, 8)}
        bg = torch.randn(B, 2, 1, 8, 8)
        assert torch.equal(regression_inputs({"hrrr": bg}, like)["x"], bg)

    def test_fallback_zeros_when_no_matching_hrrr(self):
        like = {"x": torch.randn(B, 2, 1, 8, 8)}
        for cond in (None, {}, {"hrrr": torch.randn(B, 3, 1, 4, 4)}):  # absent / channel mismatch
            assert regression_inputs(cond, like)["x"].abs().max() == 0

    def test_zero_xt_head_grad_is_cond_blind_background_is_not(self):
        """The deadlock: under zeros-xt the ONLY nonzero init grad is the head's,
        and it is IDENTICAL for different conditioning (PE-only tokens) — the
        model cannot start learning from cond. Under the background recipe the
        head grad is cond-dependent (the DiT bootstrap can fire)."""
        target = torch.randn(B, 2, 1, 8, 8)
        conds = [torch.randn(B, 2, 1, 4, 4) for _ in range(2)]

        def head_grad(xt_from_cond: bool, cond):
            model = _model()  # zero_init_output=True default, fresh identical init
            xt = regression_inputs({"hrrr": cond}, {"x": target})["x"] if xt_from_cond else torch.zeros_like(target)
            model.zero_grad()
            (model(xt, torch.zeros(B), hrrr=cond) - target).abs().mean().backward()
            head = torch.cat([p.grad.flatten() for n, p in model.named_parameters() if "unpatchify" in n])
            rest = max(
                (
                    p.grad.abs().max().item()
                    for n, p in model.named_parameters()
                    if "unpatchify" not in n and p.grad is not None
                ),
                default=0.0,
            )
            return head, rest

        g0a, rest = head_grad(False, conds[0])
        g0b, _ = head_grad(False, conds[1])
        assert rest == 0.0  # everything upstream of the zero head: exactly no gradient
        assert torch.equal(g0a, g0b)  # cond-blind

        g1a, _ = head_grad(True, conds[0])
        g1b, _ = head_grad(True, conds[1])
        assert not torch.allclose(g1a, g1b)  # cond-dependent

    def test_regress_predict_feeds_background(self):
        model = _model(zero_init_output=False).eval()  # nonzero head so inputs matter
        x0 = torch.randn(B, 2, 1, 8, 8)
        bg = torch.randn(B, 2, 1, 4, 4)
        got = regress_predict(model, x0, cond_streams={"hrrr": bg})
        assert isinstance(got, torch.Tensor)  # tensor x0 -> tensor out (narrows the dict overload)
        with torch.no_grad():
            want = model(regression_inputs({"hrrr": bg}, {"x": x0})["x"], torch.zeros(B), hrrr=bg)
        assert torch.allclose(got, want)
        with torch.no_grad():
            zero_fed = model(torch.zeros_like(x0), torch.zeros(B), hrrr=bg)
        assert not torch.allclose(got, zero_fed)  # it is NOT the old zeros recipe


def test_multi_hour_hrrr_window_is_cut_to_the_reference_frame():
    """A T-frame hrrr conditioner feeding a single-frame product (forecast_corrector.window_hours >
    target_hours) is cut to the product's frames at ref_frame — the xt input is the LAST (longest-lead)
    frame's background by default, not an all-zero fallback. (Physics-head recipes overwrite the xt slot
    with the physics mean afterwards — predict_phys_head — so this matters for plain regression.)"""
    B, T = 2, 5
    bg = torch.arange(T, dtype=torch.float32).view(1, 1, T, 1, 1).expand(B, 2, T, 8, 8).clone()
    like = {"x": torch.zeros(B, 2, 1, 8, 8)}
    assert torch.equal(regression_inputs({"hrrr": bg}, like)["x"], bg[:, :, -1:])
    assert torch.equal(regression_inputs({"hrrr": bg}, like, "first")["x"], bg[:, :, :1])
    assert torch.equal(regression_inputs({"hrrr": bg}, like, "centre")["x"], bg[:, :, 2:3])
    # a 2-frame product takes the two frames ending at the reference
    like2 = {"x": torch.zeros(B, 2, 2, 8, 8)}
    assert torch.equal(regression_inputs({"hrrr": bg}, like2, "last")["x"], bg[:, :, -2:])
