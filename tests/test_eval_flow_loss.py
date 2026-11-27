"""Exercise the held-out MSE call site with FGN's retained ensemble axis."""

import pytest
import torch

import vernier.train as train
from vernier.metrics import masked_mse_channel_sums


@pytest.mark.parametrize("members", [None, 1, 4])
@pytest.mark.parametrize("weights", [None, [1.0, 1.0], [2.0, 0.5]])
@pytest.mark.parametrize("mask_kind", ["channel", "broadcast", "none", "empty"])
def test_flow_mse_pools_memberwise_with_channel_weights(monkeypatch, members, weights, mask_kind):
    # B=40 != C=2 reproduces the production validation failure. Include a
    # partial final batch to check numerator/count pooling (also used by DDP).
    generator = torch.Generator().manual_seed(12)
    batches = []
    expected_num, expected_count = 0.0, 0.0
    w = None if weights is None else torch.tensor(weights)
    for batch_size in (40, 3):
        target = torch.randn(batch_size, 2, 1, 2, 3, generator=generator)
        prediction = torch.randn((members or 1), *target.shape, generator=generator)
        mask = torch.rand(target.shape, generator=generator) > 0.4
        if mask_kind == "broadcast":
            mask = mask[:, :1]
        elif mask_kind == "empty":
            mask[:] = False
        for p in prediction:
            num, count = masked_mse_channel_sums(p, target, None if mask_kind == "none" else mask, w)
            expected_num += float(num.sum()) * 3.0  # stream weight, applied once
            expected_count += float(count.sum())
        batches.append(
            {"target": target, "prediction": prediction if members is not None else prediction[0], "mask": mask}
        )

    monkeypatch.setattr(
        train,
        "split_batch",
        lambda b, model: (
            {"xt": b["target"]},
            {"xt": None if mask_kind == "none" else b["mask"]},
            {},
            {},
        ),
    )
    monkeypatch.setattr(
        train,
        "predict_phys_head",
        lambda model, targets, meta, cond, batch, spec, *, z=None, dropout_context=None, pyramid_context=None: {
            "final_z": batch["prediction"]
        },
    )
    model = torch.nn.Identity()
    actual, pooled_count, stats = train.eval_flow_loss(
        model,
        batches,
        None,
        torch.device("cpu"),
        regression=True,
        ph_spec={"objective": "regression"},
        chan_w={"xt": w},
        loss_mult={"xt": 3.0},
    )
    assert actual == pytest.approx(expected_num / max(expected_count, 1), rel=1e-6)
    assert pooled_count == expected_count
    assert stats["xt"] == pytest.approx((expected_num, expected_count), rel=1e-6)
    assert model.training


@pytest.mark.parametrize("regression", [False, True])
def test_non_physics_fm_and_regression_diagnostics_unchanged(monkeypatch, regression):
    target = torch.zeros(40, 2, 1, 2, 3)
    prediction = torch.ones_like(target)
    monkeypatch.setattr(train, "split_batch", lambda b, model: ({"xt": b["target"]}, {"xt": None}, {}, {}))
    monkeypatch.setattr(train, "forward_noised", lambda *args: [prediction])
    monkeypatch.setattr(train, "joint_flow", lambda matcher, x0, targets, t: (t, targets, targets))
    actual, count, _ = train.eval_flow_loss(
        torch.nn.Identity(),
        [{"target": target}],
        None,
        torch.device("cpu"),
        regression=regression,
        chan_w={"xt": torch.tensor([2.0, 0.5])},
    )
    assert actual == 1.25 and count == target.numel()
