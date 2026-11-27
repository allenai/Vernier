"""Mask semantics, indexed reproducibility and recomputation/compile behavior."""

from dataclasses import replace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from vernier.models.member_dropout import DropoutConfig, MemberContext, MemberDropout, indexed_member_context


@pytest.mark.parametrize("policy", ["shared", "independent"])
@pytest.mark.parametrize("indexed", [False, True])
def test_masks_scaling_and_independence(policy, indexed):
    drop = MemberDropout(DropoutConfig(p=0.25, train=policy), site="layer0:xt")
    ctx = indexed_member_context([12, 41], 8, 3, "cpu") if indexed else MemberContext(3, 2)
    h = torch.ones(6, 100, 128, requires_grad=True)
    out = drop(h, ctx).reshape(3, 2, 100, 128)
    assert out.detach().unique().tolist() == pytest.approx([0, 1 / 0.75])
    assert out.mean().item() == pytest.approx(1, abs=0.025)
    assert not torch.equal(out[0, 0], out[0, 1])
    assert torch.equal(out[0], out[1]) == (policy == "shared")
    out.sum().backward()
    torch.testing.assert_close(h.grad, out.detach().flatten(0, 1), rtol=0, atol=0)
    assert not list(drop.parameters()) and not drop.state_dict()


@pytest.mark.parametrize("policy", ["shared", "independent"])
def test_indexed_masks_invariant_to_batch_rank_member_chunks_and_dtype(policy):
    drop = MemberDropout(DropoutConfig(p=0.3, eval=policy), site="block3:xt").eval()
    h = torch.ones(12, 9, 32)
    rng = torch.get_rng_state().clone()
    ctx = indexed_member_context([2, 9, 5], 13, 4, "cpu")
    full = drop(h, ctx).reshape(4, 3, 9, 32)
    for sample in range(3):
        solo = indexed_member_context([[2, 9, 5][sample]], 13, 4, "cpu")
        torch.testing.assert_close(drop(h[:4], solo), full[:, sample], rtol=0, atol=0)
    permutation = indexed_member_context([5, 2, 9], 13, 4, "cpu")
    torch.testing.assert_close(drop(h, permutation).reshape_as(full), full[:, [2, 0, 1]], rtol=0, atol=0)
    for member in range(4):
        chunk = indexed_member_context([2, 9, 5], 13, 1, "cpu", member_offset=member)
        torch.testing.assert_close(drop(h[:3], chunk), full[member], rtol=0, atol=0)
    assert torch.equal(drop(h.bfloat16(), ctx) != 0, full.flatten(0, 1) != 0)
    assert not torch.equal(drop(h, indexed_member_context([2, 9, 5], 13, 4, "cpu", draw=1)), full.flatten(0, 1))
    other = MemberDropout(drop.config, site="block4:xt").eval()
    assert not torch.equal(other(h, ctx), full.flatten(0, 1))
    assert torch.equal(rng, torch.get_rng_state())


def test_policy_override_eval_off_and_zero_rate_consume_no_rng():
    drop = MemberDropout(DropoutConfig(p=0.5))
    h = torch.randn(2, 8, 16)
    assert not torch.equal(drop(h), drop(h))
    rng = torch.get_rng_state().clone()
    assert drop(h, MemberContext(1, 2, policy="off")) is h
    drop.eval()
    assert drop(h) is h
    zero = MemberDropout(DropoutConfig(p=0, train="shared", eval="independent"))
    assert zero(h) is h
    assert torch.equal(rng, torch.get_rng_state())
    assert not torch.equal(drop(h, MemberContext(1, 2, policy="independent")), h)


@pytest.mark.parametrize("indexed", [False, True])
def test_checkpoint_recomputation_replays_masks_and_gradients(indexed):
    drop = MemberDropout(DropoutConfig(p=0.3, train="shared"))
    ctx = indexed_member_context([2, 3], 1, 3, "cpu") if indexed else MemberContext(3, 2)
    h = torch.randn(6, 7, 8, requires_grad=True)
    rng = torch.get_rng_state()
    direct = drop(h, ctx).square().sum()
    (expected,) = torch.autograd.grad(direct, h)
    torch.set_rng_state(rng)
    recomputed = checkpoint(lambda x: drop(x, ctx).square().sum(), h, use_reentrant=False)
    (actual,) = torch.autograd.grad(recomputed, h)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_indexed_dropout_compiles_without_graph_breaks():
    drop = MemberDropout(DropoutConfig(p=0.25, eval="independent"), site="block1").eval()
    ctx = indexed_member_context([2, 3], 1, 2, "cpu")
    compiled = torch.compile(drop, backend="aot_eager", fullgraph=True)
    h = torch.randn(4, 7, 8, requires_grad=True)
    actual = compiled(h, ctx)
    expected = drop(h, ctx)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), h)[0], torch.autograd.grad(expected.sum(), h)[0])
    assert drop(h, replace(ctx, policy="off")) is h


@pytest.mark.parametrize(
    "cfg",
    [
        {"p": 1},
        {"p": -0.1},
        {"p": float("nan")},
        {"eval": "yes"},
        {"source": "both"},
        {"blocks": "last"},
        {"streams": "xt"},
    ],
)
def test_invalid_settings_fail(cfg):
    with pytest.raises(ValueError):
        DropoutConfig.parse(cfg)
