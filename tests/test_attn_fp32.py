"""`attn_fp32` must take effect inside an enclosing autocast region (it was a silent no-op: SDPA /
flex_attention re-cast the upcast q/k/v to the autocast dtype)."""

import torch

from vernier.models.ms_encoder import sdpa


def _qkv(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, 2, 64, 16, generator=g) for _ in range(3)]


def test_sdpa_fp32_matches_plain_fp32_under_autocast_and_differs_from_bf16():
    q, k, v = _qkv()
    reference = sdpa(q, k, v, fp32=False)  # no autocast: plain fp32
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        q16, k16, v16 = (t.to(torch.bfloat16) for t in (q, k, v))  # what a Linear emits under autocast
        fp32_out = sdpa(q16, k16, v16, fp32=True)
        bf16_out = sdpa(q16, k16, v16, fp32=False)
    assert fp32_out.dtype == torch.bfloat16 and bf16_out.dtype == torch.bfloat16  # returned in the input dtype
    # fp32 attention on the (bf16-rounded) inputs, rounded once at the end, is closer to the plain fp32 reference
    # than the bf16 computation, and the two paths are not the same computation.
    err_fp32 = (fp32_out.float() - reference).abs().max().item()
    err_bf16 = (bf16_out.float() - reference).abs().max().item()
    assert not torch.equal(fp32_out, bf16_out)
    assert err_fp32 <= err_bf16
