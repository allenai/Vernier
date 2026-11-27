"""Latency probe for the directed (noise-isolation) mask: compiled flex_attention
+ BlockMask vs SDPA with a dense additive mask vs unmasked SDPA (the flash
ceiling). NOT part of the default suite (`benchmark` marker) — run manually on
the H100/B200 box:

    uv run pytest tests/test_attn_latency.py -m benchmark -s

Geometries mirror the joint master's packed token sequences (streams
xt/terrain/hrrr): S16@240 T=1 → 225+225+64 = 514 tokens; the larger cases probe
where flash-vs-mem-efficient separation actually bites.
"""

from __future__ import annotations

from typing import cast

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

pytestmark = pytest.mark.benchmark

# name -> (noisy_tokens, clean_tokens, dim_head, heads, batch)
CASES = {
    "S16@240_T1": (225, 225 + 64, 64, 6, 400),
    "S8@240_T1": (900, 900 + 64, 64, 6, 400),
    "S8@240_T6": (1800, 1800 + 128, 64, 6, 64),
    "big_8k": (4096, 4096, 64, 8, 16),
}


def _time_ms(fn, iters=50, warmup=10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


@pytest.mark.benchmark
def test_directed_mask_attention_latency():
    if not torch.cuda.is_available():
        pytest.skip("latency probe needs a GPU (H100/B200)")
    dev = torch.device("cuda")
    flex_c = torch.compile(flex_attention, dynamic=False)
    print(f"\n{'case':<12} {'N':>6} | {'flash (no mask)':>16} {'sdpa+dense':>12} {'flex+block':>12} | flex/sdpa")
    for name, (n_noisy, n_clean, dh, heads, b) in CASES.items():
        n = n_noisy + n_clean
        q, k, v = (torch.randn(b, heads, n, dh, device=dev, dtype=torch.bfloat16) for _ in range(3))
        flags = torch.cat([torch.ones(n_noisy), torch.zeros(n_clean)]).bool().to(dev)
        keep = flags[:, None] | ~flags[None, :]
        dense = torch.zeros(1, 1, n, n, device=dev, dtype=q.dtype).masked_fill(~keep, float("-inf"))
        bm = create_block_mask(lambda _b, _h, qi, ki: flags[qi] | ~flags[ki], None, None, n, n, device=str(dev))
        t_flash = _time_ms(lambda: F.scaled_dot_product_attention(q, k, v))
        t_dense = _time_ms(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=dense))
        t_flex = _time_ms(lambda: flex_c(q, k, v, block_mask=bm))
        print(f"{name:<12} {n:>6} | {t_flash:>13.3f}ms {t_dense:>10.3f}ms {t_flex:>10.3f}ms | {t_flex / t_dense:.2f}x")
        # parity while we're here (bf16 tolerance)
        out_d = F.scaled_dot_product_attention(q, k, v, attn_mask=dense)
        out_f = cast(torch.Tensor, flex_c(q, k, v, block_mask=bm))  # no return_aux -> Tensor
        assert torch.allclose(out_d.float(), out_f.float(), atol=2e-2)
