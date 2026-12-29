"""Unit tests for FastDEdit Triton & FP8 fused kernels (single-batch & multi-batch).

Run with:
    pytest -q dedit/fast_infer/test_fast_infer.py
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import pytest
except ImportError:  # Allow standalone execution without pytest installed

    class _DummyMark:
        def skipif(self, *a, **kw):
            return lambda f: f

        def parametrize(self, *a, **kw):
            return lambda f: f

    class _DummyPytest:
        mark = _DummyMark()

    pytest = _DummyPytest()  # type: ignore
import sgl_kernel
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from batched_kernels import (  # noqa: E402
    batched_flash_gqa_attn,
    batched_qk_norm_rope_scatter_edit,
    batched_qk_norm_rope_scatter_pass1,
)
from kernels import (  # noqa: E402
    FastLinear,
    fast_argmax_2d,
    flash_gqa_attn,
    fused_add_rmsnorm_fp8_quant,
    fused_rmsnorm_fp8_quant,
    fused_silu_mul_fp8_quant,
    precompute_cos_sin,
    qk_norm_rope_scatter_edit,
    qk_norm_rope_scatter_pass1,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(
        torch.bfloat16
    ) * w


def _ref_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    c = cos[pos].unsqueeze(1)
    s = sin[pos].unsqueeze(1)
    x1, x2 = x[..., :d2].float(), x[..., d2:].float()
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(torch.bfloat16)


def test_qk_norm_rope_scatter_pass1_and_edit():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    W, HQ, HKV, D = 32, 32, 8, 128
    max_len = 1024
    cos, sin = precompute_cos_sin(max_len, D, 1_000_000.0, dev)

    old_start, ctx_len = 200, 11
    start = old_start + ctx_len
    meta = torch.tensor([old_start, ctx_len, start], dtype=torch.int32, device=dev)

    qkv_noise = torch.randn(W, (HQ + 2 * HKV) * D, dtype=torch.bfloat16, device=dev)
    kv_ctx = torch.randn(W, 2 * HKV * D, dtype=torch.bfloat16, device=dev)
    qw = torch.randn(D, dtype=torch.bfloat16, device=dev)
    kw = torch.randn(D, dtype=torch.bfloat16, device=dev)
    q_out = torch.empty(W, HQ, D, dtype=torch.bfloat16, device=dev)
    k_cache = torch.zeros(max_len, HKV, D, dtype=torch.bfloat16, device=dev)
    v_cache = torch.zeros(max_len, HKV, D, dtype=torch.bfloat16, device=dev)

    qk_norm_rope_scatter_pass1(
        qkv_noise,
        kv_ctx,
        qw,
        kw,
        cos,
        sin,
        q_out,
        k_cache,
        v_cache,
        meta,
        1e-6,
        HQ,
        HKV,
        D,
    )

    q_ref = _ref_rope(
        _ref_rmsnorm(qkv_noise[:, : HQ * D].view(W, HQ, D), qw),
        cos,
        sin,
        torch.arange(start, start + W, device=dev),
    )
    kc_ref = _ref_rope(
        _ref_rmsnorm(kv_ctx[:ctx_len, : HKV * D].view(ctx_len, HKV, D), kw),
        cos,
        sin,
        torch.arange(old_start, start, device=dev),
    )
    assert (q_out - q_ref).abs().max().item() <= 0.125
    assert (k_cache[old_start:start] - kc_ref).abs().max().item() <= 0.125
    assert (
        v_cache[old_start:start] - kv_ctx[:ctx_len, HKV * D :].view(ctx_len, HKV, D)
    ).abs().max().item() == 0.0

    # Edit pass must NOT overwrite context slots [old_start:start]
    qkv_noise2 = torch.randn_like(qkv_noise)
    qk_norm_rope_scatter_edit(
        qkv_noise2, qw, kw, cos, sin, q_out, k_cache, v_cache, meta, 1e-6, HQ, HKV, D
    )
    assert (k_cache[old_start:start] - kc_ref).abs().max().item() <= 0.125


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("start", [0, 37, 500])
def test_flash_gqa_attn(is_causal: bool, start: int):
    torch.manual_seed(1)
    dev = torch.device("cuda")
    W, HQ, HKV, D = 32, 32, 8, 128
    G = HQ // HKV
    max_len = 1024
    kv_len = start + W
    q = torch.randn(W, HQ, D, dtype=torch.bfloat16, device=dev)
    k_cache = torch.randn(max_len, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    v_cache = torch.randn(max_len, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    meta = torch.tensor([0, 0, start], dtype=torch.int32, device=dev)
    mid_o = torch.empty(HKV, 16, W * G, D, dtype=torch.float32, device=dev)
    mid_lse = torch.empty(HKV, 16, W * G, dtype=torch.float32, device=dev)
    out = torch.empty(W, HQ, D, dtype=torch.bfloat16, device=dev)

    flash_gqa_attn(
        q,
        k_cache,
        v_cache,
        meta,
        mid_o,
        mid_lse,
        out,
        is_causal=is_causal,
        num_splits=16,
    )

    q_s = q.transpose(0, 1).unsqueeze(0)
    k_s = k_cache[:kv_len].transpose(0, 1).unsqueeze(0).repeat_interleave(G, dim=1)
    v_s = v_cache[:kv_len].transpose(0, 1).unsqueeze(0).repeat_interleave(G, dim=1)
    if is_causal:
        cmask = (
            torch.arange(kv_len, device=dev)[None, :]
            <= torch.arange(start, start + W, device=dev)[:, None]
        )
        ref = (
            F.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=cmask)
            .squeeze(0)
            .transpose(0, 1)
        )
    else:
        ref = (
            F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=False)
            .squeeze(0)
            .transpose(0, 1)
        )
    assert (out - ref).abs().max().item() < 5e-3


def test_batched_heterogeneous_gqa_attn():
    torch.manual_seed(2)
    dev = torch.device("cuda")
    B, W, HQ, HKV, D = 4, 32, 32, 8, 128
    G = HQ // HKV
    max_len = 512
    starts = [12, 95, 240, 380]
    meta = torch.tensor([[0, 0, s] for s in starts], dtype=torch.int32, device=dev)

    q = torch.randn(B, W, HQ, D, dtype=torch.bfloat16, device=dev)
    k_cache = torch.randn(B, max_len, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    v_cache = torch.randn(B, max_len, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    mid_o = torch.empty(B, HKV, 4, W * G, D, dtype=torch.float32, device=dev)
    mid_lse = torch.empty(B, HKV, 4, W * G, dtype=torch.float32, device=dev)
    out = torch.empty(B, W, HQ, D, dtype=torch.bfloat16, device=dev)

    batched_flash_gqa_attn(
        q, k_cache, v_cache, meta, mid_o, mid_lse, out, is_causal=False, num_splits=4
    )
    for b, s in enumerate(starts):
        kv_len = s + W
        q_s = q[b].transpose(0, 1).unsqueeze(0)
        k_s = (
            k_cache[b, :kv_len].transpose(0, 1).unsqueeze(0).repeat_interleave(G, dim=1)
        )
        v_s = (
            v_cache[b, :kv_len].transpose(0, 1).unsqueeze(0).repeat_interleave(G, dim=1)
        )
        ref = (
            F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=False)
            .squeeze(0)
            .transpose(0, 1)
        )
        assert (out[b] - ref).abs().max().item() < 5e-3


def test_fused_fp8_quant_and_split_argmax():
    torch.manual_seed(3)
    dev = torch.device("cuda")
    x = torch.randn(32, 2560, dtype=torch.bfloat16, device=dev)
    r = torch.randn(32, 2560, dtype=torch.bfloat16, device=dev)
    w = torch.randn(2560, dtype=torch.bfloat16, device=dev)
    oq = torch.empty(32, 2560, dtype=torch.float8_e4m3fn, device=dev)
    os_ = torch.empty(32, 1, dtype=torch.float32, device=dev)

    xc, rc = x.clone(), r.clone()
    sgl_kernel.fused_add_rmsnorm(xc, rc, w, 1e-6)
    rc2 = r.clone()
    fused_add_rmsnorm_fp8_quant(x, rc2, w, oq, os_, 1e-6)
    assert (rc - rc2).abs().max().item() == 0.0
    assert ((oq.float() * os_ - xc.float()).norm() / xc.float().norm()).item() < 0.05

    gu = torch.randn(32, 19456, dtype=torch.bfloat16, device=dev)
    act_ref = sgl_kernel.silu_and_mul(gu)
    mq = torch.empty(32, 9728, dtype=torch.float8_e4m3fn, device=dev)
    ms = torch.empty(32, 1, dtype=torch.float32, device=dev)
    fused_silu_mul_fp8_quant(gu, mq, ms)
    assert (
        (mq.float() * ms - act_ref.float()).norm() / act_ref.float().norm()
    ).item() < 0.05

    logits = torch.randn(31, 151936, dtype=torch.bfloat16, device=dev)
    pv = torch.empty(31, 8, dtype=torch.float32, device=dev)
    pi = torch.empty(31, 8, dtype=torch.int32, device=dev)
    out = torch.empty(31, dtype=torch.long, device=dev)
    fast_argmax_2d(logits, pv, pi, out, 8)
    ref = logits.argmax(dim=-1).long()
    assert torch.equal(out, ref)


if __name__ == "__main__":
    test_qk_norm_rope_scatter_pass1_and_edit()
    for _causal in (False, True):
        for _start in (0, 37, 500):
            test_flash_gqa_attn(_causal, _start)
    test_batched_heterogeneous_gqa_attn()
    test_fused_fp8_quant_and_split_argmax()
    print("ALL FAST_INFER KERNEL TESTS PASSED!", flush=True)
