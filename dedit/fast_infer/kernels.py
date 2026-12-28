"""Fused Triton + sgl_kernel operators for single-graph DEdit inference.

All decode kernels are 100% CUDA-Graph-compatible and read dynamic sequence and
context lengths directly from a 3-element int32 GPU metadata tensor:
    meta = [old_start, ctx_len, start]
where start == old_start + ctx_len and total kv_len == start + W.
"""

from __future__ import annotations

import math
from typing import Optional

import sgl_kernel
import torch
import triton
import triton.language as tl


def precompute_cos_sin(
    max_len: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute half-dim NeoX RoPE cos/sin tables of shape [max_len, head_dim // 2] in fp32."""
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    t = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().contiguous(), freqs.sin().contiguous()


# ---------------------------------------------------------------------------
# Kernel 1: Fused QK-RMSNorm + RoPE + KV-Cache Scatter (Pass 1, grid = W x (HQ + 2*HKV))
# ---------------------------------------------------------------------------

@triton.jit
def _qk_norm_rope_scatter_pass1_kernel(
    qkv_noise_ptr,    # [W, (Hq + 2*Hkv) * D] bf16
    kv_ctx_ptr,       # [W_ctx_buf, 2 * Hkv * D] bf16
    q_norm_w_ptr,     # [D] bf16
    k_norm_w_ptr,     # [D] bf16
    cos_ptr,          # [max_len, D // 2] fp32
    sin_ptr,          # [max_len, D // 2] fp32
    q_out_ptr,        # [W, Hq, D] bf16
    k_cache_ptr,      # [max_len, Hkv, D] bf16
    v_cache_ptr,      # [max_len, Hkv, D] bf16
    meta_ptr,         # [3] int32: [old_start, ctx_len, start]
    eps: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    tok = tl.program_id(0)
    head_id = tl.program_id(1)
    offs_h = tl.arange(0, HALF_D)

    if head_id < HQ:
        start = tl.load(meta_ptr + 2)
        pos = start + tok
        cos = tl.load(cos_ptr + pos * HALF_D + offs_h)
        sin = tl.load(sin_ptr + pos * HALF_D + offs_h)
        qw1 = tl.load(q_norm_w_ptr + offs_h).to(tl.float32)
        qw2 = tl.load(q_norm_w_ptr + HALF_D + offs_h).to(tl.float32)
        base = tok * (HQ + 2 * HKV) * D + head_id * D
        x1 = tl.load(qkv_noise_ptr + base + offs_h).to(tl.float32)
        x2 = tl.load(qkv_noise_ptr + base + HALF_D + offs_h).to(tl.float32)
        var = (tl.sum(x1 * x1) + tl.sum(x2 * x2)) / D
        inv_rms = tl.math.rsqrt(var + eps)
        y1 = (x1 * inv_rms).to(tl.bfloat16).to(tl.float32) * qw1
        y2 = (x2 * inv_rms).to(tl.bfloat16).to(tl.float32) * qw2
        r1 = y1 * cos - y2 * sin
        r2 = y2 * cos + y1 * sin
        out_base = (tok * HQ + head_id) * D
        tl.store(q_out_ptr + out_base + offs_h, r1.to(tl.bfloat16))
        tl.store(q_out_ptr + out_base + HALF_D + offs_h, r2.to(tl.bfloat16))
    elif head_id < HQ + HKV:
        h_kv = head_id - HQ
        start = tl.load(meta_ptr + 2)
        pos = start + tok
        cos = tl.load(cos_ptr + pos * HALF_D + offs_h)
        sin = tl.load(sin_ptr + pos * HALF_D + offs_h)
        kw1 = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
        kw2 = tl.load(k_norm_w_ptr + HALF_D + offs_h).to(tl.float32)
        row_base = tok * (HQ + 2 * HKV) * D
        k_base = row_base + (HQ + h_kv) * D
        v_base = row_base + (HQ + HKV + h_kv) * D
        x1 = tl.load(qkv_noise_ptr + k_base + offs_h).to(tl.float32)
        x2 = tl.load(qkv_noise_ptr + k_base + HALF_D + offs_h).to(tl.float32)
        var = (tl.sum(x1 * x1) + tl.sum(x2 * x2)) / D
        inv_rms = tl.math.rsqrt(var + eps)
        y1 = (x1 * inv_rms).to(tl.bfloat16).to(tl.float32) * kw1
        y2 = (x2 * inv_rms).to(tl.bfloat16).to(tl.float32) * kw2
        r1 = y1 * cos - y2 * sin
        r2 = y2 * cos + y1 * sin
        c_base = (pos * HKV + h_kv) * D
        tl.store(k_cache_ptr + c_base + offs_h, r1.to(tl.bfloat16))
        tl.store(k_cache_ptr + c_base + HALF_D + offs_h, r2.to(tl.bfloat16))
        offs_d = tl.arange(0, D)
        v_val = tl.load(qkv_noise_ptr + v_base + offs_d)
        tl.store(v_cache_ptr + c_base + offs_d, v_val)
    else:
        ctx_len = tl.load(meta_ptr + 1)
        if tok >= ctx_len:
            return
        h_kv = head_id - (HQ + HKV)
        old_start = tl.load(meta_ptr + 0)
        pos = old_start + tok
        cos = tl.load(cos_ptr + pos * HALF_D + offs_h)
        sin = tl.load(sin_ptr + pos * HALF_D + offs_h)
        kw1 = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
        kw2 = tl.load(k_norm_w_ptr + HALF_D + offs_h).to(tl.float32)
        row_base = tok * (2 * HKV * D)
        k_base = row_base + h_kv * D
        v_base = row_base + (HKV + h_kv) * D
        x1 = tl.load(kv_ctx_ptr + k_base + offs_h).to(tl.float32)
        x2 = tl.load(kv_ctx_ptr + k_base + HALF_D + offs_h).to(tl.float32)
        var = (tl.sum(x1 * x1) + tl.sum(x2 * x2)) / D
        inv_rms = tl.math.rsqrt(var + eps)
        y1 = (x1 * inv_rms).to(tl.bfloat16).to(tl.float32) * kw1
        y2 = (x2 * inv_rms).to(tl.bfloat16).to(tl.float32) * kw2
        r1 = y1 * cos - y2 * sin
        r2 = y2 * cos + y1 * sin
        c_base = (pos * HKV + h_kv) * D
        tl.store(k_cache_ptr + c_base + offs_h, r1.to(tl.bfloat16))
        tl.store(k_cache_ptr + c_base + HALF_D + offs_h, r2.to(tl.bfloat16))
        offs_d = tl.arange(0, D)
        v_val = tl.load(kv_ctx_ptr + v_base + offs_d)
        tl.store(v_cache_ptr + c_base + offs_d, v_val)


# ---------------------------------------------------------------------------
# Kernel 2: Fused QK-RMSNorm + RoPE + KV-Cache Scatter (Edit Pass / Target Verify)
# ---------------------------------------------------------------------------

@triton.jit
def _qk_norm_rope_scatter_edit_kernel(
    qkv_noise_ptr,    # [W, (Hq + 2*Hkv) * D] bf16
    q_norm_w_ptr,     # [D] bf16
    k_norm_w_ptr,     # [D] bf16
    cos_ptr,          # [max_len, D // 2] fp32
    sin_ptr,          # [max_len, D // 2] fp32
    q_out_ptr,        # [W, Hq, D] bf16
    k_cache_ptr,      # [max_len, Hkv, D] bf16
    v_cache_ptr,      # [max_len, Hkv, D] bf16
    meta_ptr,         # [3] int32: [old_start, ctx_len, start]
    eps: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    tok = tl.program_id(0)
    head_id = tl.program_id(1)

    start = tl.load(meta_ptr + 2)
    pos = start + tok
    offs_h = tl.arange(0, HALF_D)
    cos = tl.load(cos_ptr + pos * HALF_D + offs_h)
    sin = tl.load(sin_ptr + pos * HALF_D + offs_h)

    row_base = tok * (HQ + 2 * HKV) * D

    if head_id < HQ:
        qw1 = tl.load(q_norm_w_ptr + offs_h).to(tl.float32)
        qw2 = tl.load(q_norm_w_ptr + HALF_D + offs_h).to(tl.float32)
        base = row_base + head_id * D
        x1 = tl.load(qkv_noise_ptr + base + offs_h).to(tl.float32)
        x2 = tl.load(qkv_noise_ptr + base + HALF_D + offs_h).to(tl.float32)
        var = (tl.sum(x1 * x1) + tl.sum(x2 * x2)) / D
        inv_rms = tl.math.rsqrt(var + eps)
        y1 = (x1 * inv_rms).to(tl.bfloat16).to(tl.float32) * qw1
        y2 = (x2 * inv_rms).to(tl.bfloat16).to(tl.float32) * qw2
        r1 = y1 * cos - y2 * sin
        r2 = y2 * cos + y1 * sin
        out_base = (tok * HQ + head_id) * D
        tl.store(q_out_ptr + out_base + offs_h, r1.to(tl.bfloat16))
        tl.store(q_out_ptr + out_base + HALF_D + offs_h, r2.to(tl.bfloat16))
    else:
        h_kv = head_id - HQ
        kw1 = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
        kw2 = tl.load(k_norm_w_ptr + HALF_D + offs_h).to(tl.float32)
        k_base = row_base + (HQ + h_kv) * D
        v_base = row_base + (HQ + HKV + h_kv) * D
        x1 = tl.load(qkv_noise_ptr + k_base + offs_h).to(tl.float32)
        x2 = tl.load(qkv_noise_ptr + k_base + HALF_D + offs_h).to(tl.float32)
        var = (tl.sum(x1 * x1) + tl.sum(x2 * x2)) / D
        inv_rms = tl.math.rsqrt(var + eps)
        y1 = (x1 * inv_rms).to(tl.bfloat16).to(tl.float32) * kw1
        y2 = (x2 * inv_rms).to(tl.bfloat16).to(tl.float32) * kw2
        r1 = y1 * cos - y2 * sin
        r2 = y2 * cos + y1 * sin
        c_base = (pos * HKV + h_kv) * D
        tl.store(k_cache_ptr + c_base + offs_h, r1.to(tl.bfloat16))
        tl.store(k_cache_ptr + c_base + HALF_D + offs_h, r2.to(tl.bfloat16))
        offs_d = tl.arange(0, D)
        v_val = tl.load(qkv_noise_ptr + v_base + offs_d)
        tl.store(v_cache_ptr + c_base + offs_d, v_val)


# ---------------------------------------------------------------------------
# Kernel 2b: Arbitrary-length Context KV Scatter (Prompt Prefill)
# ---------------------------------------------------------------------------

@triton.jit
def _k_norm_rope_scatter_prefill_kernel(
    kv_ctx_ptr,       # [N, 2 * Hkv * D] bf16
    k_norm_w_ptr,     # [D] bf16
    cos_ptr,          # [max_len, D // 2] fp32
    sin_ptr,          # [max_len, D // 2] fp32
    k_cache_ptr,      # [max_len, Hkv, D] bf16
    v_cache_ptr,      # [max_len, Hkv, D] bf16
    start_pos,        # int32 scalar
    eps: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    tok = tl.program_id(0)
    h_kv = tl.program_id(1)
    pos = start_pos + tok
    offs_h = tl.arange(0, HALF_D)
    cos = tl.load(cos_ptr + pos * HALF_D + offs_h)
    sin = tl.load(sin_ptr + pos * HALF_D + offs_h)
    kw1 = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
    kw2 = tl.load(k_norm_w_ptr + HALF_D + offs_h).to(tl.float32)

    row_base = tok * (2 * HKV * D)
    k_base = row_base + h_kv * D
    v_base = row_base + (HKV + h_kv) * D
    x1 = tl.load(kv_ctx_ptr + k_base + offs_h).to(tl.float32)
    x2 = tl.load(kv_ctx_ptr + k_base + HALF_D + offs_h).to(tl.float32)
    var = (tl.sum(x1 * x1) + tl.sum(x2 * x2)) / D
    inv_rms = tl.math.rsqrt(var + eps)
    y1 = (x1 * inv_rms).to(tl.bfloat16).to(tl.float32) * kw1
    y2 = (x2 * inv_rms).to(tl.bfloat16).to(tl.float32) * kw2
    r1 = y1 * cos - y2 * sin
    r2 = y2 * cos + y1 * sin
    c_base = (pos * HKV + h_kv) * D
    tl.store(k_cache_ptr + c_base + offs_h, r1.to(tl.bfloat16))
    tl.store(k_cache_ptr + c_base + HALF_D + offs_h, r2.to(tl.bfloat16))
    offs_d = tl.arange(0, D)
    v_val = tl.load(kv_ctx_ptr + v_base + offs_d)
    tl.store(v_cache_ptr + c_base + offs_d, v_val)


def qk_norm_rope_scatter_pass1(
    qkv_noise: torch.Tensor,
    kv_ctx: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    meta: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    W = qkv_noise.shape[0]
    _qk_norm_rope_scatter_pass1_kernel[(W, num_q_heads + 2 * num_kv_heads)](
        qkv_noise,
        kv_ctx,
        q_norm_w,
        k_norm_w,
        cos,
        sin,
        q_out,
        k_cache,
        v_cache,
        meta,
        eps=eps,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        D=head_dim,
        HALF_D=head_dim // 2,
        num_warps=2,
    )


def qk_norm_rope_scatter_edit(
    qkv_noise: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    meta: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    W = qkv_noise.shape[0]
    _qk_norm_rope_scatter_edit_kernel[(W, num_q_heads + num_kv_heads)](
        qkv_noise,
        q_norm_w,
        k_norm_w,
        cos,
        sin,
        q_out,
        k_cache,
        v_cache,
        meta,
        eps=eps,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        D=head_dim,
        HALF_D=head_dim // 2,
        num_warps=2,
    )


def k_norm_rope_scatter_prefill(
    kv_ctx: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    start_pos: int,
    eps: float,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    N = kv_ctx.shape[0]
    if N == 0:
        return
    _k_norm_rope_scatter_prefill_kernel[(N, num_kv_heads)](
        kv_ctx,
        k_norm_w,
        cos,
        sin,
        k_cache,
        v_cache,
        start_pos,
        eps=eps,
        HKV=num_kv_heads,
        D=head_dim,
        HALF_D=head_dim // 2,
        num_warps=2,
    )


# ---------------------------------------------------------------------------
# Kernel 3: Split-KV GQA FlashDecoding Attention (Bidirectional & Causal)
# ---------------------------------------------------------------------------

@triton.jit
def _gqa_split_kv_stage1(
    q_ptr,         # [W, Hq, D] bf16
    k_ptr,         # [max_len, Hkv, D] bf16
    v_ptr,         # [max_len, Hkv, D] bf16
    mid_o_ptr,     # [Hkv, NUM_SPLITS, M_TOTAL, D] fp32
    mid_lse_ptr,   # [Hkv, NUM_SPLITS, M_TOTAL] fp32
    meta_ptr,      # [3] int32: [old_start, ctx_len, start]
    sm_scale: tl.constexpr,
    W: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    M_TOTAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    FIXED_CHUNK: tl.constexpr,
):
    h_kv = tl.program_id(0)
    m_tile = tl.program_id(1)
    split_id = tl.program_id(2)

    start = tl.load(meta_ptr + 2)
    kv_len = start + W

    if FIXED_CHUNK > 0:
        chunk = FIXED_CHUNK
    else:
        chunk = tl.cdiv(kv_len, NUM_SPLITS)
        chunk = tl.cdiv(chunk, BLOCK_N) * BLOCK_N
    split_start = split_id * chunk
    split_end = tl.minimum(kv_len, split_start + chunk)

    offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M_TOTAL

    lse_base = (h_kv * NUM_SPLITS + split_id) * M_TOTAL + offs_m
    if split_start >= kv_len:
        tl.store(mid_lse_ptr + lse_base, tl.full([BLOCK_M], -1e30, dtype=tl.float32), mask=mask_m)
        return

    w_idx = offs_m // G
    g_idx = offs_m % G
    h_q = h_kv * G + g_idx
    offs_d = tl.arange(0, D)
    q_ptrs = q_ptr + (w_idx[:, None] * HQ + h_q[:, None]) * D + offs_d[None, :]
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    q_pos = start + w_idx

    m_i = tl.full([BLOCK_M], -1e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    effective_end = split_end
    if IS_CAUSAL:
        max_q_pos = start + tl.minimum(W - 1, (m_tile * BLOCK_M + BLOCK_M - 1) // G)
        effective_end = tl.minimum(split_end, max_q_pos + 1)

    if split_start >= effective_end:
        tl.store(mid_lse_ptr + lse_base, tl.full([BLOCK_M], -1e30, dtype=tl.float32), mask=mask_m)
        return

    offs_n0 = tl.arange(0, BLOCK_N)
    kv_stride = HKV * D
    k_head_base = h_kv * D

    for n_start in range(split_start, effective_end, BLOCK_N):
        offs_n = n_start + offs_n0
        mask_n = offs_n < effective_end

        k_ptrs = k_ptr + offs_n[:, None] * kv_stride + k_head_base + offs_d[None, :]
        v_ptrs = v_ptr + offs_n[:, None] * kv_stride + k_head_base + offs_d[None, :]
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if IS_CAUSAL:
            valid = mask_n[None, :] & (offs_n[None, :] <= q_pos[:, None])
        else:
            valid = mask_n[None, :]
        qk = tl.where(valid, qk, -1e30)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        p = tl.where(valid, p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    out_tile = acc / safe_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(safe_l), -1e30)

    mid_o_ptrs = mid_o_ptr + ((h_kv * NUM_SPLITS + split_id) * M_TOTAL + offs_m[:, None]) * D + offs_d[None, :]
    tl.store(mid_o_ptrs, out_tile, mask=mask_m[:, None])
    tl.store(mid_lse_ptr + lse_base, lse, mask=mask_m)


@triton.jit
def _gqa_split_kv_stage2(
    mid_o_ptr,     # [Hkv, NUM_SPLITS, M_TOTAL, D] fp32
    mid_lse_ptr,   # [Hkv, NUM_SPLITS, M_TOTAL] fp32
    out_ptr,       # [W, Hq, D] bf16
    HQ: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    M_TOTAL: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    h_kv = tl.program_id(0)
    m = tl.program_id(1)
    offs_d = tl.arange(0, D)

    max_lse = -1e30
    for s in range(NUM_SPLITS):
        lse_s = tl.load(mid_lse_ptr + (h_kv * NUM_SPLITS + s) * M_TOTAL + m)
        max_lse = tl.maximum(max_lse, lse_s)

    acc = tl.zeros([D], dtype=tl.float32)
    denom = 0.0
    for s in range(NUM_SPLITS):
        lse_s = tl.load(mid_lse_ptr + (h_kv * NUM_SPLITS + s) * M_TOTAL + m)
        w = tl.where(lse_s > -1e20, tl.exp(lse_s - max_lse), 0.0)
        if lse_s > -1e20:
            o_s = tl.load(mid_o_ptr + ((h_kv * NUM_SPLITS + s) * M_TOTAL + m) * D + offs_d)
            acc += w * o_s
            denom += w

    out = acc / tl.where(denom > 0.0, denom, 1.0)
    w_idx = m // G
    g_idx = m % G
    h_q = h_kv * G + g_idx
    tl.store(out_ptr + (w_idx * HQ + h_q) * D + offs_d, out.to(tl.bfloat16))


def flash_gqa_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    meta: torch.Tensor,
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    out: torch.Tensor,
    is_causal: bool = False,
    num_splits: int = 16,
    fixed_chunk: int = 0,
) -> torch.Tensor:
    W, HQ, D = q.shape
    HKV = k_cache.shape[1]
    G = HQ // HKV
    M_TOTAL = W * G
    BLOCK_M = 64 if M_TOTAL >= 64 else max(16, triton.next_power_of_2(M_TOTAL))
    BLOCK_N = 64
    num_m_tiles = triton.cdiv(M_TOTAL, BLOCK_M)
    sm_scale = 1.0 / math.sqrt(D)

    _gqa_split_kv_stage1[(HKV, num_m_tiles, num_splits)](
        q,
        k_cache,
        v_cache,
        mid_o,
        mid_lse,
        meta,
        sm_scale=sm_scale,
        W=W,
        HQ=HQ,
        HKV=HKV,
        G=G,
        D=D,
        M_TOTAL=M_TOTAL,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NUM_SPLITS=num_splits,
        IS_CAUSAL=is_causal,
        FIXED_CHUNK=fixed_chunk,
        num_warps=4,
        num_stages=2,
    )
    _gqa_split_kv_stage2[(HKV, M_TOTAL)](
        mid_o,
        mid_lse,
        out,
        HQ=HQ,
        G=G,
        D=D,
        M_TOTAL=M_TOTAL,
        NUM_SPLITS=num_splits,
        num_warps=2,
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 4: Fused RMSNorm / Add+RMSNorm / SiLU+Mul + Per-Token FP8 Quantization
# ---------------------------------------------------------------------------

@triton.jit
def _fused_rmsnorm_fp8_quant_kernel(
    x_ptr,         # [M, K] bf16
    w_ptr,         # [K] bf16
    out_q_ptr,     # [M, K] fp8_e4m3fn
    out_s_ptr,     # [M, 1] fp32
    eps: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(x_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x) / K
    inv_rms = tl.math.rsqrt(var + eps)
    y = (x * inv_rms).to(tl.bfloat16).to(tl.float32) * w
    amax = tl.max(tl.abs(tl.where(mask, y, 0.0)))
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out_q_ptr + row * K + offs, q, mask=mask)
    tl.store(out_s_ptr + row, scale)


@triton.jit
def _fused_add_rmsnorm_fp8_quant_kernel(
    x_ptr,         # [M, K] bf16 (input)
    res_ptr,       # [M, K] bf16 (updated in-place: res += x)
    w_ptr,         # [K] bf16
    out_q_ptr,     # [M, K] fp8_e4m3fn
    out_s_ptr,     # [M, 1] fp32
    eps: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    base = row * K + offs
    x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
    s = (x + r).to(tl.bfloat16)
    tl.store(res_ptr + base, s, mask=mask)
    sf = s.to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(sf * sf) / K
    inv_rms = tl.math.rsqrt(var + eps)
    y = (sf * inv_rms).to(tl.bfloat16).to(tl.float32) * w
    amax = tl.max(tl.abs(tl.where(mask, y, 0.0)))
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out_q_ptr + base, q, mask=mask)
    tl.store(out_s_ptr + row, scale)


@triton.jit
def _fused_silu_mul_fp8_quant_kernel(
    gu_ptr,        # [M, 2 * INTER] bf16
    out_q_ptr,     # [M, INTER] fp8_e4m3fn
    out_s_ptr,     # [M, 1] fp32
    INTER: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Two-pass L1/L2-resident fused SiLU(gate)*up + dynamic per-token FP8 quant."""
    row = tl.program_id(0)
    row_g_base = row * (2 * INTER)
    row_u_base = row_g_base + INTER
    row_o_base = row * INTER

    # Pass 1: find per-token absmax
    amax = 0.0
    for k_start in range(0, INTER, BLOCK_K):
        offs = k_start + tl.arange(0, BLOCK_K)
        mask = offs < INTER
        g = tl.load(gu_ptr + row_g_base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + row_u_base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        amax = tl.maximum(amax, tl.max(tl.abs(tl.where(mask, y, 0.0))))

    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_scale = 1.0 / scale
    tl.store(out_s_ptr + row, scale)

    # Pass 2: quantize and store FP8 directly (gu stays hot in L1/L2)
    for k_start in range(0, INTER, BLOCK_K):
        offs = k_start + tl.arange(0, BLOCK_K)
        mask = offs < INTER
        g = tl.load(gu_ptr + row_g_base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + row_u_base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        q = tl.clamp(y * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_q_ptr + row_o_base + offs, q, mask=mask)


def fused_rmsnorm_fp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    eps: float,
) -> None:
    M, K = x.shape
    BLOCK_K = triton.next_power_of_2(K)
    _fused_rmsnorm_fp8_quant_kernel[(M,)](
        x, weight, out_q, out_s, eps=eps, K=K, BLOCK_K=BLOCK_K, num_warps=8
    )


def fused_add_rmsnorm_fp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    eps: float,
) -> None:
    M, K = x.shape
    BLOCK_K = triton.next_power_of_2(K)
    _fused_add_rmsnorm_fp8_quant_kernel[(M,)](
        x, residual, weight, out_q, out_s, eps=eps, K=K, BLOCK_K=BLOCK_K, num_warps=8
    )


def fused_silu_mul_fp8_quant(
    gate_up: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
) -> None:
    M, two_inter = gate_up.shape
    INTER = two_inter // 2
    _fused_silu_mul_fp8_quant_kernel[(M,)](
        gate_up, out_q, out_s, INTER=INTER, BLOCK_K=2048, num_warps=8
    )


# ---------------------------------------------------------------------------
# Kernel 5: Split-V Parallel Argmax (Saturates 132 H100 SMs + Optional Vocab Map)
# ---------------------------------------------------------------------------

@triton.jit
def _split_argmax_stage1(
    logits_ptr,   # [M, V] bf16
    part_val_ptr, # [M, NUM_SPLITS] fp32
    part_idx_ptr, # [M, NUM_SPLITS] int32
    V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    chunk = tl.cdiv(V, NUM_SPLITS)
    v_start = split * chunk
    v_end = tl.minimum(V, v_start + chunk)

    best_v = -1e30
    best_i = 0
    row_base = row * V

    for off in range(v_start, v_end, BLOCK_V):
        offs = off + tl.arange(0, BLOCK_V)
        mask = offs < v_end
        vals = tl.load(logits_ptr + row_base + offs, mask=mask, other=-1e30).to(tl.float32)
        cur_max = tl.max(vals, axis=0)
        if cur_max > best_v:
            best_v = cur_max
            # First index matching cur_max
            is_max = (vals == cur_max) & mask
            best_i = tl.min(tl.where(is_max, offs, V), axis=0)

    out_off = row * NUM_SPLITS + split
    tl.store(part_val_ptr + out_off, best_v)
    tl.store(part_idx_ptr + out_off, best_i)


@triton.jit
def _split_argmax_stage2(
    part_val_ptr, # [M, NUM_SPLITS] fp32
    part_idx_ptr, # [M, NUM_SPLITS] int32
    out_ptr,      # [M] int64
    vocab_map_ptr,
    HAS_MAP: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, NUM_SPLITS)
    base = row * NUM_SPLITS + offs
    vals = tl.load(part_val_ptr + base)
    idxs = tl.load(part_idx_ptr + base)
    max_v = tl.max(vals, axis=0)
    is_max = vals == max_v
    best_i = tl.min(tl.where(is_max, idxs, 2147483647), axis=0)
    if HAS_MAP:
        best_i = tl.load(vocab_map_ptr + best_i)
    tl.store(out_ptr + row, best_i.to(tl.int64))


def fast_argmax_2d(
    logits: torch.Tensor,
    part_val: torch.Tensor,
    part_idx: torch.Tensor,
    out: torch.Tensor,
    vocab_map: Optional[torch.Tensor] = None,
    num_splits: int = 8,
) -> torch.Tensor:
    M, V = logits.shape
    _split_argmax_stage1[(M, num_splits)](
        logits, part_val, part_idx, V=V, BLOCK_V=2048, NUM_SPLITS=num_splits, num_warps=8
    )
    _split_argmax_stage2[(M,)](
        part_val,
        part_idx,
        out,
        vocab_map if vocab_map is not None else out,
        HAS_MAP=vocab_map is not None,
        NUM_SPLITS=num_splits,
        num_warps=1,
    )
    return out


# ---------------------------------------------------------------------------
# Fast Linear Wrapper (BF16 and Hopper FP8 Per-Channel + Per-Token Dynamic)
# ---------------------------------------------------------------------------

def quantize_weight_fp8_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight to column-major [K, N] FP8 E4M3 + [1, N] fp32 scale."""
    finfo = torch.finfo(torch.float8_e4m3fn)
    w_f32 = w.float()
    amax = w_f32.abs().amax(dim=1).clamp(min=1e-12)
    scale = (amax / finfo.max).to(torch.float32)
    w_q = (w_f32 / scale[:, None]).clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
    return w_q.contiguous().t(), scale.unsqueeze(0).contiguous()


class FastLinear:
    """BF16 or Hopper FP8 linear layer for CUDA Graph execution."""

    def __init__(self, weight: torch.Tensor, precision: str = "bf16") -> None:
        self.precision = precision
        self.out_features, self.in_features = weight.shape
        if precision == "bf16":
            self.w_t = weight.detach().to(torch.bfloat16).contiguous().t()
            self.w_scale = None
        elif precision == "fp8":
            self.w_t, self.w_scale = quantize_weight_fp8_per_channel(weight.detach())
        else:
            raise ValueError(f"unsupported precision: {precision}")

    def forward_quantized(self, x_q: torch.Tensor, x_s: torch.Tensor) -> torch.Tensor:
        return sgl_kernel.fp8_scaled_mm(x_q, self.w_t, x_s, self.w_scale, torch.bfloat16)

    def __call__(
        self,
        x: torch.Tensor,
        q_buf: Optional[torch.Tensor] = None,
        s_buf: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.precision == "bf16":
            if out is not None:
                return torch.mm(x, self.w_t, out=out)
            return torch.mm(x, self.w_t)
        M, K = x.shape
        if q_buf is None:
            q_buf = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
        if s_buf is None:
            s_buf = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        sgl_kernel.sgl_per_token_quant_fp8(x, q_buf, s_buf)
        return sgl_kernel.fp8_scaled_mm(q_buf, self.w_t, s_buf, self.w_scale, torch.bfloat16)
