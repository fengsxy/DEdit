"""Batched (multi-request) fused Triton kernels for heterogeneous multi-batch DEdit.

Supports B independent concurrent requests inside ONE single static CUDA Graph,
where each request b in [0, B) has its own independent [old_start, ctx_len, start]
stored in a [B, 3] int32 GPU metadata tensor.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _batched_qk_norm_rope_scatter_pass1_kernel(
    qkv_noise_ptr,  # [B * W, (Hq + 2*Hkv) * D] bf16
    kv_ctx_ptr,  # [B * W, 2 * Hkv * D] bf16
    q_norm_w_ptr,  # [D] bf16
    k_norm_w_ptr,  # [D] bf16
    cos_ptr,  # [max_len, D // 2] fp32
    sin_ptr,  # [max_len, D // 2] fp32
    q_out_ptr,  # [B, W, Hq, D] bf16
    k_cache_ptr,  # [B, max_len, Hkv, D] bf16
    v_cache_ptr,  # [B, max_len, Hkv, D] bf16
    meta_ptr,  # [B, 3] int32: [old_start, ctx_len, start]
    eps: tl.constexpr,
    MAX_LEN: tl.constexpr,
    W: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    flat_tok = tl.program_id(0)
    head_id = tl.program_id(1)
    b = flat_tok // W
    tok = flat_tok % W
    offs_h = tl.arange(0, HALF_D)
    cache_b_base = b * MAX_LEN * HKV * D

    if head_id < HQ:
        start = tl.load(meta_ptr + b * 3 + 2)
        pos = start + tok
        cos = tl.load(cos_ptr + pos * HALF_D + offs_h)
        sin = tl.load(sin_ptr + pos * HALF_D + offs_h)
        qw1 = tl.load(q_norm_w_ptr + offs_h).to(tl.float32)
        qw2 = tl.load(q_norm_w_ptr + HALF_D + offs_h).to(tl.float32)
        base = flat_tok * (HQ + 2 * HKV) * D + head_id * D
        x1 = tl.load(qkv_noise_ptr + base + offs_h).to(tl.float32)
        x2 = tl.load(qkv_noise_ptr + base + HALF_D + offs_h).to(tl.float32)
        var = (tl.sum(x1 * x1) + tl.sum(x2 * x2)) / D
        inv_rms = tl.math.rsqrt(var + eps)
        y1 = (x1 * inv_rms).to(tl.bfloat16).to(tl.float32) * qw1
        y2 = (x2 * inv_rms).to(tl.bfloat16).to(tl.float32) * qw2
        r1 = y1 * cos - y2 * sin
        r2 = y2 * cos + y1 * sin
        out_base = (flat_tok * HQ + head_id) * D
        tl.store(q_out_ptr + out_base + offs_h, r1.to(tl.bfloat16))
        tl.store(q_out_ptr + out_base + HALF_D + offs_h, r2.to(tl.bfloat16))
    elif head_id < HQ + HKV:
        h_kv = head_id - HQ
        start = tl.load(meta_ptr + b * 3 + 2)
        pos = start + tok
        cos = tl.load(cos_ptr + pos * HALF_D + offs_h)
        sin = tl.load(sin_ptr + pos * HALF_D + offs_h)
        kw1 = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
        kw2 = tl.load(k_norm_w_ptr + HALF_D + offs_h).to(tl.float32)
        row_base = flat_tok * (HQ + 2 * HKV) * D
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
        c_base = cache_b_base + (pos * HKV + h_kv) * D
        tl.store(k_cache_ptr + c_base + offs_h, r1.to(tl.bfloat16))
        tl.store(k_cache_ptr + c_base + HALF_D + offs_h, r2.to(tl.bfloat16))
        offs_d = tl.arange(0, D)
        v_val = tl.load(qkv_noise_ptr + v_base + offs_d)
        tl.store(v_cache_ptr + c_base + offs_d, v_val)
    else:
        ctx_len = tl.load(meta_ptr + b * 3 + 1)
        if tok >= ctx_len:
            return
        h_kv = head_id - (HQ + HKV)
        old_start = tl.load(meta_ptr + b * 3 + 0)
        pos = old_start + tok
        cos = tl.load(cos_ptr + pos * HALF_D + offs_h)
        sin = tl.load(sin_ptr + pos * HALF_D + offs_h)
        kw1 = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
        kw2 = tl.load(k_norm_w_ptr + HALF_D + offs_h).to(tl.float32)
        row_base = flat_tok * (2 * HKV * D)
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
        c_base = cache_b_base + (pos * HKV + h_kv) * D
        tl.store(k_cache_ptr + c_base + offs_h, r1.to(tl.bfloat16))
        tl.store(k_cache_ptr + c_base + HALF_D + offs_h, r2.to(tl.bfloat16))
        offs_d = tl.arange(0, D)
        v_val = tl.load(kv_ctx_ptr + v_base + offs_d)
        tl.store(v_cache_ptr + c_base + offs_d, v_val)


@triton.jit
def _batched_qk_norm_rope_scatter_edit_kernel(
    qkv_noise_ptr,  # [B * W, (Hq + 2*Hkv) * D] bf16
    q_norm_w_ptr,  # [D] bf16
    k_norm_w_ptr,  # [D] bf16
    cos_ptr,  # [max_len, D // 2] fp32
    sin_ptr,  # [max_len, D // 2] fp32
    q_out_ptr,  # [B, W, Hq, D] bf16
    k_cache_ptr,  # [B, max_len, Hkv, D] bf16
    v_cache_ptr,  # [B, max_len, Hkv, D] bf16
    meta_ptr,  # [B, 3] int32: [old_start, ctx_len, start]
    eps: tl.constexpr,
    MAX_LEN: tl.constexpr,
    W: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    flat_tok = tl.program_id(0)
    head_id = tl.program_id(1)
    b = flat_tok // W
    tok = flat_tok % W

    start = tl.load(meta_ptr + b * 3 + 2)
    pos = start + tok
    offs_h = tl.arange(0, HALF_D)
    cos = tl.load(cos_ptr + pos * HALF_D + offs_h)
    sin = tl.load(sin_ptr + pos * HALF_D + offs_h)
    row_base = flat_tok * (HQ + 2 * HKV) * D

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
        out_base = (flat_tok * HQ + head_id) * D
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
        c_base = (b * MAX_LEN + pos) * HKV * D + h_kv * D
        tl.store(k_cache_ptr + c_base + offs_h, r1.to(tl.bfloat16))
        tl.store(k_cache_ptr + c_base + HALF_D + offs_h, r2.to(tl.bfloat16))
        offs_d = tl.arange(0, D)
        v_val = tl.load(qkv_noise_ptr + v_base + offs_d)
        tl.store(v_cache_ptr + c_base + offs_d, v_val)


@triton.jit
def _batched_gqa_split_kv_stage1(
    q_ptr,  # [B, W, Hq, D] bf16
    k_ptr,  # [B, max_len, Hkv, D] bf16
    v_ptr,  # [B, max_len, Hkv, D] bf16
    mid_o_ptr,  # [B, Hkv, NUM_SPLITS, M_TOTAL, D] fp32
    mid_lse_ptr,  # [B, Hkv, NUM_SPLITS, M_TOTAL] fp32
    meta_ptr,  # [B, 3] int32: [old_start, ctx_len, start]
    sm_scale: tl.constexpr,
    MAX_LEN: tl.constexpr,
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
):
    bh_kv = tl.program_id(0)
    m_tile = tl.program_id(1)
    split_id = tl.program_id(2)

    b = bh_kv // HKV
    h_kv = bh_kv % HKV

    start = tl.load(meta_ptr + b * 3 + 2)
    kv_len = start + W

    chunk = tl.cdiv(kv_len, NUM_SPLITS)
    chunk = tl.cdiv(chunk, BLOCK_N) * BLOCK_N
    split_start = split_id * chunk
    split_end = tl.minimum(kv_len, split_start + chunk)

    offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M_TOTAL

    lse_base = (bh_kv * NUM_SPLITS + split_id) * M_TOTAL + offs_m
    if split_start >= kv_len:
        tl.store(
            mid_lse_ptr + lse_base,
            tl.full([BLOCK_M], -1e30, dtype=tl.float32),
            mask=mask_m,
        )
        return

    w_idx = offs_m // G
    g_idx = offs_m % G
    h_q = h_kv * G + g_idx
    offs_d = tl.arange(0, D)
    q_ptrs = (
        q_ptr + ((b * W + w_idx[:, None]) * HQ + h_q[:, None]) * D + offs_d[None, :]
    )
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
        tl.store(
            mid_lse_ptr + lse_base,
            tl.full([BLOCK_M], -1e30, dtype=tl.float32),
            mask=mask_m,
        )
        return

    offs_n0 = tl.arange(0, BLOCK_N)
    kv_stride = HKV * D
    kv_head_base = b * MAX_LEN * HKV * D + h_kv * D

    for n_start in range(split_start, effective_end, BLOCK_N):
        offs_n = n_start + offs_n0
        mask_n = offs_n < effective_end

        k_ptrs = k_ptr + kv_head_base + offs_n[:, None] * kv_stride + offs_d[None, :]
        v_ptrs = v_ptr + kv_head_base + offs_n[:, None] * kv_stride + offs_d[None, :]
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

    mid_o_ptrs = (
        mid_o_ptr
        + ((bh_kv * NUM_SPLITS + split_id) * M_TOTAL + offs_m[:, None]) * D
        + offs_d[None, :]
    )
    tl.store(mid_o_ptrs, out_tile, mask=mask_m[:, None])
    tl.store(mid_lse_ptr + lse_base, lse, mask=mask_m)


@triton.jit
def _batched_gqa_split_kv_stage2(
    mid_o_ptr,  # [B, Hkv, NUM_SPLITS, M_TOTAL, D] fp32
    mid_lse_ptr,  # [B, Hkv, NUM_SPLITS, M_TOTAL] fp32
    out_ptr,  # [B, W, Hq, D] bf16
    W: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    M_TOTAL: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bh_kv = tl.program_id(0)
    m = tl.program_id(1)
    b = bh_kv // HKV
    h_kv = bh_kv % HKV
    offs_d = tl.arange(0, D)

    max_lse = -1e30
    for s in range(NUM_SPLITS):
        lse_s = tl.load(mid_lse_ptr + (bh_kv * NUM_SPLITS + s) * M_TOTAL + m)
        max_lse = tl.maximum(max_lse, lse_s)

    acc = tl.zeros([D], dtype=tl.float32)
    denom = 0.0
    for s in range(NUM_SPLITS):
        lse_s = tl.load(mid_lse_ptr + (bh_kv * NUM_SPLITS + s) * M_TOTAL + m)
        w = tl.where(lse_s > -1e20, tl.exp(lse_s - max_lse), 0.0)
        if lse_s > -1e20:
            o_s = tl.load(
                mid_o_ptr + ((bh_kv * NUM_SPLITS + s) * M_TOTAL + m) * D + offs_d
            )
            acc += w * o_s
            denom += w

    out = acc / tl.where(denom > 0.0, denom, 1.0)
    w_idx = m // G
    g_idx = m % G
    h_q = h_kv * G + g_idx
    tl.store(out_ptr + ((b * W + w_idx) * HQ + h_q) * D + offs_d, out.to(tl.bfloat16))


def batched_qk_norm_rope_scatter_pass1(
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
    B: int,
    W: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    _batched_qk_norm_rope_scatter_pass1_kernel[(B * W, num_q_heads + 2 * num_kv_heads)](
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
        MAX_LEN=k_cache.shape[1],
        W=W,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        D=head_dim,
        HALF_D=head_dim // 2,
        num_warps=2,
    )


def batched_qk_norm_rope_scatter_edit(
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
    B: int,
    W: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    _batched_qk_norm_rope_scatter_edit_kernel[(B * W, num_q_heads + num_kv_heads)](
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
        MAX_LEN=k_cache.shape[1],
        W=W,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        D=head_dim,
        HALF_D=head_dim // 2,
        num_warps=2,
    )


def batched_flash_gqa_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    meta: torch.Tensor,
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    out: torch.Tensor,
    is_causal: bool = False,
    num_splits: int = 8,
) -> torch.Tensor:
    B, W, HQ, D = q.shape
    MAX_LEN = k_cache.shape[1]
    HKV = k_cache.shape[2]
    G = HQ // HKV
    M_TOTAL = W * G
    BLOCK_M = 64 if M_TOTAL >= 64 else max(16, triton.next_power_of_2(M_TOTAL))
    BLOCK_N = 64
    num_m_tiles = triton.cdiv(M_TOTAL, BLOCK_M)
    sm_scale = 1.0 / math.sqrt(D)

    _batched_gqa_split_kv_stage1[(B * HKV, num_m_tiles, num_splits)](
        q,
        k_cache,
        v_cache,
        mid_o,
        mid_lse,
        meta,
        sm_scale=sm_scale,
        MAX_LEN=MAX_LEN,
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
        num_warps=4,
        num_stages=2,
    )
    _batched_gqa_split_kv_stage2[(B * HKV, M_TOTAL)](
        mid_o,
        mid_lse,
        out,
        W=W,
        HQ=HQ,
        HKV=HKV,
        G=G,
        D=D,
        M_TOTAL=M_TOTAL,
        NUM_SPLITS=num_splits,
        num_warps=2,
    )
    return out
