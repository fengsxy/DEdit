#!/usr/bin/env python3
"""Unified 7-suite single-request benchmark for FastDEdit, Fast DFlash, and FastDomino.

Reproduces the Default Target (StandardGraphedTarget) and Optimized Target
(FastGraphedTarget, deterministic fixed_chunk=256) single-request tables in
README.md and dedit/fast_infer/README.md across all 7 official suites
(28 prompts x up to 512 tokens, greedy decoding, full 152K vocabulary).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import sgl_kernel
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from fast_drafter import FastDEditDrafter, _FastDraftLayer  # noqa: E402
from fast_target import FastGraphedTarget, StandardGraphedTarget  # noqa: E402
from generate import ar_generate_fast, fast_dedit_generate  # noqa: E402
from kernels import (  # noqa: E402
    FastLinear,
    fast_argmax_2d,
    flash_gqa_attn,
    fused_add_rmsnorm_fp8_quant,
    fused_rmsnorm_fp8_quant,
    fused_silu_mul_fp8_quant,
    k_norm_rope_scatter_prefill,
    precompute_cos_sin,
    qk_norm_rope_scatter_edit,
    qk_norm_rope_scatter_pass1,
)

SUITES = [
    "gsm8k",
    "math500",
    "aime25",
    "humaneval",
    "mbpp",
    "livecodebench",
    "mt-bench",
]


def ci95(vals: list[float]) -> tuple[float, float]:
    mean = st.mean(vals)
    if len(vals) < 2:
        return mean, 0.0
    sd = st.stdev(vals)
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(vals), 1.96)
    return mean, t_crit * sd / math.sqrt(len(vals))


def _query_gpu(phys_gpu: int) -> tuple[float, int, bool]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={phys_gpu}",
                "--query-gpu=temperature.gpu,clocks.gr,clocks_throttle_reasons.sw_thermal_slowdown",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        p = [x.strip() for x in out.split(",")]
        return float(p[0]), int(float(p[1])), p[2].lower() == "active"
    except Exception:
        return 0.0, 0, False


def _wait_cool(phys_gpu: int, max_temp: float, timeout_s: float = 90.0) -> None:
    if max_temp <= 0:
        return
    t0 = time.time()
    while True:
        t, _, thr = _query_gpu(phys_gpu)
        if t == 0.0 or (t <= max_temp and not thr):
            return
        if time.time() - t0 >= timeout_s:
            return
        time.sleep(2.0)


@triton.jit
def _gru_cell_kernel(
    gi_ptr,
    gh_ptr,
    h_in_ptr,
    h_out_ptr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < G
    r_i = tl.load(gi_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z_i = tl.load(gi_ptr + G + offs, mask=mask, other=0.0).to(tl.float32)
    n_i = tl.load(gi_ptr + 2 * G + offs, mask=mask, other=0.0).to(tl.float32)
    r_h = tl.load(gh_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z_h = tl.load(gh_ptr + G + offs, mask=mask, other=0.0).to(tl.float32)
    n_h = tl.load(gh_ptr + 2 * G + offs, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(h_in_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    r = tl.sigmoid(r_i + r_h)
    z = tl.sigmoid(z_i + z_h)
    arg = n_i + r * n_h
    n = 2.0 * tl.sigmoid(2.0 * arg) - 1.0
    h_new = (1.0 - z) * n + z * h
    tl.store(h_out_ptr + offs, h_new.to(tl.bfloat16), mask=mask)


@triton.jit
def _add_silu_kernel(a_ptr, b_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32) + tl.load(
        b_ptr + offs, mask=mask, other=0.0
    ).to(tl.float32)
    y = x * tl.sigmoid(x)
    tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _add_argmax_stage1(
    a_ptr,
    b_ptr,
    part_val_ptr,
    part_idx_ptr,
    V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    split = tl.program_id(0)
    chunk = tl.cdiv(V, NUM_SPLITS)
    v_start = split * chunk
    v_end = tl.minimum(v_start + chunk, V)
    best_v = -1e30
    best_i = 0
    for off in range(v_start, v_end, BLOCK_V):
        offs = off + tl.arange(0, BLOCK_V)
        mask = offs < v_end
        va = tl.load(a_ptr + offs, mask=mask, other=-1e30).to(tl.float32)
        vb = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        vals = va + vb
        cur_max = tl.max(vals, axis=0)
        if cur_max > best_v:
            best_v = cur_max
            is_max = (vals == cur_max) & mask
            best_i = tl.min(tl.where(is_max, offs, V), axis=0)
    tl.store(part_val_ptr + split, best_v)
    tl.store(part_idx_ptr + split, best_i)


@triton.jit
def _add_argmax_stage2(part_val_ptr, part_idx_ptr, out_ptr, NUM_SPLITS: tl.constexpr):
    offs = tl.arange(0, NUM_SPLITS)
    vals = tl.load(part_val_ptr + offs)
    idxs = tl.load(part_idx_ptr + offs)
    max_v = tl.max(vals, axis=0)
    is_max = vals == max_v
    best_i = tl.min(tl.where(is_max, idxs, 2147483647), axis=0)
    tl.store(out_ptr, best_i.to(tl.int64))


def _fast_add_argmax_1d(
    a: torch.Tensor,
    b: torch.Tensor,
    pv: torch.Tensor,
    pi: torch.Tensor,
    out: torch.Tensor,
    num_splits: int = 32,
):
    V = a.numel()
    _add_argmax_stage1[(num_splits,)](
        a, b, pv, pi, V=V, BLOCK_V=2048, NUM_SPLITS=num_splits, num_warps=8
    )
    _add_argmax_stage2[(1,)](pv, pi, out, NUM_SPLITS=num_splits, num_warps=1)
    return out


class FastDominoDrafter:
    """Single-CUDA-Graph kernel-optimized Domino drafter.

    Uses the same FP8/BF16 Triton 5-layer backbone + lm_head as FastDEdit, paired
    with a fused Triton GRU cell, hoisted parallel proj0_h, fused add_silu, and a
    BF16 serial projection head (fastest for M=1 GEMV) + fused add_argmax_1d.
    """

    def __init__(
        self,
        draft_model,
        target_model,
        max_len: int = 3072,
        precision: str = "fp8",
        num_kv_splits: int = 16,
    ):
        self.model = draft_model
        self.block_size = int(draft_model.block_size)
        self.verify_width = self.block_size + 1
        self.max_len = int(max_len)
        self.precision = precision
        self.num_kv_splits = int(num_kv_splits)
        self.mask_token_id = int(draft_model.mask_token_id)
        self.target_layer_ids = [int(x) for x in draft_model.target_layer_ids]

        cfg = draft_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.intermediate_size = int(cfg.intermediate_size)
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(
            getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        )
        self.kv_groups = self.num_q_heads // self.num_kv_heads
        self.eps = float(cfg.rms_norm_eps)
        self.rope_theta = float(getattr(cfg, "rope_theta", 1_000_000.0))
        self.th_width = len(self.target_layer_ids) * int(
            target_model.config.hidden_size
        )
        self.emb_dim = int(draft_model.emb_dim)
        self.gru_hidden_dim = int(draft_model.gru_hidden_dim)

        dev = next(draft_model.parameters()).device
        self.dev = dev
        self.dtype = torch.bfloat16

        self.embed_weight = target_model.model.embed_tokens.weight.detach().contiguous()
        self.target_embed = target_model.model.embed_tokens
        self.target_head = target_model.lm_head
        self.lm_head = FastLinear(
            target_model.lm_head.weight.detach(), precision=precision
        )
        self.fc = FastLinear(draft_model.fc.weight, precision=precision)
        self.hidden_norm_w = draft_model.hidden_norm.weight.detach().contiguous()
        self.final_norm_w = draft_model.norm.weight.detach().contiguous()

        # Serial head in BF16 (fastest for M=1 GEMV) with fused Triton GRU & split proj0.
        self.prefix_gru = draft_model.prefix_gru
        self.w_ih = draft_model.prefix_gru.weight_ih_l0.detach().contiguous()
        self.w_hh = draft_model.prefix_gru.weight_hh_l0.detach().contiguous()
        self.b_ih = (
            draft_model.prefix_gru.bias_ih_l0.detach().contiguous()
            if getattr(draft_model.prefix_gru, "bias_ih_l0", None) is not None
            else None
        )
        self.b_hh = (
            draft_model.prefix_gru.bias_hh_l0.detach().contiguous()
            if getattr(draft_model.prefix_gru, "bias_hh_l0", None) is not None
            else None
        )
        p0_w = draft_model.embed_proj[0].weight.detach().contiguous()
        self.proj0_b = (
            draft_model.embed_proj[0].bias.detach().contiguous()
            if draft_model.embed_proj[0].bias is not None
            else None
        )
        self.proj0_h = p0_w[:, : self.hidden_size].contiguous()
        self.proj0_s = p0_w[:, self.hidden_size :].contiguous()
        self.proj2 = FastLinear(
            draft_model.embed_proj[2].weight.detach(), precision="bf16"
        )
        self.emb_block = triton.next_power_of_2(self.emb_dim)

        self.layers: list[_FastDraftLayer] = []
        for layer in draft_model.layers:
            attn, mlp = layer.self_attn, layer.mlp
            self.layers.append(
                _FastDraftLayer(
                    input_norm_w=layer.input_layernorm.weight.detach().contiguous(),
                    post_norm_w=layer.post_attention_layernorm.weight.detach().contiguous(),
                    q_norm_w=attn.q_norm.weight.detach().contiguous(),
                    k_norm_w=attn.k_norm.weight.detach().contiguous(),
                    qkv_proj=FastLinear(
                        torch.cat(
                            [
                                attn.q_proj.weight,
                                attn.k_proj.weight,
                                attn.v_proj.weight,
                            ],
                            0,
                        ),
                        precision,
                    ),
                    kv_proj=FastLinear(
                        torch.cat([attn.k_proj.weight, attn.v_proj.weight], 0),
                        precision,
                    ),
                    o_proj=FastLinear(attn.o_proj.weight, precision),
                    gate_up_proj=FastLinear(
                        torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], 0),
                        precision,
                    ),
                    down_proj=FastLinear(mlp.down_proj.weight, precision),
                )
            )

        self.cos, self.sin = precompute_cos_sin(
            max_len, self.head_dim, self.rope_theta, dev
        )
        self.k_cache = [
            torch.zeros(
                max_len, self.num_kv_heads, self.head_dim, dtype=self.dtype, device=dev
            )
            for _ in range(self.num_layers)
        ]
        self.v_cache = [
            torch.zeros(
                max_len, self.num_kv_heads, self.head_dim, dtype=self.dtype, device=dev
            )
            for _ in range(self.num_layers)
        ]

        W = self.block_size
        self.feat_buf = torch.zeros(
            self.verify_width, self.th_width, dtype=self.dtype, device=dev
        )
        self.anchor_buf = torch.zeros(1, dtype=torch.long, device=dev)
        self.meta_gpu = torch.zeros(3, dtype=torch.int32, device=dev)
        self.meta_cpu = torch.zeros(3, dtype=torch.int32, pin_memory=True)
        self.mask_block_const = torch.full(
            (W,), self.mask_token_id, dtype=torch.long, device=dev
        )
        self.block_buf = torch.full(
            (W,), self.mask_token_id, dtype=torch.long, device=dev
        )
        self.out_verify_buf = torch.full(
            (1, self.verify_width), self.mask_token_id, dtype=torch.long, device=dev
        )

        self._q_buf = torch.empty(
            W, self.num_q_heads, self.head_dim, dtype=self.dtype, device=dev
        )
        self._attn_out = torch.empty(
            W, self.num_q_heads, self.head_dim, dtype=self.dtype, device=dev
        )
        self._mid_o = torch.empty(
            self.num_kv_heads,
            num_kv_splits,
            W * self.kv_groups,
            self.head_dim,
            dtype=torch.float32,
            device=dev,
        )
        self._mid_lse = torch.empty(
            self.num_kv_heads,
            num_kv_splits,
            W * self.kv_groups,
            dtype=torch.float32,
            device=dev,
        )
        self._x_norm = torch.empty(W, self.hidden_size, dtype=self.dtype, device=dev)
        self._th_norm = torch.empty(
            self.verify_width, self.hidden_size, dtype=self.dtype, device=dev
        )
        self._mlp_act = torch.empty(
            W, self.intermediate_size, dtype=self.dtype, device=dev
        )

        self._fp8_h_q = torch.empty(
            W, self.hidden_size, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_h_s = torch.empty(W, 1, dtype=torch.float32, device=dev)
        self._fp8_th_q = torch.empty(
            self.verify_width, self.hidden_size, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_th_s = torch.empty(
            self.verify_width, 1, dtype=torch.float32, device=dev
        )
        self._fp8_o_q = torch.empty(
            W, self.num_q_heads * self.head_dim, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_o_s = torch.empty(W, 1, dtype=torch.float32, device=dev)
        self._fp8_m_q = torch.empty(
            W, self.intermediate_size, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_m_s = torch.empty(W, 1, dtype=torch.float32, device=dev)
        self._fp8_fc_q = torch.empty(
            self.verify_width, self.th_width, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_fc_s = torch.empty(
            self.verify_width, 1, dtype=torch.float32, device=dev
        )
        self._arg1_pv = torch.empty(1, 32, dtype=torch.float32, device=dev)
        self._arg1_pi = torch.empty(1, 32, dtype=torch.int32, device=dev)
        self._add_pv = torch.empty(32, dtype=torch.float32, device=dev)
        self._add_pi = torch.empty(32, dtype=torch.int32, device=dev)
        self._tok_tmp = torch.empty(1, dtype=torch.long, device=dev)
        self._pair_ids = torch.empty(2, dtype=torch.long, device=dev)
        self._h_state_a = torch.zeros(
            1, self.gru_hidden_dim, dtype=self.dtype, device=dev
        )
        self._h_state_b = torch.zeros(
            1, self.gru_hidden_dim, dtype=self.dtype, device=dev
        )
        self._mid_buf = torch.empty(1, self.emb_dim, dtype=self.dtype, device=dev)
        self._zeros_h = torch.zeros(
            1, self.gru_hidden_dim, dtype=self.dtype, device=dev
        )
        self._init_gh = (
            self.b_hh.unsqueeze(0).contiguous()
            if self.b_hh is not None
            else torch.zeros(1, 3 * self.gru_hidden_dim, dtype=self.dtype, device=dev)
        )
        self._capture_graph()

    def _gru_step_fused(
        self,
        x_1h: torch.Tensor,
        h_in: torch.Tensor,
        h_out: torch.Tensor,
        first_step: bool = False,
    ) -> None:
        G = self.gru_hidden_dim
        gi = F.linear(x_1h, self.w_ih, self.b_ih)
        gh = self._init_gh if first_step else F.linear(h_in, self.w_hh, self.b_hh)
        _gru_cell_kernel[(triton.cdiv(G, 256),)](
            gi, gh, h_in, h_out, G=G, BLOCK=256, num_warps=4
        )

    def _body(self) -> None:
        W = self.block_size
        self.block_buf.copy_(self.mask_block_const)
        self.block_buf[:1].copy_(self.anchor_buf)
        residual = F.embedding(self.block_buf, self.embed_weight)
        if self.precision == "fp8":
            th_raw = self.fc(self.feat_buf, self._fp8_fc_q, self._fp8_fc_s)
            fused_rmsnorm_fp8_quant(
                th_raw, self.hidden_norm_w, self._fp8_th_q, self._fp8_th_s, self.eps
            )
            fused_rmsnorm_fp8_quant(
                residual,
                self.layers[0].input_norm_w,
                self._fp8_h_q,
                self._fp8_h_s,
                self.eps,
            )
            for idx, layer in enumerate(self.layers):
                qkv_noise = layer.qkv_proj.forward_quantized(
                    self._fp8_h_q, self._fp8_h_s
                )
                kv_ctx = layer.kv_proj.forward_quantized(self._fp8_th_q, self._fp8_th_s)
                qk_norm_rope_scatter_pass1(
                    qkv_noise,
                    kv_ctx,
                    layer.q_norm_w,
                    layer.k_norm_w,
                    self.cos,
                    self.sin,
                    self._q_buf,
                    self.k_cache[idx],
                    self.v_cache[idx],
                    self.meta_gpu,
                    self.eps,
                    self.num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                )
                flash_gqa_attn(
                    self._q_buf,
                    self.k_cache[idx],
                    self.v_cache[idx],
                    self.meta_gpu,
                    self._mid_o,
                    self._mid_lse,
                    self._attn_out,
                    is_causal=False,
                    num_splits=self.num_kv_splits,
                )
                o_out = layer.o_proj(
                    self._attn_out.view(W, self.num_q_heads * self.head_dim),
                    self._fp8_o_q,
                    self._fp8_o_s,
                )
                fused_add_rmsnorm_fp8_quant(
                    o_out,
                    residual,
                    layer.post_norm_w,
                    self._fp8_h_q,
                    self._fp8_h_s,
                    self.eps,
                )
                gu = layer.gate_up_proj.forward_quantized(self._fp8_h_q, self._fp8_h_s)
                fused_silu_mul_fp8_quant(gu, self._fp8_m_q, self._fp8_m_s)
                mlp_out = layer.down_proj.forward_quantized(
                    self._fp8_m_q, self._fp8_m_s
                )
                if idx + 1 < self.num_layers:
                    fused_add_rmsnorm_fp8_quant(
                        mlp_out,
                        residual,
                        self.layers[idx + 1].input_norm_w,
                        self._fp8_h_q,
                        self._fp8_h_s,
                        self.eps,
                    )
                else:
                    sgl_kernel.fused_add_rmsnorm(
                        mlp_out, residual, self.final_norm_w, self.eps
                    )
                    h_final = mlp_out
            base = self.lm_head(h_final, self._fp8_h_q, self._fp8_h_s)
        else:
            th_raw = self.fc(self.feat_buf)
            sgl_kernel.rmsnorm(th_raw, self.hidden_norm_w, self.eps, out=self._th_norm)
            sgl_kernel.rmsnorm(
                residual, self.layers[0].input_norm_w, self.eps, out=self._x_norm
            )
            x_norm = self._x_norm
            for idx, layer in enumerate(self.layers):
                qkv_noise = layer.qkv_proj(x_norm)
                kv_ctx = layer.kv_proj(self._th_norm)
                qk_norm_rope_scatter_pass1(
                    qkv_noise,
                    kv_ctx,
                    layer.q_norm_w,
                    layer.k_norm_w,
                    self.cos,
                    self.sin,
                    self._q_buf,
                    self.k_cache[idx],
                    self.v_cache[idx],
                    self.meta_gpu,
                    self.eps,
                    self.num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                )
                flash_gqa_attn(
                    self._q_buf,
                    self.k_cache[idx],
                    self.v_cache[idx],
                    self.meta_gpu,
                    self._mid_o,
                    self._mid_lse,
                    self._attn_out,
                    is_causal=False,
                    num_splits=self.num_kv_splits,
                )
                o_out = layer.o_proj(
                    self._attn_out.view(W, self.num_q_heads * self.head_dim)
                )
                sgl_kernel.fused_add_rmsnorm(
                    o_out, residual, layer.post_norm_w, self.eps
                )
                gu = layer.gate_up_proj(o_out)
                sgl_kernel.silu_and_mul(gu, out=self._mlp_act)
                mlp_out = layer.down_proj(self._mlp_act)
                next_norm_w = (
                    self.layers[idx + 1].input_norm_w
                    if idx + 1 < self.num_layers
                    else self.final_norm_w
                )
                sgl_kernel.fused_add_rmsnorm(mlp_out, residual, next_norm_w, self.eps)
                x_norm = mlp_out
            h_final = x_norm
            base = self.lm_head(h_final)

        self.out_verify_buf[0, :1].copy_(self.anchor_buf)
        fast_argmax_2d(
            base[:1], self._arg1_pv, self._arg1_pi, self._tok_tmp, num_splits=32
        )
        self.out_verify_buf[0, 1:2].copy_(self._tok_tmp)

        h_proj = F.linear(h_final, self.proj0_h, self.proj0_b)
        self._pair_ids[:1].copy_(self.anchor_buf)
        self._pair_ids[1:].copy_(self._tok_tmp)
        pair_gi = F.linear(
            F.embedding(self._pair_ids, self.embed_weight), self.w_ih, self.b_ih
        )
        G = self.gru_hidden_dim
        _gru_cell_kernel[(triton.cdiv(G, 256),)](
            pair_gi[0],
            self._init_gh,
            self._zeros_h,
            self._h_state_a,
            G=G,
            BLOCK=256,
            num_warps=4,
        )
        gh1 = F.linear(self._h_state_a, self.w_hh, self.b_hh)
        _gru_cell_kernel[(triton.cdiv(G, 256),)](
            pair_gi[1],
            gh1,
            self._h_state_a,
            self._h_state_b,
            G=G,
            BLOCK=256,
            num_warps=4,
        )
        h_cur, h_nxt = self._h_state_b, self._h_state_a
        for j in range(1, W):
            s_proj = F.linear(h_cur, self.proj0_s)
            _add_silu_kernel[(1,)](
                s_proj,
                h_proj[j],
                self._mid_buf,
                N=self.emb_dim,
                BLOCK=self.emb_block,
                num_warps=4,
            )
            bias = self.proj2(self._mid_buf)
            _fast_add_argmax_1d(
                base[j],
                bias[0],
                self._add_pv,
                self._add_pi,
                self._tok_tmp,
                num_splits=32,
            )
            self.out_verify_buf[0, j + 1 : j + 2].copy_(self._tok_tmp)
            if j + 1 < W:
                self._gru_step_fused(
                    F.embedding(self._tok_tmp, self.embed_weight),
                    h_cur,
                    h_nxt,
                    first_step=False,
                )
                h_cur, h_nxt = h_nxt, h_cur

    @torch.inference_mode()
    def _capture_graph(self) -> None:
        self.meta_gpu[0] = 0
        self.meta_gpu[1] = 1
        self.meta_gpu[2] = 1
        self.anchor_buf.zero_()
        self.feat_buf.zero_()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._body()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._body()
        self._graph = g

    @torch.inference_mode()
    def prefill_block0(
        self, target_hidden: torch.Tensor, anchor_id: torch.Tensor, start: int
    ) -> torch.Tensor:
        W = self.block_size
        th_2d = target_hidden.squeeze(0).contiguous()
        n_in = th_2d.shape[0]
        th_raw = self.fc(th_2d)
        th_norm = sgl_kernel.rmsnorm(th_raw, self.hidden_norm_w, self.eps)
        th_q = th_s = None
        if self.precision == "fp8":
            th_q = torch.empty(
                (n_in, self.hidden_size), dtype=torch.float8_e4m3fn, device=self.dev
            )
            th_s = torch.empty((n_in, 1), dtype=torch.float32, device=self.dev)
            sgl_kernel.sgl_per_token_quant_fp8(th_norm, th_q, th_s)
        self.meta_cpu[0] = 0
        self.meta_cpu[1] = n_in
        self.meta_cpu[2] = start
        self.meta_gpu.copy_(self.meta_cpu, non_blocking=True)
        self.anchor_buf.copy_(anchor_id.view(1))
        self.block_buf.copy_(self.mask_block_const)
        self.block_buf[:1].copy_(self.anchor_buf)
        residual = F.embedding(self.block_buf, self.embed_weight)
        x_norm = self._x_norm
        sgl_kernel.rmsnorm(residual, self.layers[0].input_norm_w, self.eps, out=x_norm)
        for idx, layer in enumerate(self.layers):
            kv_ctx = (
                layer.kv_proj.forward_quantized(th_q, th_s)
                if self.precision == "fp8"
                else layer.kv_proj(th_norm)
            )
            k_norm_rope_scatter_prefill(
                kv_ctx,
                layer.k_norm_w,
                self.cos,
                self.sin,
                self.k_cache[idx],
                self.v_cache[idx],
                0,
                self.eps,
                self.num_kv_heads,
                self.head_dim,
            )
            qkv_noise = layer.qkv_proj(x_norm, self._fp8_h_q, self._fp8_h_s)
            qk_norm_rope_scatter_edit(
                qkv_noise,
                layer.q_norm_w,
                layer.k_norm_w,
                self.cos,
                self.sin,
                self._q_buf,
                self.k_cache[idx],
                self.v_cache[idx],
                self.meta_gpu,
                self.eps,
                self.num_q_heads,
                self.num_kv_heads,
                self.head_dim,
            )
            flash_gqa_attn(
                self._q_buf,
                self.k_cache[idx],
                self.v_cache[idx],
                self.meta_gpu,
                self._mid_o,
                self._mid_lse,
                self._attn_out,
                is_causal=False,
                num_splits=self.num_kv_splits,
            )
            o_out = layer.o_proj(
                self._attn_out.view(W, self.num_q_heads * self.head_dim),
                self._fp8_o_q,
                self._fp8_o_s,
            )
            sgl_kernel.fused_add_rmsnorm(o_out, residual, layer.post_norm_w, self.eps)
            gu = layer.gate_up_proj(o_out, self._fp8_h_q, self._fp8_h_s)
            sgl_kernel.silu_and_mul(gu, out=self._mlp_act)
            mlp_out = layer.down_proj(self._mlp_act, self._fp8_m_q, self._fp8_m_s)
            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < self.num_layers
                else self.final_norm_w
            )
            sgl_kernel.fused_add_rmsnorm(mlp_out, residual, next_norm_w, self.eps)
            x_norm = mlp_out
        base = self.target_head(x_norm.unsqueeze(0))
        first = base[:, :1, :].argmax(dim=-1)
        ids = [first]
        _, state = self.prefix_gru(
            self.target_embed(torch.cat([anchor_id.view(1, 1), first], dim=1))
        )
        for j in range(1, W):
            bias = self.model.embed_proj(
                torch.cat(
                    [x_norm[j : j + 1].unsqueeze(0), state.transpose(0, 1)], dim=-1
                )
            )
            cur = (base[:, j : j + 1, :] + bias).argmax(dim=-1)
            ids.append(cur)
            if j + 1 < W:
                _, state = self.prefix_gru(self.target_embed(cur), state)
        preds = torch.cat(ids, dim=1)
        self.out_verify_buf[0, :1].copy_(self.anchor_buf)
        self.out_verify_buf[0, 1:].copy_(preds[0])
        return self.out_verify_buf

    @torch.inference_mode()
    def draft_block(
        self,
        feat_full: torch.Tensor,
        anchor_id: torch.Tensor,
        old_start: int,
        ctx_len: int,
        start: int,
    ) -> torch.Tensor:
        f2d = feat_full.squeeze(0)
        if f2d.shape[0] == self.verify_width:
            self.feat_buf.copy_(f2d)
        else:
            self.feat_buf[:ctx_len].copy_(f2d[:ctx_len])
        self.anchor_buf.copy_(anchor_id.view(1))
        self.meta_cpu[0] = old_start
        self.meta_cpu[1] = ctx_len
        self.meta_cpu[2] = start
        self.meta_gpu.copy_(self.meta_cpu, non_blocking=True)
        self._graph.replay()
        return self.out_verify_buf


@torch.inference_mode()
def run_fast_domino_prompt(
    drafter: FastDominoDrafter,
    verifier,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    stop_ids: list[int],
):
    dev = input_ids.device
    W_v = drafter.verify_width
    n_in = input_ids.shape[1]
    max_length = n_in + max_new_tokens
    stop_set = set(stop_ids)
    output_ids = torch.empty((1, max_length + W_v + 1), dtype=torch.long, device=dev)
    verifier.reset()

    torch.cuda.synchronize()
    t_e2e_0 = time.perf_counter()
    nxt, target_hidden = verifier.prefill(input_ids)
    output_ids[:, :n_in] = input_ids
    anchor = nxt[:, -1:].contiguous()
    output_ids[:, n_in : n_in + 1] = anchor
    start = n_in
    verify_blk = drafter.prefill_block0(target_hidden, anchor, start)
    torch.cuda.synchronize()
    t_dec_0 = time.perf_counter()

    d_evs, v_evs, accs = [], [], []
    vs, ve = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    vs.record()
    posterior, feat = verifier.verify(verify_blk, start)
    ve.record()
    v_evs.append((vs, ve))

    while True:
        a = int((verify_blk[0, 1:] == posterior[0, :-1]).cumprod(dim=0).sum().item())
        accepted = a + 1
        output_ids[0, start : start + accepted] = verify_blk[0, :accepted]
        bonus = posterior[0, a : a + 1]
        output_ids[0, start + accepted] = bonus[0]
        old_start = start
        start += accepted
        accs.append(accepted)
        if any(
            int(t) in stop_set for t in output_ids[0, old_start : start + 1].tolist()
        ):
            break
        if start >= max_length:
            break
        ds, de = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        ds.record()
        verify_blk = drafter.draft_block(feat, bonus, old_start, accepted, start)
        de.record()
        d_evs.append((ds, de))
        vs, ve = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        vs.record()
        posterior, feat = verifier.verify(verify_blk, start)
        ve.record()
        v_evs.append((vs, ve))

    out = output_ids[:, : min(start + 1, max_length)]
    st_t = torch.tensor(stop_ids, device=dev)
    idx = torch.isin(out[0, n_in:], st_t).nonzero(as_tuple=True)[0]
    if idx.numel() > 0:
        out = out[:, : n_in + int(idx[0].item()) + 1]
    n_out = out.shape[1] - n_in
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    return {
        "n_out": n_out,
        "dec_s": t_end - t_dec_0,
        "e2e_s": t_end - t_e2e_0,
        "tau": st.mean(accs),
        "draft_ms": st.mean([s.elapsed_time(e) for s, e in d_evs]) if d_evs else 0.0,
        "verify_ms": st.mean([s.elapsed_time(e) for s, e in v_evs]),
        "ids": out[0, n_in:].tolist(),
    }


def load_hf_draft(ref: str, dev: torch.device):
    return (
        AutoModel.from_pretrained(ref, trust_remote_code=True, dtype=torch.bfloat16)
        .to(dev)
        .eval()
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="7-suite single-request benchmark for FastDEdit"
    )
    parser.add_argument(
        "--target", default="Qwen/Qwen3-4B", help="Target HF repo ID or local path"
    )
    parser.add_argument(
        "--dflash-w16",
        default="liddlefish/Qwen3-4B-DFlash-800K",
        help="DFlash W16 HF repo ID or local path",
    )
    parser.add_argument(
        "--dedit-w16",
        default="liddlefish/Qwen3-4B-DEdit-800K-W16",
        help="DEdit W16 HF repo ID or local path",
    )
    parser.add_argument(
        "--dedit-w32",
        default="liddlefish/Qwen3-4B-DEdit-800K-W32",
        help="DEdit W32 HF repo ID or local path",
    )
    parser.add_argument(
        "--domino-w16",
        default=None,
        help="Optional Domino W16 HF repo ID or local path",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO / "dedit" / "eval" / "qwen3-4b" / "manifests" / "screen.json",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["standard", "fast"],
        default=["standard", "fast"],
    )
    parser.add_argument(
        "--prompts-per-suite",
        type=int,
        default=4,
        help="Prompts per suite (4 x 7 = 28)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-len", type=int, default=3072)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--phys-gpu", type=int, default=0)
    parser.add_argument(
        "--max-temp",
        type=float,
        default=76.0,
        help="Thermal guard threshold (C) for fast target (0=disable)",
    )
    parser.add_argument(
        "--out-json", type=Path, default=HERE / "bench_results_7suite.json"
    )
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    print(
        f"Device: {torch.cuda.get_device_name(0)} | Target: {args.target}", flush=True
    )
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.target, attn_implementation="sdpa", dtype=torch.bfloat16
        )
        .to(dev)
        .eval()
    )
    dflash_w16 = load_hf_draft(args.dflash_w16, dev)
    dedit_w16 = load_hf_draft(args.dedit_w16, dev)
    dedit_w32 = load_hf_draft(args.dedit_w32, dev)
    domino_w16 = load_hf_draft(args.domino_w16, dev) if args.domino_w16 else None
    stop_ids = [tokenizer.eos_token_id]

    manifest = json.loads(args.manifest.read_text())
    prompts: list[tuple[str, torch.Tensor]] = []
    for suite in SUITES:
        for p in manifest["suites"][suite]["prompts"][: args.prompts_per_suite]:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p["turns"][0]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append((suite, tokenizer.encode(text, return_tensors="pt").to(dev)))

    max_len = ((args.max_len + 255) // 256) * 256
    specs = [
        ("Fast DFlash W16 (BF16)", dflash_w16, 16, 1, "bf16"),
        ("FastDEdit W16 P2 (BF16)", dedit_w16, 16, 2, "bf16"),
        ("FastDEdit W32 P2 (BF16)", dedit_w32, 32, 2, "bf16"),
        ("Fast DFlash W16 (FP8)", dflash_w16, 16, 1, "fp8"),
        ("FastDEdit W16 P1 (FP8)", dedit_w16, 16, 1, "fp8"),
        ("FastDEdit W16 P2 (FP8)", dedit_w16, 16, 2, "fp8"),
        ("FastDEdit W32 P1 (FP8)", dedit_w32, 32, 1, "fp8"),
        ("FastDEdit W32 P2 (FP8)", dedit_w32, 32, 2, "fp8"),
        ("FastDEdit W32 P3 (FP8)", dedit_w32, 32, 3, "fp8"),
    ]

    all_results = {
        "device": torch.cuda.get_device_name(0),
        "target": args.target,
        "n_prompts": len(prompts),
        "max_new_tokens": args.max_new_tokens,
        "repeats": args.repeats,
        "backends": {},
    }

    for backend in args.backends:
        use_fast = backend == "fast"
        tg = (
            FastGraphedTarget(
                target, dedit_w32.target_layer_ids, max_len=max_len, fixed_chunk=256
            )
            if use_fast
            else StandardGraphedTarget(
                target, dedit_w32.target_layer_ids, max_len=max_len
            )
        )
        widths = [1, 16, 32] + ([17] if domino_w16 is not None else [])
        for w in widths:
            tg.capture(w)

        guard_temp = args.max_temp if use_fast else 0.0
        drafters = {
            lbl: FastDEditDrafter(
                mdl, target, W, max_len, num_passes=npass, precision=prec
            )
            for lbl, mdl, W, npass, prec in specs
        }
        dom_drafter: Optional[FastDominoDrafter] = (
            FastDominoDrafter(domino_w16, target, max_len=max_len, precision="fp8")
            if domino_w16 is not None
            else None
        )

        # Warmup
        _ = ar_generate_fast(tg, prompts[0][1], 64, stop_ids)
        _ = fast_dedit_generate(drafters[specs[0][0]], tg, prompts[0][1], 64, stop_ids)
        if dom_drafter is not None:
            _ = run_fast_domino_prompt(dom_drafter, tg, prompts[0][1], 64, stop_ids)

        ar_dec, ar_e2e, ar_mac = [], [], []
        ar_outs: list[list[int]] = []
        stats = {
            lbl: {
                "dec": [],
                "e2e": [],
                "mac": [],
                "draft_ms": [],
                "verify_ms": [],
                "tau": 0.0,
                "outs": None,
                "W": W,
            }
            for lbl, _, W, _, _ in specs
        }
        dom_label = "FastDomino W16 (FP8+BF16)"
        if dom_drafter is not None:
            stats[dom_label] = {
                "dec": [],
                "e2e": [],
                "mac": [],
                "draft_ms": [],
                "verify_ms": [],
                "tau": 0.0,
                "outs": None,
                "W": 17,
            }

        for rep in range(args.repeats):
            _wait_cool(args.phys_gpu, guard_temp)
            tot_tok, tot_e2e, tot_dec = 0, 0.0, 0.0
            ar_runs = []
            for _, ids in prompts:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                r = ar_generate_fast(tg, ids, args.max_new_tokens, stop_ids)
                torch.cuda.synchronize()
                tot_e2e += time.perf_counter() - t0
                tot_dec += r.decode_time_s
                tot_tok += r.num_output_tokens
                ar_runs.append(r)
                if rep == 0:
                    ar_outs.append(r.output_ids[0, r.num_input_tokens :].tolist())
            ar_dec.append(tot_tok / tot_dec)
            ar_e2e.append(tot_tok / tot_e2e)
            ar_mac.append(
                1.0
                / st.mean(
                    [
                        st.mean(
                            [
                                ar_runs[i].time_per_output_token
                                for i, (su, _) in enumerate(prompts)
                                if su == suit
                            ]
                        )
                        for suit in SUITES
                    ]
                )
            )

            if dom_drafter is not None:
                _wait_cool(args.phys_gpu, guard_temp)
                runs = [
                    run_fast_domino_prompt(
                        dom_drafter, tg, ids, args.max_new_tokens, stop_ids
                    )
                    for _, ids in prompts
                ]
                s = stats[dom_label]
                tot_tok = sum(r["n_out"] for r in runs)
                s["dec"].append(tot_tok / sum(r["dec_s"] for r in runs))
                s["e2e"].append(tot_tok / sum(r["e2e_s"] for r in runs))
                s["mac"].append(
                    1.0
                    / st.mean(
                        [
                            st.mean(
                                [
                                    runs[i]["dec_s"] / runs[i]["n_out"]
                                    for i, (su, _) in enumerate(prompts)
                                    if su == suit
                                ]
                            )
                            for suit in SUITES
                        ]
                    )
                )
                s["draft_ms"].append(st.mean([r["draft_ms"] for r in runs]))
                s["verify_ms"].append(st.mean([r["verify_ms"] for r in runs]))
                s["tau"] = st.mean(
                    [
                        st.mean(
                            [
                                runs[i]["tau"]
                                for i, (su, _) in enumerate(prompts)
                                if su == suit
                            ]
                        )
                        for suit in SUITES
                    ]
                )
                if rep == 0:
                    s["outs"] = [r["ids"] for r in runs]

            for lbl, _, W, _, _ in specs:
                _wait_cool(args.phys_gpu, guard_temp)
                fd = drafters[lbl]
                tot_tok, tot_e2e, tot_dec = 0, 0.0, 0.0
                runs, outs = [], []
                for _, ids in prompts:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    r = fast_dedit_generate(
                        fd, tg, ids, args.max_new_tokens, stop_ids, record_events=True
                    )
                    torch.cuda.synchronize()
                    tot_e2e += time.perf_counter() - t0
                    tot_dec += r.decode_time_s
                    tot_tok += r.num_output_tokens
                    runs.append(r)
                    if rep == 0:
                        outs.append(r.output_ids[0, r.num_input_tokens :].tolist())
                s = stats[lbl]
                s["dec"].append(tot_tok / tot_dec)
                s["e2e"].append(tot_tok / tot_e2e)
                s["mac"].append(
                    1.0
                    / st.mean(
                        [
                            st.mean(
                                [
                                    runs[i].time_per_output_token
                                    for i, (su, _) in enumerate(prompts)
                                    if su == suit
                                ]
                            )
                            for suit in SUITES
                        ]
                    )
                )
                s["draft_ms"].append(
                    st.mean([st.mean(r.draft_ms) for r in runs if r.draft_ms])
                )
                s["verify_ms"].append(
                    st.mean([st.mean(r.verify_ms) for r in runs if r.verify_ms])
                )
                s["tau"] = st.mean(
                    [
                        st.mean(
                            [
                                st.mean(runs[i].acceptance_lengths)
                                for i, (su, _) in enumerate(prompts)
                                if su == suit
                            ]
                        )
                        for suit in SUITES
                    ]
                )
                if rep == 0:
                    s["outs"] = outs

        ar_dec_m, ar_dec_ci = ci95(ar_dec)
        ar_e2e_m, ar_e2e_ci = ci95(ar_e2e)
        ar_mac_m, ar_mac_ci = ci95(ar_mac)
        print(
            f"\n=== BACKEND: {backend} (n={len(prompts)}, {args.repeats} repeats, AR={ar_mac_m:.1f}±{ar_mac_ci:.1f} MacDec / {ar_dec_m:.1f}±{ar_dec_ci:.1f} Dec / {ar_e2e_m:.1f}±{ar_e2e_ci:.1f} E2E) ===",
            flush=True,
        )
        print(
            f"{'Method':26s} | {'tau':>5s} | {'Draft':>6s} | {'Verify':>6s} | {'MacDec (95% CI)':>15s} | {'Dec (95% CI)':>15s} | {'E2E (95% CI)':>15s} | {'SameW':>5s} | {'ARPar':>5s}"
        )
        print("-" * 124)

        same_w_ref: dict[int, list[list[int]]] = {}
        b_out = {
            "ar_mac_dec": ar_mac_m,
            "ar_mac_dec_ci95": ar_mac_ci,
            "ar_dec": ar_dec_m,
            "ar_dec_ci95": ar_dec_ci,
            "ar_e2e": ar_e2e_m,
            "ar_e2e_ci95": ar_e2e_ci,
            "cells": {},
        }
        ordered_labels = ([dom_label] if dom_drafter is not None else []) + [
            lbl for lbl, *_ in specs
        ]
        for lbl in ordered_labels:
            s = stats[lbl]
            W = s["W"]
            if W not in same_w_ref:
                same_w_ref[W] = s["outs"]
            par = sum(s["outs"][i] == same_w_ref[W][i] for i in range(len(prompts)))
            ar_par = sum(s["outs"][i] == ar_outs[i] for i in range(len(prompts)))
            dm, vm = st.mean(s["draft_ms"]), st.mean(s["verify_ms"])
            mac_m, mac_ci = ci95(s["mac"])
            dec_m, dec_ci = ci95(s["dec"])
            e2e_m, e2e_ci = ci95(s["e2e"])
            print(
                f"{lbl:26s} | {s['tau']:5.2f} | {dm:5.2f}m | {vm:5.2f}m | "
                f"{mac_m:7.1f} ± {mac_ci:5.1f} | {dec_m:7.1f} ± {dec_ci:5.1f} | {e2e_m:7.1f} ± {e2e_ci:5.1f} | "
                f"{par:2d}/{len(prompts)} | {ar_par:2d}/{len(prompts)}",
                flush=True,
            )
            b_out["cells"][lbl] = {
                "tau": s["tau"],
                "draft_ms": dm,
                "verify_ms": vm,
                "macro_dec_tok_s": mac_m,
                "macro_dec_ci95": mac_ci,
                "dec_tok_s": dec_m,
                "dec_ci95": dec_ci,
                "e2e_tok_s": e2e_m,
                "e2e_ci95": e2e_ci,
                "speedup_vs_ar_macro": mac_m / ar_mac_m,
                "speedup_vs_ar_pooled": dec_m / ar_dec_m,
                "same_width_parity": f"{par}/{len(prompts)}",
                "ar_parity": f"{ar_par}/{len(prompts)}",
            }

        all_results["backends"][backend] = b_out
        del drafters, dom_drafter, tg
        torch.cuda.empty_cache()

    args.out_json.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"\nSaved benchmark results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
