"""Single-CUDA-Graph optimized DEdit drafter (BF16 & Hopper FP8, full vocabulary).

Key kernel-level optimizations over baseline GraphedMultiPass:
1. Cross-pass Context KV reuse: fc(target_hidden), hidden_norm, and context K/V
   projections run ONCE in Pass 1 and are reused from the static KV cache by
   all editing passes (Pass 2..K).
2. Dead fp32 softmax removed.
3. Zero-mask Split-KV GQA FlashDecoding Triton kernel reading exact dynamic
   kv_len = start + W from GPU memory (no 6144-slot padding, no repeat_kv).
4. Fused QK-RMSNorm + RoPE + KV-cache scatter Triton kernels (Pass 1 & Edit).
5. Fused QKV / Gate+Up projections + fused Add+RMSNorm+FP8Quant &
   SiLU+Mul+FP8Quant Triton kernels (eliminating 16 quant launches/pass in FP8).
6. Split-V parallel Triton argmax saturating all H100 SMs over the full
   target vocabulary (language-agnostic, verified in BF16 by the target model).
7. Single static CUDA Graph covering ALL context widths (1..W) and ALL sequence
   lengths (1..max_len) with zero bucketing and zero host allocations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sgl_kernel
import torch
import torch.nn.functional as F

try:
    from .kernels import (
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
except ImportError:
    from kernels import (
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


@dataclass
class _FastDraftLayer:
    input_norm_w: torch.Tensor
    post_norm_w: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    qkv_proj: FastLinear
    kv_proj: FastLinear
    o_proj: FastLinear
    gate_up_proj: FastLinear
    down_proj: FastLinear


class FastDEditDrafter:
    """Optimized single-CUDA-Graph multi-pass DEdit drafter."""

    def __init__(
        self,
        draft_model,
        target_model,
        block_size: int,
        max_len: int,
        num_passes: int = 3,
        precision: str = "bf16",
        lm_head_precision: Optional[str] = None,
        num_kv_splits: int = 16,
        reuse_ctx_kv: bool = True,
    ) -> None:
        if num_passes < 1:
            raise ValueError("num_passes must be >= 1")
        if precision not in ("bf16", "fp8"):
            raise ValueError(f"unsupported precision: {precision}")
        lm_prec = lm_head_precision or precision

        self.block_size = int(block_size)
        self.max_len = int(max_len)
        self.num_passes = int(num_passes)
        self.precision = precision
        self.lm_head_precision = lm_prec
        self.num_kv_splits = int(num_kv_splits)
        self.reuse_ctx_kv = bool(reuse_ctx_kv)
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

        dev = next(draft_model.parameters()).device
        self.dev = dev
        self.dtype = torch.bfloat16

        # Shared embeddings and full-vocabulary lm_head
        self.embed_weight = target_model.model.embed_tokens.weight.detach().contiguous()
        full_lm_w = target_model.lm_head.weight.detach()
        self.vocab_size = int(full_lm_w.shape[0])
        self.lm_head = FastLinear(full_lm_w, precision=lm_prec)

        # Context feature projection & final norm
        self.fc = FastLinear(draft_model.fc.weight, precision=precision)
        self.hidden_norm_w = draft_model.hidden_norm.weight.detach().contiguous()
        self.final_norm_w = draft_model.norm.weight.detach().contiguous()

        # Fused per-layer weights
        self.layers: list[_FastDraftLayer] = []
        for layer in draft_model.layers:
            attn = layer.self_attn
            mlp = layer.mlp
            qkv_w = torch.cat(
                [attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0
            )
            kv_w = torch.cat([attn.k_proj.weight, attn.v_proj.weight], dim=0)
            gu_w = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], dim=0)
            self.layers.append(
                _FastDraftLayer(
                    input_norm_w=layer.input_layernorm.weight.detach().contiguous(),
                    post_norm_w=layer.post_attention_layernorm.weight.detach().contiguous(),
                    q_norm_w=attn.q_norm.weight.detach().contiguous(),
                    k_norm_w=attn.k_norm.weight.detach().contiguous(),
                    qkv_proj=FastLinear(qkv_w, precision=precision),
                    kv_proj=FastLinear(kv_w, precision=precision),
                    o_proj=FastLinear(attn.o_proj.weight, precision=precision),
                    gate_up_proj=FastLinear(gu_w, precision=precision),
                    down_proj=FastLinear(mlp.down_proj.weight, precision=precision),
                )
            )

        # Precomputed RoPE tables
        self.cos, self.sin = precompute_cos_sin(
            max_len, self.head_dim, self.rope_theta, dev
        )

        # Static KV caches: [max_len, Hkv, D] per layer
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

        # Static I/O buffers for the single CUDA Graph
        W = self.block_size
        self.feat_buf = torch.zeros(W, self.th_width, dtype=self.dtype, device=dev)
        self.anchor_buf = torch.zeros(1, dtype=torch.long, device=dev)
        self.meta_gpu = torch.zeros(3, dtype=torch.int32, device=dev)
        self.meta_cpu = torch.zeros(3, dtype=torch.int32, pin_memory=True)
        self.mask_block_const = torch.full(
            (W,), self.mask_token_id, dtype=torch.long, device=dev
        )
        self.block_buf = torch.full(
            (W,), self.mask_token_id, dtype=torch.long, device=dev
        )
        self.out_block_buf = torch.full(
            (1, W), self.mask_token_id, dtype=torch.long, device=dev
        )

        # Static scratch buffers for kernels (zero alloc inside graph)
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
        self._th_norm = torch.empty(W, self.hidden_size, dtype=self.dtype, device=dev)
        self._mlp_act = torch.empty(
            W, self.intermediate_size, dtype=self.dtype, device=dev
        )

        # Split-V parallel argmax scratch buffers (M = W - 1)
        self._arg_splits = 8
        self._arg_val = torch.empty(
            W - 1, self._arg_splits, dtype=torch.float32, device=dev
        )
        self._arg_idx = torch.empty(
            W - 1, self._arg_splits, dtype=torch.int32, device=dev
        )
        self._preds_buf = torch.empty(W - 1, dtype=torch.long, device=dev)

        # Scratch FP8 quant buffers
        self._fp8_h_q = torch.empty(
            W, self.hidden_size, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_h_s = torch.empty(W, 1, dtype=torch.float32, device=dev)
        self._fp8_th_q = torch.empty(
            W, self.hidden_size, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_th_s = torch.empty(W, 1, dtype=torch.float32, device=dev)
        self._fp8_o_q = torch.empty(
            W, self.num_q_heads * self.head_dim, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_o_s = torch.empty(W, 1, dtype=torch.float32, device=dev)
        self._fp8_m_q = torch.empty(
            W, self.intermediate_size, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_m_s = torch.empty(W, 1, dtype=torch.float32, device=dev)
        self._fp8_fc_q = torch.empty(
            W, self.th_width, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_fc_s = torch.empty(W, 1, dtype=torch.float32, device=dev)

        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._capture_graph()

    def _run_pass_layers_bf16(
        self, block_ids: torch.Tensor, is_pass1: bool, th_norm=None
    ) -> torch.Tensor:
        W = self.block_size
        residual = F.embedding(block_ids, self.embed_weight)
        x_norm = self._x_norm
        sgl_kernel.rmsnorm(residual, self.layers[0].input_norm_w, self.eps, out=x_norm)

        for idx, layer in enumerate(self.layers):
            qkv_noise = layer.qkv_proj(x_norm)
            if is_pass1:
                kv_ctx = layer.kv_proj(th_norm)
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
            else:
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
                self._attn_out.view(W, self.num_q_heads * self.head_dim)
            )
            sgl_kernel.fused_add_rmsnorm(o_out, residual, layer.post_norm_w, self.eps)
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

        # x_norm[1:] is already contiguous [W-1, H]
        logits = self.lm_head(x_norm[1:])
        return fast_argmax_2d(
            logits,
            self._arg_val,
            self._arg_idx,
            self._preds_buf,
            num_splits=self._arg_splits,
        )

    def _run_pass_layers_fp8(
        self, block_ids: torch.Tensor, is_pass1: bool, th_q=None, th_s=None
    ) -> torch.Tensor:
        """Fully fused FP8 pass: Add+RMSNorm+FP8Quant and SiLU+Mul+FP8Quant in single kernels."""
        W = self.block_size
        residual = F.embedding(block_ids, self.embed_weight)
        fused_rmsnorm_fp8_quant(
            residual,
            self.layers[0].input_norm_w,
            self._fp8_h_q,
            self._fp8_h_s,
            self.eps,
        )

        for idx, layer in enumerate(self.layers):
            qkv_noise = layer.qkv_proj.forward_quantized(self._fp8_h_q, self._fp8_h_s)
            if is_pass1:
                kv_ctx = layer.kv_proj.forward_quantized(th_q, th_s)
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
            else:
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
            # Single fused kernel: residual += o_out; post_norm -> FP8!
            fused_add_rmsnorm_fp8_quant(
                o_out,
                residual,
                layer.post_norm_w,
                self._fp8_h_q,
                self._fp8_h_s,
                self.eps,
            )
            gu = layer.gate_up_proj.forward_quantized(self._fp8_h_q, self._fp8_h_s)
            # Single fused kernel: silu(gate)*up -> FP8!
            fused_silu_mul_fp8_quant(gu, self._fp8_m_q, self._fp8_m_s)
            mlp_out = layer.down_proj.forward_quantized(self._fp8_m_q, self._fp8_m_s)

            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < self.num_layers
                else self.final_norm_w
            )
            if idx + 1 == self.num_layers and self.lm_head_precision == "bf16":
                sgl_kernel.fused_add_rmsnorm(mlp_out, residual, next_norm_w, self.eps)
                logits = self.lm_head(mlp_out[1:])
                return fast_argmax_2d(
                    logits,
                    self._arg_val,
                    self._arg_idx,
                    self._preds_buf,
                    num_splits=self._arg_splits,
                )
            # Single fused kernel: residual += mlp_out; next_norm (or final_norm) -> FP8!
            fused_add_rmsnorm_fp8_quant(
                mlp_out, residual, next_norm_w, self._fp8_h_q, self._fp8_h_s, self.eps
            )

        # self._fp8_h_q[1:] and self._fp8_h_s[1:] are already contiguous [W-1, H] and [W-1, 1]!
        logits = self.lm_head.forward_quantized(self._fp8_h_q[1:], self._fp8_h_s[1:])
        return fast_argmax_2d(
            logits,
            self._arg_val,
            self._arg_idx,
            self._preds_buf,
            num_splits=self._arg_splits,
        )

    def _graph_body(self) -> None:
        # 1. Compute fc(feat) + hidden_norm ONCE if reuse_ctx_kv=True, else per pass (ablation)
        if self.precision == "fp8":
            th_raw = self.fc(self.feat_buf, self._fp8_fc_q, self._fp8_fc_s)
            fused_rmsnorm_fp8_quant(
                th_raw, self.hidden_norm_w, self._fp8_th_q, self._fp8_th_s, self.eps
            )
            self.block_buf.copy_(self.mask_block_const)
            self.block_buf[:1].copy_(self.anchor_buf)
            preds = self._run_pass_layers_fp8(
                self.block_buf, is_pass1=True, th_q=self._fp8_th_q, th_s=self._fp8_th_s
            )
            for _ in range(1, self.num_passes):
                self.block_buf[1:].copy_(preds)
                if self.reuse_ctx_kv:
                    preds = self._run_pass_layers_fp8(self.block_buf, is_pass1=False)
                else:
                    th_raw = self.fc(self.feat_buf, self._fp8_fc_q, self._fp8_fc_s)
                    fused_rmsnorm_fp8_quant(
                        th_raw,
                        self.hidden_norm_w,
                        self._fp8_th_q,
                        self._fp8_th_s,
                        self.eps,
                    )
                    preds = self._run_pass_layers_fp8(
                        self.block_buf,
                        is_pass1=True,
                        th_q=self._fp8_th_q,
                        th_s=self._fp8_th_s,
                    )
        else:
            th_raw = self.fc(self.feat_buf)
            sgl_kernel.rmsnorm(th_raw, self.hidden_norm_w, self.eps, out=self._th_norm)
            self.block_buf.copy_(self.mask_block_const)
            self.block_buf[:1].copy_(self.anchor_buf)
            preds = self._run_pass_layers_bf16(
                self.block_buf, is_pass1=True, th_norm=self._th_norm
            )
            for _ in range(1, self.num_passes):
                self.block_buf[1:].copy_(preds)
                if self.reuse_ctx_kv:
                    preds = self._run_pass_layers_bf16(self.block_buf, is_pass1=False)
                else:
                    th_raw = self.fc(self.feat_buf)
                    sgl_kernel.rmsnorm(
                        th_raw, self.hidden_norm_w, self.eps, out=self._th_norm
                    )
                    preds = self._run_pass_layers_bf16(
                        self.block_buf, is_pass1=True, th_norm=self._th_norm
                    )

        self.out_block_buf[0, :1].copy_(self.anchor_buf)
        self.out_block_buf[0, 1:].copy_(preds)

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
                self._graph_body()
        torch.cuda.current_stream().wait_stream(side)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._graph_body()
        self._graph = g

    @torch.inference_mode()
    def prefill_pass1(
        self, target_hidden: torch.Tensor, anchor_id: torch.Tensor, start: int
    ) -> torch.Tensor:
        """Run prompt-wide Pass 1 eagerly (arbitrary prompt length n_in == start)."""
        W = self.block_size
        th_2d = target_hidden.squeeze(0).contiguous()
        n_in = th_2d.shape[0]
        assert n_in == start, f"expected target_hidden len {n_in} == start {start}"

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
            if self.precision == "fp8":
                kv_ctx = layer.kv_proj.forward_quantized(th_q, th_s)
            else:
                kv_ctx = layer.kv_proj(th_norm)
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

        logits = self.lm_head(x_norm[1:])
        preds = fast_argmax_2d(
            logits,
            self._arg_val,
            self._arg_idx,
            self._preds_buf,
            num_splits=self._arg_splits,
        )
        self.out_block_buf[0, :1].copy_(self.anchor_buf)
        self.out_block_buf[0, 1:].copy_(preds)
        return preds

    @torch.inference_mode()
    def prefill_edit_passes(self, preds: torch.Tensor) -> torch.Tensor:
        """Run Pass 2..K for the first block (reusing the prompt KV already in cache)."""
        for _ in range(1, self.num_passes):
            self.block_buf[1:].copy_(preds)
            if self.precision == "fp8":
                preds = self._run_pass_layers_fp8(self.block_buf, is_pass1=False)
            else:
                preds = self._run_pass_layers_bf16(self.block_buf, is_pass1=False)
        self.out_block_buf[0, :1].copy_(self.anchor_buf)
        self.out_block_buf[0, 1:].copy_(preds)
        return self.out_block_buf

    @torch.inference_mode()
    def draft_block(
        self,
        feat_full: torch.Tensor,
        anchor_id: torch.Tensor,
        old_start: int,
        ctx_len: int,
        start: int,
    ) -> torch.Tensor:
        """Replay the single static CUDA Graph for all passes (P1..PK)."""
        f2d = feat_full.squeeze(0)
        if f2d.shape[0] == self.block_size:
            self.feat_buf.copy_(f2d)
        else:
            self.feat_buf[:ctx_len].copy_(f2d[:ctx_len])
        self.anchor_buf.copy_(anchor_id.view(1))
        self.meta_cpu[0] = old_start
        self.meta_cpu[1] = ctx_len
        self.meta_cpu[2] = start
        self.meta_gpu.copy_(self.meta_cpu, non_blocking=True)
        self._graph.replay()
        return self.out_block_buf
