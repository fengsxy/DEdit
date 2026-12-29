"""Heterogeneous Multi-Batch Single-CUDA-Graph DEdit Engine (B = 1, 2, 4, 8, 16+).

Each batch slot b in [0, B) maintains its own independent sequence length, KV cache,
and acceptance length. Both the BF16 Target Verifier and the BF16/FP8 DEdit Drafter
execute inside ONE static CUDA Graph per batch size (zero length/ctx bucketing).
"""

from __future__ import annotations

from typing import Optional

import sgl_kernel
import torch
import torch.nn.functional as F

try:
    from .batched_kernels import (
        batched_flash_gqa_attn,
        batched_qk_norm_rope_scatter_edit,
        batched_qk_norm_rope_scatter_pass1,
    )
    from .fast_drafter import _FastDraftLayer
    from .fast_target import _FastTargetLayer
    from .kernels import (
        FastLinear,
        fast_argmax_2d,
        fused_add_rmsnorm_fp8_quant,
        fused_rmsnorm_fp8_quant,
        fused_silu_mul_fp8_quant,
        k_norm_rope_scatter_prefill,
        precompute_cos_sin,
    )
except ImportError:
    from batched_kernels import (
        batched_flash_gqa_attn,
        batched_qk_norm_rope_scatter_edit,
        batched_qk_norm_rope_scatter_pass1,
    )
    from fast_drafter import _FastDraftLayer
    from fast_target import _FastTargetLayer
    from kernels import (
        FastLinear,
        fast_argmax_2d,
        fused_add_rmsnorm_fp8_quant,
        fused_rmsnorm_fp8_quant,
        fused_silu_mul_fp8_quant,
        k_norm_rope_scatter_prefill,
        precompute_cos_sin,
    )


class BatchedFastTarget:
    """Single-CUDA-Graph BF16 fused Qwen3 target verifier supporting heterogeneous batch B."""

    def __init__(
        self,
        target_model,
        layer_ids: list[int],
        batch_size: int,
        max_len: int = 2560,
    ) -> None:
        self.B = int(batch_size)
        self.max_len = int(max_len)
        self.layer_ids = [int(x) for x in layer_ids]
        self._layer_to_slot = {lid: slot for slot, lid in enumerate(self.layer_ids)}
        self.num_kv_splits = max(4, 16 // max(1, self.B))

        cfg = target_model.config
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
        self.th_width = len(self.layer_ids) * self.hidden_size

        dev = next(target_model.parameters()).device
        self.dev = dev
        self.dtype = torch.bfloat16

        self.embed_weight = target_model.model.embed_tokens.weight.detach().contiguous()
        self.final_norm_w = target_model.model.norm.weight.detach().contiguous()
        self.lm_head = FastLinear(target_model.lm_head.weight, precision="bf16")

        self.layers: list[_FastTargetLayer] = []
        for layer in target_model.model.layers:
            attn, mlp = layer.self_attn, layer.mlp
            self.layers.append(
                _FastTargetLayer(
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
                        "bf16",
                    ),
                    o_proj=FastLinear(attn.o_proj.weight, "bf16"),
                    gate_up_proj=FastLinear(
                        torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], 0), "bf16"
                    ),
                    down_proj=FastLinear(mlp.down_proj.weight, "bf16"),
                )
            )

        self.cos, self.sin = precompute_cos_sin(
            max_len, self.head_dim, self.rope_theta, dev
        )
        self.k_cache = [
            torch.zeros(
                self.B,
                max_len,
                self.num_kv_heads,
                self.head_dim,
                dtype=self.dtype,
                device=dev,
            )
            for _ in range(self.num_layers)
        ]
        self.v_cache = [
            torch.zeros(
                self.B,
                max_len,
                self.num_kv_heads,
                self.head_dim,
                dtype=self.dtype,
                device=dev,
            )
            for _ in range(self.num_layers)
        ]
        self._meta_gpu = torch.zeros(self.B, 3, dtype=torch.int32, device=dev)
        self._meta_cpu = torch.zeros(self.B, 3, dtype=torch.int32, pin_memory=True)
        self._graphs: dict[int, dict] = {}
        self._pool = None

    @torch.inference_mode()
    def prefill_slot(
        self, slot_idx: int, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill one request slot b=slot_idx into k_cache[l][slot_idx, :n_in]."""
        ids = input_ids.view(-1)
        n_in = ids.shape[0]
        H = self.hidden_size
        HQ, HKV, D = self.num_q_heads, self.num_kv_heads, self.head_dim

        residual = F.embedding(ids, self.embed_weight)
        x_norm = sgl_kernel.rmsnorm(residual, self.layers[0].input_norm_w, self.eps)
        feat_out = torch.empty((n_in, self.th_width), dtype=self.dtype, device=self.dev)

        pos = torch.arange(n_in, device=self.dev)
        cos_p = self.cos[pos].unsqueeze(1)
        sin_p = self.sin[pos].unsqueeze(1)

        for idx, layer in enumerate(self.layers):
            qkv = layer.qkv_proj(x_norm)
            q_raw = qkv[:, : HQ * D].view(n_in, HQ, D)
            k_raw = qkv[:, HQ * D : (HQ + HKV) * D].view(n_in, HKV, D)
            v_raw = qkv[:, (HQ + HKV) * D :].view(n_in, HKV, D)

            q_n = sgl_kernel.rmsnorm(
                q_raw.reshape(-1, D), layer.q_norm_w, self.eps
            ).view(n_in, HQ, D)
            k_n = sgl_kernel.rmsnorm(
                k_raw.reshape(-1, D), layer.k_norm_w, self.eps
            ).view(n_in, HKV, D)

            q1, q2 = q_n[..., : D // 2].float(), q_n[..., D // 2 :].float()
            q_rot = torch.cat(
                [q1 * cos_p - q2 * sin_p, q2 * cos_p + q1 * sin_p], dim=-1
            ).to(self.dtype)
            k1, k2 = k_n[..., : D // 2].float(), k_n[..., D // 2 :].float()
            k_rot = torch.cat(
                [k1 * cos_p - k2 * sin_p, k2 * cos_p + k1 * sin_p], dim=-1
            ).to(self.dtype)

            self.k_cache[idx][slot_idx, :n_in].copy_(k_rot)
            self.v_cache[idx][slot_idx, :n_in].copy_(v_raw)

            q_sdpa = q_rot.transpose(0, 1).unsqueeze(0)
            k_sdpa = (
                k_rot.transpose(0, 1)
                .unsqueeze(0)
                .repeat_interleave(self.kv_groups, dim=1)
            )
            v_sdpa = (
                v_raw.transpose(0, 1)
                .unsqueeze(0)
                .repeat_interleave(self.kv_groups, dim=1)
            )
            attn_out = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa, is_causal=True
            )
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(n_in, HQ * D)

            o_out = layer.o_proj(attn_out)
            sgl_kernel.fused_add_rmsnorm(o_out, residual, layer.post_norm_w, self.eps)
            gu = layer.gate_up_proj(o_out)
            act = sgl_kernel.silu_and_mul(gu)
            mlp_out = layer.down_proj(act)

            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < self.num_layers
                else self.final_norm_w
            )
            sgl_kernel.fused_add_rmsnorm(mlp_out, residual, next_norm_w, self.eps)
            slot = self._layer_to_slot.get(idx)
            if slot is not None:
                feat_out[:, slot * H : (slot + 1) * H].copy_(residual)
            x_norm = mlp_out

        next_tok = self.lm_head(x_norm[-1:].contiguous()).argmax(dim=-1).view(1)
        return next_tok, feat_out

    def _run_verify_body(self, buf: dict, w: int) -> None:
        B = self.B
        M = B * w
        H = self.hidden_size
        HQ, HKV, D = self.num_q_heads, self.num_kv_heads, self.head_dim

        residual = F.embedding(buf["ids"].view(M), self.embed_weight)
        x_norm = buf["x_norm"]
        sgl_kernel.rmsnorm(residual, self.layers[0].input_norm_w, self.eps, out=x_norm)

        for idx, layer in enumerate(self.layers):
            qkv = layer.qkv_proj(x_norm)
            batched_qk_norm_rope_scatter_edit(
                qkv,
                layer.q_norm_w,
                layer.k_norm_w,
                self.cos,
                self.sin,
                buf["q_buf"],
                self.k_cache[idx],
                self.v_cache[idx],
                self._meta_gpu,
                self.eps,
                B,
                w,
                HQ,
                HKV,
                D,
            )
            batched_flash_gqa_attn(
                buf["q_buf"],
                self.k_cache[idx],
                self.v_cache[idx],
                self._meta_gpu,
                buf["mid_o"],
                buf["mid_lse"],
                buf["attn_out"],
                is_causal=True,
                num_splits=self.num_kv_splits,
            )
            o_out = layer.o_proj(buf["attn_out"].view(M, HQ * D))
            sgl_kernel.fused_add_rmsnorm(o_out, residual, layer.post_norm_w, self.eps)
            gu = layer.gate_up_proj(o_out)
            sgl_kernel.silu_and_mul(gu, out=buf["mlp_act"])
            mlp_out = layer.down_proj(buf["mlp_act"])

            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < self.num_layers
                else self.final_norm_w
            )
            sgl_kernel.fused_add_rmsnorm(mlp_out, residual, next_norm_w, self.eps)
            slot = self._layer_to_slot.get(idx)
            if slot is not None:
                buf["feat"][:, slot * H : (slot + 1) * H].copy_(residual)
            x_norm = mlp_out

        logits = self.lm_head(x_norm)
        fast_argmax_2d(
            logits, buf["arg_v"], buf["arg_i"], buf["post"].view(M), num_splits=8
        )

    @torch.inference_mode()
    def capture(self, width: int) -> None:
        if width in self._graphs:
            return
        w = int(width)
        B = self.B
        M = B * w
        dev = self.dev
        buf = {
            "ids": torch.zeros(B, w, dtype=torch.long, device=dev),
            "post": torch.zeros(B, w, dtype=torch.long, device=dev),
            "feat": torch.zeros(M, self.th_width, dtype=self.dtype, device=dev),
            "x_norm": torch.empty(M, self.hidden_size, dtype=self.dtype, device=dev),
            "q_buf": torch.empty(
                B, w, self.num_q_heads, self.head_dim, dtype=self.dtype, device=dev
            ),
            "attn_out": torch.empty(
                B, w, self.num_q_heads, self.head_dim, dtype=self.dtype, device=dev
            ),
            "mid_o": torch.empty(
                B,
                self.num_kv_heads,
                self.num_kv_splits,
                w * self.kv_groups,
                self.head_dim,
                dtype=torch.float32,
                device=dev,
            ),
            "mid_lse": torch.empty(
                B,
                self.num_kv_heads,
                self.num_kv_splits,
                w * self.kv_groups,
                dtype=torch.float32,
                device=dev,
            ),
            "mlp_act": torch.empty(
                M, self.intermediate_size, dtype=self.dtype, device=dev
            ),
            "arg_v": torch.empty(M, 8, dtype=torch.float32, device=dev),
            "arg_i": torch.empty(M, 8, dtype=torch.int32, device=dev),
        }
        self._meta_gpu.zero_()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._run_verify_body(buf, w)
        torch.cuda.current_stream().wait_stream(side)

        g = torch.cuda.CUDAGraph()
        if self._pool is None:
            with torch.cuda.graph(g):
                self._run_verify_body(buf, w)
            self._pool = g.pool()
        else:
            with torch.cuda.graph(g, pool=self._pool):
                self._run_verify_body(buf, w)
        buf["graph"] = g
        self._graphs[w] = buf

    @torch.inference_mode()
    def verify(
        self, ids: torch.Tensor, starts: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = ids.shape[1]
        buf = self._graphs[w]
        buf["ids"].copy_(ids)
        for b, s in enumerate(starts):
            self._meta_cpu[b, 0] = 0
            self._meta_cpu[b, 1] = 0
            self._meta_cpu[b, 2] = s
        self._meta_gpu.copy_(self._meta_cpu, non_blocking=True)
        buf["graph"].replay()
        return buf["post"], buf["feat"].view(self.B, w, self.th_width)


class BatchedFastDEditDrafter:
    """Single-CUDA-Graph heterogeneous multi-batch DEdit drafter (BF16 & Hopper FP8)."""

    def __init__(
        self,
        draft_model,
        target_model,
        batch_size: int,
        block_size: int,
        max_len: int,
        num_passes: int = 3,
        precision: str = "fp8",
    ) -> None:
        self.B = int(batch_size)
        self.block_size = int(block_size)
        self.max_len = int(max_len)
        self.num_passes = int(num_passes)
        self.precision = precision
        self.num_kv_splits = max(4, 16 // max(1, self.B))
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

        self.embed_weight = target_model.model.embed_tokens.weight.detach().contiguous()
        self.lm_head = FastLinear(
            target_model.lm_head.weight.detach(), precision=precision
        )

        self.fc = FastLinear(draft_model.fc.weight, precision=precision)
        self.hidden_norm_w = draft_model.hidden_norm.weight.detach().contiguous()
        self.final_norm_w = draft_model.norm.weight.detach().contiguous()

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
                self.B,
                max_len,
                self.num_kv_heads,
                self.head_dim,
                dtype=self.dtype,
                device=dev,
            )
            for _ in range(self.num_layers)
        ]
        self.v_cache = [
            torch.zeros(
                self.B,
                max_len,
                self.num_kv_heads,
                self.head_dim,
                dtype=self.dtype,
                device=dev,
            )
            for _ in range(self.num_layers)
        ]

        B, W = self.B, self.block_size
        M = B * W
        M_prop = B * (W - 1)

        self.feat_buf = torch.zeros(M, self.th_width, dtype=self.dtype, device=dev)
        self.anchor_buf = torch.zeros(B, 1, dtype=torch.long, device=dev)
        self.meta_gpu = torch.zeros(B, 3, dtype=torch.int32, device=dev)
        self.meta_cpu = torch.zeros(B, 3, dtype=torch.int32, pin_memory=True)
        self.mask_block_const = torch.full(
            (B, W), self.mask_token_id, dtype=torch.long, device=dev
        )
        self.block_buf = torch.full(
            (B, W), self.mask_token_id, dtype=torch.long, device=dev
        )
        self.out_block_buf = torch.full(
            (B, W), self.mask_token_id, dtype=torch.long, device=dev
        )

        self._q_buf = torch.empty(
            B, W, self.num_q_heads, self.head_dim, dtype=self.dtype, device=dev
        )
        self._attn_out = torch.empty(
            B, W, self.num_q_heads, self.head_dim, dtype=self.dtype, device=dev
        )
        self._mid_o = torch.empty(
            B,
            self.num_kv_heads,
            self.num_kv_splits,
            W * self.kv_groups,
            self.head_dim,
            dtype=torch.float32,
            device=dev,
        )
        self._mid_lse = torch.empty(
            B,
            self.num_kv_heads,
            self.num_kv_splits,
            W * self.kv_groups,
            dtype=torch.float32,
            device=dev,
        )
        self._x_norm = torch.empty(M, self.hidden_size, dtype=self.dtype, device=dev)
        self._th_norm = torch.empty(M, self.hidden_size, dtype=self.dtype, device=dev)
        self._mlp_act = torch.empty(
            M, self.intermediate_size, dtype=self.dtype, device=dev
        )

        # Indices to select positions 1..W-1 for all B rows in one fast gather
        prop_idx = []
        for b_i in range(B):
            for t_i in range(1, W):
                prop_idx.append(b_i * W + t_i)
        self._prop_idx = torch.tensor(prop_idx, dtype=torch.long, device=dev)

        self._arg_splits = 8
        self._arg_val = torch.empty(
            M_prop, self._arg_splits, dtype=torch.float32, device=dev
        )
        self._arg_idx = torch.empty(
            M_prop, self._arg_splits, dtype=torch.int32, device=dev
        )
        self._preds_buf = torch.empty(M_prop, dtype=torch.long, device=dev)

        self._fp8_h_q = torch.empty(
            M, self.hidden_size, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_h_s = torch.empty(M, 1, dtype=torch.float32, device=dev)
        self._fp8_th_q = torch.empty(
            M, self.hidden_size, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_th_s = torch.empty(M, 1, dtype=torch.float32, device=dev)
        self._fp8_o_q = torch.empty(
            M, self.num_q_heads * self.head_dim, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_o_s = torch.empty(M, 1, dtype=torch.float32, device=dev)
        self._fp8_m_q = torch.empty(
            M, self.intermediate_size, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_m_s = torch.empty(M, 1, dtype=torch.float32, device=dev)
        self._fp8_fc_q = torch.empty(
            M, self.th_width, dtype=torch.float8_e4m3fn, device=dev
        )
        self._fp8_fc_s = torch.empty(M, 1, dtype=torch.float32, device=dev)

        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._capture_graph()

    def _run_pass_bf16(self, is_pass1: bool) -> torch.Tensor:
        B, W = self.B, self.block_size
        M = B * W
        residual = F.embedding(self.block_buf.view(M), self.embed_weight)
        x_norm = self._x_norm
        sgl_kernel.rmsnorm(residual, self.layers[0].input_norm_w, self.eps, out=x_norm)

        for idx, layer in enumerate(self.layers):
            qkv_noise = layer.qkv_proj(x_norm)
            if is_pass1:
                kv_ctx = layer.kv_proj(self._th_norm)
                batched_qk_norm_rope_scatter_pass1(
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
                    B,
                    W,
                    self.num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                )
            else:
                batched_qk_norm_rope_scatter_edit(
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
                    B,
                    W,
                    self.num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                )
            batched_flash_gqa_attn(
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
                self._attn_out.view(M, self.num_q_heads * self.head_dim)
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

        h_prop = x_norm.index_select(0, self._prop_idx)
        logits = self.lm_head(h_prop)
        return fast_argmax_2d(
            logits, self._arg_val, self._arg_idx, self._preds_buf, self._arg_splits
        ).view(B, W - 1)

    def _run_pass_fp8(self, is_pass1: bool) -> torch.Tensor:
        B, W = self.B, self.block_size
        M = B * W
        residual = F.embedding(self.block_buf.view(M), self.embed_weight)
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
                kv_ctx = layer.kv_proj.forward_quantized(self._fp8_th_q, self._fp8_th_s)
                batched_qk_norm_rope_scatter_pass1(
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
                    B,
                    W,
                    self.num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                )
            else:
                batched_qk_norm_rope_scatter_edit(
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
                    B,
                    W,
                    self.num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                )
            batched_flash_gqa_attn(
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
                self._attn_out.view(M, self.num_q_heads * self.head_dim),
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
            mlp_out = layer.down_proj.forward_quantized(self._fp8_m_q, self._fp8_m_s)
            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < self.num_layers
                else self.final_norm_w
            )
            fused_add_rmsnorm_fp8_quant(
                mlp_out, residual, next_norm_w, self._fp8_h_q, self._fp8_h_s, self.eps
            )

        h_q = self._fp8_h_q.index_select(0, self._prop_idx)
        h_s = self._fp8_h_s.index_select(0, self._prop_idx)
        logits = self.lm_head.forward_quantized(h_q, h_s)
        return fast_argmax_2d(
            logits, self._arg_val, self._arg_idx, self._preds_buf, self._arg_splits
        ).view(B, W - 1)

    def _graph_body(self) -> None:
        if self.precision == "fp8":
            th_raw = self.fc(self.feat_buf, self._fp8_fc_q, self._fp8_fc_s)
            fused_rmsnorm_fp8_quant(
                th_raw, self.hidden_norm_w, self._fp8_th_q, self._fp8_th_s, self.eps
            )
            self.block_buf.copy_(self.mask_block_const)
            self.block_buf[:, :1].copy_(self.anchor_buf)
            preds = self._run_pass_fp8(is_pass1=True)
            for _ in range(1, self.num_passes):
                self.block_buf[:, 1:].copy_(preds)
                preds = self._run_pass_fp8(is_pass1=False)
        else:
            th_raw = self.fc(self.feat_buf)
            sgl_kernel.rmsnorm(th_raw, self.hidden_norm_w, self.eps, out=self._th_norm)
            self.block_buf.copy_(self.mask_block_const)
            self.block_buf[:, :1].copy_(self.anchor_buf)
            preds = self._run_pass_bf16(is_pass1=True)
            for _ in range(1, self.num_passes):
                self.block_buf[:, 1:].copy_(preds)
                preds = self._run_pass_bf16(is_pass1=False)

        self.out_block_buf[:, :1].copy_(self.anchor_buf)
        self.out_block_buf[:, 1:].copy_(preds)

    def _capture_graph(self) -> None:
        self.meta_gpu[:, 0] = 0
        self.meta_gpu[:, 1] = 1
        self.meta_gpu[:, 2] = 1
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
    def prefill_ctx_slot(self, slot_idx: int, feat_2d: torch.Tensor) -> None:
        """Populate draft KV cache [slot_idx, 0:n_in] for prompt slot_idx."""
        n_in = feat_2d.shape[0]
        th_raw = self.fc(feat_2d.contiguous())
        th_norm = sgl_kernel.rmsnorm(th_raw, self.hidden_norm_w, self.eps)
        th_q = th_s = None
        if self.precision == "fp8":
            th_q = torch.empty(
                (n_in, self.hidden_size), dtype=torch.float8_e4m3fn, device=self.dev
            )
            th_s = torch.empty((n_in, 1), dtype=torch.float32, device=self.dev)
            sgl_kernel.sgl_per_token_quant_fp8(th_norm, th_q, th_s)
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
                self.k_cache[idx][slot_idx],
                self.v_cache[idx][slot_idx],
                0,
                self.eps,
                self.num_kv_heads,
                self.head_dim,
            )

    @torch.inference_mode()
    def draft_batch(
        self,
        feat_3d: torch.Tensor,  # [B, W, th_width]
        anchors: torch.Tensor,  # [B, 1]
        old_starts: list[int],
        ctx_lens: list[int],
        starts: list[int],
    ) -> torch.Tensor:
        self.feat_buf.copy_(feat_3d.reshape(self.B * self.block_size, self.th_width))
        self.anchor_buf.copy_(anchors)
        for b in range(self.B):
            self.meta_cpu[b, 0] = old_starts[b]
            self.meta_cpu[b, 1] = ctx_lens[b]
            self.meta_cpu[b, 2] = starts[b]
        self.meta_gpu.copy_(self.meta_cpu, non_blocking=True)
        self._graph.replay()
        return self.out_block_buf
