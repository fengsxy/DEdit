"""Single-CUDA-Graph BF16 Qwen3 Target Verifier (and StandardGraphedTarget adapter).

FastGraphedTarget fuses QKV/Gate+Up projections, sgl_kernel RMSNorm & SiLU-Mul,
and uses our dynamic-kv_len Split-KV causal GQA Triton kernel so a single static
CUDA graph per verification width (w=1, 16, 17, 32) covers ALL sequence lengths
without length bucketing.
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
        flash_gqa_attn,
        precompute_cos_sin,
        qk_norm_rope_scatter_edit,
    )
except ImportError:
    from kernels import (
        FastLinear,
        flash_gqa_attn,
        precompute_cos_sin,
        qk_norm_rope_scatter_edit,
    )


@dataclass
class _FastTargetLayer:
    input_norm_w: torch.Tensor
    post_norm_w: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    qkv_proj: FastLinear
    o_proj: FastLinear
    gate_up_proj: FastLinear
    down_proj: FastLinear


class FastGraphedTarget:
    """Pure-BF16 fused single-CUDA-Graph Qwen3 target verifier."""

    def __init__(
        self,
        target_model,
        layer_ids: list[int],
        max_len: int = 4096,
        num_kv_splits: int = 16,
        fixed_chunk: int = 256,
    ) -> None:
        self.t = target_model
        self.layer_ids = [int(x) for x in layer_ids]
        self._layer_to_slot = {lid: slot for slot, lid in enumerate(self.layer_ids)}
        self.max_len = int(max_len)
        self.num_kv_splits = int(num_kv_splits)
        self.fixed_chunk = int(fixed_chunk)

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
            attn = layer.self_attn
            mlp = layer.mlp
            qkv_w = torch.cat(
                [attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0
            )
            gu_w = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], dim=0)
            self.layers.append(
                _FastTargetLayer(
                    input_norm_w=layer.input_layernorm.weight.detach().contiguous(),
                    post_norm_w=layer.post_attention_layernorm.weight.detach().contiguous(),
                    q_norm_w=attn.q_norm.weight.detach().contiguous(),
                    k_norm_w=attn.k_norm.weight.detach().contiguous(),
                    qkv_proj=FastLinear(qkv_w, precision="bf16"),
                    o_proj=FastLinear(attn.o_proj.weight, precision="bf16"),
                    gate_up_proj=FastLinear(gu_w, precision="bf16"),
                    down_proj=FastLinear(mlp.down_proj.weight, precision="bf16"),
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
        self._meta_gpu = torch.zeros(3, dtype=torch.int32, device=dev)
        self._meta_cpu = torch.zeros(3, dtype=torch.int32, pin_memory=True)
        self._graphs: dict[int, dict] = {}
        self._pool = None

    def reset(self) -> None:
        # Stale slots beyond kv_len are never read by causal/prefix attention
        pass

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Eager fused prefill populating static KV cache [0 : n_in].

        Returns:
            next_token: [1, 1] argmax token from last prompt position
            feat:       [1, n_in, th_width] concatenated target layer hidden states
        """
        ids = input_ids.view(-1)
        n_in = ids.shape[0]
        H = self.hidden_size
        HQ, HKV, D = self.num_q_heads, self.num_kv_heads, self.head_dim

        residual = F.embedding(ids, self.embed_weight)
        x_norm = sgl_kernel.rmsnorm(residual, self.layers[0].input_norm_w, self.eps)
        feat_out = torch.empty(
            (1, n_in, self.th_width), dtype=self.dtype, device=self.dev
        )

        pos = torch.arange(n_in, device=self.dev)
        cos_p = self.cos[pos].unsqueeze(1)  # [n_in, 1, D//2]
        sin_p = self.sin[pos].unsqueeze(1)

        for idx, layer in enumerate(self.layers):
            qkv = layer.qkv_proj(x_norm)
            q_raw = qkv[:, : HQ * D].view(n_in, HQ, D)
            k_raw = qkv[:, HQ * D : (HQ + HKV) * D].view(n_in, HKV, D)
            v_raw = qkv[:, (HQ + HKV) * D :].view(n_in, HKV, D)

            # QK-RMSNorm
            q_n = sgl_kernel.rmsnorm(
                q_raw.reshape(-1, D), layer.q_norm_w, self.eps
            ).view(n_in, HQ, D)
            k_n = sgl_kernel.rmsnorm(
                k_raw.reshape(-1, D), layer.k_norm_w, self.eps
            ).view(n_in, HKV, D)

            # NeoX RoPE
            q1, q2 = q_n[..., : D // 2].float(), q_n[..., D // 2 :].float()
            q_rot = torch.cat(
                [q1 * cos_p - q2 * sin_p, q2 * cos_p + q1 * sin_p], dim=-1
            ).to(self.dtype)
            k1, k2 = k_n[..., : D // 2].float(), k_n[..., D // 2 :].float()
            k_rot = torch.cat(
                [k1 * cos_p - k2 * sin_p, k2 * cos_p + k1 * sin_p], dim=-1
            ).to(self.dtype)

            self.k_cache[idx][:n_in].copy_(k_rot)
            self.v_cache[idx][:n_in].copy_(v_raw)

            # Causal SDPA (FlashAttention/cuDNN backend, no explicit mask)
            q_sdpa = q_rot.transpose(0, 1).unsqueeze(0)  # [1, HQ, n_in, D]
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
                feat_out[0, :, slot * H : (slot + 1) * H].copy_(residual)
            x_norm = mlp_out

        # Last token logits
        last_h = x_norm[-1:].contiguous()
        next_tok = self.lm_head(last_h).argmax(dim=-1).view(1, 1)
        return next_tok, feat_out

    def _run_verify_body(self, b: dict, w: int) -> None:
        H = self.hidden_size
        HQ, HKV, D = self.num_q_heads, self.num_kv_heads, self.head_dim

        residual = F.embedding(b["ids"].view(w), self.embed_weight)
        x_norm = b["x_norm"]
        sgl_kernel.rmsnorm(residual, self.layers[0].input_norm_w, self.eps, out=x_norm)

        for idx, layer in enumerate(self.layers):
            qkv = layer.qkv_proj(x_norm)
            qk_norm_rope_scatter_edit(
                qkv,
                layer.q_norm_w,
                layer.k_norm_w,
                self.cos,
                self.sin,
                b["q_buf"],
                self.k_cache[idx],
                self.v_cache[idx],
                self._meta_gpu,
                self.eps,
                HQ,
                HKV,
                D,
            )
            flash_gqa_attn(
                b["q_buf"],
                self.k_cache[idx],
                self.v_cache[idx],
                self._meta_gpu,
                b["mid_o"],
                b["mid_lse"],
                b["attn_out"],
                is_causal=True,
                num_splits=self.num_kv_splits,
                fixed_chunk=self.fixed_chunk,
            )
            o_out = layer.o_proj(b["attn_out"].view(w, HQ * D))
            sgl_kernel.fused_add_rmsnorm(o_out, residual, layer.post_norm_w, self.eps)
            gu = layer.gate_up_proj(o_out)
            sgl_kernel.silu_and_mul(gu, out=b["mlp_act"])
            mlp_out = layer.down_proj(b["mlp_act"])

            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < self.num_layers
                else self.final_norm_w
            )
            sgl_kernel.fused_add_rmsnorm(mlp_out, residual, next_norm_w, self.eps)
            slot = self._layer_to_slot.get(idx)
            if slot is not None:
                b["feat"][0, :, slot * H : (slot + 1) * H].copy_(residual)
            x_norm = mlp_out

        logits = self.lm_head(x_norm)
        b["post"].copy_(logits.argmax(dim=-1).view(1, w))

    @torch.inference_mode()
    def capture(self, width: int) -> None:
        if width in self._graphs:
            return
        w = int(width)
        dev = self.dev
        b = {
            "ids": torch.zeros(1, w, dtype=torch.long, device=dev),
            "post": torch.zeros(1, w, dtype=torch.long, device=dev),
            "feat": torch.zeros(1, w, self.th_width, dtype=self.dtype, device=dev),
            "x_norm": torch.empty(w, self.hidden_size, dtype=self.dtype, device=dev),
            "q_buf": torch.empty(
                w, self.num_q_heads, self.head_dim, dtype=self.dtype, device=dev
            ),
            "attn_out": torch.empty(
                w, self.num_q_heads, self.head_dim, dtype=self.dtype, device=dev
            ),
            "mid_o": torch.empty(
                self.num_kv_heads,
                self.num_kv_splits,
                w * self.kv_groups,
                self.head_dim,
                dtype=torch.float32,
                device=dev,
            ),
            "mid_lse": torch.empty(
                self.num_kv_heads,
                self.num_kv_splits,
                w * self.kv_groups,
                dtype=torch.float32,
                device=dev,
            ),
            "mlp_act": torch.empty(
                w, self.intermediate_size, dtype=self.dtype, device=dev
            ),
        }
        self._meta_gpu[0] = 0
        self._meta_gpu[1] = 0
        self._meta_gpu[2] = 0

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._run_verify_body(b, w)
        torch.cuda.current_stream().wait_stream(side)

        g = torch.cuda.CUDAGraph()
        if self._pool is None:
            with torch.cuda.graph(g):
                self._run_verify_body(b, w)
            self._pool = g.pool()
        else:
            with torch.cuda.graph(g, pool=self._pool):
                self._run_verify_body(b, w)
        b["graph"] = g
        self._graphs[w] = b

    @torch.inference_mode()
    def verify(
        self, ids: torch.Tensor, start: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = ids.shape[1]
        b = self._graphs.get(w)
        if b is None:
            self.capture(w)
            b = self._graphs[w]
        b["ids"].copy_(ids)
        self._meta_cpu[0] = 0
        self._meta_cpu[1] = 0
        self._meta_cpu[2] = start
        self._meta_gpu.copy_(self._meta_cpu, non_blocking=True)
        b["graph"].replay()
        return b["post"], b["feat"]


_STD_BUCKET = 256


def _make_bucket_layer_cls(base_cls):
    class _BucketLayer(base_cls):
        view_len: Optional[int] = None

        def update(self, key_states, value_states, cache_kwargs=None):
            k, v = super().update(key_states, value_states, cache_kwargs)
            L = self.view_len or self.max_cache_len
            return k[:, :, :L], v[:, :, :L]

        def get_mask_sizes(self, cache_position):
            return (self.view_len or self.max_cache_len), 0

    return _BucketLayer


def _extract_context_feature(hidden_states, layer_ids: list[int]) -> torch.Tensor:
    return torch.cat([hidden_states[lid + 1] for lid in layer_ids], dim=-1)


class StandardGraphedTarget:
    """Default unmodified HuggingFace target verifier wrapped in bucketed CUDA Graphs.

    Runs the exact stock HuggingFace model forward pass (no custom target kernels)
    with a bucketed StaticCache so only the DEdit drafter is kernel-accelerated.
    """

    def __init__(
        self,
        target_model,
        layer_ids: list[int],
        max_len: int = 4096,
    ) -> None:
        from transformers import StaticCache
        from transformers.cache_utils import StaticLayer

        if max_len % _STD_BUCKET != 0:
            raise ValueError(f"max_len ({max_len}) must be a multiple of {_STD_BUCKET}")
        self.t = target_model
        self.layer_ids = [int(x) for x in layer_ids]
        self.dev = next(target_model.parameters()).device
        self.max_len = int(max_len)
        self.cache = StaticCache(config=target_model.config, max_cache_len=self.max_len)

        bucket_cls = _make_bucket_layer_cls(StaticLayer)
        for layer in self.cache.layers:
            if type(layer) is not StaticLayer:
                raise RuntimeError(f"unexpected cache layer type: {type(layer)}")
            layer.__class__ = bucket_cls

        self._g: dict[
            tuple[int, int], tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]
        ] = {}
        self._pool = None

    def _set_view(self, L: int) -> None:
        for layer in self.cache.layers:
            layer.view_len = L

    def _bucket(self, end: int) -> int:
        return min(self.max_len, -(-end // _STD_BUCKET) * _STD_BUCKET)

    def reset(self) -> None:
        self.cache.reset()

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = input_ids.shape[1]
        self._set_view(self._bucket(n))
        cp = torch.arange(n, device=self.dev)
        out = self.t(
            input_ids,
            position_ids=cp.unsqueeze(0),
            cache_position=cp,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
        )
        return out.logits.argmax(dim=-1), _extract_context_feature(
            out.hidden_states, self.layer_ids
        )

    def _fwd(self, b: dict[str, torch.Tensor]) -> None:
        out = self.t(
            b["ids"],
            position_ids=b["pos"],
            cache_position=b["cpos"],
            past_key_values=self.cache,
            use_cache=True,
            output_hidden_states=True,
        )
        b["post"].copy_(out.logits.argmax(dim=-1))
        b["feat"].copy_(_extract_context_feature(out.hidden_states, self.layer_ids))

    @torch.inference_mode()
    def capture(self, width: int) -> None:
        for L in range(_STD_BUCKET, self.max_len + 1, _STD_BUCKET):
            self._capture_bucket(int(width), L)

    def _capture_bucket(self, width: int, L: int):
        if (width, L) in self._g:
            return self._g[(width, L)]
        self._set_view(L)
        H = int(self.t.config.hidden_size) * len(self.layer_ids)
        b = {
            "ids": torch.zeros(1, width, dtype=torch.long, device=self.dev),
            "pos": torch.arange(width, device=self.dev).unsqueeze(0).clone(),
            "cpos": torch.arange(width, device=self.dev),
            "post": torch.zeros(1, width, dtype=torch.long, device=self.dev),
            "feat": torch.zeros(1, width, H, dtype=self.t.dtype, device=self.dev),
        }
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._fwd(b)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        if self._pool is None:
            with torch.cuda.graph(g):
                self._fwd(b)
            self._pool = g.pool()
        else:
            with torch.cuda.graph(g, pool=self._pool):
                self._fwd(b)
        self._g[(width, L)] = (g, b)
        return g, b

    @torch.inference_mode()
    def verify(
        self, ids: torch.Tensor, start: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = ids.shape[1]
        L = self._bucket(start + w)
        g, b = self._g.get((w, L)) or self._capture_bucket(w, L)
        b["ids"].copy_(ids)
        cpos = torch.arange(start, start + w, device=self.dev)
        b["pos"].copy_(cpos.unsqueeze(0))
        b["cpos"].copy_(cpos)
        g.replay()
        return b["post"], b["feat"]
