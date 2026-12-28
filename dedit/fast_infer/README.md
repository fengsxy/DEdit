# FastDEdit: Full-CUDA-Graph Kernel-Optimized DEdit Inference

`dedit/fast_infer/` provides a zero-retraining, **100% lossless** single-CUDA-Graph inference engine for **DEdit** (and DFlash) designed for real low-latency production serving where **both the target verifier and the drafter run under CUDA Graphs** (no reliance on eager-target CPU enqueue-ahead overlap).

## Why Kernel Optimization Matters for DEdit

In the original paper evaluation (drafter CUDA Graph + eager HF target), CPU host enqueue-ahead partially hid the ~3.0 ms/pass drafter latency behind eager target kernel submission. When the target verifier is **also** CUDA-graphed (or served in a production engine), there is no host enqueue-ahead overlap: the unoptimized baseline DEdit drafter takes **9.2 ms** for 3 passes (`3.0 ms/pass`), making P2/P3 **slower** than P1 (`-18%` to `-34%`).

Profiling on H100 NVL showed that >75% of baseline drafter latency was wasted on:
- Redundant `fc(target_hidden)` + `hidden_norm` + context K/V projections on Pass 2..K;
- A dead fp32 softmax (`logits1.float().softmax(-1)`) left in the graph;
- Full 4096/6144-slot additive-masked SDPA with `repeat_kv`;
- Unfused RMSNorm, residual add, RoPE, KV scatter, SiLU-Mul, and under-utilized `argmax`;
- 778 MB/pass BF16 `lm_head` + 1.01 GB/pass BF16 drafter layer reads (100% HBM-bandwidth bound at small batch).

## Kernel-Level Optimizations Implemented

All optimizations require **zero retraining** and preserve **exact lossless target verification** (target always verifies in BF16 over the full vocabulary):

1. **Cross-Pass Context KV Cache Reuse**: `fc(target_hidden)`, `hidden_norm`, and context K/V projections run **once** in Pass 1 and are reused from the static KV cache by all editing passes (Pass 2..K).
2. **Fused Triton `qk_norm_rope_scatter` (Pass 1 & Edit)**: Fuses QK-RMSNorm + NeoX RoPE + direct in-place KV-cache scatter in a single kernel (**4.2 µs/layer** on edit pass).
3. **Zero-Mask Dynamic-Length Split-KV GQA FlashDecoding (`flash_gqa_attn`)**: Reads exact `kv_len = start + W` directly from a 3-int GPU metadata tensor inside the CUDA Graph (zero padding, zero attention mask, zero `repeat_kv`, **10.1–14.1 µs/layer**).
4. **Fused Norm / Residual / Activation + Per-Token FP8 Quantization**: Custom Triton `fused_rmsnorm_fp8_quant` (`4.3 µs`), `fused_add_rmsnorm_fp8_quant` (`4.3 µs`), and `fused_silu_mul_fp8_quant` (`8.4 µs`) paired with Hopper CUTLASS FP8 GEMM (`sgl_kernel.fp8_scaled_mm`), eliminating 16 standalone quant launches per pass (48 launches saved per P3 round).
5. **Split-V Parallel Triton Argmax (`fast_argmax_2d`)**: Saturates all 132 H100 SMs (`9.6 µs` vs PyTorch `18.1–44.4 µs`), with optional **lossless active-vocabulary shortlist** (e.g. `--draft-vocab-size 98304` on Qwen3, pinning `eos_token_id`, covering 99.96% of English/Math/Code tokens with `0.00` $\tau$ drop while target still verifies the full 151,936 vocab).
6. **Single Static CUDA Graph (Zero Bucketing)**: One captured CUDA Graph covers **all** context widths (`1..W`), **all** sequence lengths (`1..max_len`), and **all** passes (`P1..PK`).
7. **Heterogeneous Multi-Batch Kernels (`batched_kernels.py`, `batched_engine.py`)**: Each concurrent request slot `b in [0, B)` tracks independent `(old_start, ctx_len, start)` inside one static CUDA Graph.

### Single-Round Drafter Microbenchmark (H100 NVL, Qwen3-4B, W=32)

| Drafter Implementation | P1 | P2 | P3 | Edit Step Cost | Speedup vs Baseline P3 |
|---|---:|---:|---:|---:|---:|
| Baseline DEdit (`GraphedMultiPass`, BF16) | 2.566 ms | 5.202 ms | 7.743 ms | 2.589 ms | 1.00× |
| **FastDEdit BF16** (exact, 152K vocab) | 0.842 ms | 1.617 ms | **2.391 ms** | 0.775 ms | **3.24×** |
| **FastDEdit FP8** (lossless, 152K vocab) | 0.622 ms | 1.175 ms | **1.730 ms** | 0.554 ms | **4.48×** |
| **FastDEdit FP8 + V98K** (lossless, 98K draft vocab) | 0.567 ms | 1.079 ms | **1.582 ms** | **0.507 ms** | **4.89×** |

---

## Verified H100 NVL End-to-End Benchmarks (Zero Overlap, Full CUDA Graph)

All measurements below were run on a dedicated idle NVIDIA H100 NVL (95 GB), BF16 target verification, greedy decoding (`temperature=0`), `enable_thinking=False`.

### 1. Seven-Suite Macro Benchmark (28 prompts × up to 1,024 tokens: GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench)

#### Setting A: Standard `GraphedTarget` (~9.68 ms verify, 119.3 tok/s AR)

| Method | $\tau$ | Draft | Verify | Round | Throughput | vs AR | vs Same-Backend P1 | W32 Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR Baseline (`w=1`) | 1.00 | — | 8.39 ms | 8.39 ms | 119.3 tok/s | 1.00× | — | — |
| Baseline DEdit W32 P1 | 5.90 | 3.01 ms | 9.69 ms | 12.70 ms | 428.3 tok/s | 3.59× | — | 28/28 |
| Baseline DEdit W32 P2 | 7.10 | 6.09 ms | 9.68 ms | 15.77 ms | 399.2 tok/s | 3.35× | -6.8% | 28/28 |
| Baseline DEdit W32 P3 | 7.60 | 9.20 ms | 9.68 ms | 18.88 ms | 351.3 tok/s | 2.95× | -18.0% | 28/28 |
| Domino W16 (Graphed) P1 | 6.74 | 3.95 ms | 9.52 ms | 13.47 ms | 458.4 tok/s | 3.84× | — | n/a |
| Fast DFlash W16 BF16 P1 *(same kernel opt)* | 5.98 | 0.85 ms | 9.46 ms | 10.31 ms | 535.0 tok/s | 4.49× | — | n/a |
| Fast DFlash W16 FP8 P1 *(same kernel opt)* | 5.95 | 0.64 ms | 9.46 ms | 10.10 ms | 544.0 tok/s | 4.56× | — | n/a |
| **FastDEdit W32 BF16 P1** | 5.90 | 0.87 ms | 9.68 ms | 10.55 ms | 512.9 tok/s | 4.30× | — | **28/28** |
| **FastDEdit W32 BF16 P2** | 7.14 | 1.62 ms | 9.69 ms | 11.31 ms | **556.2 tok/s** | **4.66×** | **+8.4%** | **28/28** |
| **FastDEdit W32 BF16 P3** | **7.62** | 2.37 ms | 9.69 ms | 12.06 ms | 548.7 tok/s | 4.60× | +7.0% | **28/28** |
| **FastDEdit W32 FP8 P1** | 5.89 | 0.66 ms | 9.68 ms | 10.34 ms | 521.2 tok/s | 4.37× | — | **28/28** |
| **FastDEdit W32 FP8 P2** | 7.10 | 1.21 ms | 9.68 ms | 10.89 ms | 570.5 tok/s | 4.78× | +9.5% | **28/28** |
| **FastDEdit W32 FP8 P3** | 7.56 | 1.76 ms | 9.69 ms | 11.45 ms | **573.7 tok/s** | **4.81×** | **+10.1%** | **28/28** |
| **FastDEdit W32 FP8+V98K P2** | 7.10 | 1.11 ms | 9.68 ms | 10.79 ms | 575.5 tok/s | 4.83× | +10.4% | **28/28** |
| **FastDEdit W32 FP8+V98K P3** | **7.56** | **1.61 ms** | 9.68 ms | 11.30 ms | **581.1 tok/s** | **4.87×** | **+11.5%** | **28/28** |

#### Setting B: Production-Roofline `FastGraphedTarget` (~4.1 ms verify, 245.2 tok/s AR)

| Method | $\tau$ | Draft | Verify | Round | Throughput | vs AR | vs Same-Backend P1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AR Baseline (`w=1`) | 1.00 | — | 4.08 ms | 4.08 ms | 245.2 tok/s | 1.00× | — |
| Baseline DEdit W32 P1 | 5.90 | 3.06 ms | 3.92 ms | 6.97 ms | 783.2 tok/s | 3.19× | — |
| Baseline DEdit W32 P3 | 7.63 | 9.10 ms | 3.88 ms | 12.98 ms | 515.6 tok/s | 2.10× | -34.2% |
| Domino W16 (Graphed) P1 | 6.67 | 3.96 ms | 3.77 ms | 7.72 ms | 793.5 tok/s | 3.24× | — |
| Fast DFlash W16 BF16 P1 *(same kernel opt)* | 5.99 | 0.90 ms | 4.08 ms | 4.98 ms | 1,097.1 tok/s | 4.47× | — |
| Fast DFlash W16 FP8 P1 *(same kernel opt)* | 5.99 | 0.74 ms | 4.12 ms | 4.85 ms | 1,128.0 tok/s | 4.60× | — |
| **FastDEdit W32 FP8 P1** | 5.90 | 0.77 ms | 4.35 ms | 5.12 ms | 1,054.6 tok/s | 4.30× | — |
| **FastDEdit W32 FP8 P2** | 7.18 | 1.37 ms | 4.26 ms | 5.63 ms | 1,114.4 tok/s | 4.54× | **+5.7%** |
| **FastDEdit W32 FP8+V98K P2** | **7.18** | **1.28 ms** | 4.20 ms | 5.48 ms | **1,143.9 tok/s** | **4.66×** | **+8.5%** |

### 2. Heterogeneous Multi-Batch Scaling (`B = 1..16`) vs SGLang 0.5.9 & Fast DFlash

Each batch slot decodes a distinct prompt with independent sequence length and acceptance length on `BatchedFastTarget` (BF16).

| Batch `B` | SGLang 0.5.9 (FA3+CG) | `BatchedFastTarget` AR | Fast DFlash W16 FP8 | **FastDEdit Optimal (Config)** | vs AR | vs SGLang | vs Fast DFlash |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 242.4 tok/s | 280.4 tok/s | 2,013.8 tok/s | **2,697.9 tok/s** *(W32 FP8+V98K P3)* | **9.62×** | **11.1×** | **+34.0%** |
| **2** | 346.0 tok/s | 559.6 tok/s | 3,162.5 tok/s | **3,997.4 tok/s** *(W32 FP8+V98K P3)* | **7.14×** | **11.6×** | **+26.4%** |
| **4** | 931.3 tok/s | 1,099.5 tok/s | 5,535.7 tok/s | **6,241.8 tok/s** *(W32 FP8+V98K P2)* | **5.68×** | **6.70×** | **+12.8%** |
| **8** | 1,496.8 tok/s | 2,152.5 tok/s | 9,316.9 tok/s | **9,504.1 tok/s** *(W16 FP8+V98K P2)* | **4.40×** | **6.35×** | **+2.0%** |
| **16** | 3,582.4 tok/s | 4,141.9 tok/s | 12,200.2 tok/s | **12,851.6 tok/s** *(W16 FP8+V98K P2)* | **3.10×** | **3.59×** | **+5.3%** |

**Deployment Guideline**:
- **Low–Medium Concurrency (`B = 1..4`)**: Use **DEdit W32** (`P3` for `B=1..2` or larger targets; `P2` for `B=4` or ultra-fast 4B target).
- **High Concurrency (`B >= 8`)**: Switch to **DEdit W16 P2** so `B × W` stays below the target compute ridge point while retaining iterative editing gains.

---

## Quickstart

### Requirements
- NVIDIA Hopper/Ada GPU (H100/H200 recommended for native FP8 Tensor Cores; BF16 mode works on Ampere+)
- PyTorch >= 2.8, Triton >= 3.3, Transformers >= 4.57, `sgl-kernel`

### Plug-and-Play CLI (Hugging Face Checkpoints)

```bash
python dedit/fast_infer/cli_generate.py \
  --target Qwen/Qwen3-4B \
  --draft liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --num-passes 3 \
  --precision fp8 \
  --draft-vocab-size 98304 \
  --compare-ar \
  --prompt "Solve 2x + 5 = 17 step by step."
```

Use `--precision bf16` and omit `--draft-vocab-size` for pure exact BF16 full-vocabulary drafting.

### Unit Tests

```bash
pytest -q dedit/fast_infer/test_fast_infer.py
```

### Files

- `kernels.py`: Single-batch fused Triton kernels (`qk_norm_rope_scatter_*`, `flash_gqa_attn`, `fused_*_fp8_quant`, `fast_argmax_2d`, `FastLinear`).
- `fast_drafter.py`: Single-CUDA-Graph `FastDEditDrafter` (BF16 / FP8 / optional lossless draft vocab shortlist).
- `fast_target.py`: Single-CUDA-Graph BF16 `FastGraphedTarget`.
- `generate.py`: Low-overhead `fast_dedit_generate` and `ar_generate_fast` decoding loops.
- `batched_kernels.py` & `batched_engine.py`: Heterogeneous multi-batch (`B >= 1`) single-CUDA-Graph kernels, verifier, and drafter.
- `cli_generate.py`: Plug-and-play Hugging Face CLI.
- `benchmark_suite.py`, `bench_multibatch.py`, `bench_sglang.py`: Reproducible benchmark runners.
- `test_fast_infer.py`: Pytest unit tests for all fused kernels.
