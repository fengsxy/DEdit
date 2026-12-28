# FastDEdit: Drafter-Only Full-CUDA-Graph Kernel Acceleration for DEdit

`dedit/fast_infer/` provides a zero-retraining, **100% lossless, full-vocabulary** single-CUDA-Graph drafter engine (`FastDEditDrafter`) that accelerates **only the DEdit/DFlash drafter** while keeping the **default unmodified Hugging Face target verifier** (`StandardGraphedTarget`, stock HF SDPA + CUDA Graph, BF16 full-vocabulary verification).

> **Design Principle**: We intentionally keep the target verifier unmodified by default (`--target-backend standard`) and preserve the full target vocabulary (`151,936` tokens on Qwen3) so the drafter acceleration is 100% language-agnostic, lossless, and free of target-side regressions. An optional fused Triton target (`FastGraphedTarget`, `--target-backend fast`, deterministic `fixed_chunk=256`) is also included as a supplementary roofline reference.

---

## Why Drafter Kernel Optimization Matters for DEdit

In the original paper evaluation (graphed drafter + eager HF target), host CPU enqueue-ahead partially hid the ~2.8 ms/pass drafter latency behind eager target kernel submission. When the target verifier is **also** CUDA-graphed (eliminating eager enqueue-ahead overlap), the unoptimized baseline DEdit drafter takes **8.28 ms** for 3 passes (`~2.80 ms/pass`), causing editing passes to **slow down** decoding (`P3/P1 = -18.0%`).

By compressing the full-vocabulary drafter's marginal edit cost from **`2.80 ms → 0.56 ms` (`4.79×` P3 speedup on Qwen3-4B)**, `FastDEdit` flips iterative editing from negative to solidly positive under full CUDA Graphs with zero retraining and `28/28` (100%) deterministic lossless parity.

## Kernel-Level Optimizations Implemented (Drafter-Only, Zero Retraining, Full Vocabulary)

1. **Fused Triton `qk_norm_rope_scatter` (Pass 1 & Edit)**: Fuses QK-RMSNorm + NeoX RoPE + direct in-place KV-cache scatter (`4.2 µs/layer` on edit passes).
2. **Zero-Mask Dynamic-Length Split-KV GQA FlashDecoding (`flash_gqa_attn`)**: Reads exact `kv_len = start + W` from a 3-int GPU metadata tensor inside the CUDA Graph (zero 6144-slot padding, zero attention mask, zero `repeat_kv`; supports deterministic `fixed_chunk=256`).
3. **Cross-Pass Context KV Cache Reuse *(iteration-specific)***: `fc(target_hidden)`, `hidden_norm`, and context K/V projections run **once** in Pass 1 and are reused directly from the static KV cache by Pass 2..K (~8–11% marginal edit savings).
4. **Fused Norm / Residual / Activation + Per-Token FP8 Quantization**: Custom Triton `fused_rmsnorm_fp8_quant`, `fused_add_rmsnorm_fp8_quant`, and `fused_silu_mul_fp8_quant` paired with Hopper CUTLASS FP8 GEMM (`sgl_kernel.fp8_scaled_mm`), eliminating 16 standalone quant launches per pass.
5. **Split-V Parallel Triton Argmax (`fast_argmax_2d`)**: Saturates all H100 SMs over the full vocabulary without any vocabulary truncation.
6. **Single Static CUDA Graph (Zero Bucketing)**: One captured CUDA Graph covers all context widths (`1..W`), all sequence lengths (`1..max_len`), and all editing passes (`P1..PK`).
7. **Heterogeneous Multi-Batch Kernels (`batched_kernels.py`, `batched_engine.py`)**: Per-slot `[old_start, ctx_len, start]` GPU metadata inside a single static CUDA Graph.

---

## Verified H100 NVL Benchmarks (Strictly Symmetric, Full 152K Vocabulary, Full CUDA Graph)

All measurements were run on NVIDIA H100 NVL (95 GB), greedy decoding (`temperature=0`, `enable_thinking=False`), across all **7 official suites** (28 prompts × up to 512 tokens: GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench). **DFlash and DEdit receive identical CUDA Graph, Triton kernel, and FP8 optimizations over the full vocabulary in every comparison.**

### 1. Kernel Optimization Ablation Ladder (Qwen3-4B, W=32)

Separates **generic drafter acceleration** (which also applies to DFlash `P1`) from **iteration-specific reuse** (`Cross-Pass KV Reuse`) on `StandardGraphedTarget` (`V ≈ 9.51 ms`):

| Optimization Stage | Isolated P1 | Marginal Edit (`P2-P1`) | Isolated P3 | Speedup vs Orig P3 | End-to-End `P3 / P1` |
|---|---:|---:|---:|---:|---:|
| 0. Original Baseline (`GraphedMultiPass`, BF16) | 2.751 ms | 2.802 ms | 8.280 ms | 1.00× | **-18.0%** |
| 1. + Remove Dead fp32 Softmax | 2.750 ms | 2.727 ms | 8.206 ms | 1.01× | -18.2% |
| 2. + Fused Kernels & Dynamic GQA *(generic)* | 0.856 ms | 0.903 ms | 2.621 ms | 3.16× | **+9.5%** *(sign flip)* |
| 3. + Cross-Pass Context KV Reuse *(iteration-specific)* | 0.894 ms | 0.803 ms | 2.514 ms | 3.29× | **+10.5%** *(+1.0 pp)* |
| 4. + Hopper FP8 + Fused Quant *(generic, full 152K)* | **0.617 ms** | **0.562 ms** | **1.730 ms** | **4.79×** | **+12.5%** |

*Takeaway*: Generic kernel fusion + FP8 provide ~90% of the drafter speedup, while `Cross-Pass KV Reuse` contributes ~10% marginal edit savings (~1 pp end-to-end). Because multi-pass editing runs $P$ drafter passes per verification, reducing per-pass drafter cost gives $P\times$ leverage to DEdit over 1-pass DFlash.

---

### 2. Primary Benchmark: Default Unmodified Target (`StandardGraphedTarget`, Full 152K Vocab)

#### Qwen3-4B (28 prompts × 512 tokens, 5 repeats, 95% CI, `AR = 117.2 ± 0.2 E2E / 118.3 ± 0.0 Dec tok/s`)

| Method | $\tau$ | E2E tok/s (95% CI) | Decode tok/s (95% CI) | vs Fast DFlash (Dec) | Same-W Parity |
|---|---:|---:|---:|---:|:---:|
| Original DEdit W32 P3 | 7.57 | — | `346.9` | `-38.6%` | 28/28 |
| Fast DFlash W16 P1 (FP8) | 5.87 | `542.6 ± 0.1` | `564.6 ± 0.1` | `+0.0%` | 28/28 |
| **FastDEdit W16 P2 (FP8)** | 6.54 | `573.0 ± 0.1` | `597.7 ± 0.0` | **`+5.9%`** | 28/28 |
| FastDEdit W32 P1 (FP8) | 5.83 | `529.8 ± 0.1` | `550.8 ± 0.1` | `-2.4%` | 28/28 |
| **FastDEdit W32 P2 (FP8)** | 6.95 | `584.7 ± 0.3` | `610.4 ± 0.1` | **`+8.1%`** (+10.8% vs P1) | 28/28 |
| **FastDEdit W32 P3 (FP8)** | **7.48** | **`590.6 ± 0.7`** | **`616.9 ± 0.1`** | **`+9.3%`** (**5.21× AR**) | 28/28 |

#### Qwen3-8B (28 prompts × 512 tokens, `AR = 98.0 tok/s`, `Verify = 11.68 ms` stable across all rows)

| Precision | Method | $\tau$ | Draft | Verify | E2E tok/s | Decode tok/s | vs Fast DFlash (E2E / Dec) | Same-W Parity |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `BF16` | Fast DFlash 8B W16 P1 | 5.97 | 1.29 ms | 11.68 ms | 427.2 | 425.7 | `+0.0% / +0.0%` | 28/28 |
| `BF16` | **FastDEdit 8B W16 P2** | 6.76 | 2.43 ms | 11.68 ms | 435.6 | 445.4 | **`+2.0% / +4.6%`** | 28/28 |
| `BF16` | **FastDEdit 8B W32 P2** | 7.28 | 2.48 ms | 11.71 ms | 465.2 | 475.2 | **`+8.9% / +11.6%`** | 28/28 |
| `FP8` | Fast DFlash 8B W16 P1 | 5.89 | 0.88 ms | 11.68 ms | 436.9 | 434.2 | `+0.0% / +0.0%` | 28/28 |
| `FP8` | **FastDEdit 8B W16 P2** | 6.81 | 1.65 ms | 11.68 ms | 462.7 | 481.4 | **`+5.9% / +10.9%`** | 28/28 |
| `FP8` | **FastDEdit 8B W32 P2** | **7.15** | **1.67 ms** | 11.72 ms | **`489.0`** | **`487.9`** | **`+11.9% / +12.4%`** (**4.98× AR**) | 28/28 |

---

### 3. Supplementary Roofline Reference: Optional `FastGraphedTarget (fixed_chunk=256)` & SGLang 0.5.9

To measure the tightest single-request roofline where target verification is fused to `4.05 ms` (4B) / `6.34 ms` (8B), we ran thermal-guarded interleaved repeats on the exact same 28 prompts (EOS enabled, full 152K vocabulary; deterministic `fixed_chunk=256` yields **`28/28` (100%)** same-width parity on every row):

- **SGLang 0.5.9 unified E2E baseline** (Qwen3-4B, same 28 prompts, EOS enabled, 5 repeats):
  `B=1`: **`211.6 ± 18.3`** | `B=2`: **`369.6 ± 15.7`** | `B=4`: **`464.5 ± 14.7`** | `B=8`: **`1226.4 ± 53.5`** | `B=16`: **`2420.1 ± 23.7 tok/s`**

| Model (Target Verify) | Precision | Fast DFlash W16 P1 (E2E / Dec) | FastDEdit W16 P2 (E2E / Dec) | FastDEdit W32 P2 (E2E / Dec) | W16 P2 vs DFlash | W32 P2 vs DFlash | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| **Qwen3-4B** (`4.05 ms`, 5 repeats) | `BF16` | `1101.8 / 1156.7` | `1089.8 / 1141.2` | — | `-1.3%` | — | 28/28 |
| **Qwen3-4B** (`4.05 ms`, 5 repeats) | `FP8` | `1158.7 / 1216.1` | **`1163.1 / 1221.0`** | **`1193.7 / 1255.2`** *(5.64× SGLang B=1)* | **`+0.4%`** | **`+3.2%`** | 28/28 |
| **Qwen3-8B** (`6.34 ms`, 3 repeats) | `BF16` | `720.7 / 750.0` | `695.5 / 721.8` | `706.0 / 733.2` | `-3.8%` | `-2.2%` | 28/28 |
| **Qwen3-8B** (`6.34 ms`, 3 repeats) | `FP8` | `765.0 / 795.6` | `757.4 / 787.3` | **`769.4 / 800.5`** | `-1.0%` | **`+0.6%`** | 28/28 |

*Scaling note*: On `FastGraphedTarget`, moving from Qwen3-4B to Qwen3-8B does **not** automatically widen DEdit's single-request advantage over symmetric DFlash because both models have 36 layers and the 5-layer drafter widens from `H=2560 → 4096` alongside the target, keeping `D_edit / V ≈ 13%`. Larger relative gains emerge whenever `D_edit / V` is smaller (default unmodified target, deeper 32B/72B targets, multi-GPU TP communication, or moderate multi-batch `B=2..7`).

### 4. Heterogeneous Multi-Batch Scaling (`BatchedFastTarget`, All 28 Prompts, FP8 Full 152K Vocab)

Each batch slot decodes a distinct prompt from the 7 official suites with independent sequence length and acceptance length in steady-state decode:

| Batch `B` | Batched AR (4B) | FastDEdit (4B) | $\tau$ (4B) | 4B Total Throughput | 4B vs AR | Batched AR (8B) | FastDEdit (8B) | $\tau$ (8B) | 8B Total Throughput | 8B vs AR |
|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| **1** | 279.0 | W32 P2 | 6.71 | **1,258.7 tok/s** | **4.51×** | 172.5 | W16 P2 | 6.99 | **870.9 tok/s** | **5.05×** |
| **2** | 512.7 | W16 P2 | 6.17 | **2,279.6 tok/s** | **4.45×** | 294.0 | W16 P2 | 7.21 | **1,637.3 tok/s** | **5.57×** |
| **4** | 962.8 | W16 P2 | 6.24 | **4,128.5 tok/s** | **4.29×** | 556.6 | W16 P2 | 7.55 | **3,055.3 tok/s** | **5.49×** |
| **7** | 1,654.5 | W16 P2 | 6.22 | **5,917.8 tok/s** | **3.58×** | 891.3 | W16 P2 | 7.56 | **4,341.6 tok/s** | **4.87×** |
| **14** | 3,010.7 | W16 P1 | 5.49 | **7,549.5 tok/s** | **2.51×** | 1,664.2 | W16 P1 | 6.84 | **5,435.9 tok/s** | **3.27×** |

---

## Quickstart

### Requirements
- NVIDIA Hopper/Ada GPU (H100/H200 recommended for native FP8 Tensor Cores; BF16 mode works on Ampere+)
- PyTorch >= 2.8, Triton >= 3.3, Transformers >= 4.57, `sgl-kernel`

### Plug-and-Play CLI (Default Unmodified Target + FastDEdit Drafter)

```bash
python dedit/fast_infer/cli_generate.py \
  --target Qwen/Qwen3-4B \
  --draft liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --num-passes 3 \
  --precision fp8 \
  --compare-ar \
  --prompt "Solve 2x + 5 = 17 step by step."
```

- By default `--target-backend standard` keeps the **unmodified Hugging Face target** (`StandardGraphedTarget`) and accelerates only the drafter over the full vocabulary.
- Pass `--precision bf16` for exact BF16 drafting.
- Pass `--target-backend fast` to optionally enable the fused Triton `FastGraphedTarget (fixed_chunk=256)`.

### Unit Tests

```bash
pytest -q dedit/fast_infer/test_fast_infer.py
```

### Files

- `kernels.py`: Single-batch fused Triton kernels (`qk_norm_rope_scatter_*`, `flash_gqa_attn` with optional deterministic `fixed_chunk`, `fused_*_fp8_quant`, `fast_argmax_2d`, `FastLinear`).
- `fast_drafter.py`: Single-CUDA-Graph `FastDEditDrafter` (BF16 / FP8, full vocabulary, `reuse_ctx_kv` ablation flag).
- `fast_target.py`: Default unmodified Hugging Face `StandardGraphedTarget` and optional fused BF16 `FastGraphedTarget (fixed_chunk=256)`.
- `generate.py`: Low-overhead `fast_dedit_generate` and `ar_generate_fast` decoding loops.
- `batched_kernels.py` & `batched_engine.py`: Experimental heterogeneous multi-batch (`B >= 1`) single-CUDA-Graph kernels, verifier, and drafter.
- `cli_generate.py`: Plug-and-play Hugging Face CLI (defaults to `--target-backend standard`).
- `benchmark_suite.py`, `bench_multibatch.py`, `bench_sglang.py`: Reproducible benchmark scripts.
- `test_fast_infer.py`: Pytest unit tests for all fused kernels.
