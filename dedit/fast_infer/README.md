# FastDEdit

`FastDEdit` is a faster inference engine for the released DEdit checkpoints, with no retraining. On Qwen3-4B, it cuts three W32 drafting passes from 8.28 ms to 1.73 ms, a 4.8× speedup.

By default, the target is the unmodified Hugging Face model, and it verifies every draft in BF16 over the full vocabulary. You can also switch to an optimized target.

Three terms appear throughout:

- **W** is the block size, so W32 drafts blocks of 32 tokens.
- **P** is the number of drafter passes. P1 only drafts, while P2 and P3 add one and two edits.
- **$\tau$** is the average number of tokens produced per verification.

## Quickstart

FP8 drafting needs a Hopper or Ada GPU, and we recommend an H100 or H200. BF16 drafting also works on Ampere. The engine requires PyTorch 2.8, Triton 3.3, and Transformers 4.57 or later, plus `sgl-kernel`.

```bash
python dedit/fast_infer/cli_generate.py \
  --target Qwen/Qwen3-4B \
  --draft liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --num-passes 3 \
  --precision fp8 \
  --compare-ar \
  --prompt "Solve 2x + 5 = 17 step by step."
```

- `--precision bf16` runs the drafter in BF16.
- `--target-backend fast` switches to the optimized target.
- `--compare-ar` also times autoregressive decoding (AR) with the target alone.

Run the kernel tests with:

```bash
pytest -q dedit/fast_infer/test_fast_infer.py
```

## Why Drafter Speed Matters

Each edit improves the draft but adds drafter time. With the original engine, an edit takes about 2.8 ms. When the target also runs under a CUDA Graph, that cost outweighs the benefit: three passes decode 18% slower than one.

`FastDEdit` reduces an edit to 0.56 ms. Three passes then decode 12.5% faster than one.

## What FastDEdit Improves

- **Fused kernels.** One Triton kernel applies query-key normalization and rotary embedding, then writes the result to the KV cache.
- **Attention without padding.** The attention kernel reads the current cache length on the GPU. It processes only valid entries and needs no mask.
- **Context KV reuse.** The first pass computes the keys and values for the context. Later edit passes read them from the cache.
- **FP8 drafting.** The drafter's linear layers run in FP8, with quantization fused into the neighboring normalization and activation kernels.
- **Parallel argmax.** Token selection is split across the GPU and still covers the full vocabulary.
- **One CUDA Graph.** A single captured graph handles every context length and every pass.
- **Batching.** Requests in a batch can have different lengths and accept different numbers of tokens.

The table adds the main changes one at a time for Qwen3-4B W32. Pass times are for the drafter alone, and the last column compares decoding throughput with three passes and one pass.

| Drafter version | Draft pass (ms) | Each edit (ms) | Three passes (ms) | Drafter speedup | P3 vs P1 throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 2.751 | 2.802 | 8.280 | 1.00× | -18.0% |
| + Remove unused softmax | 2.750 | 2.727 | 8.206 | 1.01× | -18.2% |
| + Fused kernels | 0.856 | 0.903 | 2.621 | 3.16× | +9.5% |
| + Context KV reuse | 0.894 | 0.803 | 2.514 | 3.29× | +10.5% |
| + FP8 | **0.617** | **0.562** | **1.730** | **4.79×** | **+12.5%** |

Most of the speedup comes from the fused kernels and FP8, which help DFlash as well. Context KV reuse is specific to editing and makes each edit about 11% cheaper.

## Benchmarks

We measure on one H100 NVL with prompts from GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, and MT-Bench. Decoding is greedy with thinking disabled. `FastDEdit`, Fast DFlash, and FastDomino share the same optimized kernels, and both drafter and target run under CUDA Graphs.

The single-request tests use 28 prompts with up to 512 new tokens. On every prompt, each configuration produced the same output as the reference run with the same block size.

### Default Target

**Qwen3-4B.** Results are means over 5 repeats where a 95% confidence interval is shown.

| Method | $\tau$ | Draft (ms) | Throughput (tok/s) | vs AR | vs Fast DFlash |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 1.00 | — | 118.3 ± 0.0 | 1.00× | — |
| DEdit W32 P3, original engine | **7.57** | 10.42 | 346.9 | 2.93× | -38.6% |
| FastDomino W16 | 6.27 | 1.91 | 547.9 | 4.63× | -2.9% |
| Fast DFlash W16 | 5.87 | **0.64** | 564.6 ± 0.1 | 4.77× | 0.0% |
| FastDEdit W16 P2 | 6.54 | 1.20 | 597.7 ± 0.0 | 5.05× | +5.9% |
| FastDEdit W32 P1 | 5.83 | 0.66 | 550.8 ± 0.1 | 4.66× | -2.4% |
| FastDEdit W32 P2 | 6.95 | 1.21 | 610.4 ± 0.1 | 5.16× | +8.1% |
| FastDEdit W32 P3 | 7.48 | 1.76 | **616.9 ± 0.1** | **5.21×** | **+9.3%** |

**Qwen3-8B.** AR decodes at 98.0 tok/s.

| Method | $\tau$ | Draft (ms) | Verify (ms) | Throughput (tok/s) | vs AR | vs Fast DFlash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FastDomino W16 | 6.38 | 2.40 | 11.85 | 418.6 | 4.27× | -3.6% |
| Fast DFlash W16 | 5.89 | **0.88** | 11.68 | 434.2 | 4.43× | 0.0% |
| FastDEdit W16 P2 | 6.81 | 1.65 | 11.68 | 481.4 | 4.91× | +10.9% |
| FastDEdit W32 P2 | **7.15** | 1.67 | 11.72 | **487.9** | **4.98×** | **+12.4%** |

### Optimized Target

The optimized target verifies a block in 4.05 ms on Qwen3-4B and 6.34 ms on Qwen3-8B. A faster target leaves less room for extra drafter passes, so the gap to Fast DFlash narrows. With FP8 drafting, `FastDEdit` W32 P2 is 3.2% faster on Qwen3-4B and 0.6% faster on Qwen3-8B.

Decoding throughput, in tok/s:

| Target model | Drafter precision | Fast DFlash W16 | FastDEdit W16 P2 | FastDEdit W32 P2 |
| --- | --- | ---: | ---: | ---: |
| Qwen3-4B | BF16 | **1156.7** | 1141.2 | — |
| Qwen3-4B | FP8 | 1216.1 | 1221.0 | **1255.2** |
| Qwen3-8B | BF16 | **750.0** | 721.8 | 733.2 |
| Qwen3-8B | FP8 | 795.6 | 787.3 | **800.5** |

End-to-end throughput, in tok/s:

| Target model | Drafter precision | Fast DFlash W16 | FastDEdit W16 P2 | FastDEdit W32 P2 |
| --- | --- | ---: | ---: | ---: |
| Qwen3-4B | BF16 | **1101.8** | 1089.8 | — |
| Qwen3-4B | FP8 | 1158.7 | 1163.1 | **1193.7** |
| Qwen3-8B | BF16 | **720.7** | 695.5 | 706.0 |
| Qwen3-8B | FP8 | 765.0 | 757.4 | **769.4** |

Qwen3-4B rows average 5 repeats, and Qwen3-8B rows average 3.

### SGLang Reference

This is the end-to-end throughput of SGLang 0.5.9 on Qwen3-4B without speculative decoding, over 5 repeats with 95% confidence intervals.

| Batch size | Throughput (tok/s) |
| ---: | ---: |
| 1 | 211.6 ± 18.3 |
| 2 | 369.6 ± 15.7 |
| 4 | 464.5 ± 14.7 |
| 8 | 1226.4 ± 53.5 |
| 16 | 2420.1 ± 23.7 |

### Multiple Requests

This test batches `B` different prompts on Qwen3-4B with the optimized target and FP8 drafting. Throughput is in tok/s, summed over the batch.

| `B` | FastDEdit setting | $\tau$, Fast DFlash W16 | $\tau$, FastDEdit | AR | Fast DFlash W16 | FastDEdit | vs AR | vs Fast DFlash |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | W32 P2 | 5.76 | **7.02** | 269.1 | 1,258.3 | **1,287.4** | 4.78× | +2.3% |
| 2 | W16 P2 | 5.53 | **6.34** | 544.2 | 2,319.5 | **2,386.0** | 4.38× | +2.9% |
| 4 | W16 P2 | 5.55 | **6.36** | 1,068.4 | 4,229.2 | **4,345.2** | 4.07× | +2.7% |
| 8 | W16 P2 | 5.65 | **6.30** | 2,049.3 | **6,847.1** | 6,744.2 | 3.29× | -1.5% |
| 16 | W16 P1 | **5.60** | 5.53 | 3,779.6 | **8,825.5** | 8,782.5 | 2.32× | -0.5% |

Editing raises throughput over Fast DFlash for batches of up to 4 requests. At 8 and 16, Fast DFlash is slightly faster.

## Files

| File | Contents |
| --- | --- |
| `cli_generate.py` | Command-line generation |
| `generate.py` | Decoding loops for `FastDEdit` and AR |
| `fast_drafter.py` | `FastDEditDrafter` |
| `fast_target.py` | Default and optimized targets |
| `kernels.py` | Single-request Triton kernels |
| `batched_engine.py`, `batched_kernels.py` | Batched drafter, target, and kernels (experimental) |
| `benchmark_suite.py` | Single-request benchmark |
| `bench_multibatch.py` | Multiple-request benchmark |
| `bench_sglang.py` | SGLang benchmark |
| `test_fast_infer.py` | Kernel tests |
