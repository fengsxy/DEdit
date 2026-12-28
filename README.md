# DEdit

DEdit is a parallel speculative drafter that generates a complete proposal and
then edits that proposal with the same bidirectional model before target
verification. Later proposal tokens can therefore help repair earlier
predictions.

This repository is the source and reproducibility package for the Qwen3-4B
and Qwen3-8B experiments. It is built on
[SpecForge](https://github.com/sgl-project/SpecForge) and contains the DEdit
training implementation used by the selected paper checkpoints.

## What is included

- DEdit/ProposalMix training in `specforge/core/dflash.py`.
- The matching trainer in `scripts/train_dflash.py`.
- W16 and W32 Qwen3-4B/8B drafter configs.
- Portable launchers for W16 training and weights-only W16-to-W32 continuation.
- Fixed-depth P1-P4 evaluation code with CUDA-Graph drafter paths.
- Kernel-optimized full-CUDA-Graph single-batch and heterogeneous multi-batch
  inference engine in [`dedit/fast_infer/`](dedit/fast_infer/README.md) (no
  eager-target enqueue-ahead overlap required).
- Small paper-result summaries, source-integrity manifests, and experiment
  lineage metadata.
- Self-contained plotting code and compact inputs for every paper figure.
- Release checks that reject model weights, credentials, oversized files, and
  generated logs from the Git repository.

The full private research archive, paper drafts, Week reports, raw traces,
training corpora, and model weights are intentionally not stored in Git.
The separate 27B/agentic project is released in
[`fengsxy/AgenticSepc`](https://github.com/fengsxy/AgenticSepc).

## Fast Full-CUDA-Graph Drafter (`dedit/fast_infer/`)

In production low-latency serving where **both the target verifier and the drafter execute under CUDA Graphs** (zero eager-target CPU enqueue-ahead overlap), an unoptimized multi-pass drafter exposes ~2.8 ms per pass (`8.28 ms` for P3), causing editing passes to slow down decoding (`P3/P1 = -18.0%`).

[`dedit/fast_infer/`](dedit/fast_infer/README.md) accelerates **only the drafter by default** (keeping the stock unmodified Hugging Face `StandardGraphedTarget` verifier for 100% lossless BF16 verification and zero target-side regressions) via custom Triton & Hopper FP8 kernels:
- **Fused Triton `qk_norm_rope_scatter` + zero-mask dynamic-length Split-KV GQA FlashDecoding** (`flash_gqa_attn`, no 6144-slot padding, no `repeat_kv`).
- **Cross-pass Context KV reuse *(iteration-specific)***: `fc(target_hidden)` and context K/V projections run once in Pass 1 and are reused from the static KV cache by Pass 2..K (~8–11% marginal edit savings).
- **Fused Add+RMSNorm+FP8Quant & SiLU+Mul+FP8Quant** + Hopper CUTLASS FP8 GEMM (`sgl_kernel.fp8_scaled_mm`) + **Split-V parallel Triton argmax** over the full target vocabulary.
- **Single static CUDA Graph (zero bucketing)** compressing 4B marginal edit cost from `2.80 ms → 0.56 ms` (`4.79×` P3 drafter speedup) and flipping `P3/P1` from `-18.0%` to `+12.5%`.

### Quickstart (Zero-Retraining Plug-and-Play CLI)

```bash
python dedit/fast_infer/cli_generate.py \
  --target Qwen/Qwen3-4B \
  --draft liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --num-passes 3 \
  --precision fp8 \
  --compare-ar \
  --prompt "Solve 2x + 5 = 17 step by step."
```

### Measured H100 NVL Performance (Qwen3-4B, Full CUDA Graph, Full 152K Vocabulary)

All benchmarks cover all 7 official suites (GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench) under greedy decoding (`temperature=0`, `enable_thinking=False`, zero overlap). All fast drafters share the same Triton + single-CUDA-Graph engine over the full 152K vocabulary (FP8 for `Fast DFlash` / `FastDEdit`; optimal BF16 for `FastDomino`'s 15-step serial GRU projector).

#### 1. Single-Request Speedup (Default Unmodified Target, 28 prompts × 512 tokens)

| Method | $\tau$ | Draft | Throughput | Speedup vs AR |
|---|---:|---:|---:|---:|
| AR Baseline | 1.00 | — | 118.3 tok/s | 1.00× |
| Original DEdit W32 P3 | 7.57 | 10.42 ms | 346.9 tok/s | 2.93× |
| FastDomino W16 | 6.27 | 1.91 ms | 547.9 tok/s | 4.63× |
| Fast DFlash W16 | 5.87 | 0.64 ms | 564.5 tok/s | 4.77× |
| **FastDEdit W16 P2** | 6.54 | 1.20 ms | **596.7 tok/s** | **5.04×** |
| **FastDEdit W32 P3** | **7.48** | **1.76 ms** | **615.9 tok/s** | **5.21×** |

#### 2. Heterogeneous Multi-Batch (`B = 1, 2, 4, 8, 16`, 32 Balanced Prompts, Unified FP8)

| Batch `B` | Batched AR | Fast DFlash W16 | **FastDEdit** | $\tau$ (DFlash / DEdit) | vs AR | vs Fast DFlash |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 269.1 tok/s | 1,258.3 tok/s | **1,287.4 tok/s** *(W32 P2)* | 5.76 / **7.02** | **4.78×** | **+2.3%** |
| **2** | 544.2 tok/s | 2,319.5 tok/s | **2,386.0 tok/s** *(W16 P2)* | 5.53 / **6.34** | **4.38×** | **+2.9%** |
| **4** | 1,068.4 tok/s | 4,229.2 tok/s | **4,345.2 tok/s** *(W16 P2)* | 5.55 / **6.36** | **4.07×** | **+2.7%** |
| **8** | 2,049.3 tok/s | 6,847.1 tok/s | **6,744.2 tok/s** *(W16 P2)* | 5.65 / **6.30** | **3.29×** | -1.5% |
| **16** | 3,779.6 tok/s | 8,825.5 tok/s | **8,782.5 tok/s** *(W16 P1)* | 5.60 / 5.53 | **2.32×** | -0.5% |

*Note: Multi-batch runs in steady-state decode on `BatchedFastTarget` (each slot decoding a distinct prompt independently under a single static CUDA Graph). See [`dedit/fast_infer/README.md`](dedit/fast_infer/README.md) for Qwen3-8B results, the kernel ablation ladder, 5-repeat 95% CIs, SGLang 0.5.9 unified E2E baselines, unit tests, and reproduction commands.*

## Installation

Follow [`docs/INSTALL.md`](docs/INSTALL.md) for the tested GPU environment.
The short form is:

```bash
pip install -e .
```

The paper runs used Python 3.11, PyTorch 2.9.1, Transformers 4.57.1, BF16,
and SDPA. Exact package versions and runtime notes are described in
[`docs/INSTALL.md`](docs/INSTALL.md).

## Prepare the pinned training data

The complete target-aligned corpora already exist publicly on Hugging Face:

- [Qwen3-4B 800K at the paper revision](https://huggingface.co/datasets/memset0/nemotron-mixed-800k-qwen3-4b-nothink/commit/df5f236bf69ce3c5bcd7eef54f246e403a49800d)
- [Qwen3-8B 800K at the paper revision](https://huggingface.co/datasets/memset0/nemotron-mixed-800k-qwen3-8b-nothink/commit/a6745ec5daae9698f22a312ee5a0306a4aa7788b)

Materialize the exact canonical JSONL and deterministic 200K continuation
sample with:

```bash
python dedit/scripts/prepare_training_data.py \
  --dataset qwen3-4b \
  --output-dir prepared-data/qwen3-4b
```

Use `--dataset qwen3-8b` and a separate output directory for the 8B corpus.
The command pins the source revision and validates the generated files against
the machine-readable paper lineage.
Exact machine-readable lineage is in
[`dedit/data/datasets.json`](dedit/data/datasets.json).

The eight records in
[`dedit/data/smoke/synthetic_conversations.jsonl`](dedit/data/smoke/synthetic_conversations.jsonl)
are self-authored loader smoke data, not paper training data.

## Smoke-test training

```bash
export TARGET_KEY=qwen3-4b
export TRAIN_DATA=$PWD/prepared-data/qwen3-4b/nemotron-800k-qwen3-4b-smoke16.jsonl
export OUTPUT_DIR=$PWD/outputs/qwen3-4b-smoke

bash dedit/scripts/smoke_train.sh
```

This is a one-GPU, one-update HF-backend check. It tests loading, data
processing, the objective, and checkpoint writing; it is not the paper-scale
configuration.

## Train the paper W16 model

The paper launcher requires 16 training processes, global batch 16, and the
SGLang target backend. For a two-node, eight-GPU-per-node allocation, run on
each node with the appropriate `NODE_RANK`:

```bash
export NNODES=2
export NPROC_PER_NODE=8
export NODE_RANK=0
export MASTER_ADDR=host-running-rank-0
export TRAIN_DATA=$PWD/prepared-data/qwen3-4b/nemotron-mixed-800k-qwen3-4b-nothink.jsonl
export OUTPUT_DIR=$PWD/outputs/qwen3-4b-dedit-w16

bash dedit/scripts/train_paper_qwen3_4b_w16.sh
```

The launcher resolves the Qwen target at the repository's fixed revision
before starting. It fails if the world size or effective global batch differs
from the paper protocol. Use `train_paper_qwen3_8b_w16.sh` for Qwen3-8B.

## Continue W16 to W32

```bash
export NNODES=2
export NPROC_PER_NODE=8
export NODE_RANK=0
export MASTER_ADDR=host-running-rank-0
export TRAIN_DATA=$PWD/prepared-data/qwen3-4b/nemotron-mixed-800k-qwen3-4b-nothink-sample200k-seed42.jsonl
export INIT_CHECKPOINT=$PWD/outputs/qwen3-4b-dedit-w16/epoch_6_step_FINAL
export OUTPUT_DIR=$PWD/outputs/qwen3-4b-dedit-w32

bash dedit/scripts/train_paper_qwen3_4b_w32.sh
```

Replace `epoch_6_step_FINAL` with the completed W16 checkpoint directory. This
is a weights-only continuation: optimizer, scheduler, and step counters start
fresh, and the script stops after 3,000 optimizer updates. Use
`train_paper_qwen3_8b_w32.sh` for Qwen3-8B.

## Evaluate

The exact per-target evaluation implementations and frozen screen/full
manifests are under `dedit/eval/qwen3-4b/` and `dedit/eval/qwen3-8b/`.
For example:

```bash
bash dedit/scripts/setup_eval_dependencies.sh
hf download liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --local-dir checkpoints/qwen3-4b-dedit-w32
export DEDIT_QWEN3_4B_W32=$PWD/checkpoints/qwen3-4b-dedit-w32
python dedit/eval/qwen3-4b/verify_setup.py

OUTPUT_ROOT=$PWD/outputs/qwen3-4b \
RUN_KIND=screen SUITE=gsm8k NPROC_PER_NODE=1 \
bash dedit/eval/qwen3-4b/run_suite.sh

python dedit/scripts/summarize_eval.py \
  --target qwen3-4b \
  --output-root outputs/qwen3-4b \
  --run-kind screen
```

Run all seven screen suites before summarizing. Every full suite command must
then set `SCREEN_SUMMARY=outputs/qwen3-4b/screen_summary.json`; the launcher
rejects full runs without a passing seven-suite gate. See
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for complete P1-P4
execution and aggregation. Automated agents should start with
[`agent_readme.md`](agent_readme.md).

## Reproduce the paper figures

Every figure asset referenced by the paper has public plotting code and a
compact input under
[`dedit/artifacts/paper_figures/`](dedit/artifacts/paper_figures/).
Regenerate all ten assets with:

```bash
python -m pip install -r dedit/artifacts/paper_figures/requirements.txt
python dedit/artifacts/paper_figures/render_all.py
```

## Checkpoints

All 18 paper checkpoints (main DEdit W16/W32 models, DFlash/Domino/DSpark baselines, and 100K ablations) are publicly available on Hugging Face:

- [Qwen3-4B DEdit W16](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W16) / [Qwen3-4B DEdit W32](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W32)
- [Qwen3-8B DEdit W16](https://huggingface.co/liddlefish/Qwen3-8B-DEdit-800K-W16) / [Qwen3-8B DEdit W32](https://huggingface.co/liddlefish/Qwen3-8B-DEdit-800K-W32)

See [`dedit/checkpoints/README.md`](dedit/checkpoints/README.md) for the complete 18-checkpoint index, recovery levels, and verification instructions.

## Terminology

The paper-facing name for the training canvas is **ProposalMix**. Historical
artifacts and CLI flags use `GT-Preserve`, `gt_guided`, or `oput`; these names
are preserved only where changing them would break exact lineage.

## License

This release preserves SpecForge's MIT license. See `LICENSE` and the
[upstream SpecForge repository](https://github.com/sgl-project/SpecForge).
