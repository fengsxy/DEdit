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

## Fast Full-CUDA-Graph Inference (`dedit/fast_infer/`)

In production low-latency serving where **both the target verifier and the drafter execute under CUDA Graphs** (zero eager-target CPU enqueue-ahead overlap), an unoptimized multi-pass drafter exposes ~3.0 ms per pass (`9.2 ms` for P3), causing editing passes to slow down decoding (`-18%` to `-34%` vs P1).

[`dedit/fast_infer/`](dedit/fast_infer/README.md) solves this with **zero retraining** and **100% lossless BF16 target verification** via custom Triton & Hopper FP8 kernels:
- **Cross-pass Context KV reuse**: `fc(target_hidden)` and context K/V projections run once in Pass 1 and are reused from the static KV cache by Pass 2..K.
- **Fused Triton `qk_norm_rope_scatter` (Pass 1 & Edit)** (`4.2 µs/layer`) + **zero-mask dynamic-length Split-KV GQA FlashDecoding** (`10.1–14.1 µs/layer`, no 6144-slot padding, no `repeat_kv`).
- **Fused Add+RMSNorm+FP8Quant & SiLU+Mul+FP8Quant** + Hopper CUTLASS FP8 GEMM (`sgl_kernel.fp8_scaled_mm`) + **Split-V parallel Triton argmax** (with optional lossless Qwen3 draft vocab shortlist `V=98,304`).
- **Single static CUDA Graph** covering all context widths (`1..W`), all sequence lengths, and both single-batch and heterogeneous multi-batch (`B = 1..16`).

### Quickstart (Zero-Retraining Plug-and-Play CLI)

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

### Measured H100 NVL Performance (Qwen3-4B, Full CUDA Graph, Zero Overlap)

#### 1. Seven-Suite Macro Benchmark (28 prompts × 1,024 tokens: GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench)

**Standard `GraphedTarget` (~9.68 ms verify, 119.3 tok/s AR, 28/28 exact W32 lossless parity):**

| Method | $\tau$ | Draft | Verify | Round | Throughput | vs AR | vs Domino W16 | vs Fast DFlash W16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR Baseline (`w=1`) | 1.00 | — | 8.39 ms | 8.39 ms | 119.3 tok/s | 1.00× | — | — |
| Baseline DEdit W32 P1 (unoptimized) | 5.90 | 3.01 ms | 9.69 ms | 12.70 ms | 428.3 tok/s | 3.59× | -6.6% | -21.3% |
| Baseline DEdit W32 P3 (unoptimized) | 7.60 | 9.20 ms | 9.68 ms | 18.88 ms | 351.3 tok/s | 2.95× | -23.4% | -35.4% |
| Domino W16 (Graphed) P1 | 6.74 | 3.95 ms | 9.52 ms | 13.47 ms | 458.4 tok/s | 3.84× | — | -15.7% |
| Fast DFlash W16 BF16 P1 *(same kernel opt)* | 5.98 | 0.85 ms | 9.46 ms | 10.31 ms | 535.0 tok/s | 4.49× | +16.7% | -1.7% |
| Fast DFlash W16 FP8 P1 *(same kernel opt)* | 5.95 | 0.64 ms | 9.46 ms | 10.10 ms | 544.0 tok/s | 4.56× | +18.7% | — |
| **FastDEdit W32 BF16 P2** *(exact BF16)* | 7.14 | 1.62 ms | 9.69 ms | 11.31 ms | **556.2 tok/s** | **4.66×** | **+21.3%** | **+2.2%** |
| **FastDEdit W32 FP8 P3** *(full 152K vocab)* | 7.56 | 1.76 ms | 9.69 ms | 11.45 ms | **573.7 tok/s** | **4.81×** | **+25.2%** | **+5.5%** |
| **FastDEdit W32 FP8+V98K P3** *(lossless)* | **7.56** | **1.61 ms** | 9.68 ms | 11.30 ms | **581.1 tok/s** | **4.87×** | **+26.8%** | **+6.8%** |

**Production-Roofline `FastGraphedTarget` (~4.1 ms verify, 245.2 tok/s AR — faster than stock SGLang 0.5.9):**

| Method | $\tau$ | Draft | Verify | Round | Throughput | vs AR | vs Domino W16 | vs Fast DFlash W16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR Baseline (`w=1`) | 1.00 | — | 4.08 ms | 4.08 ms | 245.2 tok/s | 1.00× | — | — |
| Baseline DEdit W32 P3 (unoptimized) | 7.63 | 9.10 ms | 3.88 ms | 12.98 ms | 515.6 tok/s | 2.10× | -35.0% | -54.3% |
| Domino W16 (Graphed) P1 | 6.67 | 3.96 ms | 3.77 ms | 7.72 ms | 793.5 tok/s | 3.24× | — | -29.7% |
| Fast DFlash W16 FP8 P1 *(same kernel opt)* | 5.99 | 0.74 ms | 4.12 ms | 4.85 ms | 1,128.0 tok/s | 4.60× | +42.2% | — |
| **FastDEdit W32 FP8 P2** *(full 152K vocab)* | 7.18 | 1.37 ms | 4.26 ms | 5.63 ms | 1,114.4 tok/s | 4.54× | **+40.4%** | -1.2% |
| **FastDEdit W32 FP8+V98K P2** *(lossless)* | **7.18** | **1.28 ms** | 4.20 ms | 5.48 ms | **1,143.9 tok/s** | **4.66×** | **+44.2%** | **+1.4%** |

#### 2. Heterogeneous Multi-Batch (`B = 1..16`) vs SGLang 0.5.9 (FA3 + CUDA Graph) & Fast DFlash

| Batch `B` | SGLang 0.5.9 (FA3+CG) | `BatchedFastTarget` AR | Fast DFlash W16 FP8 | **FastDEdit Optimal** | vs AR | vs SGLang | vs Fast DFlash |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 242.4 tok/s | 280.4 tok/s | 2,013.8 tok/s | **2,697.9 tok/s** *(W32 FP8+V98K P3)* | **9.62×** | **11.1×** | **+34.0%** |
| **2** | 346.0 tok/s | 559.6 tok/s | 3,162.5 tok/s | **3,997.4 tok/s** *(W32 FP8+V98K P3)* | **7.14×** | **11.6×** | **+26.4%** |
| **4** | 931.3 tok/s | 1,099.5 tok/s | 5,535.7 tok/s | **6,241.8 tok/s** *(W32 FP8+V98K P2)* | **5.68×** | **6.70×** | **+12.8%** |
| **8** | 1,496.8 tok/s | 2,152.5 tok/s | 9,316.9 tok/s | **9,504.1 tok/s** *(W16 FP8+V98K P2)* | **4.40×** | **6.35×** | **+2.0%** |
| **16** | 3,582.4 tok/s | 4,141.9 tok/s | 12,200.2 tok/s | **12,851.6 tok/s** *(W16 FP8+V98K P2)* | **3.10×** | **3.59×** | **+5.3%** |

See [`dedit/fast_infer/README.md`](dedit/fast_infer/README.md) for full microbenchmarks, unit tests, and benchmark reproduction commands.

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
