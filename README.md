# DEdit: Parallel Speculative Drafting via Iterative Block Editing

<p align="center">
  <a href="https://huggingface.co/liddlefish"><img src="https://img.shields.io/badge/Hugging%20Face-Models-yellow" alt="Hugging Face Models"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License"></a>
</p>

**DEdit** is a parallel speculative drafter that generates a complete draft block and iteratively edits it with the same bidirectional model before target verification, allowing later proposal tokens to repair earlier predictions.

<p align="center">
  <img src="docs/assets/dedit_overview.png" width="100%" alt="DEdit drafts a token block, edits it in two parallel passes, and verifies it once with the frozen target model. The accepted prefix grows from 8 to 18 to 30 of 31 tokens.">
</p>

*A recorded W32 example, showing proposal slots 8–20 of 31. Each edit pass rereads the whole block, so later tokens (blue lines) help repair an earlier mismatch. "Accepted" is the prefix length that matches the target after each pass. The [method diagram](dedit/artifacts/paper_figures/generated/DEdit_Method_Overview_v3.png) also covers training.*

## Supported Models

All 18 paper checkpoints (main DEdit W16/W32 models, DFlash/Domino/DSpark baselines, and 100K ablations) are publicly hosted on Hugging Face. See [`dedit/checkpoints/README.md`](dedit/checkpoints/README.md) for the complete index.

| Target Model | DEdit W16 | DEdit W32 |
| --- | --- | --- |
| `Qwen/Qwen3-4B` | [`liddlefish/Qwen3-4B-DEdit-800K-W16`](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W16) | [`liddlefish/Qwen3-4B-DEdit-800K-W32`](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W32) |
| `Qwen/Qwen3-8B` | [`liddlefish/Qwen3-8B-DEdit-800K-W16`](https://huggingface.co/liddlefish/Qwen3-8B-DEdit-800K-W16) | [`liddlefish/Qwen3-8B-DEdit-800K-W32`](https://huggingface.co/liddlefish/Qwen3-8B-DEdit-800K-W32) |

## Installation

```bash
pip install -e .
```

The paper runs used Python 3.11, PyTorch 2.9.1, Transformers 4.57.1, BF16, and SDPA (`sgl-kernel` + Triton for `FastDEdit` FP8 inference). See [`docs/INSTALL.md`](docs/INSTALL.md) for full environment notes.

## Quick Usage (`FastDEdit`)

[`dedit/fast_infer/`](dedit/fast_infer/README.md) provides a zero-retraining, **100% lossless** single-CUDA-Graph drafter engine (`FastDEdit`) that keeps the default unmodified Hugging Face target verifier (`--target-backend standard`) and compresses full-vocabulary drafter latency by **4.8×** (`2.80 → 0.56 ms/edit`) via fused Triton kernels, Hopper FP8, and cross-pass context KV cache reuse.

### CLI

```bash
python dedit/fast_infer/cli_generate.py \
  --target Qwen/Qwen3-4B \
  --draft liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --num-passes 3 \
  --precision fp8 \
  --compare-ar \
  --prompt "Solve 2x + 5 = 17 step by step."
```

### Python

```python
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from dedit.fast_infer import FastDEditDrafter, StandardGraphedTarget, fast_dedit_generate

dev = torch.device("cuda:0")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
target = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", attn_implementation="sdpa", dtype=torch.bfloat16
).to(dev).eval()
draft = AutoModel.from_pretrained(
    "liddlefish/Qwen3-4B-DEdit-800K-W32", trust_remote_code=True, dtype=torch.bfloat16
).to(dev).eval()

verifier = StandardGraphedTarget(target, draft.target_layer_ids, max_len=4096)
verifier.capture(draft.block_size)
drafter = FastDEditDrafter(draft, target, block_size=draft.block_size, max_len=4096, num_passes=3, precision="fp8")

text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Solve 2x + 5 = 17 step by step."}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
input_ids = tokenizer.encode(text, return_tensors="pt").to(dev)
res = fast_dedit_generate(drafter, verifier, input_ids, max_new_tokens=512, stop_token_ids=[tokenizer.eos_token_id])
print(tokenizer.decode(res.output_ids[0, res.num_input_tokens:], skip_special_tokens=True))
```

## Benchmarks (H100 NVL, Full CUDA Graph, Full 152K Vocabulary)

All benchmarks cover all 7 official suites (GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench) under greedy decoding (`temperature=0`, `enable_thinking=False`, zero overlap). All fast drafters use the same Triton + single-CUDA-Graph engine over the full 152K vocabulary.

### 1. Single-Request Speedup (Qwen3-4B, Default Unmodified Target)

| Method | $\tau$ | Draft | Throughput | Speedup vs AR |
| --- | ---: | ---: | ---: | ---: |
| AR Baseline | 1.00 | — | 118.3 tok/s | 1.00× |
| Original DEdit W32 P3 | 7.57 | 10.42 ms | 346.9 tok/s | 2.93× |
| FastDomino W16 | 6.27 | 1.91 ms | 547.9 tok/s | 4.63× |
| Fast DFlash W16 | 5.87 | 0.64 ms | 564.5 tok/s | 4.77× |
| **FastDEdit W16 P2** | 6.54 | 1.20 ms | **596.7 tok/s** | **5.04×** |
| **FastDEdit W32 P3** | **7.48** | **1.76 ms** | **615.9 tok/s** | **5.21×** |

### 2. Heterogeneous Multi-Batch (Qwen3-4B, `B = 1, 2, 4, 8, 16`, Unified FP8)

| Batch `B` | Batched AR | Fast DFlash W16 | **FastDEdit** | $\tau$ (DFlash / DEdit) | vs AR | vs Fast DFlash |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 269.1 tok/s | 1,258.3 tok/s | **1,287.4 tok/s** *(W32 P2)* | 5.76 / **7.02** | **4.78×** | **+2.3%** |
| **2** | 544.2 tok/s | 2,319.5 tok/s | **2,386.0 tok/s** *(W16 P2)* | 5.53 / **6.34** | **4.38×** | **+2.9%** |
| **4** | 1,068.4 tok/s | 4,229.2 tok/s | **4,345.2 tok/s** *(W16 P2)* | 5.55 / **6.36** | **4.07×** | **+2.7%** |
| **8** | 2,049.3 tok/s | 6,847.1 tok/s | **6,744.2 tok/s** *(W16 P2)* | 5.65 / **6.30** | **3.29×** | -1.5% |
| **16** | 3,779.6 tok/s | 8,825.5 tok/s | **8,782.5 tok/s** *(W16 P1)* | 5.60 / 5.53 | **2.32×** | -0.5% |

*At low-to-medium concurrency (`B = 1..4`), iterative editing (`P=2`) improves $\tau$ without expanding target verification width `B × W`; at high concurrency (`B >= 8`), switching `num_passes=1` keeps throughput on par with `Fast DFlash`. See [`dedit/fast_infer/README.md`](dedit/fast_infer/README.md) for Qwen3-8B results, the kernel ablation ladder, 5-repeat 95% CIs, SGLang 0.5.9 baselines, and unit tests.*

## Training & Reproducibility

### Prepare Training Data

The target-aligned training corpora are publicly hosted on Hugging Face ([Qwen3-4B 800K](https://huggingface.co/datasets/memset0/nemotron-mixed-800k-qwen3-4b-nothink/commit/df5f236bf69ce3c5bcd7eef54f246e403a49800d), [Qwen3-8B 800K](https://huggingface.co/datasets/memset0/nemotron-mixed-800k-qwen3-8b-nothink/commit/a6745ec5daae9698f22a312ee5a0306a4aa7788b); lineage in [`dedit/data/datasets.json`](dedit/data/datasets.json)):

```bash
python dedit/scripts/prepare_training_data.py \
  --dataset qwen3-4b \
  --output-dir prepared-data/qwen3-4b
```

### Train W16 & Continue to W32

```bash
# 1-GPU smoke test
TARGET_KEY=qwen3-4b \
TRAIN_DATA=$PWD/prepared-data/qwen3-4b/nemotron-800k-qwen3-4b-smoke16.jsonl \
OUTPUT_DIR=$PWD/outputs/qwen3-4b-smoke \
bash dedit/scripts/smoke_train.sh

# Paper W16 training (2 nodes x 8 GPUs, SGLang target backend; use train_paper_qwen3_8b_w16.sh for 8B)
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=host-running-rank-0 \
TRAIN_DATA=$PWD/prepared-data/qwen3-4b/nemotron-mixed-800k-qwen3-4b-nothink.jsonl \
OUTPUT_DIR=$PWD/outputs/qwen3-4b-dedit-w16 \
bash dedit/scripts/train_paper_qwen3_4b_w16.sh

# Weights-only W16 -> W32 continuation (3,000 optimizer updates; use train_paper_qwen3_8b_w32.sh for 8B)
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=host-running-rank-0 \
TRAIN_DATA=$PWD/prepared-data/qwen3-4b/nemotron-mixed-800k-qwen3-4b-nothink-sample200k-seed42.jsonl \
INIT_CHECKPOINT=$PWD/outputs/qwen3-4b-dedit-w16/epoch_6_step_FINAL \
OUTPUT_DIR=$PWD/outputs/qwen3-4b-dedit-w32 \
bash dedit/scripts/train_paper_qwen3_4b_w32.sh
```

### Paper Evaluation & Figures

Frozen per-target evaluation manifests live under `dedit/eval/qwen3-4b/` and `dedit/eval/qwen3-8b/` (see [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and [`agent_readme.md`](agent_readme.md)):

```bash
bash dedit/scripts/setup_eval_dependencies.sh
hf download liddlefish/Qwen3-4B-DEdit-800K-W32 --local-dir checkpoints/qwen3-4b-dedit-w32
export DEDIT_QWEN3_4B_W32=$PWD/checkpoints/qwen3-4b-dedit-w32
python dedit/eval/qwen3-4b/verify_setup.py

OUTPUT_ROOT=$PWD/outputs/qwen3-4b RUN_KIND=screen SUITE=gsm8k NPROC_PER_NODE=1 \
bash dedit/eval/qwen3-4b/run_suite.sh

# Regenerate all paper figures
python -m pip install -r dedit/artifacts/paper_figures/requirements.txt
python dedit/artifacts/paper_figures/render_all.py
```

*Note: The paper-facing name for the training canvas is **ProposalMix** (historical flags/artifacts use `GT-Preserve`, `gt_guided`, or `oput`). The separate 27B/agentic project is released in [`fengsxy/AgenticSepc`](https://github.com/fengsxy/AgenticSepc).*

## Acknowledgements

This repository is built on [SpecForge](https://github.com/sgl-project/SpecForge) and benefits from [DFlash](https://github.com/z-lab/dflash), [SGLang](https://github.com/sgl-project/sglang), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and [Qwen3](https://github.com/QwenLM/Qwen3).

## License

This release preserves SpecForge's MIT license. See [`LICENSE`](LICENSE).
