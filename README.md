# DEdit: Parallel Speculative Drafting via Iterative Block Editing

<p align="center">
  <a href="https://huggingface.co/liddlefish"><img src="https://img.shields.io/badge/Hugging%20Face-Models-yellow" alt="Hugging Face Models"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License"></a>
</p>

**DEdit** is a drafter for speculative decoding. It predicts a whole block of tokens in parallel, then edits the block with the same bidirectional model before the target verifies it. Because each edit sees the full block, later tokens can help correct earlier ones.

<p align="center">
  <img src="docs/assets/dedit_overview.png" width="100%" alt="DEdit drafts a token block, edits it in two parallel passes, and verifies it once with the frozen target model. The accepted prefix grows from 8 to 18 to 30 of 31 tokens.">
</p>

## Supported Models

The main DEdit models are listed below. W16 and W32 are the block sizes: 16 or 32 tokens. The [checkpoint index](dedit/checkpoints/README.md) also covers the DFlash, Domino, and DSpark baselines and the 100K ablations.

| Target Model | DEdit W16 | DEdit W32 |
| --- | --- | --- |
| `Qwen/Qwen3-4B` | [`liddlefish/Qwen3-4B-DEdit-800K-W16`](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W16) | [`liddlefish/Qwen3-4B-DEdit-800K-W32`](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W32) |
| `Qwen/Qwen3-8B` | [`liddlefish/Qwen3-8B-DEdit-800K-W16`](https://huggingface.co/liddlefish/Qwen3-8B-DEdit-800K-W16) | [`liddlefish/Qwen3-8B-DEdit-800K-W32`](https://huggingface.co/liddlefish/Qwen3-8B-DEdit-800K-W32) |

## Installation

```bash
pip install -e .
```

The paper runs used Python 3.11, PyTorch 2.9.1, and Transformers 4.57.1, with BF16 weights and SDPA attention. `FastDEdit` also needs Triton, and its FP8 mode needs `sgl-kernel`. See [`docs/INSTALL.md`](docs/INSTALL.md) for the full environment.

## Fast Inference with FastDEdit

[`FastDEdit`](dedit/fast_infer/README.md) is a faster inference engine for the released DEdit checkpoints, with no retraining. On Qwen3-4B, it cuts three W32 drafting passes from 8.28 ms to 1.73 ms, a 4.8× speedup.

By default, the target is the unmodified Hugging Face model, and it verifies every draft in BF16 over the full vocabulary.

### What FastDEdit Improves

- **Fused kernels.** Custom Triton kernels combine normalization, rotary embedding, and KV cache writes into one step. Attention reads only the valid part of the cache, so it needs no padding or mask.
- **Context KV reuse.** The first pass computes the keys and values for the context. Later edit passes read them from the cache.
- **FP8 drafting.** The drafter's linear layers run in FP8 on Hopper GPUs, with quantization fused into the neighboring kernels.
- **Parallel argmax.** Token selection is split across the GPU and still covers the full vocabulary.
- **One CUDA Graph.** A single captured graph handles every context length and every pass.

The table adds the main changes one at a time for Qwen3-4B W32. Times are for the drafter alone.

| Drafter version | Draft pass (ms) | Each edit (ms) | Three passes (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Original | 2.75 | 2.80 | 8.28 | 1.00× |
| + Remove unused softmax | 2.75 | 2.73 | 8.21 | 1.01× |
| + Fused kernels | 0.86 | 0.90 | 2.62 | 3.16× |
| + Context KV reuse | 0.89 | 0.80 | 2.51 | 3.29× |
| + FP8 | **0.62** | **0.56** | **1.73** | **4.79×** |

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

## Benchmarks

We measure decoding throughput on one H100 NVL with prompts from GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, and MT-Bench. Decoding is greedy with thinking disabled. `FastDEdit`, Fast DFlash, and FastDomino share the same optimized kernels, and both drafter and target run under CUDA Graphs.

In the tables, AR is autoregressive decoding with the target alone, and $\tau$ is the average number of tokens produced per verification. W is the block size, and P is the number of drafter passes: P1 only drafts, while P2 and P3 add one and two edits.

### Single Request

This test uses Qwen3-4B with the default Hugging Face target and 28 prompts (up to 512 new tokens), averaged equally across the 7 suites (`1 / mean_suite(TPOT)`, matching the paper aggregation). At a fixed block size and target, all configurations produce identical outputs on all 28 prompts; compared with `w=1` AR, exact token-by-token match is 15/28 on the default target and 8/28 on the optimized target due to BF16 GEMM vs. GEMV rounding.

| Method | $\tau$ | Draft (ms) | Throughput (tok/s) | Speedup vs AR |
| --- | ---: | ---: | ---: | ---: |
| AR | 1.00 | — | 122.3 | 1.00× |
| DEdit W32 P3, original engine | **7.57** | 10.42 | 346.9 | 2.84× |
| FastDomino W16 | 6.22 | 1.51 | 531.5 | 4.35× |
| Fast DFlash W16 | 5.87 | **0.64** | 541.0 | 4.42× |
| FastDEdit W16 P2 | 6.54 | 1.20 | 562.2 | 4.60× |
| FastDEdit W32 P3 | 7.48 | 1.76 | **567.2** | **4.64×** |

### Multiple Requests

This test batches `B` different prompts on Qwen3-4B (single thermal-guarded run). It uses the optional optimized target, which is faster than the default one, so its absolute numbers are not comparable with the table above. Throughput is in tok/s, summed over the batch, and each row reports the highest-throughput `FastDEdit` setting for that `B`.

| `B` | FastDEdit setting | $\tau$, Fast DFlash W16 | $\tau$, FastDEdit | AR | Fast DFlash W16 | FastDEdit | vs AR | vs Fast DFlash |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | W32 P2 | 5.76 | **7.02** | 269.1 | 1,258.3 | **1,287.4** | 4.78× | +2.3% |
| 2 | W16 P2 | 5.53 | **6.34** | 544.2 | 2,319.5 | **2,386.0** | 4.38× | +2.9% |
| 4 | W16 P2 | 5.55 | **6.36** | 1,068.4 | 4,229.2 | **4,345.2** | 4.07× | +2.7% |
| 8 | W16 P2 | 5.65 | **6.30** | 2,049.3 | **6,847.1** | 6,744.2 | 3.29× | -1.5% |
| 16 | W16 P1 *(no edit)* | **5.60** | 5.53 | 3,779.6 | **8,825.5** | 8,782.5 | 2.32× | -0.5% |

In this single pass, editing raises throughput by 2–3% over Fast DFlash for `B = 1..4` (within typical run-to-run variance), while Fast DFlash is slightly faster at `B = 8` and `16`. At `B = 16`, `FastDEdit` W16 P2 still keeps a higher acceptance length ($\tau = 6.23$ vs. 5.60), but the edit pass becomes compute-bound (+1.41 ms), so `W16 P1` without editing achieves slightly higher throughput (8,782.5 vs. 8,645.2 tok/s).

The [`FastDEdit` documentation](dedit/fast_infer/README.md) has Qwen3-8B results, a kernel ablation, repeated runs with confidence intervals, and an SGLang baseline.

## Training and Reproducibility

### Prepare Training Data

The training responses were generated by each target model. Both datasets are on Hugging Face: [Qwen3-4B 800K](https://huggingface.co/datasets/memset0/nemotron-mixed-800k-qwen3-4b-nothink/commit/df5f236bf69ce3c5bcd7eef54f246e403a49800d) and [Qwen3-8B 800K](https://huggingface.co/datasets/memset0/nemotron-mixed-800k-qwen3-8b-nothink/commit/a6745ec5daae9698f22a312ee5a0306a4aa7788b). [`dedit/data/datasets.json`](dedit/data/datasets.json) records their sources.

```bash
python dedit/scripts/prepare_training_data.py \
  --dataset qwen3-4b \
  --output-dir prepared-data/qwen3-4b
```

### Train the Models

Train the W16 model first, then continue from its weights to get the W32 model.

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

# Continue W16 -> W32 for 3,000 updates with a fresh optimizer (use train_paper_qwen3_8b_w32.sh for 8B)
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=host-running-rank-0 \
TRAIN_DATA=$PWD/prepared-data/qwen3-4b/nemotron-mixed-800k-qwen3-4b-nothink-sample200k-seed42.jsonl \
INIT_CHECKPOINT=$PWD/outputs/qwen3-4b-dedit-w16/epoch_6_step_FINAL \
OUTPUT_DIR=$PWD/outputs/qwen3-4b-dedit-w32 \
bash dedit/scripts/train_paper_qwen3_4b_w32.sh
```

### Evaluation and Figures

The commands below run a quick GSM8K evaluation of the Qwen3-4B W32 model and redraw the paper figures. The fixed evaluation settings are in `dedit/eval/qwen3-4b/` and `dedit/eval/qwen3-8b/`. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the full protocol.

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

The paper's **ProposalMix** training method appears in some flags and files under its earlier names: `GT-Preserve`, `gt_guided`, and `oput`.

## Acknowledgements

This repository is built on [SpecForge](https://github.com/sgl-project/SpecForge) and benefits from [DFlash](https://github.com/z-lab/dflash), [SGLang](https://github.com/sgl-project/sglang), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and [Qwen3](https://github.com/QwenLM/Qwen3).

## License

DEdit is released under the MIT license, following SpecForge. See [`LICENSE`](LICENSE).
