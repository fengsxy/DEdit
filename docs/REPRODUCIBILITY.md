# Reproducibility

Install the environment and pinned evaluator dependency by following
[`INSTALL.md`](INSTALL.md) before using this protocol.

## Frozen method identity

The main release covers two target scales:

| Target | Drafter | Target layers | W16 parent | W32 continuation |
|---|---:|---|---|---|
| Qwen3-4B | 5 layers | 1, 9, 17, 25, 33 | 800K, 6 epochs | fixed 200K sample, 3,000 updates |
| Qwen3-8B | 5 layers | 1, 9, 17, 25, 33 | 800K, 6 epochs | fixed 200K sample, 3,000 updates |

Shared settings are BF16, SDPA, maximum sequence length 2,048, seed 42,
bidirectional proposal attention, and position-weighted token CE. W16 uses
block size 16, 256 anchors, and decay 7. W32 uses block size 32, 192 anchors,
and decay 15.

Training supervises P1 and P2. P3 and P4 recursively reuse the trained editor
at inference time.

## Data contract

Input JSONL records must contain the conversational fields expected by
SpecForge's DFlash dataset loader. The paper used target-aligned responses with
Qwen thinking disabled. The full 800K corpora are not included in Git.

For W32 continuation, sample exactly 200,000 rows uniformly without
replacement with seed 42 while preserving source-file order:

```bash
python dedit/scripts/sample_jsonl.py \
  --input /path/to/full-800k.jsonl \
  --output /path/to/sample-200k-seed42.jsonl \
  --manifest /path/to/sample-200k-seed42.manifest.json \
  --sample-size 200000 \
  --seed 42
```

For exact paper reproduction, also provide the expected input row count and
SHA-256 recorded in the corresponding lineage file under `dedit/repro/`.

## Training

`dedit/scripts/train_dedit.sh` is the portable launcher. Its defaults reproduce
the W16 objective:

- all-token P1 CE plus all-token P2 CE;
- ProposalMix threshold 0.5;
- high-confidence positions replaced by ground-truth tokens in the P2 input;
- remaining positions filled with P1 predictions;
- no probability-L1 auxiliary loss.

Set `TARGET_BACKEND=sglang` for the paper's target-hidden-state generation
backend. `TARGET_BACKEND=hf` is provided as a simpler portability path and must
not be assumed timing-equivalent.

The paper W16 runs used 16 GPUs and global batch 16. The controlled 100K
ablations used global batch 8. Keep the global batch fixed when comparing
methods.

## W32 continuation

Set `INIT_CHECKPOINT` and `STOP_AFTER_STEP=3000`. The trainer validates the
drafter architecture, loads model weights strictly, and leaves optimizer,
scheduler, epoch, and global step fresh.

The W32 config keeps the five-layer architecture and changes the proposal
window. Do not resume the W16 optimizer state for this experiment.

## Evaluation

The frozen evaluators are target-specific:

- `dedit/eval/qwen3-4b/` pins the
  [Qwen3-4B paper revision](https://huggingface.co/Qwen/Qwen3-4B/commit/1cfa9a7208912126459214e8b04321603b3df60c);
- `dedit/eval/qwen3-8b/` pins the
  [Qwen3-8B paper revision](https://huggingface.co/Qwen/Qwen3-8B/commit/b968826d9c46dd6066d109eabc6255188de91218).

Download the corresponding W32 checkpoint before running an evaluation:

```bash
hf download liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --local-dir checkpoints/qwen3-4b-dedit-w32
export DEDIT_QWEN3_4B_W32=$PWD/checkpoints/qwen3-4b-dedit-w32
```

The Hugging Face repositories are private during release preparation and will
be made public without changing these repository IDs.

They support a target-only baseline and fixed-depth DEdit P1-P4 cells. Greedy
paper runs used:

- `enable_thinking=False`;
- one target verification per speculative round;
- deterministic argmax draft proposals;
- 2,048 generated tokens;
- GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, and MT-Bench;
- CUDA-Graph drafting with eager target verification;
- two mirrored timing repetitions for each pass depth.

Validate the downloaded checkpoint, then run one screen suite:

```bash
python dedit/eval/qwen3-4b/verify_setup.py

OUTPUT_ROOT=$PWD/outputs/qwen3-4b \
RUN_KIND=screen \
SUITE=gsm8k \
NPROC_PER_NODE=1 \
bash dedit/eval/qwen3-4b/run_suite.sh
```

Repeat this for all seven suite names in the manifest. Set `NPROC_PER_NODE` to
the number of local GPUs. After every screen cell passes, rerun with
`RUN_KIND=full`; full runs use the bundled 2,048-token manifest and mirrored
P1-P4 timing order.

Before accepting a full run:

1. Inspect the bundled 20-prompt screen manifest.
2. Verify the checkpoint model, config, implementation, and training state.
3. Run a target-only baseline in the same environment.
4. Run P1-P4 on the screen set.
5. Require target-output parity and one-verification-per-round invariants.
6. Run the full manifest only after the screen gate passes.
7. Aggregate mirrored timing repetitions with `summarize_eval.py`.

Each target-specific evaluator exposes only its selected DEdit W32 checkpoint.
Set `DEDIT_QWEN3_4B_W32` or `DEDIT_QWEN3_8B_W32` to the downloaded directory.
The per-target `SOURCE_MANIFEST.sha256` files seal the public evaluator code,
configuration, and prompt manifests.

## Result boundary

The small summaries in `dedit/artifacts/` are report-facing evidence, not a
replacement for raw outputs. Timing is hardware- and runtime-sensitive.
Acceptance and throughput must be reported separately.

The 27B agentic experiments, SGLang concurrency studies, and DFlash2 alignment
work are intentionally split into the `AgenticSepc` repository.
