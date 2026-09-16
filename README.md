# DEdit

DEdit is a parallel speculative drafter that generates a complete proposal and
then edits that proposal with the same bidirectional model before target
verification. Later proposal tokens can therefore help repair earlier
predictions.

This repository is the open-source release candidate for the Qwen3-4B and
Qwen3-8B experiments. It is based on SpecForge commit
`0d4f87a29ff335979be017075ce635019bf9abde` and contains the frozen DEdit
training implementation used by the selected paper checkpoints.

## What is included

- DEdit/ProposalMix training in `specforge/core/dflash.py`.
- The matching trainer in `scripts/train_dflash.py`.
- W16 and W32 Qwen3-4B/8B drafter configs.
- Portable launchers for W16 training and weights-only W16-to-W32 continuation.
- Fixed-depth P1-P4 evaluation code with CUDA-Graph drafter paths.
- Small paper-result summaries, source hashes, and experiment lineage records.
- Release checks that reject model weights, credentials, oversized files, and
  generated logs from the Git repository.

The full private research archive, paper drafts, Week reports, raw traces,
training corpora, and model weights are intentionally not stored in Git.
The separate 27B/agentic project is released in `fengsxy/AgenticSepc`.

## Installation

Create an environment suitable for the upstream SpecForge checkout, then:

```bash
pip install -e .
```

The paper runs used Python 3.11, PyTorch 2.9, Transformers 4.57, BF16, and
SDPA. Exact package snapshots and hardware-specific SGLang setup are described
in `docs/REPRODUCIBILITY.md`.

## Train DEdit at W16

```bash
export TARGET_MODEL=Qwen/Qwen3-4B
export DRAFT_CONFIG=dedit/configs/qwen3-4b-dedit-w16.json
export TRAIN_DATA=/path/to/target-aligned.jsonl
export OUTPUT_DIR=/path/to/output

bash dedit/scripts/train_dedit.sh
```

The default launcher uses all-token CE on both trained passes and ProposalMix
input construction. The historical implementation flags are retained for
checkpoint compatibility:

```text
--oput --oput-mode gt_guided
--oput-pass1-loss all
--oput-pass2-fill token
--oput-pass2-loss all
```

## Continue W16 to W32

```bash
export TARGET_MODEL=Qwen/Qwen3-4B
export DRAFT_CONFIG=dedit/configs/qwen3-4b-dedit-w32.json
export TRAIN_DATA=/path/to/fixed-200k-sample.jsonl
export INIT_CHECKPOINT=/path/to/dedit-w16
export OUTPUT_DIR=/path/to/dedit-w32
export BLOCK_SIZE=32
export NUM_ANCHORS=192
export LOSS_DECAY_GAMMA=15
export LEARNING_RATE=1e-4
export NUM_EPOCHS=1
export STOP_AFTER_STEP=3000

bash dedit/scripts/train_dedit.sh
```

This is a weights-only continuation: optimizer, scheduler, epoch, and global
step start fresh.

## Evaluate

The exact per-target evaluation implementations are under
`dedit/eval/qwen3-4b/` and `dedit/eval/qwen3-8b/`. Start with the corresponding
small screen manifest:

```bash
python dedit/eval/qwen3-4b/unified_eval.py make-manifest \
  --max-samples 20 \
  --out /tmp/dedit-screen.json
```

See `docs/REPRODUCIBILITY.md` for checkpoint registration, P1-P4 execution,
output-parity gates, and full seven-suite aggregation.

## Checkpoints

The selected W32 checkpoints are kept outside Git and will be linked from
`dedit/checkpoints/README.md` after Hugging Face publication. Their expected
model hashes are pinned there so an uploaded or downloaded payload can be
verified independently.

## Terminology

The paper-facing name for the training canvas is **ProposalMix**. Historical
artifacts and CLI flags use `GT-Preserve`, `gt_guided`, or `oput`; these names
are preserved only where changing them would break exact lineage.

## License

This release preserves SpecForge's MIT license. See `LICENSE` and
`docs/upstream/SPECFORGE_README.md`.
