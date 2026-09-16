# DEdit

DEdit is a parallel speculative drafter that generates a complete proposal and
then edits that proposal with the same bidirectional model before target
verification. Later proposal tokens can therefore help repair earlier
predictions.

This repository is the source and reproducibility package for the Qwen3-4B
and Qwen3-8B experiments. It is based on SpecForge commit
`0d4f87a29ff335979be017075ce635019bf9abde` and contains the frozen DEdit
training implementation used by the selected paper checkpoints.

## What is included

- DEdit/ProposalMix training in `specforge/core/dflash.py`.
- The matching trainer in `scripts/train_dflash.py`.
- W16 and W32 Qwen3-4B/8B drafter configs.
- Portable launchers for W16 training and weights-only W16-to-W32 continuation.
- Fixed-depth P1-P4 evaluation code with CUDA-Graph drafter paths.
- Small paper-result summaries, source hashes, and experiment lineage metadata.
- Release checks that reject model weights, credentials, oversized files, and
  generated logs from the Git repository.

The full private research archive, paper drafts, Week reports, raw traces,
training corpora, and model weights are intentionally not stored in Git.
The separate 27B/agentic project is released in
[`fengsxy/AgenticSepc`](https://github.com/fengsxy/AgenticSepc).

## Installation

Follow [`docs/INSTALL.md`](docs/INSTALL.md) for the tested GPU environment.
The short form is:

```bash
pip install -e .
```

The paper runs used Python 3.11, PyTorch 2.9.1, Transformers 4.57.1, BF16,
and SDPA. Exact package versions and runtime notes are described in
[`docs/INSTALL.md`](docs/INSTALL.md).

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
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for P1-P4 execution,
output-parity gates, and full seven-suite aggregation. Automated agents should
start with [`agent_readme.md`](agent_readme.md).

## Checkpoints

The paper checkpoints are stored on Hugging Face:

- [Qwen3-4B DEdit W32](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W32)
- [Qwen3-8B DEdit W32](https://huggingface.co/liddlefish/Qwen3-8B-DEdit-800K-W32)

These repositories are private while the release is being prepared; the same
links will become public at release time. See
[`dedit/checkpoints/README.md`](dedit/checkpoints/README.md) for the complete
18-checkpoint index, recovery levels, and verification instructions.

## Terminology

The paper-facing name for the training canvas is **ProposalMix**. Historical
artifacts and CLI flags use `GT-Preserve`, `gt_guided`, or `oput`; these names
are preserved only where changing them would break exact lineage.

## License

This release preserves SpecForge's MIT license. See `LICENSE` and the
[upstream SpecForge repository](https://github.com/sgl-project/SpecForge).
