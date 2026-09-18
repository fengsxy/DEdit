# Agent guide

This repository is the public DEdit source and reproduction package. Agents
should optimize for third-party reproducibility, stable checkpoint identity,
and the evidence boundaries documented in the paper artifacts.

## Read first

1. `README.md` for scope and entry points.
2. `docs/INSTALL.md` for the supported environment.
3. `docs/REPRODUCIBILITY.md` for frozen training and evaluation settings.
4. `dedit/data/datasets.json` for pinned dataset lineage.
5. `dedit/checkpoints/README.md` for Hugging Face repositories and recovery
   levels.

## Main implementation

- Training objective and ProposalMix canvas: `specforge/core/dflash.py`
- Trainer: `scripts/train_dflash.py`
- Portable training launcher: `dedit/scripts/train_dedit.sh`
- Smoke and paper launchers: `dedit/scripts/*train*.sh`
- Pinned public-data converter: `dedit/scripts/prepare_training_data.py`
- Dataset registry and synthetic smoke data: `dedit/data/`
- Qwen3-4B/8B W16 and W32 configs: `dedit/configs/`
- P1-P4 evaluators: `dedit/eval/qwen3-4b/` and `dedit/eval/qwen3-8b/`
- Paper-facing aggregates: `dedit/artifacts/`
- Paper figure code and compact inputs: `dedit/artifacts/paper_figures/`
- Training-design and visibility analyses: `dedit/repro/`

## Checkpoint environment variables

```text
DEDIT_QWEN3_4B_W32 -> liddlefish/Qwen3-4B-DEdit-800K-W32
DEDIT_QWEN3_8B_W32 -> liddlefish/Qwen3-8B-DEdit-800K-W32
```

The Hugging Face repository IDs are stable. They may require authentication
during release preparation and will use the same URLs after publication.

## Frozen protocol

- Target revisions must match `docs/REPRODUCIBILITY.md`.
- Dataset revisions, canonical JSONL hashes, and 200K selected-index hashes
  must match `dedit/data/datasets.json`.
- Qwen generation uses `enable_thinking=False`.
- Main paper evaluation uses BF16, SDPA, greedy decoding, and one eager target
  verification per speculative round.
- P1-P4 compare inference depth on the same checkpoint. The checkpoint was
  trained through P2; P3/P4 are recursive inference-only passes.
- Historical names such as `gt_guided`, `GT-Preserve`, and `oput` remain in
  code and artifact keys for compatibility. Public prose uses ProposalMix.

## Before committing

```bash
python dedit/scripts/verify_release.py
python -m pytest -q \
  dedit/tests_test_data_pipeline.py \
  dedit/tests_test_objective.py \
  dedit/tests_test_attention_masks.py \
  dedit/tests \
  dedit/eval/qwen3-4b/tests \
  dedit/eval/qwen3-8b/tests
python dedit/eval/qwen3-4b/verify_setup.py --static-only
python dedit/eval/qwen3-8b/verify_setup.py --static-only
python dedit/artifacts/paper_figures/render_all.py
python -m compileall -q dedit scripts specforge
```

Regenerate the nearest `SOURCE_MANIFEST.sha256` after changing a frozen
evaluation or reproduction bundle, and regenerate `dedit/artifacts/SHA256SUMS`
after changing a released aggregate. Do not silently edit a hash to hide
unexplained source or artifact drift.

Do not commit model weights, training state, raw responses, benchmark caches,
credentials, machine-specific absolute paths, scheduler logs, or profiler
captures. Do not weaken target-output parity checks or silently change frozen
hashes, target revisions, model geometry, or benchmark manifests.
