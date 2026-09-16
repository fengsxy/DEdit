# Experiment Record

## 2026-08-19: Frozen experiment identity

- Scientific object: complete raw-vs-GT-Preserve by
  T2T-only-vs-joint-M2T+T2T 2x2 training factorial.
- Intended change from the original Week 6 CE factorial: DFlash depth
  `3L -> 5L`.
- Objective: pure gamma-7 position-weighted token cross-entropy on all valid
  non-anchor positions.
- Proposal: canonical 5L 100K DFlash checkpoint
  `/fsx/yuglongx/SpecForge/outputs/paper_closure_eval_ckpts_20260806_v1/dflash_100k`.
- Proposal model SHA256:
  `2c40ecbb74fee5f23614dd552a96f9313e6fddc27e8857b9868009b88ec492bb`.
- Canonical config SHA256:
  `5f8d7b510c6aad8ebdbe5b1e272177234fffc080ecc552eb7cd5ede9d6dc0685`.
- Frozen runtime:
  `/fsx/yuglongx/SpecForge_domino_editor_20260724` at clean commit
  `8b88ca8622bc5e3451ffe8246069a1b0389527d9`.

## 2026-08-19: Fresh 5L step-0 materialized

- Path:
  `/fsx/yuglongx/SpecForge/checkpoints/fresh_init_editor_5l_seed42_20260819_v1/dflash_b16`.
- Initialization: standard untrained `DFlashDraftModel`, seed 42, converted
  to BF16 before serialization.
- Trained steps: 0.
- Tensor count: 58.
- Parameter count: 537,427,200.
- Model SHA256:
  `b2b8c52e70c2525c0aaeddfa66ec6215f086236e3f62d349b8482b668db0a41a`.
- Modeling source SHA256:
  `0647322347399f302e2a8236cccfb6e837762915c1571a1f944d67bc8a4e7f2d`.
- All four cells must load this exact file; no per-cell reinitialization is
  permitted.

## Dynamics contract

- Every output writes `trajectory.jsonl`.
- Full runs log every 10 optimizer steps.
- Both GT cells save `train/gt_fill_rate` and
  `train/gt_overwrite_rate`.
- The paper-facing canvas plot should use the Full cell:
  `gt_joint_fixed/trajectory.jsonl`.
- Smoke parity and plot-compatibility checks are mandatory before full
  submission.
