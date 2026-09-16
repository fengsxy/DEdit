# Matched 5L Token-CE Training-Design 2x2 at 100K

## Scientific comparison

This bundle repeats the original Week 6 training-design factorial with one
intended change: both the frozen proposal and the trainable editor use the
canonical five-layer DFlash architecture instead of three layers.

| Paper row | Mode | T2T canvas | Supervision |
|---|---|---|---|
| Full | `gt_joint_fixed` | GT-Preserve | M2T + T2T |
| - joint training | `gt_t2t_only` | GT-Preserve | T2T only |
| - GT-Preserve | `joint_fixed` | raw frozen-A proposal | M2T + T2T |
| - both | `t2t_only` | raw frozen-A proposal | T2T only |

All four trainable editors start from one byte-identical standard untrained
5L seed-42 state. All four use the same frozen canonical 5L 100K DFlash
proposal, data order, sampled anchors, optimizer schedule, and pure weighted
token cross-entropy.

## Frozen inputs

```text
target:
  Qwen/Qwen3-4B

frozen proposal A:
  /fsx/yuglongx/SpecForge/outputs/
    paper_closure_eval_ckpts_20260806_v1/dflash_100k
  model SHA256:
    2c40ecbb74fee5f23614dd552a96f9313e6fddc27e8857b9868009b88ec492bb

fresh trainable editor:
  /fsx/yuglongx/SpecForge/checkpoints/
    fresh_init_editor_5l_seed42_20260819_v1/dflash_b16
  model SHA256:
    b2b8c52e70c2525c0aaeddfa66ec6215f086236e3f62d349b8482b668db0a41a

5L config SHA256:
  5f8d7b510c6aad8ebdbe5b1e272177234fffc080ecc552eb7cd5ede9d6dc0685

modeling source SHA256:
  0647322347399f302e2a8236cccfb6e837762915c1571a1f944d67bc8a4e7f2d
```

Both proposal and fresh init expose 58 tensors and 537,427,200 parameters.
The runtime is the clean frozen SpecForge worktree at commit
`8b88ca8622bc5e3451ffe8246069a1b0389527d9`.

## Matched protocol

```text
data:                 qwen3-4b-100k.jsonl, 99,987 rows
trainable model:      5L, target layers [1, 9, 17, 25, 33]
block / proposals:    B16 / 15 future tokens
anchors:              256
GT threshold:         0.5
objective:            pure weighted token CE
loss decay gamma:     7
learning rate:        6e-4
warmup ratio:         0.04
global batch:         8
epochs / steps:       6 / 73,326
steps per epoch:      12,221
max length:           2,048
seed / anchor seed:   42 / 314159
precision:            BF16
attention:            SDPA
gate checkpoints:     12,221; 36,663; 73,326
```

## Training-dynamics artifact

Every cell writes `<output>/trajectory.jsonl`. Full runs append one JSON
record every 10 optimizer steps, so a completed run has steps 10 through
73,320. The GT cells record:

```text
train/gt_fill_rate
train/gt_overwrite_rate
```

`gt_joint_fixed/trajectory.jsonl` is directly compatible with
`docs/iclr2027/figures/plot_gt_preserve_training_dynamics.py` when supplied
through `--trajectory` and `--skip-hash-check`. The serial smoke refuses to
pass unless both fields are present, finite, ordered as
`0 <= overwrite <= fill <= 1`, and the file parses with mode
`gt_joint_fixed`.

## Required gates

1. Source manifest, Python compilation, shell syntax, checkpoint hashes,
   tensor inventory, config, runtime commit, and direct CE tests pass.
2. Each Slurm allocation must pass an allocation-local clean-GPU process
   check before loading a model.
3. A serial four-mode two-step H100 smoke proves common data, anchor,
   proposal, confidence, and within-canvas trajectories.
4. The smoke proves first-update T2T CE parity within both raw and GT pairs,
   common M2T CE across joint modes, pure-CE loss identities, and dynamics
   logging.
5. Only after the smoke gate passes are four full 100K jobs submitted.

## Paths

```text
local bundle:
  /Users/yuglongx/Dflash++/repro/week9/
    m2t_t2t_gt_preserve_2x2_ce_5l_100k

remote bundle:
  /fsx/yuglongx/experiments/
    m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1

smoke outputs:
  /fsx/yuglongx/SpecForge/outputs/
    m2t_t2t_gt_preserve_2x2_ce_5l_100k_smoke_20260819_v1

full outputs:
  /fsx/yuglongx/SpecForge/outputs/
    m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1
```
