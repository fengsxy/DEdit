# Qwen3-8B DEDIT CE W16-to-W32 3K Continuation

This bundle creates the Qwen3-8B W32 CE checkpoint that matches the selected
Qwen3-4B CE continuation recipe.

## Fixed Training Identity

- Initialization: Qwen3-8B GT-Preserve CE 800K W16 final, model weights only.
- Model: five draft layers with target layers `1,9,17,25,33`.
- Data: the frozen 200,000-row seed-42 sample of the Qwen3-8B 800K
  no-thinking corpus.
- W32 geometry: block 32, 192 anchors, gamma 15.
- Objective: all-token `CE_P1 + CE_P2`, with `ce_alpha=1.0` and
  `l1_alpha=0.0`.
- Optimization: fresh optimizer and scheduler, global batch 16, LR `1e-4`,
  4% warmup, and exactly 3,000 updates.

## Completion Gates

1. Source, target, data, sample, config, and initialization hashes pass.
2. A real two-node step-1 smoke proves strict weights-only initialization,
   fresh optimizer/scheduler/global step, W32/A192/gamma15, `loss == CE`,
   and zero L1 contribution.
3. The formal run produces exactly one checkpoint, `epoch_0_step_3000`.
4. The formal log and serialized state pass the same identity checks.

## Paths

```text
local bundle:
  /Users/yuglongx/Dflash++/repro/week9/
    qwen3_8b_gt_ce_w16_to_w32_3k_20260818

remote bundle:
  /fsx/yuglongx/experiments/
    qwen3_8b_gt_ce_w16_to_w32_3k_20260818_v1

isolated source:
  /fsx/yuglongx/SpecForge_qwen3_8b_gt_ce_w32_20260818_hpd

formal output:
  /fsx/yuglongx/SpecForge/outputs/
    qwen3_8b_gt_ce_w16_to_w32_3k_20260818_v1
```

After the trained gate, the evaluation runs P1-P4 at temperature 0 on GSM8K,
MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench-1055, and MT-Bench.
