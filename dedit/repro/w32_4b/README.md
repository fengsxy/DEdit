# GT5 CE W16-to-W32 3K Continuation

This bundle trains the single report-facing Qwen3-4B DEdit checkpoint requested
for the CE rewrite.

## Fixed Training Identity

- Initialization: GT-Preserve CE 800K W16 final checkpoint, model weights only.
- Model: five draft layers with target layers `1,9,17,25,33`.
- Data: the established deterministic 200,000-row sample, seed 42.
- W32 geometry: block 32, 192 anchors, gamma 15.
- Objective: all-token CE on P1 and P2, `ce_alpha=1.0`, `l1_alpha=0.0`.
- GT-Preserve: threshold 0.5, token fill, all-token P1/P2 supervision.
- Optimization: fresh optimizer and scheduler, global batch 16, LR `1e-4`,
  4% warmup, and exactly 3,000 updates.

There is deliberately no W24-to-W32 arm. The completed Probability-L1 path
comparison found direct W16-to-W32 and W24-to-W32 tied at W32, so this CE
replacement uses the shorter direct path.

W32 keeps 192 anchors because `32 * 192 = 24 * 256 = 6,144` proposal
positions per sequence. This matches the successful W24 workload and the
existing W32 operating point while avoiding the W32/A256 memory failure.

## Completion Gates

1. Source, data, sample, config, and initialization hashes pass.
2. A real two-node step-1 smoke proves strict weights-only initialization,
   fresh optimizer/scheduler/global step, `loss == CE`, and zero L1 loss.
3. The formal run produces exactly one checkpoint, `epoch_0_step_3000`.
4. The formal log and serialized state pass the same CE-only checks.

## Paths

```text
local bundle:
  /Users/yuglongx/Dflash++/repro/week9/
    gt5_ce_w16_to_w32_3k_20260818

remote bundle:
  /fsx/yuglongx/experiments/
    gt5_ce_w16_to_w32_3k_20260818_v1

isolated source:
  /fsx/yuglongx/SpecForge_gt5_ce_w32_20260818_hpd

formal output:
  /fsx/yuglongx/SpecForge/outputs/
    gt5_ce_w16_to_w32_3k_20260818_v1
```

Seven-suite P1-P4 and task-trace evaluation are separate checkpoint-gated
bundles. They must not start until the formal checkpoint passes this bundle's
full-output validator.
