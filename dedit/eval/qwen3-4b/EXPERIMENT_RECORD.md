# Experiment Record

## Question

For the CE W32 checkpoint, how do accepted tokens per verification and
end-to-end single-request throughput change from P1 through P4?

## Comparison Class

This is a clean inference-pass ablation on one checkpoint. All pass depths
share the same target, drafter weights, prompts, verifier, token budget, and
temperature. P1 uses its dedicated one-pass CUDA Graph; P2-P4 use the
recursive multipass CUDA Graph. The eager target boundary is unchanged.

## Checkpoint

```text
/fsx/yuglongx/SpecForge/outputs/
  gt5_ce_w16_to_w32_3k_20260818_v1/
epoch_0_step_3000
```

Model SHA-256:
`de2f65a1a0f8547bc2426a9127bb01ff929f0d60d4594c690c1b9af169c21320`.

The gate requires W32, five draft layers, target layers `1,9,17,25,33`,
192 anchors, gamma 15, all-token CE on P1/P2, seed 42, global step 3000,
and zero L1 weight.

## Timing Order

Full cells run in one suite allocation as:

```text
P1a, P2a, P3a, P4a, P4b, P3b, P2b, P1b
```

This symmetric order controls monotonic allocation drift. P3 and P4 are
inference-only recurrences; the checkpoint was trained through P2.

## Lifecycle

Current stage: `trained`.

The formal training validator passed. Evaluation still requires its own deep
checkpoint-identity and frozen-baseline gate before any screen cell starts.
