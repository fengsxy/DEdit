# DEdit CE Future-Visibility Experiment Record

## Scientific Comparison

```text
Control:
  fixed W32 P1 -> explicit-all-visible P2 -> explicit-all-visible P3

Counterfactual:
  same fixed W32 P1 -> explicit-causal P2 -> explicit-causal P3
```

The causal mask permits every query to attend to all cached and fresh target
context. Within the 32-token proposal canvas, query position `i` can attend
only to proposal positions `j <= i`.

## Identity

```text
Target:
  Qwen3-4B revision
  1cfa9a7208912126459214e8b04321603b3df60c

DEdit:
  /fsx/yuglongx/SpecForge/outputs/
    gt5_ce_w16_to_w32_3k_20260818_v1/epoch_0_step_3000
  model sha256:
    de2f65a1a0f8547bc2426a9127bb01ff929f0d60d4594c690c1b9af169c21320

CE task-trace reference:
  /fsx/yuglongx/SpecForge/outputs/
    dedit_w32_ce_p3_task_trace_20260818_v1
```

All arms use greedy decoding, `enable_thinking=false`, BF16 SDPA, target
layers `[1,9,17,25,33]`, and the native DEdit P3 trajectory.

The DEdit checkpoint is the exact 3,000-step W16-to-W32 CE-only
continuation with W32/A192/gamma15, seed 42, `ce_alpha=1.0`, and
`l1_alpha=0.0`.

## Gates

1. Unit-test exact lower-triangular proposal geometry.
2. Record native versus explicit-all-visible SDPA numerical drift.
3. Match a direct target reference in one-response smoke runs.
4. Validate every shard and reproduce the six frozen CE task-table columns.
5. Report paired accepted-prefix effects and readable first-error repairs.

## Claim Boundary

The primary explicit-all-visible versus explicit-causal contrast establishes
whether this trained model's realized repair changes when future proposal
visibility is removed on a matched SDPA mask path. It does not by itself
estimate the performance of a model trained causally from scratch.
