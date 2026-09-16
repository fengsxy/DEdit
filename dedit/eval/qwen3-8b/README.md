# Qwen3-8B DEDIT CE W32 P1-P4 Evaluation

This bundle evaluates the direct Qwen3-8B W16-to-W32 CE continuation at
inference depths P1, P2, P3, and P4.

## Frozen Protocol

```text
target: Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218
drafter: DEDIT 5L CE, direct W16-to-W32 continuation
checkpoint: qwen3_8b_gt_ce_w16_to_w32_3k_20260818_v1/epoch_0_step_3000
window: W32 (31 proposed tokens)
decode modes: P1, P2, P3, P4
temperature: 0
template: enable_thinking=false
target verifications per round: 1
P1 graph: complete one-pass drafter forward, lm_head, and argmax
P2-P4 graph: all requested drafter passes plus token-canvas glue
target verifier: eager
suites: GSM8K, MATH-500, AIME25, HumanEval, MBPP,
        LiveCodeBench-1055, MT-Bench
screen: 20 fixed prompts per suite, 128 generated tokens
full: 3,405 prompts / 3,485 responses, 2,048 generated tokens
```

Each full suite job uses symmetric timing order:

```text
P1a -> P2a -> P3a -> P4a -> P4b -> P3b -> P2b -> P1b
```

Each full suite allocation first runs a fresh target-only baseline, which is
the speedup denominator for all eight P1/P2/P3/P4 timing cells in that
allocation.
Its inputs and outputs must match the frozen Qwen3-8B baseline on every
response. The six standard-suite references come from the completed 8B eager
evaluation; LiveCodeBench uses the refreshed 1,055-prompt 8B baseline. Every
reference is pinned by path, response identity, and SHA-256 in
`baseline_sources.json`.

## Gates

1. Wait for training job `6939` and its exact-step-3000 validator.
2. Verify the checkpoint state, CE-only arguments, launch provenance,
   implementation, model geometry, and all seven frozen baseline references.
3. Run seven independent `20x128` screen jobs.
4. Require complete P1/P2/P3/P4 input and final-output parity.
5. Run a fresh target-only baseline and eight symmetric method timings in each
   of seven independent `2048`-token full jobs, then aggregate both repeats.

Throughput is drafter-CG with an eager target verifier, not target single-CG.

## Paths

```text
remote bundle:
  /fsx/yuglongx/experiments/qwen3_8b_gt_ce_w32_p1_p4_eval_20260818_v1
remote output:
  /fsx/yuglongx/SpecForge/outputs/
    qwen3_8b_gt_ce_w32_p1_p4_7suite_2048_eval_20260818_v1
```
