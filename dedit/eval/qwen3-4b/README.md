# GT5 CE W32 P1-P4 Seven-Suite Evaluation

This bundle evaluates the single Qwen3-4B DEdit CE W32 step-3000 checkpoint
at inference depths P1, P2, P3, and P4.

## Frozen Protocol

```text
target: Qwen3-4B @ 1cfa9a7208912126459214e8b04321603b3df60c
drafter: DEdit 5L CE, direct W16-to-W32 continuation
checkpoint: gt5_ce_w16_to_w32_3k_20260818_v1/epoch_0_step_3000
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

All pass depths share one target-only baseline. P1 uses the one-pass CUDA
Graph implementation; P2-P4 use the recursive multipass CUDA Graph
implementation. This keeps the drafter graph boundary appropriate to each
pass count while preserving one eager target verification per round.

## Gates

1. Verify the formal training checkpoint, serialized CE-only arguments,
   launch manifest, implementation hash, and frozen baseline cache.
2. Run seven independent 20x128 screen jobs.
3. Require complete P1-P4 input/output parity and valid metrics.
4. Run seven independent full 2048-token jobs.
5. Aggregate symmetric timing repeats and archive result hashes.

## Paths

```text
remote bundle:
  /fsx/yuglongx/experiments/gt5_ce_w32_p1_p4_eval_20260818_v1
remote output:
  /fsx/yuglongx/SpecForge/outputs/
    gt5_ce_w32_p1_p4_7suite_2048_eval_20260818_v1
```
