# Experiment Record

## Question

What are the temperature-0 P1, P2, P3, and P4 speedup and accepted-length
results for the new Qwen3-8B DEDIT CE W32 checkpoint?

## Comparison Class

This is a clean inference-pass ablation on one checkpoint. P1 through P4 share
the target, drafter weights, prompts, verifier, token budget, and temperature.
The W16-to-W32 training recipe itself is an operating-point continuation, not
a pure window-size ablation.

## Checkpoint Identity

```text
initialization: Qwen3-8B DEDIT CE W16 final, weights only
continuation: W32 / A192 / gamma15
objective: all-token CE on P1/P2, ce_alpha=1.0, l1_alpha=0.0
optimizer: fresh AdamW and scheduler
training budget: exactly 3,000 W32 updates
checkpoint: epoch_0_step_3000
```

## Evaluation Identity

```text
target revision: b968826d9c46dd6066d109eabc6255188de91218
decode modes: P1, P2, P3, P4
temperature: 0
enable_thinking: false
first EOS: true
maximum new tokens: 2,048
full prompts / responses: 3,405 / 3,485
CUDA graph scope: drafter only
target verifier: eager, once per speculative round
speed denominator: fresh target-only run in the same suite allocation
```

Lifecycle: `trained`; the corrected seven-suite evaluation is being relaunched.
