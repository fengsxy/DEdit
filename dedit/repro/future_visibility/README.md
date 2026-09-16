# DEdit CE Future-Visibility Counterfactual

## Question

Re-run the fixed-weight future-visibility counterfactual with the selected CE
DEdit model while preventing each edited proposal position from attending to
proposal tokens on its right. This tests whether observed early-error repairs
depend on future proposal information.

## Fixed Comparison

- DEdit checkpoint: Qwen3-4B, 5L/5H, CE-only, direct W16-to-W32 3K
  continuation, inference P3.
- Shared state: the native W32 P1 proposal.
- Trajectory: native bidirectional W32 P3.
- Data: the exact General, Reasoning/Summary, and Explicit Patch manifests
  used by the completed CE task-trace campaign.
- Target, tokenizer, template, BF16 SDPA backend, verifier, and decoding:
  unchanged.

The counterfactual keeps P1 fixed. Its matched control uses an explicit
all-visible mask; the treatment uses an explicit lower-triangular mask. This
keeps both arms on the same SDPA mask path. P3 recursively edits its own P2
proposal under the same visibility mode. All cached and newly available
target-prefix states remain visible.

## Reported Arms

- `Domino`: the frozen CE task-trace causal-corrector arm.
- `DEdit P3 (BI)`: the frozen native CE task-trace arm.
- `DEdit P3 (explicit BI)`: the matched all-visible SDPA-mask control.
- `DEdit P3 (C)`: the same DEdit weights and mask path with causal P2/P3.
- `DEdit P2 (explicit BI/C)`: same-input diagnostic on the fixed P1 state.

The finalizer refuses to report the new arm unless all six native CE
task-table columns reproduce to three decimal places.

## Interpretation Boundary

The primary contrast is explicit-BI versus explicit-causal. The native no-mask
arm is retained only for CE task-table reproduction and the fixed trajectory
because SDPA can change numerical behavior when any explicit mask is supplied.
This is not a topology-matched training ablation: the checkpoint was trained
with bidirectional edit attention, so aggregate degradation can include
train-test topology shift. The direct P2 comparison is the cleanest behavioral
test because both arms receive exactly the same P1 input.

## Lifecycle

```text
planned -> code-ready -> smoke-passed -> full-running -> evaluated -> reported
```

Current state: `reported`. See `LAUNCH_STATUS.md` for job IDs and the result
summary. Final local artifacts are under `results/final_20260819_v1/`.

## Paths

```text
remote bundle:
  /fsx/yuglongx/experiments/
    dedit_ce_future_visibility_counterfactual_20260818_v1
remote output:
  /fsx/yuglongx/SpecForge/outputs/
    dedit_ce_future_visibility_counterfactual_20260818_v1
```
