# Matched 5L Token-CE Training-Design 2x2 Full Evaluation

This bundle evaluates the new 5L version of the original four-cell
training-design factorial under the same paper-standard protocol used for the
completed 3L CE table.

## Scientific identity

```text
target:             Qwen3-4B revision 1cfa9a7...
proposal:           frozen canonical 5L DFlash 100K
proposal SHA256:    2c40ecbb74fee5f23614dd552a96f9313e6fddc27e8857b9868009b88ec492bb
editors:            four matched 5L token-CE 100K step-73,326 checkpoints
parameters/model:   537,427,200
target layers:      [1, 9, 17, 25, 33]
suite coverage:     all 3,405 prompts / 3,485 response turns
LiveCodeBench:      all 1,055 prompts / 1,055 response turns
generation cap:     2,048 tokens
decode:             greedy, enable_thinking=False, first EOS
geometry:           B16 / 15 draft tokens
verification:       one target verification per speculative round
graph scope:        frozen proposal + separate editor + token-canvas glue
```

## Factorial mapping

| Paper row | Joint | GT-Preserve | Mode | Train job |
|---|---:|---:|---|---:|
| Full | + | + | `gt_joint_fixed` | 7302 |
| - joint training | - | + | `gt_t2t_only` | 7301 |
| - GT-Preserve | + | - | `joint_fixed` | 7300 |
| - both | - | - | `t2t_only` | 7299 |

GT-Preserve changes only the pass-2 input canvas. Every enabled branch uses
hard-label token CE over all valid non-anchor positions with gamma-7
positional weighting. Joint cells optimize `L_T2T + L_M2T`; the other cells
optimize `L_T2T`.

## Dependency graph

Evaluation is split by `method x suite` so completed cells do not wait for the
slowest training run:

1. Each method has one 1-prompt graph/eager smoke. A running train job is
   attached with `afterok`; an already completed train job is revalidated and
   submitted without a stale dependency.
2. The method's seven full-suite jobs depend on its smoke.
3. One CPU reconcile job per suite waits for all four methods and requires
   exact target-output parity across cells and captures.
4. The final summary waits for all seven reconcile jobs.

Each full cell is captured twice (`a`, `b`) and both captures are pooled.

## Integrity gates

- `verify_setup.py` checks the source manifest, target revision, full prompt
  hashes/counts, 5L config and parameter inventory, proposal hash, final editor
  training mode/state/recipe, and the suite's cached target baseline.
- Each smoke computes and freezes the final editor SHA256. Every downstream
  suite job rehashes the editor and must match that record.
- Each method smoke requires target-baseline parity and Full-CG/eager parity.
- `verify_cell.py` checks every response key, graph flag, parameter count,
  verifier count, and acceptance-length bound.
- Suite reconciliation requires target-output parity across all four cells and
  both captures before the final table can be generated.

The target baselines are reused from the byte-identical full manifest in the
completed 3L Probability-L1 Full-CG evaluation. They contain target-policy
outputs only and are independent of drafter depth or editor objective.

## Paths

```text
local bundle:
  /Users/yuglongx/Dflash++/repro/week9/
    m2t_t2t_gt_preserve_2x2_ce_5l_full_eval_20260819

remote bundle:
  /fsx/yuglongx/experiments/
    m2t_t2t_gt_preserve_2x2_ce_5l_full_eval_20260819_v1

remote output:
  /fsx/yuglongx/SpecForge/outputs/
    m2t_t2t_gt_preserve_2x2_ce_5l_full_eval_20260819_v1
```
