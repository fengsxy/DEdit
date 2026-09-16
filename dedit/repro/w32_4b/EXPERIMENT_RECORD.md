# Experiment Record

## Identity

- Hypothesis: a direct 3,000-update W16-to-W32 CE continuation supplies a
  simpler report-facing DEdit operating point without Probability-L1 training.
- Comparison class: objective replacement at the established W32 operating
  point; cross-objective comparison to Probability-L1 remains informative
  because the initialization checkpoint also differs by objective.
- Source checkpoint:
  `/fsx/yuglongx/SpecForge/outputs/gt_preserve_5l5h_b16_800k_a256_e6_2node_20260725/epoch_6_step_289620`.
- Source model SHA-256:
  `3156b2177eca3b497a4f449c2d2ac26ff816cca27bdc243f67859d59cdb7b1eb`.
- Source config SHA-256:
  `5f8d7b510c6aad8ebdbe5b1e272177234fffc080ecc552eb7cd5ede9d6dc0685`.
- Initialization boundary: model weights only; optimizer, scheduler, epoch,
  and global step are not restored.
- Runtime source: detached base commit
  `0d4f87a29ff335979be017075ce635019bf9abde` plus the pinned training,
  CE/L1-core, and target-backend patch set recorded in `SOURCE_MANIFEST.sha256`.

## Frozen Settings

```text
target: Qwen/Qwen3-4B @ 1cfa9a7208912126459214e8b04321603b3df60c
drafter: 5 layers, target layers 1,9,17,25,33
source data: 799,864-row 800K no-thinking corpus
sample: uniform without replacement, 200,000 rows, seed 42
sample order: original source order
sample SHA-256: 459e9caafd0d8cdf46af8b91dba8dcb28452b326f0d918c8b1f52105f3835d68
selected-index SHA-256: 3381ea1bfb1af6f30103e11c564b90d4a2cf63629f7f222cdb4a94d5f712b415
source block / anchors / gamma: 16 / 256 / 7
target block / anchors / gamma: 32 / 192 / 15
objective: CE(P1 all valid tokens) + CE(P2 all valid tokens)
ce_alpha / l1_alpha: 1.0 / 0.0
GT-Preserve: threshold 0.5, token fill, all-token P1 and P2 loss
attention: bidirectional P1 + bidirectional P2
planned scheduler: one sampled-200K epoch, 11,911 optimizer steps
actual W32 budget: stop after optimizer step 3,000
LR / warmup / seed: 1e-4 / 0.04 / 42
nodes / GPUs / global batch: 2 / 16 / 16
max length: 2048
```

The optimizer scheduler retains the full one-epoch horizon. The explicit
step-3,000 stop truncates only the training loop, preserving the same first-3K
LR trajectory used by the established W32 setting.

## Lifecycle

Current stage: `code-ready`.

The run is not `smoke-passed` until a real two-node W32 step strictly loads
the CE W16 weights, starts fresh state, writes `epoch_0_step_1`, and verifies
`loss == CE` with zero L1 contribution. It is not `trained` until
`epoch_0_step_3000` is the sole formal checkpoint and the full validator
passes.

## Evaluation Plan

After the trained gate, evaluate P1, P2, P3, and P4 on the frozen seven-suite
2048-token protocol with `enable_thinking=False`, greedy decoding, one target
verification per round, drafter CUDA graphs, and an eager target verifier.
Run the matched task-trace probes against the same CE W32 checkpoint.
