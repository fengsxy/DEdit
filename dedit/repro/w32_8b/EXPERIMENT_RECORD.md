# Experiment Record

## Scientific Question

Does the direct W16-to-W32 3K CE continuation transfer the selected DEDIT
operating point from Qwen3-4B to Qwen3-8B?

## Comparison Class

This is a window-expansion recipe, not a clean window-size ablation. It changes
the draft window from 16 to 32 and adds 3,000 post-training updates while
preserving the target, architecture, CE objective, seed, and evaluation
protocol.

## Frozen Settings

```text
target: Qwen/Qwen3-8B
target revision: b968826d9c46dd6066d109eabc6255188de91218
initial checkpoint: qwen3_8b_gt_preserve_ce_only_800k.../epoch_6_step_289692
initial model SHA-256: 12c0339e042e21492596d21864a3a6d9e8cfff988d5f38b5a85ff8293b0e1193
initialization: weights only; fresh optimizer/scheduler/global step
draft / target layers: 5 / 1,9,17,25,33
source window / anchors / gamma: 16 / 256 / 7
W32 window / anchors / gamma: 32 / 192 / 15
data: deterministic 200K sample of the pinned Qwen3-8B 800K corpus
W32-filtered rows / planned steps: 190,245 / 11,891
full data SHA-256: f76885a747ca0a663911ade43639e544e8632108048cc82c70ecae203fe10ea1
sample SHA-256: 02929af0450bf35274860d9eb3dfc42c7945f3b324288d92f0b08a719e05cfbb
sample index SHA-256: bca76ec384e265f5aa6169efe57875487427b9f02fb93ab73689244b615b6eff
objective: CE(P1 all valid tokens) + CE(P2 all valid tokens)
ce_alpha / l1_alpha: 1.0 / 0.0
GT-Preserve: threshold 0.5, token fill, all-token P1/P2 supervision
nodes / GPUs / global batch: 2 / 16 / 16
LR / warmup / seed: 1e-4 / 0.04 / 42
maximum length / precision / attention: 2048 / BF16 / SDPA
formal update budget: exactly 3,000
```

## Lifecycle

Current stage: `code-ready`.

The bundle must pass local static checks, remote provenance checks, and a real
two-node step-1 smoke before the formal continuation starts. Completion
requires `epoch_0_step_3000`, `loss == CE`, and zero L1 contribution.
