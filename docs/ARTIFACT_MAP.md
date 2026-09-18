# Artifact map

This file maps the public release surface to the frozen experiment families
that produced the selected DEdit results.

| Purpose | Public path | Frozen experiment family |
|---|---|---|
| DEdit trainer | `scripts/train_dflash.py` | Qwen3-4B W16-to-W32 CE continuation |
| DEdit objective and masks | `specforge/core/dflash.py` | same frozen continuation source |
| Qwen3-4B W32 config | `dedit/configs/qwen3-4b-dedit-w32.json` | `gt5_ce_w16_to_w32_3k_20260818` |
| Qwen3-8B W32 config | `dedit/configs/qwen3-8b-dedit-w32.json` | `qwen3_8b_gt_ce_w16_to_w32_3k_20260818` |
| P1-P4 evaluators | `dedit/eval/qwen3-4b/`, `dedit/eval/qwen3-8b/` | `gt5_ce_w32_p1_p4_eval_20260818` |
| Main DEdit summaries | `dedit/artifacts/main/` | 4B/8B W32 P1-P4 and temperature-1 evaluations |
| Training-design ablation | `dedit/repro/training_ablation/` | matched 5-layer 100K 2x2 factorial |
| Future-visibility analysis | `dedit/repro/future_visibility/` | fixed-weight causal/bidirectional intervention |
| Window scaling | `dedit/artifacts/window_scaling/` | matched W16/W24/W32 continuation summaries |
| Paper figures | `dedit/artifacts/paper_figures/` | compact inputs and plotting code for every paper figure |

Historical bundle identifiers are retained where they help trace a reported
result. Machine-specific paths, scheduler wrappers, and cluster job metadata
have been removed or normalized to repository-relative placeholders.

The Git repository excludes model and optimizer weights, full target-aligned
corpora, raw response traces, scheduler logs, profiler captures, private paper
drafts, weekly reports, and diagnostic-only or unfinished experiment families.
