# 5L Token-CE Training-Design 2x2 Full Evaluation

Paper-standard protocol: seven complete suites, 3,405 prompts / 3,485 response turns per repeat, greedy decoding, and a 2,048-token generation cap.

| Variant | Joint | Canvas | tau | Delta tau |
|---|---:|---:|---:|---:|
| Full | + | + | 5.4989 | - |
| - joint training | - | + | 5.4141 | -0.0848 |
| - ProposalMix | + | - | 5.3549 | -0.1440 |
| - both | - | - | 5.2423 | -0.2565 |

| Effect | Delta tau |
|---|---:|
| Joint under ProposalMix | +0.0848 |
| ProposalMix under joint training | +0.1440 |
| Factorial interaction | -0.0277 |

| Suite | Full | - joint | - ProposalMix | - both |
|---|---:|---:|---:|---:|
| gsm8k | 5.6991 | 5.6088 | 5.5300 | 5.4000 |
| math500 | 6.8798 | 6.7555 | 6.6548 | 6.5402 |
| aime25 | 5.9816 | 5.9026 | 5.7181 | 5.5858 |
| humaneval | 5.7268 | 5.6130 | 5.5876 | 5.4823 |
| mbpp | 5.0263 | 4.9883 | 4.9365 | 4.8634 |
| livecodebench | 5.3962 | 5.3086 | 5.3316 | 5.1797 |
| mt-bench | 3.7823 | 3.7215 | 3.7253 | 3.6447 |

Cross-cell and repeat target-output parity: `True`.
Same-cell repeat trajectory parity: `False`.
Repeat trajectory match rate: `96.61%`.

Target-verified outputs must match across cells and repeats. Proposal trajectories may differ across independent Full-CG captures because padded-K BF16 reductions can flip borderline draft argmaxes; tau therefore pools the symmetric A/B captures and reports their drift.
