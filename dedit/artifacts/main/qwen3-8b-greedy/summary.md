# DEdit CE Qwen3-8B W32 P1-P4

| Pass | Tau | Accepted drafts | Acceptance | tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| P1 | 6.0074 | 5.0074 | 15.75% | 126.91 | 4.8887x |
| P2 | 7.2622 | 6.2622 | 19.42% | 148.97 | 5.7372x |
| P3 | 7.7488 | 6.7488 | 20.77% | 154.98 | 5.9681x |
| P4 | 7.9421 | 6.9421 | 21.31% | 156.21 | 6.0150x |

| Comparison | Tau | Acceptance | tok/s | Positive suites |
|---|---:|---:|---:|---:|
| pass2 vs pass1 | +20.89% | +3.67 pp | +17.38% | 7/7 tau, 7/7 speed |
| pass3 vs pass2 | +6.70% | +1.35 pp | +4.04% | 7/7 tau, 7/7 speed |
| pass4 vs pass3 | +2.50% | +0.55 pp | +0.79% | 7/7 tau, 4/7 speed |

| Pass | Repeat A tok/s | Repeat B tok/s | B vs A |
|---|---:|---:|---:|
| P1 | 127.11 | 126.71 | -0.31% |
| P2 | 148.87 | 149.07 | +0.14% |
| P3 | 155.35 | 154.63 | -0.46% |
| P4 | 156.57 | 155.86 | -0.46% |

Input and final-output parity: `True`.

P1 uses one-pass drafter-CG; P2-P4 use recursive multipass drafter-CG; target verification remains eager.
