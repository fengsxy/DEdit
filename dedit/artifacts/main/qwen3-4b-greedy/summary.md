# DEdit CE W32 P1-P4

| Pass | Tau | Accepted drafts | Acceptance | tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| P1 | 5.9304 | 4.9304 | 15.53% | 124.98 | 4.7370x |
| P2 | 7.1234 | 6.1234 | 19.00% | 144.51 | 5.4781x |
| P3 | 7.5769 | 6.5769 | 20.26% | 150.98 | 5.7241x |
| P4 | 7.7704 | 6.7704 | 20.76% | 151.25 | 5.7349x |

| Comparison | Tau | Acceptance | tok/s | Positive suites |
|---|---:|---:|---:|---:|
| pass2 vs pass1 | +20.12% | +3.48 pp | +15.63% | 7/7 tau, 7/7 speed |
| pass3 vs pass2 | +6.37% | +1.25 pp | +4.48% | 7/7 tau, 7/7 speed |
| pass4 vs pass3 | +2.55% | +0.51 pp | +0.18% | 7/7 tau, 4/7 speed |

| Pass | Repeat A tok/s | Repeat B tok/s | B vs A |
|---|---:|---:|---:|
| P1 | 124.98 | 124.99 | +0.01% |
| P2 | 144.27 | 144.75 | +0.33% |
| P3 | 151.41 | 150.57 | -0.55% |
| P4 | 151.85 | 150.67 | -0.78% |

Input and final-output parity: `True`.

P1 uses one-pass drafter-CG; P2-P4 use recursive multipass drafter-CG; target verification remains eager.
