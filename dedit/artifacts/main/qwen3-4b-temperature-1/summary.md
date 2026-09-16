# DEdit CE W16 to W32 step 3000 P3, Temperature 1

| Scope | Tau | Accepted drafts | Acceptance | tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| Macro | 6.2208 | 5.2208 | 14.29% | 128.73 | 4.8796x |

| Repeat | tok/s | Speedup |
|---|---:|---:|
| A | 129.01 | 4.8903x |
| B | 128.46 | 4.8694x |

Repeat B vs A tok/s: `-0.42%`.
Seeded A/B output and trajectory parity: `True`.

Sampling uses T_p=1, deterministic T_q=0 proposals, top-p=1, and one eager target verification per speculative round.
