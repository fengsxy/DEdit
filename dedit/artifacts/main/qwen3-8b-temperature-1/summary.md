# DEDIT CE Qwen3-8B W16 to W32 step 3000 P3, Temperature 1

| Scope | Tau | Accepted drafts | Acceptance | tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| Macro | 6.0899 | 5.0899 | 14.05% | 127.18 | 4.8967x |

| Repeat | tok/s | Speedup |
|---|---:|---:|
| A | 127.23 | 4.8988x |
| B | 127.14 | 4.8950x |

Repeat B vs A tok/s: `-0.07%`.
Seeded A/B output and trajectory parity: `True`.

Sampling uses T_p=1, deterministic T_q=0 proposals, top-p=1, and one eager target verification per speculative round.
