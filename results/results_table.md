| method | seeds | success rate | return | intervention |
|---|---|---|---|---|
| random agent | 3 | 0% ± 0 | 8 ± 1 | — |
| frozen base policy (no learning) | 3 | 45% ± 20 | 2467 ± 487 | 0% |
| PPO (on-policy PG) | 1 | 0% | 15 | — |
| SAC (off-policy Q) | 1 | 0% | 281 | — |
| PETS (model-based) | 1 | 0% | 10 | — |
| SAC + forces (mod 2) | 1 | 0% | 43 | — |
| SAC + forces + aux (mod 2) | 1 | 0% | 15 | — |
| always-on residual | 3 | 75% ± 15 | 2842 ± 587 | 100% |
| gated residual (mod 1) | 3 | 85% ± 4 | 3295 ± 270 | 66% |
| gated + forces (mod 1+2) | 3 | 63% ± 14 | 2494 ± 320 | 63% |
| gated + forces + aux (mod 1+2) | 1 | 35% | 1890 | 64% |
