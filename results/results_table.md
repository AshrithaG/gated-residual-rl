| method | role | final return | success | gate open |
|---|---|---|---|---|
| random agent | baseline | 8 | 0% | - |
| frozen base policy | baseline | 2403 | 53% | - |
| PPO (on-policy PG) | on_policy | 11 | 0% | - |
| PETS (model-based, MPPI) | model_based | 9 | 0% | - |
| SAC + gated residual (mod 1) | mod1 | 2561 | 45% | 35% |
| SAC + forces + aux contact loss (mod 2) | mod2 | 7 | 0% | - |
