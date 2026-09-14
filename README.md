# When should a learned policy take over?

Gated residual reinforcement learning for contact-rich peg insertion. MetaWorld
`peg-insert-side`, Gymnasium API, MuJoCo, 200k environment steps per run, CPU only.

**[Videos of every agent →](https://ashrithag.github.io/gated-residual-rl/)** ·
**[Report (PDF) →](report/main.pdf)**

![return and success rate for every method](results/figures/learning_curves.png)

## The short version

Nobody trains manipulation policies from scratch anymore — you start from a
pretrained or scripted controller and improve it. The open question is not *what*
the learned component should do but *when* it should be in control. This measures
that.

| method | seeds | success | return | intervention |
|---|---|---|---|---|
| random agent | 3 | 0% | 8 ± 1 | — |
| PPO (on-policy PG) | 1 | 0% | 15 | — |
| SAC (off-policy Q) | 1 | 0% | 281 | — |
| PETS (model-based, own implementation) | 1 | 0% | 10 | — |
| SAC + contact forces (mod 2) | 1 | 0% | 43 | — |
| SAC + forces + aux loss (mod 2) | 1 | 0% | 15 | — |
| frozen base policy | 3 | 45% ± 20 | 2467 ± 487 | 0% |
| always-on residual | 3 | 75% ± 15 | 2842 ± 587 | 100% |
| **gated residual (mod 1)** | 3 | **85% ± 4** | **3295 ± 270** | **66%** |
| gated + forces (mod 1+2) | 3 | 63% ± 14 | 2494 ± 320 | 63% |
| gated + forces + aux (mod 1+2) | 1 | 35% | 1890 | 64% |

20 evaluation episodes on an environment seed never trained on. ± is the standard
deviation across training seeds.

## Three findings

**No from-scratch method learns anything, and it is not undertuning.** PPO, SAC
and a PETS-style planner all finish at the random-agent line with 0% success. The
reason is measurable: across 5000 steps a random policy averages **0.015** reward
per step, never exceeds 0.057, and never once grasps the peg, while the base
controller averages **4.60**: a **307× gap in mean reward density**. MetaWorld's reward is dense in the
sense of being defined everywhere, but its magnitude lives entirely where the
gripper is already holding the peg. There is no gradient to climb. The PETS run
makes this sharper: its dynamics model trains cleanly (loss 0.157 → 0.008), so
the failure is planning against a reward never observed, not a bad model.

```bash
uv run python -m grrl.diagnose     # reproduces the 307x measurement in ~1 min
```

**Gating looks like it buys reliability — but three seeds cannot prove it.** The
gated residual reaches 85% ± 4 against 75% ± 15 for an always-on residual. Per
seed: gated `[80, 85, 90]`, always-on `[55, 80, 90]`. It is tempting to say the
means are within noise while the spread difference is real, and an earlier version
of this README said exactly that. It does not survive a test: the variance ratio
is 15²/4² ≈ 14 on (2,2) degrees of freedom, and *F*(2,2) at 5% is about 19. A
standard deviation from three points is barely an estimate.

So the honest status is **suggestive, not established**: the gated residual is
never worse on any seed, its worst seed beats the always-on variant's worst by 25
points, and it does this while holding control in 66% of timesteps instead of 100%
and perturbing the base action 38% less (mean correction 0.138 vs 0.221,
averaged over the three seeds).
Eight seeds are queued to settle it — see [NEXT_STEPS.md](NEXT_STEPS.md).

**The control that decides whether any of this is about learning.** The gate could
be helping simply because intervening less perturbs a decent base policy less,
which any reduction in intervention would achieve. `sac_gate_random` opens at a
fixed 66% with no state information; if it matches the learned gate, modification
1's learning contributes nothing. That experiment is implemented and unrun, and it
is the first thing to run next.

The comparison that matters most: the base policy itself scores 45% ± 20, ranging
from 20% to 70% purely on which goals the environment sampled. The gated residual
is both 40 points better and about five times more consistent than the controller
it corrects.

**Contact sensing failed in both compositions.** Bolted onto from-scratch SAC it
changes nothing, and the reason is worth stating precisely because my first
explanation was wrong. The channels are *not* zero — a flailing arm registers
incidental table and self-contact. What is true is that the signal is
**105× smaller in magnitude, 53× lower in variance, and 5 of its 10 dimensions
never vary at all**, because the peg is never grasped. It is non-constant but
task-uninformative, which is the worst case: it costs input dimensions and buys
nothing.

Composing it with the gated residual — where the same channels have zero dead
dimensions and 105× the magnitude — gave a real answer: it *costs* 22 points of
success (63% ± 14 vs 85% ± 4), and the auxiliary contact loss costs more (35%).
Ten extra observation dimensions were not worth their sample cost at this budget.

I deliberately did not tune it after seeing it fail. Normalising the forces or
lowering the auxiliary weight might rescue it, and choosing those changes with
knowledge of the result they were meant to produce is how a negative result gets
laundered into a positive one.

## A result I had to withdraw

On seed 0 the gate's intervention rate climbed to 76% by 50k steps and then fell
to 34% — the gate apparently learning to hand control back as it improved. It was
a clean story and it did not replicate. Averaged over three seeds the rate climbs
and plateaus near 60%; seed 2 ends at 91% intervention with 80% success. The
figure title says what happens, not what I hoped happened.

Two further measurement bugs are worth naming because both produced confident
wrong numbers:

- **The videos showed a different task than the table.** The recorder used the
  training env seed while reported evaluations use `seed + 9000` (unseen goal
  samples). Same trained policy: 85% in the table, **0% on camera**.
- **The reference was measured on the wrong protocol.** An early ad-hoc
  evaluation of the base policy gave 52% ± 10; under the identical protocol every
  trained config uses, it is **45% ± 20**. Every claim in this repo is relative to
  that number, so it had to be measured the same way.

![gate behaviour and per-seed success](results/figures/gating.png)

## The two modifications

**Modification 1 — learned intervention gating.** The standard residual
formulation executes `clip(π_base(s) + α·a_r)` with the learned correction always
active. Here the policy emits one extra action dimension `g`, and the correction
applies only when `g > 0`:

```
a = clip( π_base(s) + α · a_r · 1[g > 0] )
```

with `α = 0.5` and a small penalty `λ = 0.02` per intervening step — about 0.4% of
the reward available in a good step, enough to break ties toward the base
controller without discouraging a correction that earns anything. The gate is a
hard threshold rather than a soft blend on purpose: a soft blend can only scale
the correction, never decline to make one, so it could not answer the question.

**Modification 2 — contact forces and an auxiliary loss.** Six-dimensional
external contact force on the gripper bodies from MuJoCo's `cfrc_ext`, plus a
binary contact flag and three-step history (39 → 49 observation dims), and an
auxiliary head predicting next-step contact trained with BCE at weight 0.1
alongside the critic.

## Running it

Needs [uv](https://docs.astral.sh/uv/). Everything runs on CPU; a residual run is
about 18 minutes on an M4 Pro.

```bash
uv sync

uv run python -m grrl.diagnose                         # reward-density table
uv run python -m grrl.train ppo sac --steps 200000     # required baselines
uv run python -m grrl.pets --steps 40000               # model-based
uv run python -m grrl.train sac_residual sac_gated sac_gated_force \
    --steps 200000 --seeds 0 1 2                       # modifications
uv run python -m grrl.plots                            # figures + results table
uv run python -m grrl.record random base ppo sac pets \
    sac_residual sac_gated sac_gated_force             # videos
uv run python tools/build_site.py                      # videos page in docs/
cd report && tectonic -X compile main.tex              # the PDF
```

```
grrl/
  envs.py        MetaWorld wrapper, force-observation variant, episode stats
  base_policy.py the frozen scripted controller
  residual.py    always-on and gated residual wrappers
  agents.py      every configuration in one registry, so curves stay comparable
  train.py       PPO/SAC training with a shared periodic evaluation
  pets.py        ensemble dynamics model + MPPI planner, from scratch
  nets.py        the auxiliary contact-prediction head
  evaluate.py    one evaluation routine used by every method
  diagnose.py    the reward-density measurement
  plots.py       figures
  record.py      videos
report/main.tex  the write-up
docs/            generated videos page
```

`report/main.tex` picks up the official `corl_2025.sty` automatically if you drop
it beside the file; otherwise it compiles with a close fallback layout.

## References

- Yu et al., [Meta-World](https://arxiv.org/abs/1910.10897) — the benchmark
- Johannink et al., [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201)
- Silver et al., [Residual Policy Learning](https://arxiv.org/abs/1812.06298)
- Chua et al., [PETS](https://arxiv.org/abs/1805.12114) — the model-based baseline
- Williams et al., [Information-Theoretic MPC](https://ieeexplore.ieee.org/document/7989202) — MPPI
- Haarnoja et al., [SAC](https://arxiv.org/abs/1801.01290) · Schulman et al., [PPO](https://arxiv.org/abs/1707.06347)
