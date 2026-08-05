#!/usr/bin/env bash
# Every experiment in the report. Hours, not minutes -- SAC takes one gradient
# step per environment step and the MPPI planner replans on every step.
#
# Safe to run in pieces: each config writes its own curve and final-result file,
# so you can stop after any line and the figures will use whatever exists.
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONUNBUFFERED=1
STEPS=${STEPS:-200000}
SEED=${SEED:-0}

echo "== baselines (minutes)"
uv run python -m grrl.baselines --runs 3 --episodes 20

echo "== the three required methods"
uv run python -m grrl.train sac --steps "$STEPS" --seed "$SEED"
uv run python -m grrl.train ppo --steps "$STEPS" --seed "$SEED"
# the planner is the bottleneck here, so the step budget is smaller by design
uv run python -m grrl.pets --steps 40000 --seed "$SEED"

echo "== modification 1: residual, and learning when to use it"
uv run python -m grrl.train sac_residual --steps "$STEPS" --seed "$SEED"
uv run python -m grrl.train sac_gated    --steps "$STEPS" --seed "$SEED"

echo "== modification 2: contact forces, and the auxiliary loss"
uv run python -m grrl.train sac_force     --steps "$STEPS" --seed "$SEED"
uv run python -m grrl.train sac_force_aux --steps "$STEPS" --seed "$SEED"

echo "== videos and figures"
uv run python -m grrl.record random base sac ppo pets sac_residual sac_gated \
    sac_force sac_force_aux --episodes 3
uv run python -m grrl.plots
