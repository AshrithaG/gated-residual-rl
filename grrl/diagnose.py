"""Why from-scratch RL cannot solve this task, measured rather than asserted.

The learning curves show PPO, SAC and PETS flat at the random-agent line. That
invites the obvious objection -- that the baselines were simply undertrained or
badly tuned -- so this quantifies the actual obstacle.

MetaWorld's peg-insertion reward is dense in principle: it is a sum of reaching,
grasping and placing terms. But the terms that carry real magnitude only activate
once the gripper is near the peg and holding it. A random policy never gets there,
so the reward it experiences is nearly flat, and a flat reward gives no gradient
to climb regardless of algorithm or step budget.

The base policy does reach that region. That is the whole mechanism behind
modification 1: the residual learner inherits a starting point inside the part of
the state space where the reward actually has structure.
"""

from __future__ import annotations

import argparse
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from grrl import agents  # noqa: E402
from grrl.evaluate import RESULTS  # noqa: E402


def probe(name: str, steps: int = 6000, seed: int = 0) -> dict:
    """Reward density and how much of the observation ever moves."""
    cfg = agents.get(name)
    env = cfg.build_env(seed=seed)
    rng = np.random.default_rng(seed)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)

    rewards, observations = [], []
    grasped_steps = 0
    obs, _ = env.reset(seed=seed)
    episodes = 0
    for i in range(steps):
        if cfg.algo == "random":
            action = rng.uniform(env.action_space.low, env.action_space.high)
        else:
            action = zero  # the wrapper supplies the base action
        obs, reward, term, trunc, info = env.step(action.astype(np.float32))
        rewards.append(float(reward))
        observations.append(np.asarray(obs, dtype=np.float64))
        grasped_steps += int(float(info.get("grasp_success", 0.0)) > 0)
        if term or trunc:
            episodes += 1
            obs, _ = env.reset(seed=seed + episodes)
    env.close()

    r = np.array(rewards)
    x = np.array(observations)
    std = x.std(axis=0)
    return {
        "config": name,
        "label": cfg.label,
        "steps": steps,
        "reward_mean_per_step": round(float(r.mean()), 4),
        "reward_max_per_step": round(float(r.max()), 4),
        "reward_p99_per_step": round(float(np.percentile(r, 99)), 4),
        # the fraction of time the reward is doing anything at all
        "frac_steps_reward_above_0.1": round(float((r > 0.1).mean()), 4),
        "frac_steps_reward_above_1.0": round(float((r > 1.0).mean()), 4),
        "frac_steps_holding_peg": round(grasped_steps / steps, 4),
        "obs_dims": int(x.shape[1]),
        "obs_dims_effectively_constant": int((std < 0.01).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["random", "base"])
    ap.add_argument("--steps", type=int, default=6000)
    args = ap.parse_args()

    rows = [probe(n, args.steps) for n in args.configs]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "reward_density.json").write_text(json.dumps(rows, indent=2))

    print(f"{'policy':22s} {'reward/step':>12s} {'max':>7s} {'>0.1':>7s} "
          f"{'>1.0':>7s} {'holding':>8s} {'dead obs dims':>14s}")
    print("-" * 82)
    for r in rows:
        print(f"{r['label']:22s} {r['reward_mean_per_step']:12.4f} "
              f"{r['reward_max_per_step']:7.3f} "
              f"{r['frac_steps_reward_above_0.1']:7.1%} "
              f"{r['frac_steps_reward_above_1.0']:7.1%} "
              f"{r['frac_steps_holding_peg']:8.1%} "
              f"{r['obs_dims_effectively_constant']}/{r['obs_dims']:>12}")

    if len(rows) >= 2:
        a, b = rows[0], rows[1]
        ratio = b["reward_mean_per_step"] / max(a["reward_mean_per_step"], 1e-9)
        print(f"\nThe base policy experiences {ratio:.0f}x the reward per step that "
              f"random exploration does.")
        print("A learner starting from scratch has to cross that gap before the "
              "reward tells it anything;\nthe residual learner starts on the far "
              "side of it. That is the argument for modification 1,\nand the reason "
              "the from-scratch curves stay flat.")
    print(f"\nwrote {RESULTS / 'reward_density.json'}")


if __name__ == "__main__":
    main()
