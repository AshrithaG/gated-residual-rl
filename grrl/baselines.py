"""The two reference points: a random agent and the frozen base policy.

The proposal asks for the random agent over three runs. The base policy is
reported alongside it because it is the number every modification is actually
trying to beat -- a residual that beats random but not the controller it sits on
top of has not done anything.
"""

from __future__ import annotations

import argparse
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from grrl import agents  # noqa: E402
from grrl.evaluate import RESULTS, evaluate  # noqa: E402


def run(name: str, runs: int = 3, episodes: int = 20) -> dict:
    cfg = agents.get(name)
    per_run = []
    for r in range(runs):
        env = cfg.build_env(seed=r)
        if cfg.algo == "random":
            def act(_obs, env=env):
                return env.action_space.sample()
        else:
            # the base policy is driven by its wrapper, so the action is ignored
            zero = np.zeros(env.action_space.shape, dtype=np.float32)

            def act(_obs, zero=zero):
                return zero
        per_run.append(evaluate(env, act, episodes=episodes, seed_base=100_000 + r * 1000))
        env.close()
        print(f"  run {r}: return {per_run[-1]['mean_return']:8.1f}  "
              f"success {per_run[-1]['success_rate']:.0%}")

    returns = np.array([p["mean_return"] for p in per_run])
    out = {
        "config": name,
        "label": cfg.label,
        "runs": runs,
        "episodes_per_run": episodes,
        "mean_return": float(returns.mean()),
        "std_return_across_runs": float(returns.std()),
        "success_rate": float(np.mean([p["success_rate"] for p in per_run])),
        "grasp_rate": float(np.mean([p["grasp_rate"] for p in per_run])),
        "mean_best_distance": float(np.mean([p["mean_best_distance"] for p in per_run])),
        "per_run": [{k: v for k, v in p.items() if k != "per_episode"} for p in per_run],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"baseline_{name}.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["random", "base"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()

    summary = {}
    for name in args.configs:
        print(f"\n{name}:")
        summary[name] = run(name, args.runs, args.episodes)

    print(f"\n{'config':16s} {'mean return':>12s} {'+/- across runs':>16s} "
          f"{'success':>8s} {'grasp':>7s}")
    print("-" * 66)
    for name, s in summary.items():
        print(f"{name:16s} {s['mean_return']:12.1f} {s['std_return_across_runs']:16.1f} "
              f"{s['success_rate']:7.0%} {s['grasp_rate']:6.0%}")


if __name__ == "__main__":
    main()
