"""One evaluation loop, used by every method.

The rubric wants mean return against environment steps, on shared axes. That only
means anything if every curve is measured the same way, so evaluation lives here
and not inside each training script: a fixed set of held-out episode seeds, the
policy acting deterministically, and the same statistics recorded for all of them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS = Path("results")
# Evaluation seeds are disjoint from training seeds so a policy cannot be
# rewarded for memorising the episodes it will be scored on.
EVAL_SEED_BASE = 100_000


def rollout(env, act, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    done = False
    total = 0.0
    while not done:
        action = act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        done = terminated or truncated
    stats = dict(info.get("episode_stats", {}))
    stats.setdefault("return", round(total, 2))
    return stats


def evaluate(env, act, episodes: int = 20, seed_base: int = EVAL_SEED_BASE) -> dict:
    rows = [rollout(env, act, seed_base + i) for i in range(episodes)]

    def mean_of(key, default=0.0):
        vals = [r.get(key, default) for r in rows]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    returns = np.array([r["return"] for r in rows], dtype=float)
    return {
        "episodes": episodes,
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        # standard error, because the figure needs a band that shrinks with
        # episodes rather than one that just shows task variance
        "sem_return": float(returns.std() / max(np.sqrt(len(returns)), 1)),
        "success_rate": mean_of("success"),
        "grasp_rate": mean_of("grasped"),
        "mean_best_distance": mean_of("best_obj_to_target", 1.0),
        "intervention_fraction": mean_of("intervention_fraction", None),
        "mean_correction": mean_of("mean_correction", None),
        "per_episode": rows,
    }


def curve_path(name: str) -> Path:
    return RESULTS / "curves" / f"{name}.json"


def append_point(name: str, steps: int, stats: dict) -> None:
    """Record one evaluation on the learning curve."""
    path = curve_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {"name": name, "points": []}
    if path.exists():
        blob = json.loads(path.read_text())
    point = {k: v for k, v in stats.items() if k != "per_episode"}
    point["steps"] = int(steps)
    blob["points"].append(point)
    path.write_text(json.dumps(blob, indent=2))


def load_curve(name: str) -> dict | None:
    path = curve_path(name)
    return json.loads(path.read_text()) if path.exists() else None
