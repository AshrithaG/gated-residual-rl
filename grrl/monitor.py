"""Is the gate a free runtime monitor for the policy it corrects?

This is the claim that would make the project more than a performance comparison.
If the gate opens where the base controller is about to fail, then training a
residual yields something useful for nothing: a signal that predicts base-policy
failure, which is exactly what anyone deploying a pretrained manipulation policy
lacks.

The test is paired and counterfactual. For each episode seed we run the frozen
base policy alone and record whether it succeeded, then run the gated policy on
the *same* seed and record when its gate opened. If the gate carries information
about base-policy failure, its early-episode open rate should separate the seeds
the base policy was going to fail from the ones it was going to solve. We report
that separation as an AUC, which needs no threshold and is not fooled by the base
policy's success rate being far from 50%.

An AUC near 0.5 means the gate is uninformative about base failure --- it may
still improve performance, but not by knowing where the base policy is weak, and
the monitor framing would be wrong.
"""

from __future__ import annotations

import argparse
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from grrl import agents  # noqa: E402
from grrl.evaluate import RESULTS  # noqa: E402
from grrl.record import policy_for  # noqa: E402

# fraction of the episode the monitor is allowed to see before it must commit;
# a signal that only fires after the failure has happened is not a prediction
PREFIX = 0.4


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney form of the ROC AUC, so ties are handled correctly."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(order.size, dtype=float)
    ranks[order] = np.arange(1, order.size + 1)
    # average ranks within ties
    combined = np.concatenate([pos, neg])
    for value in np.unique(combined):
        mask = combined == value
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2)
                 / (pos.size * neg.size))


def base_outcomes(episodes: int, env_seed: int, seed_base: int) -> dict[int, int]:
    """Did the frozen base policy solve each episode seed, on its own?"""
    env = agents.get("base").build_env(seed=env_seed)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    out = {}
    for i in range(episodes):
        s = seed_base + i
        env.reset(seed=s)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(zero)
            done = term or trunc
        out[s] = int(float(info.get("episode_stats", {}).get("success", 0.0)) > 0)
    env.close()
    return out


def gate_traces(config: str, episodes: int, env_seed: int, seed_base: int,
                model_seed: int) -> dict[int, dict]:
    """Per-episode gate behaviour of the trained gated policy."""
    cfg = agents.get(config)
    env = cfg.build_env(seed=env_seed)
    act = policy_for(cfg, model_seed)
    out = {}
    for i in range(episodes):
        s = seed_base + i
        obs, _ = env.reset(seed=s)
        opens, done, steps = [], False, 0
        while not done:
            action = np.asarray(act(obs), dtype=np.float32)
            opens.append(float(action[4]) > 0.0)
            obs, _, term, trunc, info = env.step(action)
            steps += 1
            done = term or trunc
        opens = np.array(opens, dtype=float)
        cut = max(1, int(len(opens) * PREFIX))
        out[s] = {
            "open_rate_prefix": float(opens[:cut].mean()),
            "open_rate_full": float(opens.mean()),
            "first_open_step": int(np.argmax(opens)) if opens.any() else steps,
            "success": int(float(info.get("episode_stats", {}).get("success", 0.0)) > 0),
        }
    env.close()
    return out


def run(config: str = "sac_gated", episodes: int = 60, model_seed: int = 0,
        env_seed: int | None = None, seed_base: int = 20_000) -> dict:
    env_seed = model_seed + 9_000 if env_seed is None else env_seed
    base = base_outcomes(episodes, env_seed, seed_base)
    gated = gate_traces(config, episodes, env_seed, seed_base, model_seed)

    seeds = sorted(set(base) & set(gated))
    # label 1 = the base policy failed this episode, which is what we want the
    # gate to have anticipated
    labels = np.array([1 - base[s] for s in seeds], dtype=float)
    prefix = np.array([gated[s]["open_rate_prefix"] for s in seeds])
    full = np.array([gated[s]["open_rate_full"] for s in seeds])

    rescued = [s for s in seeds if base[s] == 0 and gated[s]["success"] == 1]
    broken = [s for s in seeds if base[s] == 1 and gated[s]["success"] == 0]

    out = {
        "config": config,
        "model_seed": model_seed,
        "episodes": len(seeds),
        "base_success_rate": round(float(np.mean([base[s] for s in seeds])), 4),
        "gated_success_rate": round(
            float(np.mean([gated[s]["success"] for s in seeds])), 4),
        "auc_prefix": round(auc(labels, prefix), 4),
        "auc_full_episode": round(auc(labels, full), 4),
        "mean_open_rate_when_base_fails": round(
            float(prefix[labels == 1].mean()) if (labels == 1).any() else float("nan"), 4),
        "mean_open_rate_when_base_succeeds": round(
            float(prefix[labels == 0].mean()) if (labels == 0).any() else float("nan"), 4),
        "episodes_rescued": len(rescued),
        "episodes_broken": len(broken),
        "prefix_fraction": PREFIX,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"monitor_{config}_seed{model_seed}.json").write_text(
        json.dumps({"summary": out, "per_episode": gated,
                    "base_success": base}, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="sac_gated")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = ap.parse_args()

    rows = [run(args.config, args.episodes, s) for s in args.seeds]
    print(f"\n{'seed':>4s} {'base':>6s} {'gated':>6s} {'AUC pre':>8s} {'AUC full':>9s} "
          f"{'open|fail':>10s} {'open|ok':>8s} {'rescued':>8s} {'broken':>7s}")
    print("-" * 74)
    for r in rows:
        print(f"{r['model_seed']:4d} {r['base_success_rate']:6.0%} "
              f"{r['gated_success_rate']:6.0%} {r['auc_prefix']:8.3f} "
              f"{r['auc_full_episode']:9.3f} "
              f"{r['mean_open_rate_when_base_fails']:10.3f} "
              f"{r['mean_open_rate_when_base_succeeds']:8.3f} "
              f"{r['episodes_rescued']:8d} {r['episodes_broken']:7d}")

    a = np.array([r["auc_prefix"] for r in rows], dtype=float)
    print(f"\nAUC over the first {PREFIX:.0%} of each episode: "
          f"{np.nanmean(a):.3f} (n={len(a)} model seeds)")
    if np.nanmean(a) > 0.65:
        print("The gate opens earlier and more often on episodes the base policy "
              "would have failed.\nThat is a usable failure predictor obtained as "
              "a by-product of training the residual.")
    elif np.nanmean(a) < 0.58:
        print("The gate carries little information about base-policy failure. It "
              "may still improve\nperformance, but not by knowing where the base "
              "policy is weak, and the monitor\nframing is not supported.")
    else:
        print("Inconclusive at this sample size; more episodes or model seeds "
              "are needed.")


if __name__ == "__main__":
    main()
