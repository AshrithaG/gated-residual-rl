"""Train one configuration and record its learning curve.

Evaluation is periodic and identical for every method (grrl.evaluate), so the
curves land on shared axes as the rubric requires. Training seeds and evaluation
seeds are disjoint.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

from grrl import agents  # noqa: E402
from grrl.evaluate import RESULTS, append_point, evaluate  # noqa: E402
from grrl.nets import AuxContactCallback, ContactAuxExtractor  # noqa: E402

MODELS = Path("results/models")

# Kept close to SB3 defaults on purpose. The project's claims are about the
# environment wrappers and the observation, so tuning each algorithm separately
# would confound exactly the comparison it is trying to make.
PPO_KWARGS = dict(n_steps=2048, batch_size=64, gae_lambda=0.95, gamma=0.99,
                  n_epochs=10, ent_coef=0.0, learning_rate=3e-4, clip_range=0.2,
                  policy_kwargs=dict(net_arch=[256, 256]))
SAC_KWARGS = dict(buffer_size=300_000, batch_size=256, gamma=0.99, tau=0.005,
                  learning_starts=2_000, train_freq=1, gradient_steps=1,
                  learning_rate=3e-4, policy_kwargs=dict(net_arch=[256, 256]))


class PeriodicEval(BaseCallback):
    """Evaluate on held-out seeds every `every` steps and append to the curve."""

    def __init__(self, cfg: agents.Config, every: int, episodes: int,
                 seed: int, verbose: int = 0):
        super().__init__(verbose)
        self.cfg = cfg
        self.every = every
        self.episodes = episodes
        self.seed = seed
        self._next = 0
        self._env = None

    def _on_training_start(self) -> None:
        self._env = self.cfg.build_env(seed=self.seed + 5_000)
        self._evaluate()

    def _evaluate(self) -> None:
        def act(obs):
            action, _ = self.model.predict(obs, deterministic=True)
            return action

        stats = evaluate(self._env, act, episodes=self.episodes)
        append_point(self.cfg.name, self.num_timesteps, stats)
        extra = ""
        if stats.get("intervention_fraction") is not None:
            extra = f"  gate open {stats['intervention_fraction']:.0%}"
        print(f"    [{self.num_timesteps:>7,}] return {stats['mean_return']:8.1f}  "
              f"success {stats['success_rate']:.0%}{extra}", flush=True)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._next = self.num_timesteps + self.every
            self._evaluate()
        return True

    def _on_training_end(self) -> None:
        self._evaluate()
        if self._env is not None:
            self._env.close()


def build_agent(cfg: agents.Config, env, seed: int):
    if cfg.algo == "ppo":
        return PPO("MlpPolicy", env, seed=seed, verbose=0, **PPO_KWARGS)
    if cfg.algo != "sac":
        raise ValueError(f"{cfg.algo} is not trained here; see grrl.pets")

    kwargs = dict(SAC_KWARGS)
    if cfg.kwargs.get("aux_contact"):
        kwargs["policy_kwargs"] = dict(
            net_arch=[256, 256],
            features_extractor_class=ContactAuxExtractor,
            features_extractor_kwargs=dict(features_dim=256),
            # the encoder is shared so the auxiliary gradient reaches the critic's
            # representation too, which is the point of the modification
            share_features_extractor=True,
        )
    return SAC("MlpPolicy", env, seed=seed, verbose=0, **kwargs)


def train(name: str, steps: int, seed: int = 0, eval_every: int = 10_000,
          eval_episodes: int = 10) -> dict:
    cfg = agents.get(name)
    env = Monitor(cfg.build_env(seed=seed))
    model = build_agent(cfg, env, seed)

    callbacks: list[BaseCallback] = [
        PeriodicEval(cfg, eval_every, eval_episodes, seed)]
    if cfg.kwargs.get("aux_contact"):
        callbacks.append(AuxContactCallback())

    print(f"{name}: {cfg.label}  ({steps:,} steps, seed {seed})", flush=True)
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    MODELS.mkdir(parents=True, exist_ok=True)
    model.save(MODELS / f"{name}_seed{seed}")
    env.close()

    final = agents.get(name).build_env(seed=seed + 9_000)

    def act(obs):
        action, _ = model.predict(obs, deterministic=True)
        return action

    stats = evaluate(final, act, episodes=20)
    final.close()
    out = {"config": name, "label": cfg.label, "steps": steps, "seed": seed,
           "seconds": round(elapsed, 1),
           **{k: v for k, v in stats.items() if k != "per_episode"}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"final_{name}_seed{seed}.json").write_text(json.dumps(out, indent=2))
    print(f"  done in {elapsed / 60:.1f} min: return {stats['mean_return']:.1f}, "
          f"success {stats['success_rate']:.0%}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="run several seeds; overrides --seed. Error bars over "
                         "seeds are the only honest way to compare two configs "
                         "whose success rates differ by less than the noise.")
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    args = ap.parse_args()
    seeds = args.seeds if args.seeds else [args.seed]
    for seed in seeds:
        for name in args.configs:
            train(name, args.steps, seed, args.eval_every, args.eval_episodes)


if __name__ == "__main__":
    main()
