"""Model-based RL: a probabilistic ensemble with MPPI planning.

PETS in the shape it is usually written: learn an ensemble of one-step dynamics
models, then act by optimising a short action sequence through the model and
executing only its first action.

Two details matter enough to spell out.

The model predicts a *state delta* rather than the next state. Absolute positions
in this observation span very different scales, and a model that has to reproduce
them exactly spends its capacity learning the identity function.

The reward is learned too. PETS is normally given the true reward function, but
MetaWorld's reward is computed inside the environment from quantities the
observation does not fully expose, so planning against the real reward would mean
reaching into the simulator -- which the policies it is being compared against
cannot do. Learning a reward head keeps the comparison fair and is the honest
version of the algorithm for this setting.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from grrl import agents  # noqa: E402
from grrl.evaluate import RESULTS, append_point, evaluate  # noqa: E402


class DynamicsEnsemble(nn.Module):
    """`n_models` MLPs, each predicting [delta_state, reward].

    Disagreement between members is what makes the planner cautious in parts of
    the state space nobody has visited, which is the entire reason to use an
    ensemble rather than one network.
    """

    def __init__(self, obs_dim: int, act_dim: int, n_models: int = 5,
                 hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.SiLU(),
                nn.Linear(hidden, obs_dim + 1),
            ) for _ in range(n_models)
        ])
        # input normalisation, fitted on the buffer before each round of training
        self.register_buffer("in_mean", torch.zeros(obs_dim + act_dim))
        self.register_buffer("in_std", torch.ones(obs_dim + act_dim))
        self.register_buffer("out_mean", torch.zeros(obs_dim + 1))
        self.register_buffer("out_std", torch.ones(obs_dim + 1))

    def fit_normalizer(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.in_mean, self.in_std = x.mean(0), x.std(0).clamp_min(1e-6)
        self.out_mean, self.out_std = y.mean(0), y.std(0).clamp_min(1e-6)

    def forward(self, obs: torch.Tensor, act: torch.Tensor,
                member: int | None = None) -> torch.Tensor:
        x = (torch.cat([obs, act], dim=-1) - self.in_mean) / self.in_std
        nets = self.nets if member is None else [self.nets[member]]
        out = torch.stack([n(x) for n in nets])
        return out * self.out_std + self.out_mean

    @torch.no_grad()
    def rollout(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Predicted cumulative reward for each action sequence.

        `obs` is [B, obs_dim], `actions` is [B, H, act_dim]. Each candidate is
        propagated through one randomly chosen ensemble member per step, which is
        the standard trajectory-sampling scheme: it mixes model uncertainty into
        the returns instead of trusting a single member for the whole horizon.
        """
        b, horizon, _ = actions.shape
        state = obs.clone()
        total = torch.zeros(b)
        for t in range(horizon):
            member = int(torch.randint(len(self.nets), (1,)))
            pred = self.forward(state, actions[:, t], member=member)[0]
            state = state + pred[:, : self.obs_dim]
            total = total + pred[:, self.obs_dim]
        return total


class MPPIPlanner:
    """Sample action sequences, reweight by predicted return, iterate.

    MPPI rather than CEM: the softmax reweighting uses every sample instead of
    discarding all but an elite set, which behaves better when the model is poor
    early in training and the return estimates are mostly noise.
    """

    def __init__(self, model: DynamicsEnsemble, act_dim: int, horizon: int = 12,
                 samples: int = 300, iterations: int = 4, temperature: float = 1.0,
                 noise: float = 0.5, seed: int = 0):
        self.model = model
        self.act_dim = act_dim
        self.horizon = horizon
        self.samples = samples
        self.iterations = iterations
        self.temperature = temperature
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self._mean = np.zeros((horizon, act_dim), dtype=np.float32)

    def reset(self):
        self._mean[:] = 0.0

    def act(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        obs_b = obs_t.repeat(self.samples, 1)
        mean = self._mean.copy()

        for _ in range(self.iterations):
            noise = self.rng.normal(0, self.noise,
                                    (self.samples, self.horizon, self.act_dim))
            candidates = np.clip(mean[None] + noise, -1.0, 1.0).astype(np.float32)
            returns = self.model.rollout(
                obs_b, torch.as_tensor(candidates)).numpy()
            # softmax weights over predicted return
            adv = returns - returns.max()
            weights = np.exp(adv / max(self.temperature, 1e-6))
            weights /= weights.sum() + 1e-9
            mean = np.einsum("b,bha->ha", weights, candidates).astype(np.float32)

        action = np.clip(mean[0], -1.0, 1.0)
        # warm-start the next step with this plan shifted forward by one
        self._mean[:-1] = mean[1:]
        self._mean[-1] = 0.0
        return action.astype(np.float32)


def train_model(model: DynamicsEnsemble, buffer: list, epochs: int = 40,
                batch: int = 256, lr: float = 1e-3, seed: int = 0) -> float:
    obs = torch.as_tensor(np.array([t[0] for t in buffer]), dtype=torch.float32)
    act = torch.as_tensor(np.array([t[1] for t in buffer]), dtype=torch.float32)
    nxt = torch.as_tensor(np.array([t[2] for t in buffer]), dtype=torch.float32)
    rew = torch.as_tensor(np.array([t[3] for t in buffer]), dtype=torch.float32)
    target = torch.cat([nxt - obs, rew.unsqueeze(-1)], dim=-1)

    model.fit_normalizer(torch.cat([obs, act], dim=-1), target)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    n = obs.shape[0]
    last = 0.0
    for _ in range(epochs):
        # each member sees its own bootstrap sample, so they stay diverse
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            idx = perm[i: i + batch]
            loss = 0.0
            for m in range(len(model.nets)):
                boot = idx[torch.randint(len(idx), (len(idx),), generator=g)]
                pred = model.forward(obs[boot], act[boot], member=m)[0]
                norm_t = (target[boot] - model.out_mean) / model.out_std
                norm_p = (pred - model.out_mean) / model.out_std
                loss = loss + nn.functional.mse_loss(norm_p, norm_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            last = float(loss.detach()) / len(model.nets)
    return last


def run(name: str = "pets", total_steps: int = 30_000, seed: int = 0,
        random_steps: int = 2_000, retrain_every: int = 2_500,
        eval_episodes: int = 5, horizon: int = 12, samples: int = 300) -> dict:
    cfg = agents.get(name)
    env = cfg.build_env(seed=seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))

    torch.manual_seed(seed)
    model = DynamicsEnsemble(obs_dim, act_dim)
    planner = MPPIPlanner(model, act_dim, horizon=horizon, samples=samples, seed=seed)
    buffer: list[tuple] = []
    rng = np.random.default_rng(seed)

    def planner_act(obs):
        return planner.act(np.asarray(obs, dtype=np.float32))

    print(f"{name}: {cfg.label}  ({total_steps:,} steps, seed {seed})", flush=True)
    t0 = time.time()
    steps = 0
    next_train = random_steps
    trained = False

    while steps < total_steps:
        obs, _ = env.reset(seed=seed + len(buffer))
        planner.reset()
        done = False
        while not done and steps < total_steps:
            if steps < random_steps or not trained:
                action = rng.uniform(-1, 1, act_dim).astype(np.float32)
            else:
                action = planner_act(obs)
            nxt, reward, term, trunc, _ = env.step(action)
            buffer.append((np.asarray(obs, dtype=np.float32), action,
                           np.asarray(nxt, dtype=np.float32), float(reward)))
            obs = nxt
            steps += 1
            done = term or trunc

            if steps >= next_train:
                next_train = steps + retrain_every
                loss = train_model(model, buffer, seed=seed)
                trained = True
                eval_env = cfg.build_env(seed=seed + 5_000)
                planner_eval = MPPIPlanner(model, act_dim, horizon=horizon,
                                           samples=samples, seed=seed)

                def eval_act(o, p=planner_eval):
                    return p.act(np.asarray(o, dtype=np.float32))

                stats = evaluate(eval_env, eval_act, episodes=eval_episodes)
                eval_env.close()
                append_point(name, steps, stats)
                print(f"    [{steps:>7,}] model loss {loss:.4f}  "
                      f"return {stats['mean_return']:8.1f}  "
                      f"success {stats['success_rate']:.0%}", flush=True)

    elapsed = time.time() - t0
    eval_env = cfg.build_env(seed=seed + 9_000)
    final_planner = MPPIPlanner(model, act_dim, horizon=horizon, samples=samples,
                                seed=seed)
    stats = evaluate(eval_env, lambda o: final_planner.act(
        np.asarray(o, dtype=np.float32)), episodes=10)
    eval_env.close()
    env.close()

    Path("results/models").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), f"results/models/{name}_seed{seed}.pt")
    out = {"config": name, "label": cfg.label, "steps": total_steps, "seed": seed,
           "seconds": round(elapsed, 1), "buffer": len(buffer),
           **{k: v for k, v in stats.items() if k != "per_episode"}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"final_{name}_seed{seed}.json").write_text(json.dumps(out, indent=2))
    print(f"  done in {elapsed / 60:.1f} min: return {stats['mean_return']:.1f}, "
          f"success {stats['success_rate']:.0%}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--eval-episodes", type=int, default=5)
    args = ap.parse_args()
    run(total_steps=args.steps, seed=args.seed, horizon=args.horizon,
        samples=args.samples, eval_episodes=args.eval_episodes)
