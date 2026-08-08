"""Modification 1: residual control, and learning when to use it.

Standard residual RL adds a learned correction to a base action at every
timestep: a = clip(base(s) + alpha * residual(s)). It works, but it makes the
learner responsible for the whole trajectory even where the base policy was
already fine, and every correction it emits on a healthy episode is a chance to
break something that was working.

The gated variant lets the policy also decide *whether* to intervene. It emits
one extra action dimension, a gate value in [-1, 1]; the residual is applied only
when the gate is open, and holding it open costs a small penalty. So the learner
is pushed toward correcting the moments that matter and leaving the rest alone,
and the fraction of the episode it chooses to touch becomes a measurable output
rather than an assumption.

Both wrappers expose the same interface to Stable-Baselines3, so PPO and SAC can
train on either without knowing which one they are in.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from grrl.base_policy import DEFAULT_DEGRADATION, BasePolicy, Degradation


class ResidualWrapper(gym.Wrapper):
    """Always-on residual: the learner corrects every base action.

    `alpha` bounds the correction. Too large and the residual can ignore the base
    policy entirely, which turns the comparison against from-scratch RL into a
    comparison of initialisations; too small and it cannot fix the miscalibration
    it is there to fix. 0.3 leaves the base policy in charge of the trajectory
    while allowing roughly twice the largest calibration error in the sweep.
    """

    def __init__(self, env: gym.Env, alpha: float = 0.3,
                 degradation: Degradation | None = None, seed: int = 0):
        super().__init__(env)
        self.alpha = alpha
        self.base = BasePolicy(degradation or DEFAULT_DEGRADATION, seed=seed)
        self._obs: np.ndarray | None = None
        self._base_action: np.ndarray | None = None
        self.episode_correction = 0.0
        self.episode_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.base.reset()
        self._obs = np.asarray(obs, dtype=np.float64)
        self.episode_correction = 0.0
        self.episode_steps = 0
        return obs, info

    def _combine(self, residual: np.ndarray) -> np.ndarray:
        base = self.base.act(self._obs)
        self._base_action = base
        return np.clip(base + self.alpha * np.asarray(residual, dtype=np.float32),
                       -1.0, 1.0).astype(np.float32)

    def step(self, action):
        combined = self._combine(action)
        self.episode_correction += float(
            np.abs(self.alpha * np.asarray(action[:4])).mean())
        self.episode_steps += 1
        obs, reward, terminated, truncated, info = self.env.step(combined)
        self._obs = np.asarray(obs, dtype=np.float64)
        if terminated or truncated:
            stats = info.setdefault("episode_stats", {})
            stats["mean_correction"] = round(
                self.episode_correction / max(self.episode_steps, 1), 4)
            stats["intervention_fraction"] = 1.0
            stats["base_offset_y"] = round(float(self.base.offset[1]), 4)
        return obs, reward, terminated, truncated, info


class GatedResidualWrapper(ResidualWrapper):
    """Residual plus a learned gate, with a cost for intervening.

    The action is [residual(4), gate(1)]. The gate is a continuous value the
    policy can straddle; thresholding at zero keeps the action space compatible
    with SAC's squashed Gaussian rather than needing a mixed discrete/continuous
    policy.

    `gate_cost` is what makes the gate mean anything. At zero the policy has no
    reason ever to close it and the wrapper degenerates to the always-on case;
    too high and it never opens and the wrapper degenerates to the frozen base
    policy. It is reported as a swept hyper-parameter for exactly that reason.
    """

    def __init__(self, env: gym.Env, alpha: float = 0.3, gate_cost: float = 0.02,
                 degradation: Degradation | None = None, seed: int = 0):
        super().__init__(env, alpha=alpha, degradation=degradation, seed=seed)
        self.gate_cost = gate_cost
        low = np.concatenate([env.action_space.low, [-1.0]]).astype(np.float32)
        high = np.concatenate([env.action_space.high, [1.0]]).astype(np.float32)
        self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self.episode_open = 0

    def reset(self, **kwargs):
        out = super().reset(**kwargs)
        self.episode_open = 0
        return out

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        residual, gate = action[:4], float(action[4])
        open_gate = gate > 0.0
        self.episode_steps += 1

        base = self.base.act(self._obs)
        self._base_action = base
        if open_gate:
            self.episode_open += 1
            self.episode_correction += float(np.abs(self.alpha * residual).mean())
            combined = np.clip(base + self.alpha * residual, -1.0, 1.0)
        else:
            combined = base

        obs, reward, terminated, truncated, info = self.env.step(
            combined.astype(np.float32))
        if open_gate:
            reward = float(reward) - self.gate_cost
        self._obs = np.asarray(obs, dtype=np.float64)

        if terminated or truncated:
            stats = info.setdefault("episode_stats", {})
            frac = self.episode_open / max(self.episode_steps, 1)
            stats["intervention_fraction"] = round(frac, 4)
            stats["mean_correction"] = round(
                self.episode_correction / max(self.episode_steps, 1), 4)
            stats["base_offset_y"] = round(float(self.base.offset[1]), 4)
        return obs, reward, terminated, truncated, info


class BaseOnlyWrapper(gym.Wrapper):
    """The frozen base policy exposed as an environment, so it appears on the
    same axes as everything else. The agent's action is ignored."""

    def __init__(self, env: gym.Env, degradation: Degradation | None = None,
                 seed: int = 0):
        super().__init__(env)
        self.base = BasePolicy(degradation or DEFAULT_DEGRADATION, seed=seed)
        self._obs: np.ndarray | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.base.reset()
        self._obs = np.asarray(obs, dtype=np.float64)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(
            self.base.act(self._obs))
        self._obs = np.asarray(obs, dtype=np.float64)
        if terminated or truncated:
            stats = info.setdefault("episode_stats", {})
            stats["intervention_fraction"] = 0.0
            stats["base_offset_y"] = round(float(self.base.offset[1]), 4)
        return obs, reward, terminated, truncated, info


class ScriptedGateWrapper(ResidualWrapper):
    """Residual behind a gate the policy does not control.

    These are the controls that decide whether modification 1's learning matters.
    The learned gate intervenes about 66% of the time and outperforms an always-on
    residual, which admits two explanations: the gate learned *where* the base
    policy needs help, or simply perturbing a decent controller less often is
    better regardless of where you do it. Only a gate that opens without any
    information can separate them.

    modes
    -----
    ``random``
        Opens with fixed probability, independent of state. Matched to the
        learned gate's measured rate, this is the decisive control: if it scores
        the same, modification 1's gate is contributing nothing beyond a lower
        intervention rate.
    ``phase``
        Opens only while the gripper holds the peg -- a rule anyone could write
        in one line without learning. Tests whether a *learned* gate is worth its
        complexity over a hand-written one.
    ``oracle``
        Opens only during the final portion of the episode, where the base
        policy's misalignment failure actually occurs. An upper bound on what
        well-placed intervention can buy, not a deployable policy.
    """

    def __init__(self, env: gym.Env, mode: str = "random", rate: float = 0.66,
                 alpha: float = 0.3, degradation: Degradation | None = None,
                 seed: int = 0):
        super().__init__(env, alpha=alpha, degradation=degradation, seed=seed)
        if mode not in ("random", "phase", "oracle"):
            raise ValueError(f"unknown gate mode {mode!r}")
        self.mode = mode
        self.rate = rate
        self._rng = np.random.default_rng(seed + 555)
        self.episode_open = 0
        self._holding = False

    def reset(self, **kwargs):
        out = super().reset(**kwargs)
        self.episode_open = 0
        self._holding = False
        return out

    def _should_open(self) -> bool:
        if self.mode == "random":
            return bool(self._rng.random() < self.rate)
        if self.mode == "phase":
            return self._holding
        # oracle: the last stretch of the episode, where insertion happens
        horizon = getattr(self.env, "_max_episode_steps", 500) or 500
        return self.episode_steps > horizon * (1.0 - self.rate)

    def step(self, action):
        residual = np.asarray(action, dtype=np.float32)[:4]
        self.episode_steps += 1
        open_gate = self._should_open()

        base = self.base.act(self._obs)
        self._base_action = base
        if open_gate:
            self.episode_open += 1
            self.episode_correction += float(np.abs(self.alpha * residual).mean())
            combined = np.clip(base + self.alpha * residual, -1.0, 1.0)
        else:
            combined = base

        obs, reward, terminated, truncated, info = self.env.step(
            combined.astype(np.float32))
        self._obs = np.asarray(obs, dtype=np.float64)
        self._holding = float(info.get("grasp_success", 0.0)) > 0

        if terminated or truncated:
            stats = info.setdefault("episode_stats", {})
            stats["intervention_fraction"] = round(
                self.episode_open / max(self.episode_steps, 1), 4)
            stats["mean_correction"] = round(
                self.episode_correction / max(self.episode_steps, 1), 4)
            stats["gate_mode"] = self.mode
        return obs, reward, terminated, truncated, info
