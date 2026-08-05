"""The frozen base policy the residual learns on top of.

MetaWorld ships a scripted controller for each task. It is not a neural policy,
but for the question this project asks it plays the same role a pretrained
manipulation policy would: it is fixed, it is decent, and it fails in
structured, repeatable ways.

An expert that succeeds every time leaves nothing for a residual to learn, so
the base policy is deliberately degraded to a stated competence level. That is
also the realistic case -- a pretrained policy transferred to a new instance of
a task is usually good-not-perfect, and the degradations here (miscalibrated
end-effector offset, noisy actions, delayed gripper) are the three ways such a
transfer actually goes wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from metaworld.policies import SawyerPegInsertionSideV3Policy


@dataclass
class Degradation:
    """How far the base policy is from ideal.

    calibration_offset: error in where the controller believes the hole is, in
        metres -- the miscalibration a real deployment has, and the one a residual
        can genuinely fix.
    offset_jitter: if set, the y-offset is redrawn uniformly from
        `offset_range` at every reset instead of held fixed.
    action_noise: per-step Gaussian noise on the commanded action.
    gripper_delay: steps by which the grasp command lags, which causes the
        fumbled pickups that make the task fail early.
    """

    calibration_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    action_noise: float = 0.0
    gripper_delay: int = 0
    offset_jitter: bool = False
    offset_range: tuple[float, float] = (-0.048, -0.028)

    def as_dict(self) -> dict:
        return {"calibration_offset": list(self.calibration_offset),
                "action_noise": self.action_noise,
                "gripper_delay": self.gripper_delay,
                "offset_jitter": self.offset_jitter,
                "offset_range": list(self.offset_range)}


# Success is a cliff in this task: sweeping the y-offset, the scripted controller
# goes from 70% success at -0.038 m to 15% at -0.040 m. A fixed offset anywhere
# near 50% would therefore be decided by which side of a 2 mm knife-edge the seed
# lands on, which is no basis for a benchmark.
#
# So the offset is redrawn every episode across that cliff. The base policy then
# succeeds on easy draws and fails on hard ones at a stable overall rate, and --
# the reason this matters for modification 1 -- whether help is needed becomes a
# property of the episode that a gate can actually learn to detect.
DEFAULT_DEGRADATION = Degradation(calibration_offset=(0.0, -0.038, 0.012),
                                  action_noise=0.05,
                                  gripper_delay=2,
                                  offset_jitter=True)


class BasePolicy:
    """Scripted peg-insertion controller, optionally degraded."""

    def __init__(self, degradation: Degradation | None = None, seed: int = 0):
        self.policy = SawyerPegInsertionSideV3Policy()
        self.deg = degradation or Degradation()
        self.rng = np.random.default_rng(seed)
        self._gripper_queue: list[float] = []

    def reset(self):
        self._gripper_queue = []
        if self.deg.offset_jitter:
            lo, hi = self.deg.offset_range
            x, _, z = self.deg.calibration_offset
            self._offset = np.array([x, float(self.rng.uniform(lo, hi)), z])
        else:
            self._offset = np.asarray(self.deg.calibration_offset, dtype=float)

    @property
    def offset(self) -> np.ndarray:
        """This episode's miscalibration, for logging and for the gate's oracle."""
        return getattr(self, "_offset", np.asarray(self.deg.calibration_offset,
                                                   dtype=float))

    def act(self, obs: np.ndarray) -> np.ndarray:
        """The base action for this observation.

        Only the first 39 entries are passed to the scripted policy: the force
        features appended by the observation wrapper are for the learner, and the
        base controller must behave identically with or without them.
        """
        state = np.asarray(obs, dtype=np.float64)[:39]
        offset = self.offset
        if np.any(offset):
            state = state.copy()
            # entries 36:39 are the goal position in the MetaWorld observation
            state[36:39] = state[36:39] + offset
        action = np.asarray(self.policy.get_action(state), dtype=np.float32)

        if self.deg.action_noise:
            action = action + self.rng.normal(0, self.deg.action_noise, action.shape)

        if self.deg.gripper_delay:
            self._gripper_queue.append(float(action[3]))
            if len(self._gripper_queue) > self.deg.gripper_delay:
                action[3] = self._gripper_queue.pop(0)
            else:
                action[3] = self._gripper_queue[0] * 0.0

        return np.clip(action, -1.0, 1.0).astype(np.float32)


def evaluate_base(episodes: int = 30, observation: str = "state",
                  degradation: Degradation | None = None,
                  seed: int = 0) -> dict:
    """Success rate and return of the base policy alone."""
    from grrl.envs import make_env

    env = make_env(observation, seed=seed)
    policy = BasePolicy(degradation, seed=seed)
    stats = []
    offsets = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        policy.reset()
        offsets.append(float(policy.offset[1]))
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(policy.act(obs))
            done = term or trunc
        stats.append(info["episode_stats"])
    env.close()
    return {
        "episodes": episodes,
        "success_rate": float(np.mean([s["success"] for s in stats])),
        "grasp_rate": float(np.mean([s["grasped"] for s in stats])),
        "mean_return": float(np.mean([s["return"] for s in stats])),
        "mean_best_distance": float(np.mean([s["best_obj_to_target"] or 1.0
                                             for s in stats])),
        "offset_y_mean": round(float(np.mean(offsets)), 4),
        "per_episode_success": [s["success"] for s in stats],
        "per_episode_offset_y": [round(o, 4) for o in offsets],
    }
