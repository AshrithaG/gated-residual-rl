"""Environment construction for peg insertion.

One task, three observation variants, so every method in the comparison sees the
same physics and differs only in what it is allowed to sense:

  state    the 39-dim MetaWorld observation (positions, quaternions, goal)
  force    state plus contact forces on the gripper pads and the peg
  ...and the residual wrappers in residual.py sit on top of either.

MetaWorld's own reward is used unchanged. It is dense and well studied, and
inventing a reward would make the comparison against published numbers
meaningless -- the reward is described in the report rather than replaced.
"""

from __future__ import annotations

import gymnasium as gym
import metaworld  # noqa: F401  (registers the Meta-World namespace)
import numpy as np

TASK = "peg-insert-side-v3"
MAX_EPISODE_STEPS = 500

# Bodies whose external contact force says something about the insertion. The
# peg and the two gripper pads are the ones a real setup would instrument.
FORCE_BODIES = ("peg", "leftpad", "rightpad")


class ContactForceObservation(gym.ObservationWrapper):
    """Append contact-force features to the observation.

    Insertion is a task done by feel: the informative moment is when the peg
    touches the hole rim rather than sliding into it, and nothing in the
    position-only observation distinguishes those two states. MuJoCo already
    computes the external force on every body, so this is a sensor a real cell
    would plausibly have (a wrist force-torque sensor) rather than privileged
    simulator state.
    """

    def __init__(self, env: gym.Env, bodies: tuple[str, ...] = FORCE_BODIES,
                 clip: float = 50.0):
        super().__init__(env)
        self.clip = clip
        self._ids: list[int] = []
        model = self.unwrapped.model
        for name in bodies:
            try:
                self._ids.append(int(mujoco_body_id(model, name)))
            except KeyError:
                continue
        extra = 3 * len(self._ids) + 1  # xyz force per body, plus total magnitude
        low = np.concatenate([env.observation_space.low, np.full(extra, -np.inf)])
        high = np.concatenate([env.observation_space.high, np.full(extra, np.inf)])
        self.observation_space = gym.spaces.Box(low=low.astype(np.float64),
                                                high=high.astype(np.float64),
                                                dtype=np.float64)

    def contact_features(self) -> np.ndarray:
        data = self.unwrapped.data
        parts = []
        for bid in self._ids:
            # cfrc_ext is [torque(3), force(3)] per body; the force half is what a
            # wrist sensor would read
            f = np.asarray(data.cfrc_ext[bid][3:6], dtype=np.float64)
            parts.append(np.clip(f, -self.clip, self.clip))
        if not parts:
            return np.zeros(1)
        stacked = np.concatenate(parts)
        return np.concatenate([stacked, [float(np.linalg.norm(stacked))]])

    def observation(self, obs):
        return np.concatenate([np.asarray(obs, dtype=np.float64),
                              self.contact_features()])


def mujoco_body_id(model, name: str) -> int:
    import mujoco

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise KeyError(name)
    return bid


class EpisodeStats(gym.Wrapper):
    """Carry success and final distance-to-goal into the episode summary.

    Return alone is a poor description of an insertion attempt: a policy that
    hovers next to the hole collecting shaping reward can out-return one that
    inserts late. `success` and `obj_to_target` are what the task actually cares
    about, so they ride along with every episode.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._reset_stats()

    def _reset_stats(self):
        self._success = 0.0
        self._grasped = 0.0
        self._best_dist = np.inf
        self._steps = 0
        self._ret = 0.0

    def reset(self, **kwargs):
        self._reset_stats()
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        self._ret += float(reward)
        self._success = max(self._success, float(info.get("success", 0.0)))
        self._grasped = max(self._grasped, float(info.get("grasp_success", 0.0)))
        dist = info.get("obj_to_target")
        if dist is not None:
            self._best_dist = min(self._best_dist, float(dist))
        if terminated or truncated:
            info["episode_stats"] = {
                "success": self._success,
                "grasped": self._grasped,
                "best_obj_to_target": None if np.isinf(self._best_dist)
                else round(self._best_dist, 4),
                "length": self._steps,
                "return": round(self._ret, 2),
            }
        return obs, reward, terminated, truncated, info


def make_env(observation: str = "state", seed: int | None = None,
             render_mode: str | None = None,
             max_episode_steps: int = MAX_EPISODE_STEPS) -> gym.Env:
    """Build the task. `observation` is 'state' or 'force'."""
    env = gym.make("Meta-World/MT1", env_name=TASK, seed=seed or 0,
                   render_mode=render_mode, max_episode_steps=max_episode_steps,
                   # MetaWorld reports goal coordinates outside the declared box,
                   # which trips the passive checker on every single step
                   disable_env_checker=True)
    if observation == "force":
        env = ContactForceObservation(env)
    elif observation != "state":
        raise ValueError(f"unknown observation mode {observation!r}")
    env = EpisodeStats(env)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def obs_dim(observation: str = "state") -> int:
    env = make_env(observation)
    n = int(np.prod(env.observation_space.shape))
    env.close()
    return n
