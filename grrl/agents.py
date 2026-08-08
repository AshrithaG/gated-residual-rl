"""Every configuration in the comparison, in one place.

Each entry is a name, how to build the environment, and how to build the agent.
Keeping them in a single registry is what makes the final figure honest: every
curve is produced by the same evaluation loop over the same task, and the only
thing that varies is what this table says varies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import gymnasium as gym

from grrl.envs import make_env
from grrl.residual import (
    BaseOnlyWrapper,
    GatedResidualWrapper,
    ResidualWrapper,
    ScriptedGateWrapper,
)


@dataclass
class Config:
    name: str
    algo: str                      # random | base | ppo | sac | pets
    observation: str = "state"     # state | force
    wrapper: str | None = None     # None | residual | gated | base_only
    kwargs: dict = field(default_factory=dict)
    label: str = ""
    # rubric grouping: which requirement this run satisfies
    role: str = "baseline"

    def build_env(self, seed: int = 0, render_mode: str | None = None) -> gym.Env:
        env = make_env(self.observation, seed=seed, render_mode=render_mode)
        if self.wrapper == "residual":
            env = ResidualWrapper(env, seed=seed, **self.kwargs.get("wrapper", {}))
        elif self.wrapper == "gated":
            env = GatedResidualWrapper(env, seed=seed, **self.kwargs.get("wrapper", {}))
        elif self.wrapper == "base_only":
            env = BaseOnlyWrapper(env, seed=seed)
        elif self.wrapper == "scripted_gate":
            env = ScriptedGateWrapper(env, seed=seed, **self.kwargs.get("wrapper", {}))
        elif self.wrapper is not None:
            raise ValueError(f"unknown wrapper {self.wrapper!r}")
        return env


CONFIGS: dict[str, Config] = {
    "random": Config(
        "random", algo="random", label="random agent", role="baseline"),
    "base": Config(
        "base", algo="base", wrapper="base_only",
        label="frozen base policy", role="baseline"),
    "ppo": Config(
        "ppo", algo="ppo", label="PPO (on-policy PG)", role="on_policy"),
    "sac": Config(
        "sac", algo="sac", label="SAC (off-policy Q)", role="off_policy"),
    "pets": Config(
        "pets", algo="pets", label="PETS (model-based, MPPI)", role="model_based"),
    # modification 1
    "sac_residual": Config(
        "sac_residual", algo="sac", wrapper="residual",
        label="SAC + always-on residual", role="mod1"),
    "sac_gated": Config(
        "sac_gated", algo="sac", wrapper="gated",
        label="SAC + gated residual (mod 1)", role="mod1"),
    # modification 2
    "sac_force": Config(
        "sac_force", algo="sac", observation="force",
        label="SAC + contact forces (mod 2)", role="mod2"),
    "sac_force_aux": Config(
        "sac_force_aux", algo="sac", observation="force",
        kwargs={"aux_contact": True},
        label="SAC + forces + aux contact loss (mod 2)", role="mod2"),
    # Modification 2, composed with modification 1 instead of with from-scratch
    # SAC. Contact forces can only inform a policy that makes contact, and a
    # from-scratch agent has a 0% grasp rate here: the sensor reads zero for the
    # entire run. On top of the residual, the gripper holds the peg most of the
    # time, so the channel finally carries something.
    "sac_gated_force": Config(
        "sac_gated_force", algo="sac", observation="force", wrapper="gated",
        label="SAC + gated residual + forces (mod 1 + 2)", role="mod2"),
    "sac_gated_force_aux": Config(
        "sac_gated_force_aux", algo="sac", observation="force", wrapper="gated",
        kwargs={"aux_contact": True},
        label="SAC + gated residual + forces + aux loss (mod 1 + 2)", role="mod2"),

    # Controls for modification 1. The learned gate intervenes ~66% of the time
    # and beats an always-on residual; these decide whether that is because it
    # learned *where* to intervene or merely because it intervenes less.
    "sac_gate_random": Config(
        "sac_gate_random", algo="sac", wrapper="scripted_gate",
        kwargs={"wrapper": {"mode": "random", "rate": 0.66}},
        label="residual, random gate at 66% (control)", role="control"),
    "sac_gate_phase": Config(
        "sac_gate_phase", algo="sac", wrapper="scripted_gate",
        kwargs={"wrapper": {"mode": "phase"}},
        label="residual, hand-written phase gate (control)", role="control"),
    "sac_gate_oracle": Config(
        "sac_gate_oracle", algo="sac", wrapper="scripted_gate",
        kwargs={"wrapper": {"mode": "oracle", "rate": 0.4}},
        label="residual, oracle gate on final 40% (upper bound)", role="control"),
}


def get(name: str) -> Config:
    if name not in CONFIGS:
        raise KeyError(f"unknown config {name!r}; have {sorted(CONFIGS)}")
    return CONFIGS[name]


def by_role(role: str) -> list[Config]:
    return [c for c in CONFIGS.values() if c.role == role]


def env_factory(cfg: Config, seed: int = 0) -> Callable[[], gym.Env]:
    def _make():
        return cfg.build_env(seed=seed)
    return _make
