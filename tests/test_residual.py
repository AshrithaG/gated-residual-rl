"""Tests for the wrappers the modifications live in.

The claims in the report reduce to two mechanical properties: when the gate is
closed the base controller's action must reach the simulator untouched, and the
base policy must never be updated. If either is false, the numbers describe
something other than what the report says they do.
"""

import numpy as np
import pytest

from grrl import agents


@pytest.fixture(scope="module")
def gated():
    env = agents.get("sac_gated").build_env(seed=0)
    yield env
    env.close()


@pytest.fixture(scope="module")
def always_on():
    env = agents.get("sac_residual").build_env(seed=0)
    yield env
    env.close()


def test_gated_action_space_adds_exactly_one_dimension(gated, always_on):
    assert gated.action_space.shape[0] == always_on.action_space.shape[0] + 1


def test_closed_gate_reproduces_the_base_policy_exactly(gated):
    """The whole point of the gate: with it shut, the residual must be invisible.
    Compared against the base-only wrapper stepping the same seeds."""
    base_env = agents.get("base").build_env(seed=0)
    obs_g, _ = gated.reset(seed=4242)
    obs_b, _ = base_env.reset(seed=4242)
    assert np.allclose(obs_g, obs_b, atol=1e-6)

    rewards_g, rewards_b = [], []
    for _ in range(60):
        # large residual, gate firmly shut -> must have no effect whatsoever
        a_g = np.concatenate([np.ones(4, dtype=np.float32), [-1.0]]).astype(np.float32)
        og, rg, tg, ug, _ = gated.step(a_g)
        ob, rb, tb, ub, _ = base_env.step(np.zeros(4, dtype=np.float32))
        rewards_g.append(rg)
        rewards_b.append(rb)
        assert np.allclose(og, ob, atol=1e-5)
        if tg or ug or tb or ub:
            break
    base_env.close()
    # the gate penalty must not be charged when the gate is shut
    assert np.allclose(rewards_g, rewards_b, atol=1e-6)


def test_open_gate_changes_the_trajectory(gated):
    gated.reset(seed=99)
    closed = []
    for _ in range(40):
        o, _, t, u, _ = gated.step(
            np.concatenate([np.ones(4), [-1.0]]).astype(np.float32))
        closed.append(o.copy())
        if t or u:
            break
    gated.reset(seed=99)
    opened = []
    for _ in range(40):
        o, _, t, u, _ = gated.step(
            np.concatenate([np.ones(4), [1.0]]).astype(np.float32))
        opened.append(o.copy())
        if t or u:
            break
    n = min(len(closed), len(opened))
    assert not np.allclose(np.array(closed[:n]), np.array(opened[:n]), atol=1e-4)


def test_intervention_fraction_matches_the_gate_commands(gated):
    """The headline intervention numbers come from this counter, so it has to
    agree with what was actually commanded."""
    gated.reset(seed=7)
    opened = 0
    steps = 0
    info = {}
    for i in range(80):
        g = 1.0 if i % 4 == 0 else -1.0  # open a quarter of the time
        opened += int(g > 0)
        steps += 1
        _, _, t, u, info = gated.step(
            np.concatenate([np.zeros(4), [g]]).astype(np.float32))
        if t or u:
            break
    stats = info.get("episode_stats")
    if stats is None:      # episode did not end within the loop
        pytest.skip("episode did not terminate; counter is reported at episode end")
    assert stats["intervention_fraction"] == pytest.approx(opened / steps, abs=0.02)


def test_force_observation_is_wider_than_state_observation():
    state = agents.get("sac_gated").build_env(seed=0)
    force = agents.get("sac_gated_force").build_env(seed=0)
    assert force.observation_space.shape[0] > state.observation_space.shape[0]
    state.close()
    force.close()


def _force_stats(config: str, mode: str, steps: int = 800) -> dict:
    env = agents.get(config).build_env(seed=9000)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    rows = []
    for i in range(steps):
        action = (rng.uniform(env.action_space.low, env.action_space.high)
                  if mode == "random" else np.zeros(env.action_space.shape))
        obs, _, term, trunc, _ = env.step(action.astype(np.float32))
        rows.append(np.asarray(obs[39:], dtype=float))
        if term or trunc:
            obs, _ = env.reset(seed=i)
    env.close()
    f = np.array(rows)
    return {"mean_abs": float(np.abs(f).mean()),
            "dead_dims": int((f.std(axis=0) < 1e-6).sum()),
            "dims": f.shape[1]}


def test_force_channels_are_uninformative_without_contact():
    """Why modification 2 did nothing on from-scratch SAC.

    The channels are *not* zero -- a still or flailing arm registers incidental
    table and self-contact -- which was my first, wrong explanation. What is
    actually true is that the signal is two orders of magnitude smaller and half
    the dimensions never vary at all, because the peg is never grasped. Feeding a
    policy a sensor that is non-constant but carries no task information is worse
    than useless: it costs input dimensions and buys nothing.
    """
    scratch = _force_stats("sac_force", "random")
    on_base = _force_stats("sac_gated_force", "base")

    assert scratch["dead_dims"] >= scratch["dims"] // 2
    assert on_base["dead_dims"] == 0
    assert on_base["mean_abs"] > 20 * scratch["mean_abs"]
