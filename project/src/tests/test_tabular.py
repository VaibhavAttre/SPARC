"""Tests for the tabular Q agent, the training loop, and how they connect to the environment."""
import json

import numpy as np
import pytest

from agents.tabular import TabularQAgent
from agents.train_loop import evaluate, run_episode, train

# Layout of a fake observation used by the unit tests: 5 window features + a one-hot policy.
N_FEATURES, N_ACTIONS = 5, 6


def make_agent(**kwargs):
    return TabularQAgent(n_actions=N_ACTIONS, **kwargs)


def make_obs(features=(0.0,) * N_FEATURES, policy=0):
    obs = np.zeros(N_FEATURES + N_ACTIONS, dtype=np.float32)
    obs[:N_FEATURES] = features
    obs[N_FEATURES + policy] = 1.0
    return obs


class ToyEnv:
    """A tiny fake environment: action 2 pays +1, every other action pays 0."""

    trace_names = ["toy"]

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return make_obs(policy=0), {"trace": "toy"}

    def step(self, action):
        self.t += 1
        stats = {"estimated_io_latency": 0.0, "hits": 1, "requests": 2,
                 "backing_store_writes": 0, "switches": 0}
        reward = 1.0 if action == 2 else 0.0
        return make_obs(policy=action), reward, self.t >= 10, False, {"stats": stats}

def test_save_and_load_round_trip(tmp_path):
    agent = make_agent(bins=(3, 3, 3, 3, 3), seed=5)
    agent.q = np.random.default_rng(1).random(agent.q.shape)
    agent.save(tmp_path / "agent.npz")
    loaded = TabularQAgent.load(tmp_path / "agent.npz")
    assert np.array_equal(agent.q, loaded.q)
    assert loaded.bins == (3, 3, 3, 3, 3) and loaded.n_actions == N_ACTIONS


def test_agent_is_wired_to_the_real_environment_and_simulator():
    pytest.importorskip("libcachesim")
    pytest.importorskip("gymnasium")
    from environment.gym_env import CacheEnv
    from workloads.generators import generate_zipf

    traces = [generate_zipf(num_requests=3000, num_keys=100, write_fraction=0.3, seed=s)
              for s in (1, 2)]
    env = CacheEnv(traces, capacity=20, window=500)

    # Sizes come from the environment, and a mismatched layout is rejected.
    agent = TabularQAgent.for_env(env)
    assert agent.n_actions == env.action_space.n
    with pytest.raises(ValueError):
        TabularQAgent.for_env(env, bins=(4, 4))

    # The agent's idea of "policy in force" matches what the environment reports.
    obs, _ = env.reset(seed=0)
    for action in (3, 1, 5):
        obs, *_ = env.step(action)
        assert agent.current_policy(obs) == action

    # The loop's totals equal the simulator's own cumulative counters.
    result = run_episode(env, agent, learn=False, trace_index=0)
    cache_stats = env.cache.get_stats()
    assert result["latency"] == pytest.approx(cache_stats["estimated_io_latency"])
    assert result["hit_rate"] == pytest.approx(cache_stats["hits"] / cache_stats["requests"])
    assert result["backing_writes"] == cache_stats["backing_store_writes"]
    assert result["switches"] == cache_stats["switches"]

    # Training updates the table once per window, and validation runs after the last episode.
    train(env, agent, episodes=4, seed=0, eval_env=env, eval_every=3)
    assert agent.visits.sum() == 4 * 6            # 4 episodes x 6 windows (3000 / 500)
    history = train(env, agent, episodes=2, eval_env=env, eval_every=10)
    assert [e["episode"] for e in history["eval"]] == [2]
