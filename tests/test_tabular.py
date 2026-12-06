"""Tests for the tabular Q agent and the training loop."""
import numpy as np
import pytest

from agents.tabular import N_ACTIONS, N_WINDOW_FEATURES, TabularQAgent
from agents.train_loop import evaluate, train


def make_obs(features=(0.0,) * N_WINDOW_FEATURES, policy=0):
    """An observation like the environment's: 5 window features + a one-hot policy."""
    obs = np.zeros(N_WINDOW_FEATURES + N_ACTIONS, dtype=np.float32)
    obs[:N_WINDOW_FEATURES] = features
    obs[N_WINDOW_FEATURES + policy] = 1.0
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


def test_state_depends_on_features_and_on_the_current_policy():
    agent = TabularQAgent()
    assert agent.n_states == 4 * 3 * 4 * 3 * 4 * 6
    base = agent.state(make_obs((0, 0, 0, 0, 0), policy=0))
    other_feature = agent.state(make_obs((1, 0, 0, 0, 0), policy=0))
    other_policy = agent.state(make_obs((0, 0, 0, 0, 0), policy=3))
    assert len({base, other_feature, other_policy}) == 3
    assert all(0 <= s < agent.n_states for s in (base, other_feature, other_policy))


def test_update_follows_the_q_learning_formula():
    agent = TabularQAgent(alpha=0.5, gamma=0.9)
    obs, next_obs = make_obs(policy=0), make_obs(policy=1)
    s, s_next = agent.state(obs), agent.state(next_obs)
    agent.q[s_next] = [0, 4, 2, 0, 0, 0]          # best value in the next state is 4

    agent.update(obs, 3, reward=-1.0, next_obs=next_obs, terminated=False)
    # new Q = 0 + 0.5 * (-1 + 0.9 * 4 - 0) = 1.3
    assert agent.q[s, 3] == pytest.approx(1.3)

    agent.update(obs, 3, reward=-1.0, next_obs=next_obs, terminated=True)
    # trace over, so no future term: 1.3 + 0.5 * (-1 - 1.3) = 0.15
    assert agent.q[s, 3] == pytest.approx(0.15)


def test_agent_learns_the_rewarding_action():
    env, agent = ToyEnv(), TabularQAgent(epsilon_decay=0.97, seed=0)
    train(env, agent, episodes=300)
    result = evaluate(env, agent)["per_trace"][0]
    assert result["reward"] == 10.0               # it chose action 2 in all 10 windows
    assert set(result["actions"]) == {2}


def test_save_and_load_round_trip(tmp_path):
    agent = TabularQAgent(bins=(3, 3, 3, 3, 3), seed=5)
    agent.q = np.random.default_rng(1).random(agent.q.shape)
    agent.save(tmp_path / "agent.npz")
    loaded = TabularQAgent.load(tmp_path / "agent.npz")
    assert np.array_equal(agent.q, loaded.q)
    assert loaded.bins == (3, 3, 3, 3, 3)


def test_trains_and_evaluates_on_the_real_environment():
    pytest.importorskip("libcachesim")
    pytest.importorskip("gymnasium")
    from environment.gym_env import N_ACTIONS as ENV_ACTIONS
    from environment.gym_env import N_WINDOW_FEATURES as ENV_FEATURES
    from environment.gym_env import CacheEnv
    from workloads.generators import generate_zipf

    assert (ENV_FEATURES, ENV_ACTIONS) == (N_WINDOW_FEATURES, N_ACTIONS)   # agent matches env
    traces = [generate_zipf(num_requests=3000, num_keys=100, seed=s) for s in (1, 2)]
    env = CacheEnv(traces, capacity=20, window=500)
    agent = TabularQAgent()
    train(env, agent, episodes=4, seed=0)
    assert agent.visits.sum() == 4 * 6            # 4 episodes x 6 windows (3000 / 500)
    assert len(evaluate(env, agent)["per_trace"]) == 2

