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


def test_state_depends_on_features_and_on_the_current_policy():
    agent = make_agent()
    assert agent.n_states == 4 * 3 * 4 * 3 * 4 * 6
    base = agent.state(make_obs((0, 0, 0, 0, 0), policy=0))
    other_feature = agent.state(make_obs((1, 0, 0, 0, 0), policy=0))
    other_policy = agent.state(make_obs((0, 0, 0, 0, 0), policy=3))
    assert len({base, other_feature, other_policy}) == 3
    assert all(0 <= s < agent.n_states for s in (base, other_feature, other_policy))


def test_update_follows_the_q_learning_formula():
    agent = make_agent(alpha=0.5, gamma=0.9)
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
    env, agent = ToyEnv(), make_agent(epsilon_decay=0.97, seed=0)
    train(env, agent, episodes=300)
    result = evaluate(env, agent)["per_trace"][0]
    assert result["reward"] == 10.0               # it chose action 2 in all 10 windows
    assert set(result["actions"]) == {2}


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


def test_training_script_runs_end_to_end(tmp_path):
    pytest.importorskip("libcachesim")
    pytest.importorskip("gymnasium")
    from scripts.train_tabular import main as train_main
    from workloads.generate_splits import main as make_data

    make_data(["--out", str(tmp_path / "data"), "--num-requests", "2000", "--num-keys", "100",
               "--capacity-ratio", "0.1", "--train-sets", "1", "--val-sets", "1", "--test-sets", "1"])
    out = tmp_path / "results"
    train_main(["--data", str(tmp_path / "data"), "--out", str(out), "--episodes", "3",
                "--eval-every", "3", "--window", "500"])

    agent = TabularQAgent.load(out / "tabular_q.npz")
    history = json.loads((out / "tabular_q_history.json").read_text())
    assert agent.visits.sum() == 3 * 4                      # 3 episodes x 4 windows (2000 / 500)
    assert history["settings"]["capacity"] == 10
    assert len(history["train"]) == 3 and history["eval"][-1]["episode"] == 3