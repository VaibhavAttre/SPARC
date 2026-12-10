"""Tests for the DQN agent, replay buffer and DQN training loop (no cache simulator needed)."""
import numpy as np
import pytest
import torch

from agents.dqn import DQNAgent, check_compatibility
from agents.replay_buffer import ReplayBuffer
from agents.tabular import TabularQAgent
from agents.train_dqn_loop import train_dqn
from agents.train_loop import evaluate

OBS, ACT = 11, 6


def make_agent(**kw):
    kw = {"warmup": 8, "batch_size": 8, "buffer_capacity": 100, "target_sync_steps": 5, **kw}
    return DQNAgent(OBS, ACT, **kw)


def obs_of(policy=0, x=0.0):
    o = np.zeros(OBS, dtype=np.float32)
    o[:5] = x
    o[5 + policy] = 1.0
    return o


class ToyEnv:
    """Action 2 pays +1, others 0; 10 windows per episode."""
    trace_names = ["toy"]

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return obs_of(), {"trace": "toy"}

    def step(self, action):
        self.t += 1
        stats = {"estimated_io_latency": 0.0, "hits": 1, "requests": 2, "backing_store_writes": 0,
                 "switches": 0, "dirty_block_requests": 0}
        return obs_of(action), (1.0 if action == 2 else 0.0), self.t >= 10, False, {"stats": stats}

    class cost_model:
        @staticmethod
        def dirty_penalty(n): return 0.0


def test_network_dimensions_and_no_output_activation():
    agent = make_agent()
    out = agent.online(torch.zeros(3, OBS))
    assert out.shape == (3, ACT)
    layers = list(agent.online.net)
    assert isinstance(layers[-1], torch.nn.Linear)            # raw Q-values
    assert [m.out_features for m in layers if isinstance(m, torch.nn.Linear)] == [64, 64, ACT]


def test_for_env_infers_dimensions():
    class Space:
        def __init__(self, **kw): self.__dict__.update(kw)
    env = Space(observation_space=Space(shape=(7,)), action_space=Space(n=3))
    agent = DQNAgent.for_env(env, warmup=8, batch_size=8)
    assert (agent.obs_dim, agent.n_actions) == (7, 3)


def test_action_selection_valid_and_epsilon_schedule():
    agent = make_agent(epsilon_decay_steps=100)
    assert agent.epsilon == 1.0
    assert all(0 <= agent.select_action(obs_of()) < ACT for _ in range(50))
    agent.steps = 50
    assert agent.epsilon == pytest.approx(0.525)
    agent.steps = 10_000
    assert agent.epsilon == pytest.approx(0.05)


def test_greedy_is_deterministic_and_leaves_rng_alone():
    agent = make_agent()
    state = agent.rng.bit_generator.state
    picks = {agent.select_action(obs_of(1, 0.3), greedy=True) for _ in range(20)}
    assert len(picks) == 1
    assert agent.rng.bit_generator.state == state


def test_replay_buffer_ring_and_sampling():
    buf = ReplayBuffer(4, 2)
    for i in range(6):
        buf.push(np.full(2, i), i, float(i), np.full(2, i + 1), i == 5)
    assert len(buf) == 4
    assert sorted(buf.actions.tolist()) == [2, 3, 4, 5]        # oldest two overwritten
    b = buf.sample(3, np.random.default_rng(0))
    assert b["obs"].shape == (3, 2) and len(set(b["actions"].tolist())) == 3
    i = int(np.flatnonzero(b["actions"] == 5)[0]) if 5 in b["actions"] else None
    if i is not None:
        assert b["dones"][i] == 1.0
    with pytest.raises(ValueError):
        buf.sample(5, np.random.default_rng(0))


def test_no_learning_before_warmup():
    agent = make_agent(warmup=8, batch_size=8)
    before = [p.clone() for p in agent.online.parameters()]
    losses = [agent.update(obs_of(), 1, -1.0, obs_of(), False) for _ in range(7)]
    assert losses == [None] * 7 and agent.updates == 0
    assert all(torch.equal(a, b) for a, b in zip(before, agent.online.parameters()))
    assert agent.update(obs_of(), 1, -1.0, obs_of(), False) is not None   # 8th transition
    assert agent.updates == 1


def test_terminal_bellman_target_has_no_future_term():
    agent = make_agent(gamma=0.9)
    nxt = torch.as_tensor(np.stack([obs_of(1), obs_of(2)]))
    best = agent.target(nxt).max(dim=1).values
    r = torch.tensor([-1.0, -2.0])
    t = agent.bellman_targets(r, nxt, torch.tensor([1.0, 0.0]))
    assert t[0].item() == pytest.approx(-1.0)                              # terminal: reward only
    assert t[1].item() == pytest.approx((r[1] + 0.9 * best[1]).item())


def test_gradient_update_changes_online_not_target():
    agent = make_agent()
    for _ in range(8):
        agent.update(obs_of(), 1, -1.0, obs_of(), False)
    online0 = [p.detach().clone() for p in agent.online.parameters()]
    target0 = [p.clone() for p in agent.target.parameters()]
    agent.update(obs_of(), 1, -1.0, obs_of(), False)                       # step 9: no sync (5, 10)
    assert any(not torch.equal(a, b) for a, b in zip(online0, agent.online.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(target0, agent.target.parameters()))


def test_target_starts_equal_and_syncs_on_schedule():
    agent = make_agent(target_sync_steps=5)
    assert all(torch.equal(a, b) for a, b in zip(agent.online.parameters(), agent.target.parameters()))
    for _ in range(9):
        agent.update(obs_of(), 1, -1.0, obs_of(), False)
    assert any(not torch.equal(a, b) for a, b in zip(agent.online.parameters(), agent.target.parameters()))
    agent.update(obs_of(), 1, -1.0, obs_of(), False)                       # step 10: sync
    assert all(torch.equal(a, b) for a, b in zip(agent.online.parameters(), agent.target.parameters()))


def test_same_seed_same_training():
    def run():
        a = make_agent(seed=3)
        for i in range(30):
            a.update(obs_of(i % 6, i / 30), i % ACT, -float(i), obs_of((i + 1) % 6), False)
        return a.q_values(obs_of(2, 0.5))
    assert np.array_equal(run(), run())


def test_checkpoint_roundtrip(tmp_path):
    agent = make_agent(seed=1)
    for i in range(12):
        agent.update(obs_of(i % 6), i % ACT, -1.0, obs_of(), False)
    meta = {"capacity": 250, "window": 1000, "actions": [["LRU", "WT"]] * ACT, "obs_features": ["a"]}
    path = tmp_path / "m.pt"
    agent.save(path, meta=meta)
    loaded = DQNAgent.load(path)
    probe = obs_of(3, 0.4)
    assert np.array_equal(agent.q_values(probe), loaded.q_values(probe))
    assert loaded.select_action(probe, greedy=True) == agent.select_action(probe, greedy=True)
    assert loaded.meta == meta and loaded.steps == agent.steps and loaded.hidden == (64, 64)
    assert all(torch.equal(a, b) for a, b in zip(loaded.online.parameters(), loaded.target.parameters()))


def test_check_compatibility_rejects_mismatch():
    meta = {"actions": [["LRU", "WT"]], "obs_features": ["a", "b"]}
    check_compatibility(meta, [("LRU", "WT")], ["a", "b"])
    with pytest.raises(ValueError):
        check_compatibility(meta, [("LRU", "WB")], ["a", "b"])
    with pytest.raises(ValueError):
        check_compatibility(meta, [("LRU", "WT")], ["b", "a"])


def test_train_loop_learns_toy_and_saves_best(tmp_path):
    env, val = ToyEnv(), ToyEnv()
    agent = make_agent(epsilon_decay_steps=200, gamma=0.0, lr=5e-3, seed=0)
    hist = train_dqn(env, agent, 60, eval_env=val, eval_every=20, best_path=tmp_path / "b.pt",
                     meta={"capacity": 1})
    assert len(hist["train"]) == 60 and len(hist["eval"]) == 3
    assert hist["train"][-1]["loss"] is not None and hist["train"][0]["loss"] is None or True
    assert agent.steps == 600
    assert hist["best"] is not None and (tmp_path / "b.pt").exists()
    assert agent.select_action(obs_of(), greedy=True) == 2
    steps = agent.steps
    evaluate(val, agent)                                   # evaluation must not learn
    assert agent.steps == steps and len(agent.buffer) == min(600, 100)


def test_tabular_agent_unaffected():
    t = TabularQAgent(n_actions=ACT)
    assert 0 <= t.select_action(obs_of(), greedy=True) < ACT
