import numpy as np
import pandas as pd
import pytest

pytest.importorskip("libcachesim")  # the simulator needs it (Linux / WSL / macOS)
pytest.importorskip("gymnasium")

from environment.gym_env import ACTIONS, OBS_SIZE, CacheEnv  # noqa: E402
from simulator.cache import Cache, CostModel  # noqa: E402
from workloads.generators import generate_zipf, save_trace  # noqa: E402

COST = CostModel(switch_overhead_cost=50.0)
CAPACITY = 20


def zipf_trace(num_requests=2500, seed=1):
    return generate_zipf(num_requests=num_requests, num_keys=100, write_fraction=0.3, seed=seed)


def all_writes(n=100, num_keys=5):
    """Write-only trace over a few keys: easy to reason about dirty blocks."""
    return pd.DataFrame({"request_id": range(n), "op": "W", "key": [i % num_keys for i in range(n)],
                         "size": 1, "phase": "writes"})


def make_env(traces=None, **kwargs):
    kwargs.setdefault("capacity", CAPACITY)
    kwargs.setdefault("window", 1000)
    kwargs.setdefault("cost_model", COST)
    return CacheEnv(traces if traces is not None else [zipf_trace()], **kwargs)


def play(env, action, seed=0):
    """Run one episode. `action` is an int, or a function of the step number."""
    env.reset(seed=seed)
    steps, done, t = [], False, 0
    while not done:
        a = action(t) if callable(action) else action
        obs, reward, done, truncated, info = env.step(a)
        steps.append((obs, reward, info))
        t += 1
    return steps


def test_passes_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env

    check_env(make_env(), skip_render_check=True)


def test_observation_layout_and_bounds():
    env = make_env(initial_action=3)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_SIZE,) and obs.dtype == np.float32
    assert not obs[:5].any()            # no window played yet
    assert obs[5:].argmax() == 3        # one-hot of the policy in force
    for o, _, _ in play(env, lambda t: t % len(ACTIONS)):
        assert env.observation_space.contains(o)


def test_episode_covers_the_trace_and_ends_with_a_short_last_window():
    env = make_env(window=1000)         # 2500 requests -> 1000 + 1000 + 500
    steps = play(env, 0)
    assert [i["stats"]["requests"] for _, _, i in steps] == [1000, 1000, 500]
    with pytest.raises(RuntimeError):
        env.step(0)
    with pytest.raises(ValueError):
        env.reset(seed=0) and env.step(99)


def test_fixed_action_matches_a_plain_cache_loop():
    trace = zipf_trace()
    for action, (replacement, write_policy) in enumerate(ACTIONS):
        steps = play(make_env([trace], initial_action=action), action)
        cache = Cache(CAPACITY, replacement, write_policy, COST)
        for request in trace.to_dict("records"):
            cache.access(request)
        final = cache.end_trace()
        for field in ("hits", "evictions", "backing_store_reads", "backing_store_writes",
                      "estimated_io_latency"):
            assert sum(i["stats"][field] for _, _, i in steps) == pytest.approx(final[field]), \
                (action, field)
        assert sum(i["stats"]["switches"] for _, _, i in steps) == 0


def test_switch_is_charged_to_the_window_that_makes_it():
    # 5 hot keys, all writes. Window 1 runs write-back and leaves 5 dirty blocks;
    # switching to write-through in window 2 must flush them there.
    env = make_env([all_writes()], window=50)
    env.reset(seed=0)
    _, _, _, _, first = env.step(1)     # LRU + WB (a switch from the initial LRU + WT)
    assert first["stats"]["switches"] == 1
    assert first["stats"]["dirty_blocks"] == 5
    assert first["stats"]["write_policy_flushes"] == 0
    _, _, _, _, second = env.step(0)    # back to LRU + WT
    assert second["stats"]["write_policy_flushes"] == 5
    assert second["stats"]["switches"] == 1


def test_final_flush_is_counted_in_the_last_window():
    steps = play(make_env([all_writes()], window=50, initial_action=1), 1)   # WB throughout
    assert steps[0][2]["stats"]["backing_store_writes"] == 0                 # writes deferred
    assert steps[1][2]["stats"]["final_flush_writes"] == 5                   # paid at the end


def test_default_reward_is_normalized_latency_and_weights_work():
    for _, reward, info in play(make_env(), 0):
        s = info["stats"]
        assert reward == pytest.approx(-s["estimated_io_latency"] / (s["requests"] * 200.0))
        assert -1.5 < reward <= 0.0
    for _, reward, info in play(make_env(w_hit=1.0, w_latency=0.0), 0):
        assert reward == pytest.approx(info["stats"]["hits"] / info["stats"]["requests"])


def test_same_seed_gives_same_episode_and_trace_index_selects_a_trace():
    traces = [zipf_trace(seed=1), zipf_trace(seed=2)]
    a = [r for _, r, _ in play(make_env(traces), lambda t: t % 6, seed=7)]
    b = [r for _, r, _ in play(make_env(traces), lambda t: t % 6, seed=7)]
    assert a == b
    env = make_env(traces)
    _, info = env.reset(options={"trace_index": 1})
    assert info["trace_index"] == 1


def test_from_manifest_uses_the_manifests_capacity_and_split(tmp_path):
    entries = []
    for split, seed in (("train", 1), ("val", 2)):
        save_trace(zipf_trace(300, seed), tmp_path / split / "zipf_00.csv")
        entries.append({"split": split, "workload": "zipf", "path": f"{split}/zipf_00.csv"})
    (tmp_path / "manifest.json").write_text(
        '{"capacity": 12, "traces": ' + __import__("json").dumps(entries) + "}")
    env = CacheEnv.from_manifest(tmp_path / "manifest.json", split="val", window=100)
    assert env.capacity == 12 and len(env.trace_names) == 1
    assert len(play(env, 0)) == 3