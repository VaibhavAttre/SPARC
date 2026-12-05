import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("libcachesim")  # the simulator needs it (Linux / WSL / macOS)
pytest.importorskip("gymnasium")

from environment.gym_env import ACTIONS, N_WINDOW_FEATURES, OBS_SIZE, CacheEnv  # noqa: E402
from simulator.cache import (  # noqa: E402
    Cache, CostModel, REPLACEMENT_POLICIES, WRITE_POLICIES
)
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
        assert not truncated
        steps.append((obs, reward, info))
        t += 1
    return steps


def test_actions_match_cache_policy_lists():
    assert ACTIONS == tuple(product(REPLACEMENT_POLICIES, WRITE_POLICIES))
    assert len(ACTIONS) == 6
    assert len(set(ACTIONS)) == len(ACTIONS)


def test_passes_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env

    check_env(make_env(), skip_render_check=True)


def test_observation_layout_and_bounds():
    initial_action = ACTIONS.index(("LFU", "WB"))
    env = make_env(initial_action=initial_action)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_SIZE,) and obs.dtype == np.float32
    assert not obs[:5].any()            # no window played yet
    assert obs[5:].argmax() == initial_action        # one-hot of the policy in force
    for o, _, _ in play(env, lambda t: t % len(ACTIONS)):
        assert env.observation_space.contains(o)


def test_observation_tracks_live_cache_policy():
    """The observation must not rely on a stale, separately stored action."""
    env = make_env(initial_action=ACTIONS.index(("LRU", "WT")))
    env.reset(seed=0)

    selected = ACTIONS.index(("LFU", "WB"))
    env.cache.set_policy(*ACTIONS[selected])

    assert env._action == selected
    obs = env._observation((0.0,) * N_WINDOW_FEATURES)
    assert obs[N_WINDOW_FEATURES:].sum() == pytest.approx(1.0)
    assert obs[N_WINDOW_FEATURES + selected] == pytest.approx(1.0)

    # reset() starts a new cache with the configured initial policy.
    initial_obs, _ = env.reset(seed=0)
    assert initial_obs[N_WINDOW_FEATURES:].argmax() == env.initial_action


def test_write_fraction_uses_window_write_count():
    env = make_env([all_writes(n=100)], window=50)
    env.reset(seed=0)
    obs, _, _, _, info = env.step(ACTIONS.index(("LRU", "WT")))

    stats = info["stats"]
    assert stats["writes"] == stats["requests"] == 50
    assert obs[1] == pytest.approx(stats["writes"] / stats["requests"])
    assert obs[1] == pytest.approx(1.0)


def test_episode_covers_the_trace_and_ends_with_a_short_last_window():
    env = make_env(window=1000)         # 2500 requests -> 1000 + 1000 + 500
    steps = play(env, 0)
    assert [i["stats"]["requests"] for _, _, i in steps] == [1000, 1000, 500]
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(99)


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
    wb_action = ACTIONS.index(("LRU", "WB"))
    wt_action = ACTIONS.index(("LRU", "WT"))
    _, _, _, _, first = env.step(wb_action)     # switch from LRU + WT to LRU + WB
    assert first["stats"]["switches"] == 1
    assert first["stats"]["dirty_blocks"] == 5
    assert first["stats"]["write_policy_flushes"] == 0
    _, _, _, _, second = env.step(wt_action)    # back to LRU + WT
    assert second["stats"]["write_policy_flushes"] == 5
    assert second["stats"]["switches"] == 1


def test_final_flush_is_counted_in_the_last_window():
    steps = play(make_env([all_writes()], window=50, initial_action=ACTIONS.index(("LRU", "WB"))),
                 ACTIONS.index(("LRU", "WB")))   # WB throughout
    assert steps[0][2]["stats"]["backing_store_writes"] == 0                 # writes deferred
    assert steps[1][2]["stats"]["final_flush_writes"] == 5                   # paid at the end


def test_reward_is_negative_normalized_latency():
    cm = COST
    scale = max(cm.cache_hit_cost, cm.backing_read_cost + cm.backing_write_cost) or 1.0
    for _, reward, info in play(make_env(), 0):
        s = info["stats"]
        assert reward == pytest.approx(-s["estimated_io_latency"] / s["requests"])
        assert reward <= 0.0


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
        json.dumps({"capacity": 12, "traces": entries}))
    env = CacheEnv.from_manifest(tmp_path / "manifest.json", split="val", window=100)
    assert env.capacity == 12 and len(env.trace_names) == 1
    assert len(play(env, 0)) == 3