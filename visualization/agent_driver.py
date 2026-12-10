"""Lets a trained TabularQAgent choose the policy while the visualizer plays a trace.

Mirrors CacheEnv: at the start of every window of K requests the agent sees the
features of the window just played plus the policy in force, and picks the policy
pair for the next window. Before the first window the features are zero.
No pygame import, so it can be tested headless.
"""

import json
from collections import deque
from pathlib import Path

import numpy as np

from agents.tabular import TabularQAgent
from environment.gym_env import ACTIONS, N_ACTIONS, OBS_SIZE, N_WINDOW_FEATURES, WINDOW_FEATURES
from simulator.cache import Cache


def is_dqn(agent_path) -> bool:
    return str(agent_path).endswith(".pt")


def read_settings(agent_path) -> dict:
    """Training settings (window, capacity, ...): saved next to a tabular .npz, or inside
    a DQN .pt checkpoint. {} if unknown."""
    if is_dqn(agent_path):
        from agents.dqn import read_meta
        return read_meta(agent_path)
    hist = Path(agent_path).with_name(Path(agent_path).stem + "_history.json")
    if hist.exists():
        return json.loads(hist.read_text()).get("settings", {})
    return {}


class AgentDriver:
    def __init__(self, agent_path, window: int, capacity: int):
        if is_dqn(agent_path):      # same select_action(obs, greedy=True) interface
            from agents.dqn import DQNAgent, check_compatibility
            self.agent = DQNAgent.load(agent_path)
            check_compatibility(self.agent.meta, [list(a) for a in ACTIONS],
                                [*WINDOW_FEATURES, *(f"policy_{'+'.join(a)}" for a in ACTIONS)])
        else:
            self.agent = TabularQAgent.load(agent_path)
        self.window = window
        self.lookback = capacity            # CacheEnv's default locality_lookback
        self.reset()

    def reset(self):
        self._before = None
        self._keys = []
        self._recent = deque()
        self._counts = {}

    def note_request(self, key):
        """Call for every request played, after cache.access."""
        self._keys.append(key)

    def _locality(self) -> float:
        reused = 0
        for key in self._keys:
            if key in self._counts:
                reused += 1
            self._recent.append(key)
            self._counts[key] = self._counts.get(key, 0) + 1
            if len(self._recent) > self.lookback:
                old = self._recent.popleft()
                self._counts[old] -= 1
                if self._counts[old] == 0:
                    del self._counts[old]
        return reused / len(self._keys)

    def decide(self, cache: Cache, position: int):
        """Call before request `position` is played. At a window boundary, applies the
        agent's choice to `cache` and returns the new policy pair, else returns None."""
        if position % self.window:
            return None
        feats = (0.0,) * N_WINDOW_FEATURES
        if self._before is not None and self._keys:
            state = cache.get_stats()
            s = Cache.diff(self._before, state)
            n = s["requests"]
            feats = (s["hits"] / n, s["writes"] / n, self._locality(),
                     state["dirty_blocks"] / state["n_objects"] if state["n_objects"] else 0.0,
                     len(set(self._keys)) / n)
        obs = np.zeros(OBS_SIZE, dtype=np.float32)
        obs[:N_WINDOW_FEATURES] = feats
        obs[N_WINDOW_FEATURES + ACTIONS.index(cache.policy)] = 1.0
        action = self.agent.select_action(np.clip(obs, 0.0, 1.0), greedy=True)
        self._before = cache.get_stats()    # snapshot before the switch, as in the env
        self._keys = []
        policy = ACTIONS[action]
        cache.set_policy(*policy)
        return policy
