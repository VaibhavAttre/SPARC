"""Gymnasium environment for cache-policy control.

One step = one decision window:
    1. the agent picks one of six (replacement, write) policy pairs,
    2. the pair is applied to the persistent cache (nothing is cleared),
    3. the next `window` (K) requests of the trace are replayed through `Cache`,
    4. the observation and reward are computed from that window.
An episode is one full trace; the cache is rebuilt only in reset().

Actions:
    0 LRU+WT   1 LRU+WB   2 LFU+WT   3 LFU+WB   4 FIFO+WT   5 FIFO+WB

Observation: float32 vector of 11 values, every one in [0, 1].
    [0] hit_rate          hits / requests in the window just played
    [1] write_fraction    writes / requests in that window
    [2] locality          share of window requests whose key was requested within
                          the previous `locality_lookback` requests (default: capacity)
    [3] dirty_ratio       dirty cached blocks / cached blocks, after the window
    [4] unique_key_ratio  distinct keys / requests in the window (flags scans)
    [5:11] one-hot of the policy pair now in force (= the last action)
Before the first step the five window features are zero. The `phase` label is
never part of the observation; it appears only in `info`, for plots.

Reward, per window:
    w_hit * hit_rate - w_latency * latency - w_writes * writes - w_switch * switches
where latency = estimated_io_latency / (requests * worst-case cost per request),
writes = backing-store writes / requests, and switches is 0 or 1. Everything the
window caused is included: flushes from a WB -> WT switch, and, in the last window,
the final flush of dirty blocks (end_trace). The default reward is just
-latency. Note that estimated_io_latency already contains switch overhead and
write costs from the CostModel, so extra w_writes / w_switch terms double count them.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from simulator.cache import Cache, CostModel
from workloads.generators import load_trace

ACTIONS = (
    ("LRU", "WT"), ("LRU", "WB"),
    ("LFU", "WT"), ("LFU", "WB"),
    ("FIFO", "WT"), ("FIFO", "WB"),
)
N_ACTIONS = len(ACTIONS)
WINDOW_FEATURES = ("hit_rate", "write_fraction", "locality", "dirty_ratio", "unique_key_ratio")
N_WINDOW_FEATURES = len(WINDOW_FEATURES)
OBS_SIZE = N_WINDOW_FEATURES + N_ACTIONS


class _Trace(NamedTuple):
    name: str
    keys: np.ndarray
    sizes: np.ndarray
    is_write: np.ndarray
    request_ids: np.ndarray
    phases: np.ndarray


def _prepare(trace, default_name: str) -> _Trace:
    """Turn a DataFrame or CSV path into plain arrays (done once, not per step)."""
    name = default_name
    if isinstance(trace, (str, Path)):
        name, trace = Path(trace).stem, load_trace(trace)
    missing = [c for c in ("op", "key", "size") if c not in trace.columns]
    if missing:
        raise ValueError(f"trace {name!r} is missing columns {missing}")
    n = len(trace)
    if n == 0:
        raise ValueError(f"trace {name!r} is empty")
    ops = trace["op"].to_numpy()
    is_write = ops == "W"
    if not np.all(is_write | (ops == "R")):
        raise ValueError(f"trace {name!r}: op must be 'R' or 'W'")
    request_ids = (trace["request_id"].to_numpy(np.int64) if "request_id" in trace
                   else np.arange(n, dtype=np.int64))
    phases = (trace["phase"].astype(str).to_numpy() if "phase" in trace
              else np.full(n, "", dtype=object))
    return _Trace(name, trace["key"].to_numpy(np.int64), trace["size"].to_numpy(np.int64),
                  is_write, request_ids, phases)


class CacheEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        traces,
        capacity: int,
        window: int = 1000,
        cost_model: CostModel = None,
        locality_lookback: int = None,
        initial_action: int = 0,
        trace_order: str = "random",
        w_hit: float = 0.0,
        w_latency: float = 1.0,
        w_writes: float = 0.0,
        w_switch: float = 0.0,
    ):
        """
        traces             list of DataFrames (SPARC trace schema) and/or CSV paths.
        capacity           cache size in blocks (requests have size 1).
        window             K, requests per decision step.
        cost_model         shared by every policy you compare; defaults to CostModel().
        locality_lookback  N for the locality feature; defaults to `capacity`.
        initial_action     policy pair in force at the start of every episode.
        trace_order        "random" (seeded, for training) or "sequential". For
                           evaluation, pass reset(options={"trace_index": i}).
        w_*                reward weights (see module docstring).
        """
        super().__init__()
        traces = list(traces)
        if not traces:
            raise ValueError("traces must not be empty")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if window < 1:
            raise ValueError("window must be >= 1")
        if not 0 <= initial_action < N_ACTIONS:
            raise ValueError(f"initial_action must be in [0, {N_ACTIONS})")
        if trace_order not in ("random", "sequential"):
            raise ValueError("trace_order must be 'random' or 'sequential'")
        lookback = capacity if locality_lookback is None else locality_lookback
        if lookback < 1:
            raise ValueError("locality_lookback must be >= 1")

        self._traces = [_prepare(t, f"trace_{i}") for i, t in enumerate(traces)]
        self.capacity = capacity
        self.window = window
        self.cost_model = cost_model if cost_model is not None else CostModel()
        self.locality_lookback = lookback
        self.initial_action = initial_action
        self.trace_order = trace_order
        self.w_hit, self.w_latency = w_hit, w_latency
        self.w_writes, self.w_switch = w_writes, w_switch

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)

        cm = self.cost_model
        # Worst case per request: a miss plus one backing write.
        self._max_request_cost = max(cm.cache_hit_cost,
                                     cm.backing_read_cost + cm.backing_write_cost) or 1.0

        self._cache = None
        self._trace = None
        self._trace_index = None
        self._pos = 0
        self._window_index = 0
        self._action = initial_action
        self._last_seen = {}
        self._done = True
        self._next_sequential = 0

    # --- construction helper ------------------------------------------------
    @classmethod
    def from_manifest(cls, manifest_path, split: str, workloads=None, **kwargs):
        """Build an env from the traces of one split in data/manifest.json.

        `capacity` comes from the manifest unless you pass your own. `workloads`
        optionally restricts to some workload names, e.g. ["zipf", "mixed"].
        """
        manifest_path = Path(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        entries = [t for t in manifest["traces"]
                   if t["split"] == split and (workloads is None or t["workload"] in workloads)]
        if not entries:
            raise ValueError(f"no traces for split={split!r}, workloads={workloads!r}")
        kwargs.setdefault("capacity", manifest["capacity"])
        return cls([manifest_path.parent / t["path"] for t in entries], **kwargs)

    # --- inspection ---------------------------------------------------------
    @property
    def cache(self) -> Cache:
        """The live Cache of the current episode (for debugging and tests)."""
        return self._cache

    @property
    def trace_names(self) -> list:
        return [t.name for t in self._traces]

    # --- Gymnasium API ------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if options.get("trace_index") is not None:
            idx = int(options["trace_index"])
            if not 0 <= idx < len(self._traces):
                raise IndexError(f"trace_index {idx} out of range (0..{len(self._traces) - 1})")
        elif self.trace_order == "sequential":
            idx = self._next_sequential % len(self._traces)
            self._next_sequential += 1
        else:
            idx = int(self.np_random.integers(len(self._traces)))

        replacement, write_policy = ACTIONS[self.initial_action]
        self._cache = Cache(self.capacity, replacement, write_policy, self.cost_model)
        self._trace_index, self._trace = idx, self._traces[idx]
        self._pos = 0
        self._window_index = 0
        self._action = self.initial_action
        self._last_seen = {}
        self._done = False

        info = {
            "trace": self._trace.name,
            "trace_index": idx,
            "capacity": self.capacity,
            "num_windows": math.ceil(len(self._trace.keys) / self.window),
        }
        return self._observation((0.0,) * N_WINDOW_FEATURES), info

    def step(self, action):
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        action = int(action)
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f"action must be in [0, {N_ACTIONS}), got {action}")

        cache, trace = self._cache, self._trace
        start = self._pos
        end = min(start + self.window, len(trace.keys))
        last_window = end >= len(trace.keys)

        # Snapshot first, so a switch (and any WB -> WT flush) is charged to this window.
        before = cache.get_stats()
        cache.set_policy(*ACTIONS[action])
        self._action = action

        keys = trace.keys[start:end].tolist()
        for key, size, is_write, rid in zip(
            keys, trace.sizes[start:end].tolist(),
            trace.is_write[start:end].tolist(), trace.request_ids[start:end].tolist(),
        ):
            cache.access({"op": "W" if is_write else "R", "key": key, "size": size,
                          "request_id": rid})

        locality = self._window_locality(keys, start)
        state = cache.get_stats()            # cache state the next observation describes
        if last_window:
            cache.end_trace()                # count the final flush in this window's cost
        stats = Cache.diff(before, cache.get_stats())

        n = stats["requests"]
        hit_rate = stats["hits"] / n
        features = (
            hit_rate,
            float(trace.is_write[start:end].mean()),
            locality,
            state["dirty_blocks"] / state["n_objects"] if state["n_objects"] else 0.0,
            len(set(keys)) / n,
        )

        latency = stats["estimated_io_latency"] / (n * self._max_request_cost)
        writes = stats["backing_store_writes"] / n
        switch = float(stats["switches"])
        reward = (self.w_hit * hit_rate - self.w_latency * latency
                  - self.w_writes * writes - self.w_switch * switch)

        self._pos = end
        self._done = last_window
        self._window_index += 1
        info = {
            "trace": trace.name,
            "trace_index": self._trace_index,
            "window_index": self._window_index - 1,
            "requests_done": end,
            "action": action,
            "policy": ACTIONS[action],
            "phase": str(trace.phases[end - 1]),   # analysis only, never in the observation
            "stats": stats,
            "reward_terms": {"hit_rate": hit_rate, "latency": latency,
                             "writes": writes, "switch": switch},
        }
        return self._observation(features), float(reward), last_window, False, info

    # --- helpers --------------------------------------------------------------
    def _observation(self, features) -> np.ndarray:
        obs = np.zeros(OBS_SIZE, dtype=np.float32)
        obs[:N_WINDOW_FEATURES] = features
        obs[N_WINDOW_FEATURES + self._action] = 1.0
        return np.clip(obs, 0.0, 1.0)

    def _window_locality(self, keys, start: int) -> float:
        """Share of requests whose key appeared within the previous N requests.

        The look-back crosses window boundaries, so the first requests of a window
        can still count reuse of keys from the end of the previous one.
        """
        last_seen, lookback, reused = self._last_seen, self.locality_lookback, 0
        for pos, key in enumerate(keys, start):
            prev = last_seen.get(key)
            if prev is not None and pos - prev <= lookback:
                reused += 1
            last_seen[key] = pos
        return reused / len(keys)