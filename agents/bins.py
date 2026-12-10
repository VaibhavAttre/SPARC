"""Data-driven bin edges for the tabular agent."""

import numpy as np

from environment.gym_env import N_ACTIONS, N_WINDOW_FEATURES

DIRTY_RATIO = 3   # index of dirty_ratio in the window features


class _Fixed:
    def __init__(self, action): self.action = action
    def select_action(self, obs, greedy=False): return self.action


def collect_observations(env, agents=None) -> np.ndarray:
    """Window features seen while each agent plays every trace of `env` once.

    Use the TRAIN env only, so validation/test data never shapes the bins. Playing all
    six fixed pairs covers the feature ranges every policy produces (dirty_ratio, for
    instance, is always 0 under WT). The all-zero observation returned by reset() is
    skipped, since it isn't a real window.
    """
    agents = agents or [_Fixed(i) for i in range(N_ACTIONS)]
    rows = []
    for agent in agents:
        for i in range(len(env.trace_names)):
            obs, _ = env.reset(options={"trace_index": i})
            done = False
            while not done:
                obs, _, terminated, truncated, _ = env.step(agent.select_action(obs, greedy=True))
                done = terminated or truncated
                rows.append(obs[:N_WINDOW_FEATURES].copy())
    return np.array(rows)


def quantile_edges(features: np.ndarray, bins=(3, 2, 3, 2, 3)) -> list:
    """Interior bin edges per feature, placed at evenly spaced percentiles.

    dirty_ratio is special: a large share of windows are exactly 0 (all of WT), so
    exact zeros get their own bin and the remaining bins split the nonzero values.
    Duplicate edges (a feature that barely varies) are merged, so a feature can end
    up with fewer bins than requested.
    """
    edges = []
    for j, b in enumerate(bins):
        col = features[:, j]
        if j == DIRTY_RATIO:
            nz = col[col > 0]
            cuts = [1e-9]                                    # zero vs nonzero
            if b > 2 and len(nz):
                cuts += list(np.quantile(nz, [k / (b - 1) for k in range(1, b - 1)]))
        else:
            cuts = list(np.quantile(col, [k / b for k in range(1, b)]))
        edges.append(sorted(set(float(c) for c in cuts)))
    return edges