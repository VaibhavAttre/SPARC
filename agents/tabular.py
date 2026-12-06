"""Tabular Q-learning agent for the cache-policy environment.

The agent sees the environment's observation vector (11 floats in [0, 1]):
    obs[:5]   window features: hit rate, write fraction, locality, dirty ratio,
              unique-key ratio
    obs[5:11] one-hot of the policy pair currently in force (= the last action)
and chooses one of 6 actions (LRU/LFU/FIFO x WT/WB).

A Q-table needs a finite number of states, so each continuous feature is cut into
a few bins and the policy in force is kept as an integer 0-5. With the default
bins (4, 3, 4, 3, 4) that is 4*3*4*3*4 * 6 = 3,456 states, which fits the
README's advice to keep tabular state spaces small (3-4 bins per feature).

This file depends only on numpy. The constants below must match
environment/gym_env.py (a test checks that they do).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_WINDOW_FEATURES = 5
N_ACTIONS = 6


class TabularQAgent:
    def __init__(
        self,
        bins=(4, 3, 4, 3, 4),
        n_actions: int = N_ACTIONS,

        # Configure parameters here

        alpha: float = 0.1,          # learning rate
        gamma: float = 0.9,          # discount: how much future windows matter
        epsilon_start: float = 1.0,  # exploration rate at the start of training
        epsilon_end: float = 0.05,   # floor for the exploration rate
        epsilon_decay: float = 0.99, # multiplied in once per episode
        seed: int = 0,
    ):
        if any(b < 1 for b in bins):
            raise ValueError("every bin count must be >= 1")
        if not 0.0 < alpha <= 1.0 or not 0.0 <= gamma <= 1.0:
            raise ValueError("need 0 < alpha <= 1 and 0 <= gamma <= 1")
        if not 0.0 <= epsilon_end <= epsilon_start <= 1.0 or not 0.0 < epsilon_decay <= 1.0:
            raise ValueError("need 0 <= epsilon_end <= epsilon_start <= 1 and 0 < decay <= 1")

        self.bins = tuple(int(b) for b in bins)
        self.n_features = len(self.bins)
        self.n_actions = n_actions
        self.alpha, self.gamma = alpha, gamma
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Interior bin edges per feature, e.g. 4 bins -> [0.25, 0.5, 0.75].
        self._edges = [np.linspace(0.0, 1.0, b + 1)[1:-1] for b in self.bins]
        # State = (one bin per feature, policy in force). One flat index per state.
        self._dims = (*self.bins, n_actions)
        self.n_states = int(np.prod(self._dims))

        self.q = np.zeros((self.n_states, n_actions))
        self.visits = np.zeros((self.n_states, n_actions), dtype=np.int64)

    # --- state ----------------------------------------------------------------
    def state(self, obs) -> int:
        """Map an observation to a Q-table row."""
        bin_ids = [int(np.digitize(obs[i], edges)) for i, edges in enumerate(self._edges)]
        policy = int(np.argmax(obs[self.n_features:self.n_features + self.n_actions]))
        return int(np.ravel_multi_index((*bin_ids, policy), self._dims))

    def current_policy(self, obs) -> int:
        return int(np.argmax(obs[self.n_features:self.n_features + self.n_actions]))

    # --- acting ---------------------------------------------------------------
    def select_action(self, obs, greedy: bool = False) -> int:
        """Epsilon-greedy while learning; purely greedy when evaluating.

        Ties between equally good actions (every unvisited state starts at all
        zeros) are broken randomly while learning, which spreads early exploration.
        When greedy, a tie goes to the policy already in force, so an agent that
        knows nothing about a state does not pay switching costs for no reason.
        """
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q = self.q[self.state(obs)]
        best = np.flatnonzero(q == q.max())
        if not greedy:
            return int(self.rng.choice(best))
        current = self.current_policy(obs)
        return current if current in best else int(best[0])

    # --- learning -------------------------------------------------------------
    def update(self, obs, action: int, reward: float, next_obs, terminated: bool) -> float:
        """One Q-learning step. Returns the TD error.

        Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a)),
        with no future term when the trace has ended.
        """
        s = self.state(obs)
        target = reward if terminated else reward + self.gamma * self.q[self.state(next_obs)].max()
        td_error = target - self.q[s, action]
        self.q[s, action] += self.alpha * td_error
        self.visits[s, action] += 1
        return float(td_error)

    def end_episode(self) -> None:
        """Decay exploration once per episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    # --- diagnostics ------------------------------------------------------------
    def states_visited(self) -> int:
        """How many distinct states the agent has seen (vs. n_states in total)."""
        return int((self.visits.sum(axis=1) > 0).sum())

    # --- saving -----------------------------------------------------------------
    def _config(self) -> dict:
        return {"bins": list(self.bins), "n_actions": self.n_actions, "alpha": self.alpha,
                "gamma": self.gamma, "epsilon_start": self.epsilon_start,
                "epsilon_end": self.epsilon_end, "epsilon_decay": self.epsilon_decay,
                "seed": self.seed}

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, q=self.q, visits=self.visits, epsilon=self.epsilon,
                            config=json.dumps(self._config()))

    @classmethod
    def load(cls, path) -> "TabularQAgent":
        data = np.load(path, allow_pickle=False)
        agent = cls(**json.loads(str(data["config"])))
        agent.q, agent.visits = data["q"], data["visits"]
        agent.epsilon = float(data["epsilon"])
        return agent