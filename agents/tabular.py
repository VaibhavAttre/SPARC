"""Tabular Q-learning agent for the cache-policy environment.

The agent sees the environment's observation vector and chooses one of its discrete
actions (the six LRU/FIFO/LFU x WT/WB pairs). The observation layout it relies on
(defined in environment/gym_env.py) is:
    obs[:len(bins)]   window features, each in [0, 1] (hit rate, write fraction,
                      locality, dirty ratio, unique-key ratio)
    obs[len(bins):]   one-hot of the policy pair now in force (= the last action)

A Q-table needs a finite number of states, so each continuous feature is cut into
a few bins and the policy in force is kept as an integer. With the default bins
(3, 2, 3, 2, 3) that is 3*2*3*2*3 * 6 = 648 states.

Two choices keep the learned values trustworthy:
* Q starts at 0 but every reward is negative, so an untried action would look
  better than any tried one. Untried (state, action) pairs are therefore never used
  as a bootstrap target and never chosen greedily; they are reached only by
  exploration.
* Each window's reward depends mostly on the workload and only partly on the policy
  just chosen, so a large `gamma` fills Q with workload difficulty and hides the
  differences between actions. The default gamma is low for that reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_BINS = (3, 2, 3, 2, 3)   # one entry per window feature


class TabularQAgent:
    def __init__(
        self,
        n_actions: int,
        bins=DEFAULT_BINS,
        edges=None,
        alpha: float = 0.05,          # learning-rate FLOOR; the rate is max(alpha, 1/visits)
        gamma: float = 0.5,           # discount: low, so Q reflects the action, not the workload
        epsilon_start: float = 1.0,   # exploration rate at the start of training
        epsilon_end: float = 0.05,    # floor for the exploration rate
        epsilon_decay: float = 0.99,  # multiplied in once per episode
        seed: int = 0,
    ):
        if n_actions < 1 or any(b < 1 for b in bins):
            raise ValueError("n_actions and every bin count must be >= 1")
        if not 0.0 < alpha <= 1.0 or not 0.0 <= gamma <= 1.0:
            raise ValueError("need 0 < alpha <= 1 and 0 <= gamma <= 1")
        if not 0.0 <= epsilon_end <= epsilon_start <= 1.0 or not 0.0 < epsilon_decay <= 1.0:
            raise ValueError("need 0 <= epsilon_end <= epsilon_start <= 1 and 0 < decay <= 1")

        if edges is not None:
            self._edges = [np.asarray(e, dtype=float) for e in edges]
            bins = tuple(len(e) + 1 for e in self._edges)
        else:
            self._edges = [np.linspace(0.0, 1.0, b + 1)[1:-1] for b in bins]
        self.bins = tuple(int(b) for b in bins)

        self.n_features = len(self.bins)
        self.n_actions = n_actions
        self.alpha, self.gamma = alpha, gamma
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # State = (one bin per feature, policy in force). One flat index per state.
        self._dims = (*self.bins, n_actions)
        self.n_states = int(np.prod(self._dims))

        self.q = np.zeros((self.n_states, n_actions))
        self.visits = np.zeros((self.n_states, n_actions), dtype=np.int64)

    @classmethod
    def for_env(cls, env, bins=DEFAULT_BINS, **kwargs) -> "TabularQAgent":
        """Build an agent sized for `env`, so the action count lives only in the env.

        Raises ValueError if the observation is not `len(bins)` window features
        followed by a one-hot over the actions.
        """
        n_actions = int(env.action_space.n)
        obs_size = int(env.observation_space.shape[0])
        if obs_size != len(bins) + n_actions:
            raise ValueError(
                f"observation has {obs_size} values, but {len(bins)} binned features + a "
                f"one-hot over {n_actions} actions need {len(bins) + n_actions}")
        return cls(n_actions=n_actions, bins=bins, **kwargs)

    # --- state ----------------------------------------------------------------
    def current_policy(self, obs) -> int:
        """Index of the policy pair in force (the one-hot part of the observation)."""
        return int(np.argmax(obs[self.n_features:self.n_features + self.n_actions]))

    def state(self, obs) -> int:
        """Map an observation to a Q-table row."""
        bin_ids = [int(np.digitize(obs[i], edges)) for i, edges in enumerate(self._edges)]
        return int(np.ravel_multi_index((*bin_ids, self.current_policy(obs)), self._dims))

    # --- acting ---------------------------------------------------------------
    def select_action(self, obs, greedy: bool = False) -> int:
        """Epsilon-greedy while learning; purely greedy when evaluating.

        Only actions tried at least once in this state compete for "best", because
        an untried action's Q of 0 is an initial value, not an estimate. If nothing
        has been tried here yet: when learning, pick a random action (this is how
        new states get explored); when evaluating, keep the policy in force so an
        agent that knows nothing about a state pays no switching cost.
        Ties go to the policy already in force.
        (Relies on action i meaning "switch to policy i", as in the env.)
        """
        s = self.state(obs)
        current = self.current_policy(obs)

        if not greedy and self.rng.random() < self.epsilon:
            n = self.visits[s]
            least = np.flatnonzero(n == n.min())
            return int(self.rng.choice(least))

        tried = self.visits[s] > 0
        if not tried.any():
            return current if greedy else int(self.rng.integers(self.n_actions))

        candidates = np.flatnonzero(tried)
        values = self.q[s, candidates]
        best = candidates[values == values.max()]
        if current in best:
            return int(current)
        return int(self.rng.choice(best))

    # --- learning -------------------------------------------------------------
    def update(self, obs, action: int, reward: float, next_obs, terminated: bool) -> float:
        """One Q-learning step. Returns the TD error.

        Q(s,a) <- Q(s,a) + lr * (r + gamma * max_a' Q(s',a') - Q(s,a))

        * max_a' runs over TRIED actions of s' only (0 if none), so untried
          zeros never inflate the target.
        * No future term when the trace has ended.
        * lr = max(alpha, 1 / visits(s,a)): the first visit to a pair sets its value
          to the target, then the rate shrinks to the floor `alpha`.
        """
        s = self.state(obs)

        future = 0.0
        if not terminated:
            s_next = self.state(next_obs)
            tried = self.visits[s_next] > 0
            if tried.any():
                future = float(self.q[s_next][tried].max())

        self.visits[s, action] += 1
        lr = max(self.alpha, 1.0 / self.visits[s, action])
        td_error = reward + self.gamma * future - self.q[s, action]
        self.q[s, action] += lr * td_error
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
        return {"n_actions": self.n_actions, "bins": list(self.bins),
                "edges": [e.tolist() for e in self._edges], "alpha": self.alpha,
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