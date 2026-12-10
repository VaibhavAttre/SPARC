"""Deep Q-Network agent for the cache-policy environment.

Same public interface as TabularQAgent, so train_loop.evaluate and the visualizer can
use either one:
    select_action(obs, greedy=False) -> int
    update(obs, action, reward, next_obs, terminated)
    end_episode()
    save(path) / load(path)

The network reads the env's observation vector directly (5 window features + one-hot of
the policy in force, all in [0, 1]) and outputs one raw Q-value per action. Plain DQN:
online + target network, uniform replay, Huber loss, Adam, gradient clipping.

Time is counted in environment decision steps (one per window of K requests): epsilon
decays linearly over `epsilon_decay_steps` steps and the target network is copied every
`target_sync_steps` steps.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from agents.replay_buffer import ReplayBuffer

CHECKPOINT_FORMAT = "sparc-dqn-v1"


class QNetwork(nn.Module):
    """obs_dim -> hidden (ReLU) ... -> n_actions. No activation on the output."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(64, 64)):
        super().__init__()
        sizes = [obs_dim, *hidden]
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(sizes[-1], n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden=(64, 64),
        lr: float = 1e-3,
        gamma: float = 0.9,
        batch_size: int = 64,
        buffer_capacity: int = 50_000,
        warmup: int = 500,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 10_000,
        target_sync_steps: int = 250,
        grad_clip: float = 10.0,
        seed: int = 0,
    ):
        if obs_dim < 1 or n_actions < 1:
            raise ValueError("obs_dim and n_actions must be >= 1")
        if not 0.0 <= gamma <= 1.0 or lr <= 0:
            raise ValueError("need 0 <= gamma <= 1 and lr > 0")
        if not 0.0 <= epsilon_end <= epsilon_start <= 1.0 or epsilon_decay_steps < 1:
            raise ValueError("need 0 <= epsilon_end <= epsilon_start <= 1 and decay steps >= 1")
        if warmup < batch_size or buffer_capacity < warmup:
            raise ValueError("need batch_size <= warmup <= buffer_capacity")

        self.obs_dim, self.n_actions = int(obs_dim), int(n_actions)
        self.hidden = tuple(int(h) for h in hidden)
        self.lr, self.gamma, self.batch_size = lr, gamma, int(batch_size)
        self.buffer_capacity, self.warmup = int(buffer_capacity), int(warmup)
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.epsilon_decay_steps = int(epsilon_decay_steps)
        self.target_sync_steps, self.grad_clip = int(target_sync_steps), grad_clip
        self.seed = seed

        torch.manual_seed(seed)          # network initialisation
        self.rng = np.random.default_rng(seed)   # epsilon draws and replay sampling
        self.online = QNetwork(self.obs_dim, self.n_actions, self.hidden)
        self.target = QNetwork(self.obs_dim, self.n_actions, self.hidden)
        self.target.load_state_dict(self.online.state_dict())   # start identical
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer(self.buffer_capacity, self.obs_dim)

        self.steps = 0          # environment decision steps seen while learning
        self.episodes = 0
        self.updates = 0        # gradient steps taken
        self.last_loss = None
        self.meta = {}          # environment settings stored with / loaded from a checkpoint

    @classmethod
    def for_env(cls, env, **kwargs) -> "DQNAgent":
        """Size the network from the env, so the dimensions live only in the env."""
        return cls(obs_dim=int(env.observation_space.shape[0]),
                   n_actions=int(env.action_space.n), **kwargs)

    # --- exploration ------------------------------------------------------------
    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.steps / self.epsilon_decay_steps)
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * frac

    # --- acting ---------------------------------------------------------------
    def q_values(self, obs) -> np.ndarray:
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
            return self.online(x).squeeze(0).numpy()

    def select_action(self, obs, greedy: bool = False) -> int:
        """Epsilon-greedy while learning; deterministic argmax (lowest index on ties)
        when greedy, which does not touch the random generator."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_values(obs)))

    # --- learning -------------------------------------------------------------
    def update(self, obs, action: int, reward: float, next_obs, terminated: bool):
        """Store one transition, then (after warm-up) take one gradient step and
        sync the target network on schedule. Returns the loss, or None before warm-up."""
        self.buffer.push(obs, action, reward, next_obs, terminated)
        self.steps += 1
        loss = None
        if len(self.buffer) >= self.warmup:
            loss = self._learn()
        if self.steps % self.target_sync_steps == 0:
            self.sync_target()
        return loss

    def bellman_targets(self, rewards, next_obs, dones) -> torch.Tensor:
        """r + gamma * max_a' Q_target(s', a'), with no future term at terminal states."""
        with torch.no_grad():
            next_q = self.target(next_obs).max(dim=1).values
            return rewards + self.gamma * (1.0 - dones) * next_q

    def _learn(self) -> float:
        b = self.buffer.sample(self.batch_size, self.rng)
        obs, next_obs = torch.as_tensor(b["obs"]), torch.as_tensor(b["next_obs"])
        actions = torch.as_tensor(b["actions"]).unsqueeze(1)
        rewards, dones = torch.as_tensor(b["rewards"]), torch.as_tensor(b["dones"])
        q = self.online(obs).gather(1, actions).squeeze(1)
        loss = F.smooth_l1_loss(q, self.bellman_targets(rewards, next_obs, dones))
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.optimizer.step()
        self.updates += 1
        self.last_loss = float(loss.item())
        return self.last_loss

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def end_episode(self) -> None:
        self.episodes += 1

    # --- saving -----------------------------------------------------------------
    def _config(self) -> dict:
        return {"obs_dim": self.obs_dim, "n_actions": self.n_actions, "hidden": list(self.hidden),
                "lr": self.lr, "gamma": self.gamma, "batch_size": self.batch_size,
                "buffer_capacity": self.buffer_capacity, "warmup": self.warmup,
                "epsilon_start": self.epsilon_start, "epsilon_end": self.epsilon_end,
                "epsilon_decay_steps": self.epsilon_decay_steps,
                "target_sync_steps": self.target_sync_steps, "grad_clip": self.grad_clip,
                "seed": self.seed}

    def save(self, path, meta: dict | None = None, progress: dict | None = None) -> None:
        """Write a PyTorch checkpoint. `meta` describes the environment the agent was
        trained in (capacity, window, cost model, action mapping, feature order);
        it is kept on the agent and reused if `meta` is omitted."""
        if meta is not None:
            self.meta = meta
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format": CHECKPOINT_FORMAT,
            "model_state": self.online.state_dict(),
            "config": self._config(),
            "meta": self.meta,
            "progress": {"steps": self.steps, "episodes": self.episodes, "updates": self.updates,
                         "epsilon": self.epsilon, **(progress or {})},
        }, path)

    @classmethod
    def load(cls, path) -> "DQNAgent":
        """Rebuild an agent for evaluation / inference (weights, config, meta)."""
        ckpt = read_checkpoint(path)
        agent = cls(**ckpt["config"])
        agent.online.load_state_dict(ckpt["model_state"])
        agent.sync_target()
        agent.meta = ckpt["meta"]
        p = ckpt["progress"]
        agent.steps, agent.episodes, agent.updates = p["steps"], p["episodes"], p["updates"]
        return agent


def read_checkpoint(path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a SPARC DQN checkpoint")
    return ckpt


def read_meta(path) -> dict:
    """Environment settings stored in a DQN checkpoint."""
    return read_checkpoint(path)["meta"]


def check_compatibility(meta: dict, actions, obs_features) -> None:
    """Raise if the checkpoint's action mapping or feature order differs from the
    current environment's. Both would silently scramble the agent's decisions."""
    if [list(a) for a in meta.get("actions", [])] != [list(a) for a in actions]:
        raise ValueError("checkpoint action mapping differs from the environment's ACTIONS")
    if list(meta.get("obs_features", [])) != list(obs_features):
        raise ValueError("checkpoint observation feature order differs from the environment's")
