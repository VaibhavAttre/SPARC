"""Episode loop for the DQN agent. Independent of agents/train_loop.train; it reuses
train_loop.evaluate (greedy, non-learning scoring) and the same per-episode result
fields, so DQN and tabular runs are scored and logged identically.

Differences from the tabular loop: the agent's update() returns the training loss
(None before replay warm-up), and the checkpoint with the best VALIDATION score is
kept (never test).
"""

from __future__ import annotations

import numpy as np

from agents.train_loop import _SUMMED_STATS, evaluate

# Model selection: lowest mean validation (latency + dirty penalty) per trace, i.e. the
# same "total cost" the evaluation reports.
SELECT_KEY = "mean_latency_plus_penalty"


def run_dqn_episode(env, agent, seed=None) -> dict:
    """Play one full training trace with epsilon-greedy actions and replay learning."""
    obs, info = env.reset(seed=seed)
    totals = dict.fromkeys(_SUMMED_STATS, 0.0)
    total_reward, windows, losses = 0.0, 0, []
    done = False
    while not done:
        action = agent.select_action(obs)
        next_obs, reward, terminated, truncated, step_info = env.step(action)
        done = terminated or truncated
        # Only a true terminal cuts the bootstrap; a truncation would still have a future.
        loss = agent.update(obs, action, reward, next_obs, terminated)
        if loss is not None:
            losses.append(loss)
        for name, field in _SUMMED_STATS.items():
            totals[name] += step_info["stats"][field]
        total_reward += reward
        windows += 1
        obs = next_obs
    penalty = env.cost_model.dirty_penalty(totals["dirty_block_requests"])
    return {
        "trace": info["trace"], "reward": float(total_reward), "windows": windows,
        "latency": totals["latency"], "requests": totals["requests"],
        "hit_rate": totals["hits"] / totals["requests"] if totals["requests"] else 0.0,
        "backing_writes": totals["backing_writes"], "switches": totals["switches"],
        "dirty_penalty": penalty, "latency_plus_penalty": totals["latency"] + penalty,
        "loss": float(np.mean(losses)) if losses else None,
    }


def train_dqn(env, agent, episodes: int, seed: int = 0, eval_env=None, eval_every: int = 0,
              log=None, best_path=None, meta=None) -> dict:
    """Train for `episodes` episodes, validating every `eval_every` episodes and after the
    last. If `best_path` is given, the agent is saved there each time the validation score
    improves. Returns {"train": [...], "eval": [...], "best": {...}}."""
    history = {"train": [], "eval": [], "best": None}
    for episode in range(episodes):
        epsilon = agent.epsilon
        result = run_dqn_episode(env, agent, seed=seed if episode == 0 else None)
        agent.end_episode()
        result.update(episode=episode, epsilon=epsilon, steps=agent.steps)
        history["train"].append(result)

        last = episode + 1 == episodes
        if eval_env is not None and eval_every and ((episode + 1) % eval_every == 0 or last):
            summary = evaluate(eval_env, agent)      # greedy, no learning, no replay writes
            summary["episode"] = episode + 1
            history["eval"].append(summary)
            score = summary[SELECT_KEY]
            if history["best"] is None or score < history["best"]["score"]:
                history["best"] = {"episode": episode + 1, "score": score}
                if best_path is not None:
                    agent.save(best_path, meta=meta, progress={"best_val_score": score,
                                                               "best_episode": episode + 1})
            if log:
                loss = result["loss"]
                log(f"episode {episode + 1:5d}  epsilon {epsilon:.3f}  "
                    f"loss {'n/a' if loss is None else f'{loss:8.3f}'}  "
                    f"train reward {result['reward']:8.3f}  "
                    f"val reward {summary['mean_reward']:8.3f}  "
                    f"val latency {summary['mean_latency']:12.0f}  "
                    f"val hit rate {summary['mean_hit_rate']:.3f}"
                    f"{'  *best' if history['best']['episode'] == episode + 1 else ''}")
    return history
