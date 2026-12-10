"""Episode loop shared by every agent (tabular Q, later DQN, and fixed-policy baselines).

An "agent" is any object with
    select_action(obs, greedy=False) -> int
    update(obs, action, reward, next_obs, terminated)   # only called while learning
    end_episode()
Using one loop for all of them means every policy is scored by identical
accounting, which is what the README's fairness rules ask for.
"""

from __future__ import annotations
import numpy as np

# Result name -> key of the env's info["stats"] (a Cache.diff dict). Each is summed over
# the episode's windows, so run_episode never recomputes anything the cache already counts.
_SUMMED_STATS = {"latency": "estimated_io_latency", "hits": "hits", "requests": "requests",
                 "backing_writes": "backing_store_writes", "switches": "switches", "dirty_block_requests": "dirty_block_requests"}


def run_episode(env, agent, learn: bool = True, seed=None, trace_index=None,
                record: bool = False) -> dict:
    """Play one full trace.

    learn=True   epsilon-greedy actions and a Q update after every window.
    learn=False  greedy actions, no updates (evaluation).
    trace_index  force a particular trace (used for evaluation).
    record=True  also return the action and workload phase of every window, for plots
                 (the phase is for display only; the agent never receives it).
    """
    options = None if trace_index is None else {"trace_index": trace_index}
    obs, info = env.reset(seed=seed, options=options)
    trace = info["trace"]
    totals = dict.fromkeys(_SUMMED_STATS, 0.0)
    total_reward, windows, actions, phases = 0.0, 0, [], []

    done = False
    while not done:
        action = agent.select_action(obs, greedy=not learn)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if learn:
            agent.update(obs, action, reward, next_obs, terminated)

        for name, field in _SUMMED_STATS.items():
            totals[name] += info["stats"][field]
        total_reward += reward
        windows += 1
        if record:
            actions.append(int(action))
            phases.append(info.get("phase", ""))
        obs = next_obs

    result = {
        "trace": trace,
        "reward": float(total_reward),
        "windows": windows,
        "latency": totals["latency"],
        "requests": totals["requests"],
        "hit_rate": totals["hits"] / totals["requests"] if totals["requests"] else 0.0,
        "backing_writes": totals["backing_writes"],
        "switches": totals["switches"],
        "dirty_penalty": env.cost_model.dirty_penalty(totals["dirty_block_requests"]),
        "latency_plus_penalty": totals["latency"] + env.cost_model.dirty_penalty(totals["dirty_block_requests"]),
    }
    if record:
        result.update(actions=actions, phases=phases)
    return result


def evaluate(env, agent, trace_indices=None) -> dict:
    """Greedy, non-learning run over each trace in `env` (or just `trace_indices`)."""
    indices = range(len(env.trace_names)) if trace_indices is None else trace_indices
    per_trace = [run_episode(env, agent, learn=False, trace_index=i, record=True)
                 for i in indices]
    summary = {"per_trace": per_trace}
    for key in ("reward", "latency", "hit_rate", "backing_writes", "switches", "dirty_penalty", "latency_plus_penalty"):
        summary[f"mean_{key}"] = float(np.mean([r[key] for r in per_trace]))
    return summary


def train(env, agent, episodes: int, seed: int = 0, eval_env=None, eval_every: int = 0,
          log=None) -> dict:
    """Train for `episodes` episodes; optionally evaluate on `eval_env` every few
    episodes and after the last one.

    Returns {"train": [one dict per episode], "eval": [one summary per evaluation]}.
    `log` is an optional callable such as print.
    """
    history = {"train": [], "eval": []}
    for episode in range(episodes):
        epsilon = agent.epsilon
        result = run_episode(env, agent, learn=True, seed=seed if episode == 0 else None)
        agent.end_episode()
        result.update(episode=episode, epsilon=epsilon)
        history["train"].append(result)

        last = episode + 1 == episodes
        if eval_env is not None and eval_every and ((episode + 1) % eval_every == 0 or last):
            summary = evaluate(eval_env, agent)
            summary["episode"] = episode + 1
            history["eval"].append(summary)
            if log:
                log(f"episode {episode + 1:5d}  epsilon {epsilon:.3f}  "
                    f"train reward {result['reward']:8.3f}  "
                    f"val reward {summary['mean_reward']:8.3f}  "
                    f"val latency {summary['mean_latency']:12.0f}  "
                    f"val hit rate {summary['mean_hit_rate']:.3f}")
    return history