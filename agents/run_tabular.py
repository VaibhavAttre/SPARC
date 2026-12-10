"""Train the tabular Q-learning agent on the train split and check it on the validation split.

Usage (from the repo root, in WSL / Linux):
    python workloads/generate_splits.py            # once: writes data/ and data/manifest.json
    python scripts/train_tabular.py --episodes 500

Outputs, in --out (default results/):
    tabular_q.npz            the trained Q-table (reload with TabularQAgent.load)
    tabular_q_history.json   settings, per-episode training results, validation results

The test split is not used here; keep it for the final comparison against the baselines.
Use the same --window and --switch-cost for every policy you compare.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

# Make the project's packages importable when this file is run as a script from any folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.tabular import TabularQAgent  # noqa: E402
from agents.train_loop import train  # noqa: E402
from environment.gym_env import CacheEnv  # noqa: E402
from simulator.cache import CostModel  # noqa: E402
from agents.bins import collect_observations, quantile_edges


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train the tabular Q agent.")
    p.add_argument("--data", type=Path, default=Path("data"), help="folder with manifest.json")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=25, help="validate every N episodes")
    p.add_argument("--window", type=int, default=1000, help="K, requests per decision")
    p.add_argument("--switch-cost", type=float, default=0.0,
                   help="CostModel switch_overhead_cost (> 0 makes switching expensive)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dirty-cost", type=float, default=0.0,
                   help="CostModel dirty_residency_cost: penalty per dirty block per request")
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.05, help="learning-rate floor")
    args = p.parse_args(argv)

    

    cost = CostModel(switch_overhead_cost=args.switch_cost,
                     dirty_residency_cost=args.dirty_cost)
    manifest = args.data / "manifest.json"
    train_env = CacheEnv.from_manifest(manifest, "train", window=args.window, cost_model=cost)
    val_env = CacheEnv.from_manifest(manifest, "val", window=args.window, cost_model=cost)

    edges = quantile_edges(collect_observations(train_env))
    print("bins per feature:", [len(e) + 1 for e in edges])
    agent = TabularQAgent.for_env(train_env, edges=edges, seed=args.seed,
                                gamma=args.gamma, alpha=args.alpha)
    
    history = train(train_env, agent, args.episodes, seed=args.seed,
                    eval_env=val_env, eval_every=args.eval_every, log=print)

    args.out.mkdir(parents=True, exist_ok=True)
    agent.save(args.out / "tabular_q.npz")
    settings = {"episodes": args.episodes, "window": args.window, "seed": args.seed,
                "capacity": train_env.capacity, "cost_model": asdict(cost),
                "agent": agent._config()}
    (args.out / "tabular_q_history.json").write_text(json.dumps({"settings": settings, **history}))

    final = history["eval"][-1]
    print(f"\nvalidation after {args.episodes} episodes: latency {final['mean_latency']:.0f}, "
          f"penalty {final['mean_dirty_penalty']:.0f}, "
          f"total {final['mean_latency_plus_penalty']:.0f}, "
          f"hit rate {final['mean_hit_rate']:.3f}, switches {final['mean_switches']:.1f} per trace")
    print(f"states visited: {agent.states_visited()} of {agent.n_states}")
    print(f"saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())