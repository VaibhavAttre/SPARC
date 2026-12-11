"""Train the DQN agent on the train split, pick the best checkpoint on the validation split.

Usage (from the repo root, in WSL / Linux):
    python scripts/run_dqn.py --episodes 500 --dirty-cost 0.15

Use the same --window, --switch-cost and --dirty-cost as the tabular run you compare against.

Outputs, in --out (default results/dqn; the tabular files in results/ are never touched):
    dqn_best.pt        checkpoint with the best validation score (use this one)
    dqn_last.pt        weights after the final episode
    dqn_history.json   settings, per-episode training results (with loss), validation results

The test split is not used here.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.dqn import DQNAgent  # noqa: E402
from agents.train_dqn_loop import train_dqn  # noqa: E402
from environment.gym_env import ACTIONS, WINDOW_FEATURES, CacheEnv  # noqa: E402
from simulator.cache import CostModel  # noqa: E402


def obs_feature_names() -> list:
    return [*WINDOW_FEATURES, *(f"policy_{'+'.join(a)}" for a in ACTIONS)]


def env_meta(env, window: int, cost: CostModel) -> dict:
    """Everything needed to rebuild the evaluation environment and decode the agent."""
    return {"capacity": env.capacity, "window": window, "cost_model": asdict(cost),
            "initial_action": env.initial_action, "obs_features": obs_feature_names(),
            "actions": [list(a) for a in ACTIONS], "reward": "-(latency + dirty_penalty) per request"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train the DQN agent.")
    p.add_argument("--data", type=Path, default=Path("data"), help="folder with manifest.json")
    p.add_argument("--out", type=Path, default=Path("results/dqn"))
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=25, help="validate every N episodes")
    p.add_argument("--window", type=int, default=1000, help="K, requests per decision")
    p.add_argument("--switch-cost", type=float, default=0.0)
    p.add_argument("--dirty-cost", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-capacity", type=int, default=50_000)
    p.add_argument("--warmup", type=int, default=500, help="transitions before learning starts")
    p.add_argument("--epsilon-start", type=float, default=1.0)
    p.add_argument("--epsilon-end", type=float, default=0.05)
    p.add_argument("--epsilon-decay-steps", type=int, default=10_000, help="env decision steps")
    p.add_argument("--target-sync-steps", type=int, default=250, help="env decision steps")
    p.add_argument("--grad-clip", type=float, default=10.0)
    args = p.parse_args(argv)

    cost = CostModel(switch_overhead_cost=args.switch_cost, dirty_residency_cost=args.dirty_cost)
    manifest = args.data / "manifest.json"
    train_env = CacheEnv.from_manifest(manifest, "train", window=args.window, cost_model=cost)
    val_env = CacheEnv.from_manifest(manifest, "val", window=args.window, cost_model=cost)

    agent = DQNAgent.for_env(
        train_env, hidden=args.hidden, lr=args.lr, gamma=args.gamma, batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity, warmup=args.warmup, epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end, epsilon_decay_steps=args.epsilon_decay_steps,
        target_sync_steps=args.target_sync_steps, grad_clip=args.grad_clip, seed=args.seed)
    meta = env_meta(train_env, args.window, cost)

    args.out.mkdir(parents=True, exist_ok=True)
    history = train_dqn(train_env, agent, args.episodes, seed=args.seed, eval_env=val_env,
                        eval_every=args.eval_every, log=print,
                        best_path=args.out / "dqn_best.pt", meta=meta)
    agent.save(args.out / "dqn_last.pt", meta=meta)
    settings = {"episodes": args.episodes, "window": args.window, "seed": args.seed,
                "capacity": train_env.capacity, "cost_model": asdict(cost), "agent": agent._config()}
    (args.out / "dqn_history.json").write_text(json.dumps({"settings": settings, **history}))

    final, best = history["eval"][-1], history["best"]
    print(f"\nfinal validation: latency {final['mean_latency']:.0f}, "
          f"total {final['mean_latency_plus_penalty']:.0f}, hit rate {final['mean_hit_rate']:.3f}, "
          f"switches {final['mean_switches']:.1f} per trace")
    print(f"best validation: episode {best['episode']}, total {best['score']:.0f}  -> dqn_best.pt")
    print(f"saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
