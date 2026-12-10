"""Sweep the tabular Q agent over a parameter grid and compare with the baselines.

Replaces agents/run_tabular.py + evaluation/compare_baselines.py for tuning work:
for every --dirty-costs value it evaluates all six fixed policy pairs and a random
policy once, then trains one agent per (parameters x seed) and reports mean/std
across seeds against the best fixed pair.

Examples (from the repo root, in WSL / Linux):
    # 1. seed spread at the two interesting penalty weights
    python evaluation/sweep.py --dirty-costs 0.1 0.15 --gammas 0.3 --seeds 0 1 2 3 4

    # 2. gamma sweep at one penalty weight
    python evaluation/sweep.py --dirty-costs 0.15 --gammas 0 0.3 0.5 --seeds 0 1 2 3 4

    # 3. slower exploration decay and longer training
    python evaluation/sweep.py --dirty-costs 0.15 --gammas 0.3 \
        --epsilon-decays 0.995 --episodes 1000 --seeds 0 1 2 3 4

    python evaluation/sweep.py ... --dry-run      # only print how many runs it would do

Finished runs are appended to <out>/runs.jsonl and skipped if you run the same
command again, so an interrupted sweep can be resumed. DELETE runs.jsonl if you
change the agent, environment or simulator code, because a run's key does not include
the code. Tune on --split val; run --split test once at the end.
"""

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.tabular import TabularQAgent  # noqa: E402
from agents.train_loop import evaluate, train  # noqa: E402
from environment.gym_env import ACTIONS, CacheEnv  # noqa: E402
from simulator.cache import CostModel  # noqa: E402
from agents.bins import collect_observations, quantile_edges  # noqa: E402


# --------------------------------------------------------------------------- #
# Baseline agents
# --------------------------------------------------------------------------- #
class Fixed:
    """Always plays one policy pair."""
    def __init__(self, action): self.action = action
    def select_action(self, obs, greedy=False): return self.action


class RandomPolicy:
    def __init__(self, n, seed=0): self.n, self.rng = n, np.random.default_rng(seed)
    def select_action(self, obs, greedy=False): return int(self.rng.integers(self.n))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def run_key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True)


def build_envs(args, dirty_cost):
    cost = CostModel(switch_overhead_cost=args.switch_cost, dirty_residency_cost=dirty_cost)
    manifest = args.data / "manifest.json"
    train_env = CacheEnv.from_manifest(manifest, "train", window=args.window, cost_model=cost)
    eval_env = CacheEnv.from_manifest(manifest, args.split, window=args.window, cost_model=cost)
    return train_env, eval_env


def summarize_eval(r: dict) -> dict:
    return {
        "total": r["mean_latency_plus_penalty"],
        "latency": r["mean_latency"],
        "penalty": r["mean_dirty_penalty"],
        "hit_rate": r["mean_hit_rate"],
        "switches": r["mean_switches"],
        "per_trace": [{"trace": t["trace"], "total": t["latency_plus_penalty"]}
                      for t in r["per_trace"]],
    }


def evaluate_baselines(eval_env) -> dict:
    out = {}
    for i, (repl, write) in enumerate(ACTIONS):
        out[f"{repl}+{write}"] = summarize_eval(evaluate(eval_env, Fixed(i)))
    out["random"] = summarize_eval(evaluate(eval_env, RandomPolicy(len(ACTIONS), seed=0)))
    return out


def run_one(cfg: dict, train_env, eval_env, model_dir) -> dict:
    agent = TabularQAgent.for_env(train_env, seed=cfg["seed"], gamma=cfg["gamma"],
                                  alpha=cfg["alpha"], epsilon_decay=cfg["epsilon_decay"])
    t0 = time.time()
    train(train_env, agent, cfg["episodes"], seed=cfg["seed"])
    result = summarize_eval(evaluate(eval_env, agent))
    result["seconds"] = time.time() - t0
    result["states_visited"] = agent.states_visited()
    if model_dir is not None:
        model_dir.mkdir(parents=True, exist_ok=True)
        name = "_".join(f"{k}{v}" for k, v in cfg.items() if k not in ("split", "window", "switch_cost"))
        agent.save(model_dir / f"{name}.npz")
    return {"cfg": cfg, "result": result}


def load_runs(path: Path) -> dict:
    runs = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                runs[run_key(rec["cfg"])] = rec
    return runs


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
PARAM_KEYS = ("gamma", "alpha", "episodes", "epsilon_decay")


def label(params) -> str:
    g, a, e, d = params
    return f"g={g} a={a} ep={e} dec={d}"


def report(dirty_cost, baselines, records, args, rows_out, show_per_trace):
    fixed_names = [n for n in baselines if n != "random"]
    best_name = min(fixed_names, key=lambda n: baselines[n]["total"])
    best = baselines[best_name]
    best_pt = np.array([t["total"] for t in best["per_trace"]])
    trace_names = [t["trace"] for t in best["per_trace"]]

    print(f"\n=== dirty-cost {dirty_cost}  split={args.split}  window={args.window}  "
          f"switch-cost={args.switch_cost} ===")
    print(f"{'policy':<30}{'total':>12}{'vs best':>9}{'latency':>12}{'penalty':>11}{'hit':>7}{'sw':>6}")
    for name, b in sorted(baselines.items(), key=lambda kv: kv[1]["total"]):
        pct = 100 * (b["total"] / best["total"] - 1)
        print(f"{name:<30}{b['total']:>12.0f}{pct:>+8.1f}%{b['latency']:>12.0f}"
              f"{b['penalty']:>11.0f}{b['hit_rate']:>7.3f}{b['switches']:>6.1f}")
        rows_out.append({"dirty_cost": dirty_cost, "policy": name, "seeds": "", "mean_total": b["total"],
                         "std_total": "", "min_total": "", "max_total": "",
                         "pct_vs_best_fixed": pct, "mean_wins": "", "mean_switches": b["switches"]})

    groups = {}
    for rec in records:
        c = rec["cfg"]
        groups.setdefault(tuple(c[k] for k in PARAM_KEYS), []).append(rec["result"])

    print(f"\nTabular Q, mean over seeds (best fixed = {best_name}); lower total is better")
    print(f"{'config':<30}{'mean':>12}{'std':>9}{'min':>11}{'max':>11}{'vs best':>9}"
          f"{'wins/tr':>9}{'beats':>7}{'sw':>6}")
    ranked = sorted(groups.items(), key=lambda kv: np.mean([r["total"] for r in kv[1]]))
    for params, results in ranked:
        totals = np.array([r["total"] for r in results])
        pct = 100 * (totals.mean() / best["total"] - 1)
        wins = np.mean([np.sum(np.array([t["total"] for t in r["per_trace"]]) < best_pt)
                        for r in results])
        beats = int(np.sum(totals < best["total"]))
        sw = np.mean([r["switches"] for r in results])
        print(f"{label(params):<30}{totals.mean():>12.0f}{totals.std():>9.0f}{totals.min():>11.0f}"
              f"{totals.max():>11.0f}{pct:>+8.1f}%{wins:>6.1f}/{len(best_pt):<2}"
              f"{beats:>4}/{len(totals):<2}{sw:>5.1f}")
        rows_out.append({"dirty_cost": dirty_cost, "policy": "tabular Q " + label(params),
                         "seeds": len(totals), "mean_total": totals.mean(), "std_total": totals.std(),
                         "min_total": totals.min(), "max_total": totals.max(),
                         "pct_vs_best_fixed": pct, "mean_wins": wins, "mean_switches": sw})
    print("  (beats = seeds whose total is below the best fixed pair; wins/tr = mean traces won)")

    if show_per_trace and ranked:
        params, results = ranked[0]
        agent_pt = np.mean([[t["total"] for t in r["per_trace"]] for r in results], axis=0)
        print(f"\nPer-trace totals for the best config ({label(params)}), mean over seeds:")
        print(f"{'trace':<28}{best_name:>14}{'tabular Q':>14}{'diff':>9}")
        for name, b, a in zip(trace_names, best_pt, agent_pt):
            print(f"{name:<28}{b:>14.0f}{a:>14.0f}{100 * (a / b - 1):>+8.1f}%")


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results/sweep"))
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--window", type=int, default=1000)
    p.add_argument("--switch-cost", type=float, default=0.0)
    p.add_argument("--dirty-costs", type=float, nargs="+", default=[0.1, 0.15])
    p.add_argument("--gammas", type=float, nargs="+", default=[0.3])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.05])
    p.add_argument("--episodes", type=int, nargs="+", default=[500])
    p.add_argument("--epsilon-decays", type=float, nargs="+", default=[0.99])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--per-trace", action="store_true", help="also print per-trace totals for the best config")
    p.add_argument("--save-models", action="store_true", help="save each trained Q-table under <out>/models")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    grid = list(itertools.product(args.dirty_costs, args.gammas, args.alphas, args.episodes,
                                  args.epsilon_decays, args.seeds))
    cfgs = [{"dirty_cost": dc, "gamma": g, "alpha": a, "episodes": ep, "epsilon_decay": d,
             "seed": s, "split": args.split, "window": args.window,
             "switch_cost": args.switch_cost}
            for dc, g, a, ep, d, s in grid]

    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"
    done = load_runs(runs_path)
    todo = [c for c in cfgs if run_key(c) not in done]
    print(f"{len(cfgs)} runs requested, {len(cfgs) - len(todo)} already done, {len(todo)} to run "
          f"(total episodes to train: {sum(c['episodes'] for c in todo)})")
    if args.dry_run:
        return 0
    if args.split == "test":
        print("NOTE: the test split is for the final comparison only; do not tune on it.")

    envs, baselines = {}, {}
    rows_out = []
    for dc in args.dirty_costs:
        envs[dc] = build_envs(args, dc)
        print(f"evaluating fixed baselines for dirty-cost {dc} ...", flush=True)
        baselines[dc] = evaluate_baselines(envs[dc][1])

    edges = None
    if args.quantile_bins:
        first = next(iter(envs.values()))[0]
        edges = quantile_edges(collect_observations(first))
        print("bins per feature:", [len(e) + 1 for e in edges])

    
    model_dir = args.out / "models" if args.save_models else None
    for i, cfg in enumerate(todo, 1):
        train_env, eval_env = envs[cfg["dirty_cost"]]
        rec = run_one(cfg, train_env, eval_env, model_dir)
        done[run_key(cfg)] = rec
        with runs_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        r = rec["result"]
        print(f"[{i}/{len(todo)}] cost={cfg['dirty_cost']} g={cfg['gamma']} a={cfg['alpha']} "
              f"ep={cfg['episodes']} dec={cfg['epsilon_decay']} seed={cfg['seed']}: "
              f"total {r['total']:.0f}  switches {r['switches']:.1f}  {r['seconds']:.0f}s", flush=True)

    for dc in args.dirty_costs:
        records = [done[run_key(c)] for c in cfgs if c["dirty_cost"] == dc]
        report(dc, baselines[dc], records, args, rows_out, args.per_trace)

    csv_path = args.out / f"summary_{args.split}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nsummary written to {csv_path}; raw runs in {runs_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())