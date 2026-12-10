"""Evaluate a saved tabular Q checkpoint on the held-out test traces against the six
fixed policy pairs and the random policy, then write tables and plots.

Reuses CacheEnv, train_loop.evaluate, TabularQAgent.load and the Fixed / RandomPolicy
baselines from scripts/tune_tabular.py; nothing is retrained.

Usage (from the repo root, in WSL / Linux):
    python scripts/evaluate_checkpoint.py --agent models/tabular_q.npz --dirty-cost 0.15

Window, switch cost and dirty cost must equal the training run's. They are read from
<agent>_history.json (written by agents/run_tabular.py) when it sits next to the .npz.
Without it the .npz does not record them, so pass them explicitly. Explicit flags win.
The dirty cost changes only "total cost" (latency + dirty penalty), never latency.

Add --dqn <checkpoint.pt> to include a DQN agent in the same comparison (same traces, capacity,
window, cost model and metrics). A DQN checkpoint carries its own environment settings; they
are used unless a flag overrides them (then a warning is printed), and a checkpoint whose
action mapping or feature order differs from the environment is rejected. Results then go to
results/dqn_eval by default, so the tabular-only results are not overwritten.

Outputs in --out (default results/test_eval): per_trace.csv, aggregate.csv, and
aggregate_latency.png, per_trace_improvement.png, hit_rate_and_writes.png.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.tabular import TabularQAgent  # noqa: E402
from agents.train_loop import evaluate  # noqa: E402
from environment.gym_env import ACTIONS, CacheEnv  # noqa: E402
from simulator.cache import CostModel  # noqa: E402
from tune_tabular import Fixed, RandomPolicy  # noqa: E402

AGENT = "tabular Q"
DQN = "DQN"


def policy_name(i: int) -> str:
    return "+".join(ACTIONS[i])


def metrics(r: dict) -> dict:
    return {"hit_rate": r["hit_rate"], "avg_latency": r["latency"] / r["requests"],
            "total_cost": r["latency_plus_penalty"], "backing_writes": r["backing_writes"],
            "switches": r["switches"]}


def run_all(env, learned: dict, seed: int) -> dict:
    """{policy name: [per-trace metrics dict, in env.trace_names order]}
    `learned` maps a display name to a trained agent (evaluated greedily, no learning)."""
    policies = {policy_name(i): Fixed(i) for i in range(len(ACTIONS))}
    policies["random"] = RandomPolicy(len(ACTIONS), seed=seed)
    policies.update(learned)
    return {name: [metrics(t) for t in evaluate(env, p)["per_trace"]]
            for name, p in policies.items()}


def aggregate(results: dict, traces: list) -> list:
    """One row per policy: mean over traces, plus latency improvement vs the best static
    pair (lowest mean total cost among the six fixed pairs; positive = lower latency)."""
    def mean(name, key): return float(np.mean([t[key] for t in results[name]]))
    static = [policy_name(i) for i in range(len(ACTIONS))]
    best = min(static, key=lambda n: mean(n, "total_cost"))
    best_lat = np.array([t["avg_latency"] for t in results[best]])
    rows = []
    for name, per in results.items():
        lat = np.array([t["avg_latency"] for t in per])
        rows.append({"policy": name, **{k: mean(name, k) for k in
                     ("hit_rate", "avg_latency", "total_cost", "backing_writes", "switches")},
                     "latency_improvement_pct": 100 * (1 - mean(name, "avg_latency") / best_lat.mean()),
                     "traces_beating_best_static": f"{int(np.sum(lat < best_lat))}/{len(traces)}",
                     "best_static": best})
    return sorted(rows, key=lambda r: r["total_cost"])


def per_trace_rows(results: dict, traces: list, best: str) -> list:
    rows = []
    for j, trace in enumerate(traces):
        best_lat = results[best][j]["avg_latency"]
        for name, per in results.items():
            m = per[j]
            rows.append({"trace": trace, "policy": name, **m,
                         "latency_improvement_pct": 100 * (1 - m["avg_latency"] / best_lat)})
    return rows


def write_csv(path: Path, rows: list) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def print_table(rows: list, cols: list) -> None:
    print("  ".join(f"{c:>{max(len(c), 10)}}" if i else f"{c:<14}" for i, c in enumerate(cols)))
    for r in rows:
        print("  ".join((f"{r[c]:>{max(len(c), 10)}.3f}" if isinstance(r[c], float) else
                         f"{str(r[c]):>{max(len(c), 10)}}") if i else f"{r[c]:<14}"
                         for i, c in enumerate(cols)))


def names_all(agg: list) -> list:
    return [r["policy"] for r in agg]


def plots(out: Path, agg: list, per_rows: list, traces: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grey, accent, rand = "#9aa0a6", "#1a73e8", "#d9a441"
    dqn_color = "#7b1fa2"
    def color(n): return (accent if n == AGENT else dqn_color if n == DQN
                          else rand if n == "random" else grey)
    learned = [n for n in (AGENT, DQN) if n in names_all(agg)]
    best = agg[0]["best_static"]
    names = [r["policy"] for r in agg]

    # 1. aggregate average latency
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals = [r["avg_latency"] for r in agg]
    ax.bar(names, vals, color=[color(n) for n in names])
    for x, v in enumerate(vals):
        ax.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(min(vals) * 0.9, max(vals) * 1.03)
    ax.set_ylabel("average I/O latency per request (lower is better)")
    ax.set_title(f"Held-out test traces (n={len(traces)}), mean over traces; best static = {best}")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(out / "aggregate_latency.png", dpi=200); plt.close(fig)

    # 2. per-trace latency improvement of the agent over the best static pair
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / len(learned)
    for k, name in enumerate(learned):
        imp = {r["trace"]: r["latency_improvement_pct"] for r in per_rows if r["policy"] == name}
        ax.bar(np.arange(len(traces)) + k * width, [imp[t] for t in traces], width,
               label=name, color=color(name))
    ax.set_xticks(np.arange(len(traces)) + width * (len(learned) - 1) / 2, traces)
    ax.axhline(0, color="black", lw=0.8)
    ax.legend()
    ax.set_ylabel(f"latency improvement over {best} (%)")
    ax.set_title("learned agents vs best static policy, per trace (positive = agent better)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "per_trace_improvement.png", dpi=200); plt.close(fig)

    # 3. hit rate and backing-store writes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, label in ((axes[0], "hit_rate", "hit rate"),
                           (axes[1], "backing_writes", "backing-store writes per trace")):
        ax.bar(names, [r[key] for r in agg], color=[color(n) for n in names])
        ax.set_ylabel(label)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(out / "hit_rate_and_writes.png", dpi=200); plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", type=Path, default=Path("models/tabular_q.npz"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--dqn", type=Path, default=None, help="DQN checkpoint (.pt) to include")
    p.add_argument("--out", type=Path, default=None,
                   help="default results/test_eval, or results/dqn_eval with --dqn")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--switch-cost", type=float, default=None)
    p.add_argument("--dirty-cost", type=float, default=None)
    p.add_argument("--random-seed", type=int, default=0)
    args = p.parse_args(argv)

    from agents.dqn import DQNAgent, check_compatibility  # lazy: torch only needed for --dqn
    from run_dqn import obs_feature_names  # noqa: E402

    use_tabular = args.agent.exists()
    if not use_tabular and args.dqn is None:
        p.error(f"{args.agent} not found")
    hist = args.agent.with_name(args.agent.stem + "_history.json")
    dqn = DQNAgent.load(args.dqn) if args.dqn else None
    if dqn is not None:
        check_compatibility(dqn.meta, [list(a) for a in ACTIONS], obs_feature_names())
        saved = {"window": dqn.meta["window"], "cost_model": dqn.meta["cost_model"],
                 "capacity": dqn.meta["capacity"]}
        source = f"{args.dqn} (DQN checkpoint)"
        if use_tabular and hist.exists():
            t = json.loads(hist.read_text())["settings"]
            if (t["window"], t["cost_model"]) != (saved["window"], saved["cost_model"]):
                print(f"WARNING: tabular training settings differ from the DQN's "
                      f"({t['window']}, {t['cost_model']} vs {saved['window']}, {saved['cost_model']}); "
                      f"both are evaluated with the settings below.")
    else:
        saved = json.loads(hist.read_text())["settings"] if hist.exists() else {}
        source = str(hist)
    cm = saved.get("cost_model", {})
    window = args.window or saved.get("window", 1000)
    switch = args.switch_cost if args.switch_cost is not None else cm.get("switch_overhead_cost", 0.0)
    dirty = args.dirty_cost if args.dirty_cost is not None else cm.get("dirty_residency_cost", 0.0)
    if saved:
        print(f"training settings read from {source}")
        if dqn is not None and (window, switch, dirty) != (
                saved["window"], cm["switch_overhead_cost"], cm["dirty_residency_cost"]):
            print("WARNING: command-line flags override the DQN checkpoint's saved settings.")
    else:
        print(f"WARNING: {hist} not found; window/switch/dirty cost are NOT verified against training.")
    print(f"window={window}  switch-cost={switch}  dirty-cost={dirty}  initial policy=LRU+WT")

    cost = CostModel(switch_overhead_cost=switch, dirty_residency_cost=dirty)
    env = CacheEnv.from_manifest(args.data / "manifest.json", args.split, window=window,
                                 cost_model=cost, initial_action=0)
    if "capacity" in saved and saved["capacity"] != env.capacity:
        print(f"WARNING: training capacity {saved['capacity']} != manifest capacity {env.capacity}")
    print(f"capacity={env.capacity}  {args.split} traces={len(env.trace_names)}")
    learned = {}
    if use_tabular:
        learned[AGENT] = TabularQAgent.load(args.agent)
    if dqn is not None:
        learned[DQN] = dqn
    if args.out is None:
        args.out = Path("results/dqn_eval" if dqn is not None else "results/test_eval")

    results = run_all(env, learned, args.random_seed)
    traces = env.trace_names
    agg = aggregate(results, traces)
    per_rows = per_trace_rows(results, traces, agg[0]["best_static"])

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "aggregate.csv", agg)
    write_csv(args.out / "per_trace.csv", per_rows)

    cols = ["policy", "hit_rate", "avg_latency", "total_cost", "backing_writes", "switches",
            "latency_improvement_pct"]
    print(f"\nAGGREGATE (mean over {len(traces)} {args.split} traces); best static = {agg[0]['best_static']}; "
          f"improvement = latency vs best static, positive is better")
    print_table(agg, cols)
    for ag in (r for r in agg if r["policy"] in learned):
        print(f"{ag['policy']} beats the best static pair on {ag['traces_beating_best_static']} traces")
    for t in traces:
        print(f"\n{t}")
        print_table([r for r in per_rows if r["trace"] == t], cols[:1] + cols[1:])

    plots(args.out, agg, per_rows, traces)
    print(f"\nwrote tables and plots to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
