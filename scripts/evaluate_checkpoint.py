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

Learned agents are trained on total cost = latency + dirty penalty, so every improvement is
reported twice, for average latency and for total cost, each against its own best static pair
(they can differ). per_trace_best_fixed.csv names the best fixed pair of every trace.

Outputs in --out (default results/test_eval): per_trace.csv, aggregate.csv,
per_trace_best_fixed.csv, and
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


STATIC = [policy_name(i) for i in range(len(ACTIONS))]
# metric -> (per-trace key, column prefix). Agents are trained on cost = latency + dirty penalty,
# so both are reported; lower is better for both.
METRICS = {"latency": "avg_latency", "cost": "total_cost"}


def improvement(value: float, reference: float) -> float:
    """Percent reduction versus `reference` (positive = better, lower is better)."""
    return 100 * (1 - value / reference)


def aggregate(results: dict, traces: list) -> list:
    """One row per policy: mean over traces, and improvement over the best static pair,
    reported separately for latency and for total cost (latency + dirty penalty).
    Each metric has its own best static pair (lowest mean of that metric); they can differ.
    `wins_*` counts traces where the policy beats that pair; `vs_per_trace_best_*` is the mean
    over traces of the improvement over the best fixed pair of THAT trace (hindsight, harder)."""
    def col(name, key): return np.array([t[key] for t in results[name]])
    best = {m: min(STATIC, key=lambda n: col(n, k).mean()) for m, k in METRICS.items()}
    rows = []
    for name in results:
        row = {"policy": name, **{k: float(col(name, k).mean()) for k in
               ("hit_rate", "avg_latency", "total_cost", "backing_writes", "switches")}}
        for m, k in METRICS.items():
            ref = col(best[m], k)
            per_trace_best = np.min([col(n, k) for n in STATIC], axis=0)
            row[f"{m}_improvement_pct"] = improvement(col(name, k).mean(), ref.mean())
            row[f"wins_vs_best_static_{m}"] = f"{int(np.sum(col(name, k) < ref))}/{len(traces)}"
            row[f"vs_per_trace_best_{m}_pct"] = float(np.mean(
                [improvement(v, b) for v, b in zip(col(name, k), per_trace_best)]))
            row[f"best_static_{m}"] = best[m]
        rows.append(row)
    return sorted(rows, key=lambda r: r["total_cost"])


def per_trace_rows(results: dict, traces: list) -> list:
    """Per trace and policy: metrics plus improvement over THAT trace's best fixed pair,
    for latency and for cost, with the pair named."""
    rows = []
    for j, trace in enumerate(traces):
        best = {m: min(STATIC, key=lambda n: results[n][j][k]) for m, k in METRICS.items()}
        for name, per in results.items():
            row = {"trace": trace, "policy": name, **per[j]}
            for m, k in METRICS.items():
                row[f"{m}_improvement_pct"] = improvement(per[j][k], results[best[m]][j][k])
                row[f"best_fixed_{m}"] = best[m]
            rows.append(row)
    return rows


def best_fixed_summary(results: dict, traces: list, learned: list) -> list:
    """One row per trace and metric: the best fixed pair and each learned agent against it."""
    rows = []
    for j, trace in enumerate(traces):
        for m, k in METRICS.items():
            best = min(STATIC, key=lambda n: results[n][j][k])
            row = {"trace": trace, "metric": m, "best_fixed": best,
                   "best_fixed_value": results[best][j][k]}
            for name in learned:
                v = results[name][j][k]
                row[f"{name} value"] = v
                row[f"{name} vs best fixed %"] = improvement(v, row["best_fixed_value"])
            rows.append(row)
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
    names = [r["policy"] for r in agg]

    # 1. aggregate latency and total cost
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, key, label in ((axes[0], "avg_latency", "average I/O latency per request"),
                           (axes[1], "total_cost", "total cost per trace (latency + dirty penalty)")):
        vals = [r[key] for r in agg]
        ax.bar(names, vals, color=[color(n) for n in names])
        for x, v in enumerate(vals):
            ax.text(x, v, f"{v:.1f}" if key == "avg_latency" else f"{v:.3g}", ha="center",
                    va="bottom", fontsize=7)
        ax.set_ylim(min(vals) * 0.9, max(vals) * 1.03)
        ax.set_ylabel(label + " (lower is better)")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.suptitle(f"Held-out test traces (n={len(traces)}), mean over traces")
    fig.tight_layout(); fig.savefig(out / "aggregate_latency.png", dpi=200); plt.close(fig)

    # 2. per-trace improvement over each trace's best fixed pair, latency and cost
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    width = 0.8 / len(learned)
    for ax, m in zip(axes, METRICS):
        for k, name in enumerate(learned):
            imp = {r["trace"]: r[f"{m}_improvement_pct"] for r in per_rows if r["policy"] == name}
            ax.bar(np.arange(len(traces)) + k * width, [imp[t] for t in traces], width,
                   label=name, color=color(name))
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel(f"{m} vs best fixed pair of the trace (%)")
        ax.legend()
    axes[0].set_title("learned agents vs the best fixed pair per trace (positive = agent better)")
    axes[1].set_xticks(np.arange(len(traces)) + width * (len(learned) - 1) / 2, traces)
    plt.setp(axes[1].get_xticklabels(), rotation=45, ha="right", fontsize=8)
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
    per_rows = per_trace_rows(results, traces)
    summary = best_fixed_summary(results, traces, list(learned))

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "aggregate.csv", agg)
    write_csv(args.out / "per_trace.csv", per_rows)
    write_csv(args.out / "per_trace_best_fixed.csv", summary)

    cols = ["policy", "hit_rate", "avg_latency", "total_cost", "backing_writes", "switches",
            "latency_improvement_pct", "cost_improvement_pct"]
    print(f"\nAGGREGATE (mean over {len(traces)} {args.split} traces), sorted by total cost")
    print(f"best static by total cost   = {agg[0]['best_static_cost']}   (cost_improvement_pct reference)")
    print(f"best static by avg latency  = {agg[0]['best_static_latency']}   (latency_improvement_pct reference)")
    print("improvements are percent reductions vs that pair; positive = better")
    print_table(agg, cols)
    wcols = ["policy", "wins_vs_best_static_latency", "wins_vs_best_static_cost",
             "vs_per_trace_best_latency_pct", "vs_per_trace_best_cost_pct"]
    print("\nTRACE WINS vs the best static pair, and mean improvement vs each trace's own best fixed pair")
    print_table([r for r in agg if r["policy"] in learned], wcols)

    print("\nPER TRACE (improvements vs that trace's best fixed pair for the metric)")
    pcols = cols[:-2] + ["latency_improvement_pct", "cost_improvement_pct"]
    for t in traces:
        rows = [r for r in per_rows if r["trace"] == t]
        print(f"\n{t}   best fixed by cost: {rows[0]['best_fixed_cost']}   "
              f"by latency: {rows[0]['best_fixed_latency']}")
        print_table(rows, pcols)

    plots(args.out, agg, per_rows, traces)
    print(f"\nwrote tables and plots to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
