"""Notebook support code for project.ipynb (new wrappers only; the SPARC code is in src/).

Nothing here re-implements the simulator, environment, agents or reward. It only
  * puts src/ on sys.path,
  * loads the shipped traces / checkpoints with the repository's own loaders,
  * steps the repository's CacheEnv with a greedy agent while keeping per-window records
    (agents.train_loop.run_episode does the same loop but keeps only episode totals), and
  * holds the plotting palette and a few figure helpers.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from agents.dqn import DQNAgent  # noqa: E402
from agents.tabular import TabularQAgent  # noqa: E402
from environment.gym_env import ACTIONS, CacheEnv  # noqa: E402
from simulator.cache import CostModel  # noqa: E402
from tune_tabular import Fixed, RandomPolicy  # noqa: E402  (the repo's baseline policies)

POLICY_NAMES = ["+".join(a) for a in ACTIONS]
TABULAR, DQN, RANDOM = "tabular Q", "DQN", "random"

# --- palette (dataviz skill, categorical slots 1-6 in fixed order; light surface) --------------
POLICY_COLORS = dict(zip(POLICY_NAMES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
AGENT_COLORS = {TABULAR: "#257de0", DQN: "#6a4ce2"}
GREY, LIGHT_GREY, INK, INK2 = "#9c9c9c", "#cfcfcf", "#191919", "#666666"


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.labelsize": 9,
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
    })


def bar_color(name):
    return AGENT_COLORS.get(name, LIGHT_GREY if name == RANDOM else GREY)


# --- loading -------------------------------------------------------------------------------------
def load_frames(names):
    """Shipped test traces (gzip CSV: request_id, op, key, size, phase) as DataFrames."""
    return {n: pd.read_csv(ROOT / "data" / "test" / f"{n}.csv.gz") for n in names}


def load_settings():
    """Training settings of each checkpoint, read from the checkpoints / their history files."""
    tab_hist = json.loads((ROOT / "models" / "tabular_q_history.json").read_text())["settings"]
    dqn_meta = dict(DQNAgent.load(ROOT / "models" / "dqn_best.pt").meta)       # env settings stored in the checkpoint
    dqn_hist = json.loads((ROOT / "results" / "dqn_history.json").read_text())["settings"]
    for k in ("agent", "episodes"):                                              # agent hyper-parameters: from its training history
        dqn_meta.setdefault(k, dqn_hist[k])
    for k in ("window", "capacity", "cost_model"):
        assert dqn_meta[k] == dqn_hist[k], f"DQN checkpoint and history disagree on {k}"
    return {TABULAR: tab_hist, DQN: dqn_meta}


def make_env(frames, settings):
    """A CacheEnv over the given traces with an agent's own training settings."""
    cm = settings["cost_model"]
    return CacheEnv(list(frames.values()), capacity=settings["capacity"], window=settings["window"],
                    cost_model=CostModel(**cm), initial_action=0)


# --- one evaluation run with per-window records -----------------------------------------------
def rollout(env, policy, trace_index):
    """Play one full trace greedily (no learning) and return one row per decision window.
    Same loop as agents.train_loop.run_episode(learn=False); the final end-of-trace flush is
    charged to the last window by the environment itself."""
    obs, _ = env.reset(options={"trace_index": trace_index})
    rows, done = [], False
    while not done:
        action = policy.select_action(obs, greedy=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        s = info["stats"]
        rows.append({
            "window": info["window_index"], "end": info["requests_done"],
            "start": info["requests_done"] - s["requests"],
            "action": int(action), "policy": "+".join(info["policy"]), "phase": info["phase"],
            "reward": reward, "requests": s["requests"], "hits": s["hits"],
            "latency": s["estimated_io_latency"],
            "dirty_penalty": env.cost_model.dirty_penalty(s["dirty_block_requests"]),
            "evictions": s["evictions"], "backing_reads": s["backing_store_reads"],
            "backing_writes": s["backing_store_writes"], "switches": s["switches"],
        })
    df = pd.DataFrame(rows)
    df["cost"] = df["latency"] + df["dirty_penalty"]
    return df


def summarize(df):
    n = df["requests"].sum()
    return {"hit_rate": df["hits"].sum() / n, "avg_latency": df["latency"].sum() / n,
            "total_latency": df["latency"].sum(), "total_cost": df["cost"].sum(),
            "backing_reads": int(df["backing_reads"].sum()), "backing_writes": int(df["backing_writes"].sum()),
            "evictions": int(df["evictions"].sum()), "switches": int(df["switches"].sum())}


def evaluate_agent(agent_name, agent, settings, frames, seed=0, reuse=None):
    """Agent + six fixed pairs + random on the same traces, one fresh env state per run.
    Returns {(trace, policy): per-window DataFrame}. If `reuse` (the result of an earlier call
    under identical settings) is given, its fixed / random rollouts are copied, not recomputed."""
    env = make_env(frames, settings)
    out = {}
    for i, trace in enumerate(frames):
        policies = {}
        if reuse is None:
            policies = {name: Fixed(k) for k, name in enumerate(POLICY_NAMES)}
            policies[RANDOM] = RandomPolicy(len(ACTIONS), seed=seed)
        else:
            out.update({k: v for k, v in reuse.items() if k[0] == trace and k[1] != agent_name and k[1] not in AGENT_COLORS})
        policies[agent_name] = agent
        for name, pol in policies.items():
            out[(trace, name)] = rollout(env, pol, i)
    env.close()
    return out


def table(runs, traces=None):
    rows = []
    for (trace, name), df in runs.items():
        if traces is None or trace in traces:
            rows.append({"trace": trace, "policy": name, **summarize(df)})
    return pd.DataFrame(rows)


def best_fixed(runs, trace, metric="total_cost"):
    vals = {n: summarize(runs[(trace, n)])[metric] for n in POLICY_NAMES}
    n = min(vals, key=vals.get)
    return n, vals[n]


# --- shared figure helpers ---------------------------------------------------------------------
def phase_spans(phases):
    """[(start_index, end_index, label)] for consecutive runs of the same phase label."""
    phases = np.asarray(phases)
    cut = np.flatnonzero(phases[1:] != phases[:-1]) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(phases)]
    return [(int(a), int(b), str(phases[a])) for a, b in zip(starts, ends)]


def shade_phases(ax, spans, labels=False):
    shades = ["#f4f4f4", "#ffffff"]
    for k, (a, b, lab) in enumerate(spans):
        ax.axvspan(a, b, color=shades[k % 2], zorder=0, lw=0)
        if k:
            ax.axvline(a, color="#b5b5b5", lw=0.8, ls="--", zorder=1)
        if labels:
            ax.text((a + b) / 2, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7, color=INK2)


def _roll(df, span=5000):
    """Hit rate and cost per request over a trailing span of ~`span` requests (whole windows)."""
    w = max(1, round(span / df["requests"].iloc[0]))
    r = df[["hits", "cost", "requests"]].rolling(w, min_periods=1).sum()
    x = df["end"] - df["requests"] / 2
    return x, r["hits"] / r["requests"], r["cost"] / r["requests"]


def timeline_figure(runs, trace, spans, fixed_name, title=None, hit_cost=True):
    """Policy timeline, rolling hit rate, rolling cost/request, cumulative cost vs the best fixed
    pair and cumulative switches, all on one request axis. `runs` = {agent: {(trace, policy): df}}
    (both agents are evaluated under the same settings); `fixed_name` = {agent: best fixed pair}."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    agents = list(runs)
    n_rows = 5 if hit_cost else 3
    ratios = [len(agents) * 0.55 + 0.4] + [1.0] * (n_rows - 1)
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, 2.2 * n_rows + 1), sharex=True,
                             gridspec_kw={"height_ratios": ratios})
    # 1. policy timeline: one strip per agent
    ax = axes[0]
    for k, a in enumerate(agents):
        df = runs[a][(trace, a)]
        for _, r in df.iterrows():
            ax.broken_barh([(r["start"], r["requests"])], (k, 0.8), facecolors=POLICY_COLORS[r["policy"]],
                           edgecolor="white", linewidth=0.4)
    ax.set_yticks([k + 0.4 for k in range(len(agents))], agents)
    ax.set_ylim(-0.1, len(agents) + 0.0)
    ax.grid(False)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in POLICY_COLORS.items()], ncol=6, title="policy chosen per decision window",
              title_fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.3), fontsize=7.5)
    shade_phases(ax, spans, labels=True)
    i = 1
    if hit_cost:
        for key_i, (ylab) in enumerate(("hit rate (trailing ~5000 requests)", "cost per request (trailing ~5000)")):
            ax = axes[i]; i += 1
            for a in agents:
                x, h, c = _roll(runs[a][(trace, a)])
                ax.plot(x, h if key_i == 0 else c, color=AGENT_COLORS[a], lw=1.6, label=a)
            f = list(runs.values())[-1][(trace, fixed_name[agents[-1]])]
            x, h, c = _roll(f)
            ax.plot(x, h if key_i == 0 else c, color=GREY, lw=1.4, ls="--", label=f"best fixed: {fixed_name[agents[-1]]}")
            ax.set_ylabel(ylab, fontsize=8); ax.legend(loc="best", ncol=3)
            shade_phases(ax, spans)
    ax = axes[i]; i += 1
    for a in agents:
        ag, fx = runs[a][(trace, a)], runs[a][(trace, fixed_name[a])]
        ax.plot(ag["end"], ag["cost"].cumsum() - fx["cost"].cumsum(), color=AGENT_COLORS[a], lw=1.6,
                label=f"{a} - best fixed ({fixed_name[a]})")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("cumulative cost vs best fixed\n(below 0 = agent ahead)", fontsize=8); ax.legend(loc="best")
    shade_phases(ax, spans)
    ax = axes[i]
    for a in agents:
        ag = runs[a][(trace, a)]
        ax.step(ag["end"], ag["switches"].cumsum(), where="post", color=AGENT_COLORS[a], lw=1.6, label=a)
    ax.set_ylabel("cumulative policy\nswitches", fontsize=8); ax.set_xlabel("request index"); ax.legend(loc="upper left")
    shade_phases(ax, spans)
    if title:
        fig.suptitle(title, y=0.995, fontsize=11)
    fig.tight_layout()
    return fig


def fmt(df, formats, mark=None):
    """Format selected columns of a DataFrame as strings for display (no jinja2/Styler needed).
    `mark` prefixes that index label with an arrow."""
    out = df.copy()
    for col, f in formats.items():
        if col in out.columns:
            out[col] = [f.format(v) if pd.notna(v) else "" for v in out[col]]
    if mark is not None:
        out.index = [f"▶ {i}" if i == mark else i for i in out.index]
    return out
