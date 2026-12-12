# SPARC — Smart Policy Adaptation for Replacement Caches (UCI CS 175)

A trace-driven cache simulator where an RL agent picks, once per decision window of K requests, one of six (replacement, write) policy pairs ({LRU, FIFO, LFU} × {write-through, write-back}) from window statistics. Two agents: tabular Q-learning and a DQN (11→64→64→6). `project.ipynb` evaluates the **pretrained** agents (no training) on held-out traces against the six fixed policies and a random policy.

## Run it
```bash
cd project
python -m venv .venv && source .venv/bin/activate   # Linux / WSL / macOS, Python >= 3.10
pip install -r requirements.txt                     # optional: the notebook's first cell installs missing packages itself
jupyter nbconvert --to notebook --execute project.ipynb --output project.ipynb   # or open in jupyter lab -> Run All
```
* Linux / WSL / macOS only (`libcachesim` has no Windows build). CPU only, no network needed.
* Runtime ≈ 35 s (25–50 s depending on machine load; budget 60 s). `project.html` is the already-executed notebook.
* Everything the notebook reads is inside `project/` (≈ 14 MB, `data/` 3.1 MB).

## Provenance
* **[LIVE]** numbers are recomputed when the notebook runs (§6 on 4 test traces, §8/§10 timelines). **[SAVED]** numbers come from `results/` (full 14-trace evaluation, training histories, sweeps).
* **Shared environment:** both agents use window K = 2000, switch cost 500, dirty cost 0.15, capacity 250. The DQN was retrained for this (same hyper-parameters, seeds 0–2, 500 episodes); the tabular agent got two extra seeds (1000 episodes). The earlier DQN (K = 1000, switch cost 0) was not comparable and is kept only in `results/superseded_dqn_window1000_switch0/`.
* Shipped models: `models/tabular_q.npz` (tabular seed 0) and `models/dqn_best.pt` (DQN seed 2, lowest validation cost, chosen on validation not test).
* `results/matched/` was produced with the unchanged `src/scripts/evaluate_checkpoint.py`.

## Files
| Path | Description |
|---|---|
| `project.ipynb` / `project.html` | the notebook (executed) and its HTML export |
| `nb_helpers.py` | new wrapper code only: paths, per-window roll-out around `CacheEnv`, plot helpers |
| `requirements.txt` | dependencies |
| `models/tabular_q.npz`, `tabular_q_history.json` | shipped tabular Q-table (648×6) and its settings |
| `models/dqn_best.pt` | shipped DQN (seed 2, best-validation episode 300) |
| `models/seeds/` | other seeds (`dqn_s0..2.pt`, `tabular_q_s1..2.npz`) + histories |
| `data/manifest.json`, `data/test/*.csv.gz` | 14 held-out test traces (2 each: zipf, temporal, scan, hot_shift, write_ramp, write_dispersion, mixed) |
| `results/dqn_history.json` | training history of the shipped DQN |
| `results/matched/eval_{tab,dqn}_s{0,1,2}/` | per-seed 14-trace evaluation: `aggregate.csv`, `per_trace.csv`, `per_trace_best_fixed.csv` and the three PNGs (`aggregate_latency.png`, `hit_rate_and_writes.png`, `per_trace_improvement.png`) |
| `results/matched/*.log` | evaluation and retraining logs |
| `results/superseded_dqn_window1000_switch0/` | old non-comparable DQN + evaluations (reference only) |
| `results/sweep/` | tabular hyper-parameter / seed sweeps on validation traces |
| `results/teammate_tabular_val_runs.txt` | early tabular validation notes (unused) |

### `src/` (unmodified copies of the repo)
| Path | Description |
|---|---|
| `simulator/cache.py` | switchable LRU/FIFO/LFU + WT/WB cache on libCacheSim, cost model |
| `environment/gym_env.py` | Gymnasium `CacheEnv` (windowed decisions, observation, reward) |
| `agents/tabular.py`, `run_tabular.py` | tabular agent and its training CLI |
| `agents/dqn.py`, `replay_buffer.py` | DQN agent / checkpoint loader and replay buffer |
| `agents/train_loop.py`, `train_dqn_loop.py` | shared episode loop; DQN loop with validation checkpointing |
| `scripts/run_dqn.py` | DQN training CLI |
| `scripts/evaluate_checkpoint.py` | test-set evaluation vs fixed/random baselines; writes the CSVs and PNGs above |
| `scripts/tune_tabular.py` | tabular sweeps; defines `Fixed` and `RandomPolicy` baselines |
| `scripts/check_dqn.py` | prints a DQN checkpoint's metadata |
| `workloads/generators.py`, `generate_splits.py` | synthetic trace generators and train/val/test split builder |
| `evaluation/libcachesim_trace.py` | trace → libCacheSim format converter (cross-check) |
| `visualization/app.py` | interactive Pygame visualizer (window, drawing, controls) |
| `visualization/model.py` | simulation state/stepping model behind the visualizer |
| `visualization/agent_driver.py` | loads a trained agent and drives the visualizer with its decisions |
| `visualization/__main__.py`, `__init__.py` | `python -m visualization` entry point |
| `tests/` | the repo's pytest suite (cache, dqn, environment, generator, tabular, visualization) |

The visualizer is **not** launched by the notebook (no Pygame); the notebook's timeline figures (§8, §10) replace it. Training scripts need the full train/val data, which is not shipped; the notebook never trains.
