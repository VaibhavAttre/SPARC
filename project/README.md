# SPARC — Smart Policy Adaptation for Replacement Caches (UCI CS 175)

SPARC is a trace-driven cache simulator in which a reinforcement-learning agent chooses, once per
decision window of K requests, one of six (replacement, write) policy pairs — {LRU, FIFO, LFU} × {write-through, write-back} —
using only window statistics (hit rate, write fraction, locality, dirty ratio, unique-key ratio) and the pair currently in force.
Two agents are provided: a tabular Q-learner and a DQN (11→64→64→6). `project.ipynb` demonstrates the **pretrained** agents
(no training, no tuning is run) on held-out test traces, next to the six fixed policies and a random policy.

## Run it
```bash
cd project
python -m venv .venv && source .venv/bin/activate      # Linux / WSL / macOS, Python >= 3.10
pip install -r requirements.txt      # optional: the notebook's first cell installs any missing package itself
jupyter nbconvert --to notebook --execute project.ipynb --output project.ipynb   # or: jupyter lab project.ipynb -> Run All
```
* **Linux / WSL / macOS only** — the simulator needs `libcachesim`, which has no native Windows build.
* CPU only, no GPU, no network access needed. Start the kernel with `project/` as working directory (the notebook also copes with being opened one level up).
* **Expected runtime: ≈ 35 s** (measured 35–39 s end to end on a loaded machine, ≈ 25 s on an idle one; budget 60 s). It scales with CPU speed.
* `project.html` is the same notebook already executed (all tables and figures included) for reading without running anything.
* Everything the notebook reads lives inside `project/`. Sizes: `data/` 3.1 MB (limit 5 MB), whole folder ≈ 14 MB.

## Provenance of results
* **[LIVE]** numbers/figures are recomputed when the notebook runs (§6 live evaluation on 4 test traces, §8 and §10 timelines).
* **[SAVED]** numbers/figures come from earlier runs stored in `results/` (full 14-trace test evaluation, training histories, tuning sweeps).
* **One shared environment.** Both agents are trained and evaluated with window K = 2000, switch cost 500, dirty cost 0.15, capacity 250 (the tabular agent's original settings). The DQN was **retrained for this** (same DQN hyper-parameters, 3 seeds, 500 episodes; `scripts/run_dqn.py --window 2000 --switch-cost 500 --dirty-cost 0.15 --seed {0,1,2}`), and the tabular agent was retrained with two more seeds (`agents/run_tabular.py`, same config as the shipped seed 0, 1000 episodes). An earlier DQN trained at K = 1000 / switch cost 0 was not comparable with the tabular agent; it and its evaluations are kept in `results/superseded_dqn_window1000_switch0/` for reference only.
* Shipped checkpoints: `models/tabular_q.npz` (original seed 0) and `models/dqn_best.pt` (= `models/seeds/dqn_s2.pt`, the DQN seed with the lowest validation cost; selected on validation traces, not test). All six seeds are evaluated in `results/matched/`.
* `results/matched/eval_*` were produced with the unchanged `scripts/evaluate_checkpoint.py` (`--window 2000 --switch-cost 500 --dirty-cost 0.15`); `train_*.log` are the retraining logs. Training was not re-run by the notebook.

## Files
| File | Description |
|---|---|
| `README.md` | this file |
| `requirements.txt` | Python dependencies |
| `project.ipynb` | the submission notebook (executed, outputs included) |
| `project.html` | the executed notebook exported to HTML |
| `nb_helpers.py` | new notebook wrapper code: path setup, per-window roll-out helper around the repo's `CacheEnv`, plot helpers (no re-implementation of simulator/agents) |
| `models/tabular_q.npz` | pretrained tabular Q-table (648×6) |
| `models/tabular_q_history.json` | training history/settings of the tabular agent (window, costs, hyper-parameters) |
| `models/dqn_best.pt` | pretrained DQN (seed 2), best-validation checkpoint (episode 300) |
| `models/seeds/` | the other seeds: `dqn_s0.pt`, `dqn_s1.pt`, `dqn_s2.pt`, `tabular_q_s1.npz`, `tabular_q_s2.npz` and their training histories |
| `data/manifest.json` | manifest of the shipped test traces (capacity, seeds, generator overrides) |
| `data/test/*.csv.gz` | the 14 held-out test traces (2 each of zipf, temporal, scan, hot_shift, write_ramp, write_dispersion, mixed); `timestamp` column dropped, gzipped |
| `results/dqn_history.json` | training history of the shipped DQN (seed 2) |
| `results/matched/eval_tab_s{0,1,2}/`, `eval_dqn_s{0,1,2}/` | `aggregate.csv`, `per_trace.csv`, `per_trace_best_fixed.csv` and PNGs: full 14-trace test evaluation of each seed + 6 fixed + random, all in the shared environment (`tab_s0` and `dqn_s2` are the shipped checkpoints) |
| `results/matched/*.log` | logs of the evaluation and retraining runs |
| `results/superseded_dqn_window1000_switch0/` | the earlier DQN (K = 1000, switch cost 0), its history and evaluations; reference only, not used by the notebook |
| `results/sweep/` | tabular hyper-parameter / seed sweeps on the validation split (`runs*.jsonl`, `summary_val*.csv`, `compare.csv`, `gamma_dirty_cost_sweep.jsonl`) |
| `results/teammate_tabular_val_runs.txt` | teammate's notes of early tabular validation runs (not used by the notebook) |
| `src/simulator/cache.py` | cache simulator: switchable LRU/FIFO/LFU + WT/WB on libCacheSim, cost model |
| `src/environment/gym_env.py` | Gymnasium environment `CacheEnv` (windowed decisions, observation, reward) |
| `src/agents/tabular.py` | tabular Q-learning agent |
| `src/agents/dqn.py` | DQN agent and checkpoint loader |
| `src/agents/replay_buffer.py` | DQN replay buffer |
| `src/agents/train_loop.py` | episode / evaluation / training loop shared by agents and baselines |
| `src/agents/train_dqn_loop.py` | DQN training loop with validation-based best-checkpoint selection |
| `src/agents/run_tabular.py` | CLI to train the tabular agent |
| `src/scripts/run_dqn.py` | CLI to train the DQN |
| `src/scripts/evaluate_checkpoint.py` | CLI test-set evaluation of the agents vs fixed/random baselines |
| `src/scripts/tune_tabular.py` | tabular sweep script; also defines the `Fixed` and `RandomPolicy` baselines |
| `src/scripts/check_dqn.py` | prints the metadata of a DQN checkpoint |
| `src/workloads/generators.py`, `generate_splits.py` | synthetic trace generators and the train/val/test split builder |
| `src/evaluation/libcachesim_trace.py` | converts a trace to libCacheSim format (cross-check utility) |
| `src/visualization/` | interactive Pygame visualizer (`app.py`, `model.py`, `agent_driver.py`) — not launched by the notebook |
| `src/tests/` | the repository's pytest suite (copied for completeness) |

The files in `src/` are unmodified copies of the project repository. Training scripts expect the full train/validation data (`data/train`, `data/val`), which is not included (size); the notebook never trains.
