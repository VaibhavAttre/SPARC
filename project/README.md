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
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute project.ipynb --output project.ipynb   # or: jupyter lab project.ipynb -> Run All
```
* **Linux / WSL / macOS only** — the simulator needs `libcachesim`, which has no native Windows build.
* CPU only, no GPU, no network access needed. Start the kernel with `project/` as working directory (the notebook also copes with being opened one level up).
* **Expected runtime: ≈ 35 s** (measured 33–36 s end to end, including imports; budget 60 s). It scales with CPU speed.
* `project.html` is the same notebook already executed (all tables and figures included) for reading without running anything.
* Everything the notebook reads lives inside `project/`. Sizes: `data/` 3.0 MB (limit 5 MB), whole folder ≈ 6.7 MB.

## Provenance of results
* **[LIVE]** numbers/figures are recomputed when the notebook runs (§6 live evaluation on 5 test traces, §8 and §10 timelines).
* **[SAVED]** numbers/figures come from earlier runs stored in `results/` (full 14-trace test evaluation, training histories, tuning sweeps).
* The two agents were trained with **different settings** (tabular: window 2000, switch cost 500; DQN: window 1000, switch cost 0; both capacity 250, dirty cost 0.15), so each is evaluated under its own settings, read from its checkpoint/history.
* `results/eval_tabular_native/` and `results/eval_dqn_native/` were produced for this submission by running the unchanged `scripts/evaluate_checkpoint.py` once per agent with that agent's settings
  (`--agent models/tabular_q.npz --window 2000 --switch-cost 500 --dirty-cost 0.15` and `--dqn results/dqn/dqn_best.pt`); logs are `eval_*_native.log`.
  `results/eval_as_run_by_script_dqn_settings/` is an earlier run that scored the tabular model under the DQN's settings — kept for reference, not used by the notebook.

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
| `models/dqn_best.pt` | pretrained DQN, best-validation checkpoint (episode 450) |
| `data/manifest.json` | manifest of the shipped test traces (capacity, seeds, generator overrides) |
| `data/test/*.csv.gz` | the 14 held-out test traces (2 each of zipf, temporal, scan, hot_shift, write_ramp, write_dispersion, mixed); `timestamp` column dropped, gzipped |
| `results/dqn_history.json` | DQN training history (per-episode and validation metrics, settings) |
| `results/eval_tabular_native/` | `aggregate.csv`, `per_trace.csv`, `per_trace_best_fixed.csv` and PNGs: full test evaluation of the tabular agent + 6 fixed + random |
| `results/eval_dqn_native/` | same for the DQN |
| `results/eval_tabular_native.log`, `results/eval_dqn_native.log` | console output of those two evaluation runs |
| `results/eval_as_run_by_script_dqn_settings/` | earlier combined evaluation (tabular scored under the DQN's settings); reference only |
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
