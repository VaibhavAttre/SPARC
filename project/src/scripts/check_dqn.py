"""Print what a DQN checkpoint contains and confirm the visualizer loads it as a DQN.

    python scripts/check_dqn.py results/dqn/dqn_best.pt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualization.agent_driver import AgentDriver, read_settings  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "results/dqn/dqn_best.pt"
s = read_settings(path)
print({k: s[k] for k in ("capacity", "window", "cost_model")})
d = AgentDriver(path, s["window"], s["capacity"])
print(type(d.agent).__name__, d.agent.hidden, "trained steps:", d.agent.steps)
