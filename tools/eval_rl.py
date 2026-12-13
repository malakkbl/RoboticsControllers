#!/usr/bin/env python3
"""Score a trained RL policy on the TEST maps (never used in training), level by level.

    python tools/eval_rl.py outputs/rl/<run>/model.zip            # 100 maps per level
    python tools/eval_rl.py outputs/rl/<run>/model.zip --maps 30 --planner   # also the planner + PID, for comparison

Prints a table and saves <run>/eval.png (the first 5 maps of every level).
"""
import argparse, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from stable_baselines3 import SAC

from controllers.rl.env import NavEnv
from controllers.rl.evaluate import evaluate
from controllers.rl.planner import PlannerPID
from controllers.rl.viz import plot_map

p = argparse.ArgumentParser()
p.add_argument("model", type=pathlib.Path)
p.add_argument("--maps", type=int, default=100)
p.add_argument("--planner", action="store_true", help="also score the planner + PID (knows the boxes)")
a = p.parse_args()

run = a.model.parent
rl_file = run / "config_rl.yaml"
rl = yaml.safe_load(rl_file.read_text()) if rl_file.exists() else None    # the settings it was trained with
model = SAC.load(a.model, device="cpu")
levels = range(len(NavEnv(rl=rl).rl["levels"]))

print(f"{a.maps} test maps per level")
print(f"{'level':>5s} {'policy':>8s} {'success':>8s} {'collision':>9s} {'timeout':>8s} {'time[s]':>8s} {'clearance[cm]':>14s}")
fig, axes = plt.subplots(len(levels), 5, figsize=(20, 4 * len(levels)), squeeze=False)
for level in levels:
    env = NavEnv(level=level, rl=rl)
    policies = {"RL": lambda obs: model.predict(obs, deterministic=True)[0]}
    if a.planner:
        policies["planner"] = PlannerPID(env)
    for name, policy in policies.items():
        r = evaluate(env, policy, range(a.maps))
        print(f"{level:5d} {name:>8s} {100 * r['success']:7.0f}% {100 * r['collision']:8.0f}% {100 * r['timeout']:7.0f}% "
              f"{r['time_s']:8.1f} {100 * r['min_clearance_m']:14.1f}")
        if name == "RL":
            for j, (info, _, trace) in enumerate(r["runs"][:5]):
                env.reset(options={"test_map": j})
                result = "ok" if info["is_success"] else "HIT" if info["collision"] else "timeout"
                plot_map(axes[level, j], env.map, trace, f"level {level}, map {j}: {result}")
fig.savefig(run / "eval.png", dpi=70, bbox_inches="tight")
print(f"\nclearance = median over maps of the smallest gap to an obstacle. Paths drawn in {run / 'eval.png'}")
