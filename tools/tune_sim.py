#!/usr/bin/env python3
"""Run the online gain tuning in the SIMULATOR (the same procedure ros/tune_node.py runs on the robot).

    python3 tools/tune_sim.py                       # tune with the config.yaml simulator settings
    python3 tools/tune_sim.py --delay-steps 6 --noise-scale 3 --w-bias 0.05    # a harder robot than the one assumed
    python3 tools/tune_sim.py --max-evals 8 --out outputs/quick.yaml

Like on the robot, every shape starts where the previous one ended (shifted there, not rotated), the noise changes
from run to run, and the tuner only sees the costs, never the simulator settings.
Result: printed, and saved as a yaml file with the line to paste into config.yaml.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from common.config import load_config
from common.paths import make_path, translate_path
from common.runner import run
from common.tuning import GainTuner, config_snippet, get_gains, save_result, trial_cost, trial_metrics, with_gains
from controllers.pid import PIDPathTracker


def evaluate(cfg, gains, shapes, state, v_ref=None):
    """Drive every shape once with `gains`. Returns (cost, per-shape info). A failed shape ends the evaluation."""
    t = cfg["tuning"]
    infos, costs = [], []
    for name, base in shapes.items():
        path = translate_path(base, state["pose"][:2])
        c = with_gains(cfg, gains, v_ref)
        c["noise"]["seed"] = state["seed"]                           # new noise every run, like a real sensor
        state["seed"] += 1
        c["sim"]["max_time"] = 3.0 * path.length / c["controllers"]["pid"]["v_ref"] + 10.0
        log = run(PIDPathTracker(c), path, c, start_pose=list(state["pose"]))
        state["pose"] = [log["x"][-1], log["y"][-1], log["th"][-1]]
        m = trial_metrics(log["t"], log["cte"], log["w_cmd"], t["skip_s"])
        if not log["reached"] or m["max_cte_m"] > t["abort_cte"]:
            infos.append(f"{name}: FAILED")
            return t["fail_cost"], infos
        costs.append(trial_cost(m, t["weights"]))
        infos.append(f"{name}: rmse {100 * m['rmse_m']:.1f} cm, effort {m['effort']:.1f}")
    return float(np.mean(costs)), infos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delay-steps", type=int, help="command latency of the simulated robot (control steps)")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="multiply the pose noise of config.yaml")
    ap.add_argument("--w-bias", type=float, help="constant yaw drift of the simulated robot (rad/s)")
    ap.add_argument("--v-ref", type=float, help="cruise speed for the tuning (default: config.yaml)")
    ap.add_argument("--max-evals", type=int, help="override tuning.max_evals")
    ap.add_argument("--start", help="starting gains, e.g. kp=4,ki=0,kd=0.3 (default: config.yaml)")
    ap.add_argument("--out", default="outputs/tuning_sim_result.yaml")
    a = ap.parse_args()

    cfg = load_config()
    if a.delay_steps is not None:
        cfg["robot"]["cmd_delay_steps"] = a.delay_steps
    if a.w_bias is not None:
        cfg["robot"]["w_bias"] = a.w_bias
    cfg["noise"]["pos_std"] *= a.noise_scale
    cfg["noise"]["yaw_std"] *= a.noise_scale
    t = cfg["tuning"]
    start = get_gains(cfg)
    if a.start:
        start.update({k: float(v) for k, v in (kv.split("=") for kv in a.start.split(","))})
    radius = cfg["smoothing"]["corner_radius"]
    shapes = {n: make_path(spec, corner_radius=radius) for n, spec in t["paths"].items()}
    tuner = GainTuner(start, t["bounds"], t["tune"], t["step"], t["min_step"], t["min_improve"], a.max_evals or t["max_evals"])

    print(f"tuning {t['tune']} from {config_snippet(start)}")
    print(f"shapes: {', '.join(f'{n} ({p.length:.1f} m)' for n, p in shapes.items())}, corner radius {radius} m")
    print(f"simulated robot: delay {cfg['robot']['cmd_delay_steps']} steps, noise x{a.noise_scale}, yaw drift {cfg['robot']['w_bias']} rad/s\n")
    state = {"pose": [0.0, 0.0, 0.0], "seed": 1000}
    n = 0
    while (g := tuner.ask()) is not None:
        cost, infos = evaluate(cfg, g, shapes, state, a.v_ref)
        tuner.tell(cost)
        n += 1
        print(f"{n:3d}  kp={g['kp']:.3f} ki={g['ki']:.3f} kd={g['kd']:.3f}  cost {cost:7.2f}   ({'; '.join(infos)})")
    r = tuner.result
    print(f"\nresult ({r['reason']}):")
    print(f"  start  {config_snippet(r['start_gains'])}   cost {r['baseline_cost']}")
    print(f"  tuned  {config_snippet(r['gains'])}   cost {r['tuned_cost']}")
    f = save_result(r, tuner.history, a.out, extra={"mode": "simulator"})
    print(f"saved to {f}")


if __name__ == "__main__":
    main()
