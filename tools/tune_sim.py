#!/usr/bin/env python3
"""Run the online gain tuning in the SIMULATOR (the same procedure ros/tune_node.py runs on the robot).

    python3 tools/tune_sim.py                       # tune with the config.yaml simulator settings
    python3 tools/tune_sim.py --delay-steps 6 --noise-scale 3 --w-bias 0.05    # a harder robot than the one assumed
    python3 tools/tune_sim.py --max-evals 8 --out outputs/quick.yaml
    python3 tools/tune_sim.py --tune kp,kd,lookahead --max-evals 40       # tune the lookahead too
    python3 tools/tune_sim.py --odo-turn-gain 1.047 --heading-scale 0.955 --score true     # the robot's turn flaw, corrected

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
from common.sim_eval import evaluate, tuning_shapes, with_plant
from common.tuning import GainTuner, config_snippet, get_params, save_result


def describe(details):
    return "; ".join(f"{d['name']}: FAILED" if d["failed"] else f"{d['name']}: rmse {100 * d['rmse_m']:.1f} cm, effort {d['effort']:.1f}"
                     for d in details)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delay-steps", type=int, help="command latency of the simulated robot (control steps)")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="multiply the pose noise of config.yaml")
    ap.add_argument("--w-bias", type=float, help="constant yaw drift of the simulated robot (rad/s)")
    ap.add_argument("--v-ref", type=float, help="cruise speed for the tuning (default: config.yaml)")
    ap.add_argument("--max-evals", type=int, help="override tuning.max_evals")
    ap.add_argument("--start", help="starting values, e.g. kp=4,ki=0,kd=0.3,lookahead=0.2 (default: config.yaml)")
    ap.add_argument("--tune", help="what to tune, e.g. kp,kd,lookahead (default: tuning.tune of config.yaml)")
    ap.add_argument("--odo-turn-gain", type=float, help="the simulated odometry turns this many times what the robot really turns (1.047 = the CC robot)")
    ap.add_argument("--heading-scale", type=float, default=1.0, help="correct the odometry's turns by this factor (0.955 for the CC robot)")
    ap.add_argument("--score", choices=("true", "belief"), default="true",
                    help="score the error of the real pose (what a LiDAR would show) or of the pose the controller saw (what the robot can measure)")
    ap.add_argument("--out", default="outputs/tuning_sim_result.yaml")
    a = ap.parse_args()

    cfg = with_plant(load_config(), noise_scale=a.noise_scale, cmd_delay_steps=a.delay_steps, w_bias=a.w_bias,
                     odo_turn_gain=a.odo_turn_gain)
    t = cfg["tuning"]
    names = a.tune.split(",") if a.tune else t["tune"]
    start = get_params(cfg, names)
    if a.start:
        start.update({k: float(v) for k, v in (kv.split("=") for kv in a.start.split(","))})
    shapes = tuning_shapes(cfg)
    tuner = GainTuner(start, t["bounds"], names, t["step"], t["min_step"], t["min_improve"], a.max_evals or t["max_evals"])

    print(f"tuning {names} from {config_snippet(start)}")
    print(f"shapes: {', '.join(f'{n} ({p.length:.1f} m)' for n, p in shapes.items())}, corner radius {cfg['smoothing']['corner_radius']} m")
    print(f"simulated robot: delay {cfg['robot']['cmd_delay_steps']} steps, noise x{a.noise_scale}, yaw drift {cfg['robot']['w_bias']} rad/s, "
          f"odometry turn gain {cfg['robot'].get('odo_turn_gain', 1.0):.3f}; heading correction {a.heading_scale}; scored on the {a.score} pose\n")
    state = {"pose": [0.0, 0.0, 0.0], "seed": 1000}
    n = 0
    while (g := tuner.ask()) is not None:
        cost, details = evaluate(cfg, g, shapes, state, a.v_ref, a.heading_scale, a.score)
        tuner.tell(cost)
        n += 1
        vals = "  ".join(f"{k}={v:.3f}" for k, v in g.items() if k in names or k in ("kp", "kd"))
        print(f"{n:3d}  {vals}  cost {cost:7.2f}   ({describe(details)})")
    r = tuner.result
    print(f"\nresult ({r['reason']}):")
    print(f"  start  {config_snippet(r['start_gains'])}   cost {r['baseline_cost']}")
    print(f"  tuned  {config_snippet(r['gains'])}   cost {r['tuned_cost']}")
    f = save_result(r, tuner.history, a.out, extra={"mode": "simulator"})
    print(f"saved to {f}")


if __name__ == "__main__":
    main()
