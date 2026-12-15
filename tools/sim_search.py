#!/usr/bin/env python3
"""Search the tuning values (kp, kd, lookahead, ...) in the SIMULATOR, robustly: nothing is driven on the robot.

A few thousand simulated evaluations take seconds (one on the robot takes 80 s). The simulated robot is the one that
tools/calibrate_sim.py fitted to a real tuning run (outputs/sim_calibration.yaml). To avoid values that only work for
exactly that robot, every candidate is tried on several VARIANTS of it, and the score is the average over the variants:
  - the calibrated robot
  - more and less command delay
  - a noisier pose
  - the real robot's turn flaw (the odometry turns 1/0.955 times too much), without and with the heading correction
  - a higher speed
The error is scored on the REAL pose (a simulator knows it; on the robot only a LiDAR does).

    python3 tools/sim_search.py                                 # kp, kd, lookahead
    python3 tools/sim_search.py --tune kp,kd,lookahead,xkp      # and the cross-track gain
    python3 tools/sim_search.py --variants calibrated,flaw_corrected      # fewer variants

Result: the best values, compared with the values now in config.yaml on every variant, and what to try on the robot.
It is a prediction by a simulator: confirm it on the robot (ros/tune_node.py, starting from these values).
"""
import argparse
import itertools
import multiprocessing
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
from common.config import load_config
from common.sim_eval import evaluate, tuning_shapes, with_plant
from common.tuning import GainTuner, config_snippet, get_params, save_result

K_TRUE = 0.955                      # the real robot turns this much of what its wheels say (symbolic team, 12 Dec)


def make_variants(base_plant):
    """name -> (plant overrides, heading_scale, v_ref). The plant overrides come on top of the calibrated robot."""
    d = int(base_plant.get("cmd_delay_steps", 2))
    return {
        "calibrated":       ({}, 1.0, None),
        "more_delay":       ({"cmd_delay_steps": d + 3}, 1.0, None),
        "less_delay":       ({"cmd_delay_steps": max(1, d - 3)}, 1.0, None),
        "noisier":          ({"noise_scale": 0.4}, 1.0, None),
        "flaw_uncorrected": ({"odo_turn_gain": 1 / K_TRUE}, 1.0, None),
        "flaw_corrected":   ({"odo_turn_gain": 1 / K_TRUE}, K_TRUE, None),
        "faster":           ({}, 1.0, 0.20),
    }


def cost_on_variants(args):
    """Mean and worst cost of `gains` over the variants; also every variant's cost."""
    gains, cfg, base_plant, variants = args
    costs = {}
    for name, (over, hs, v_ref) in variants.items():
        c = with_plant(cfg, **{**base_plant, **over})
        state = {"pose": [0.0, 0.0, 0.0], "seed": 4000}
        costs[name], _ = evaluate(c, gains, tuning_shapes(c), state, v_ref=v_ref, heading_scale=hs, score="true")
    vals = list(costs.values())
    return float(np.mean(vals)), float(np.max(vals)), costs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", default="kp,kd,lookahead", help="what to search: any of kp, ki, kd, lookahead, xkp")
    ap.add_argument("--plant", default=str(ROOT / "outputs" / "sim_calibration.yaml"),
                    help="the fitted simulated robot (tools/calibrate_sim.py). If missing, the robot assumed in config.yaml is used")
    ap.add_argument("--variants", help="comma-separated subset of the variants (default: all)")
    ap.add_argument("--refine-evals", type=int, default=60, help="evaluations of the final local refinement")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "sim_search.yaml"))
    a = ap.parse_args()

    cfg = load_config()
    names = a.tune.split(",")
    plant_file = pathlib.Path(a.plant)
    base_plant = {}
    if plant_file.exists():
        cal = yaml.safe_load(plant_file.read_text())
        base_plant = cal["best_plant"]
        print(f"simulated robot: {base_plant} (fitted to {cal['from_log']}: Spearman {cal['spearman']}, "
              f"median rmse error {100 * cal['median_rmse_error']:.0f} %)")
    else:
        print("simulated robot: the one assumed in config.yaml (no calibration file found; run tools/calibrate_sim.py)")
    variants = make_variants(base_plant)
    if a.variants:
        variants = {k: variants[k] for k in a.variants.split(",")}
    print(f"variants: {', '.join(variants)}")

    t = cfg["tuning"]
    start = get_params(cfg, names)
    grids = {"kp": (0.5, 0.7, 0.94, 1.25, 1.6, 2.2), "ki": (0.0,), "kd": (0.0, 0.0375, 0.1),
             "lookahead": (0.12, 0.16, 0.20, 0.25, 0.30, 0.40), "xkp": (0.0, 1.0, 2.5)}
    axes = [grids[n] for n in names]
    points = [dict(start, **dict(zip(names, vals))) for vals in itertools.product(*axes)]
    print(f"coarse grid: {len(points)} combinations x {len(variants)} variants ...", flush=True)
    with multiprocessing.Pool() as pool:
        scored = pool.map(cost_on_variants, [(g, cfg, base_plant, variants) for g in points])
    order = np.argsort([m for m, _, _ in scored])
    print(f"\n{'rank':>4s} {'mean':>6s} {'worst':>6s}   values")
    for r, i in enumerate(order[:6]):
        print(f"{r + 1:4d} {scored[i][0]:6.2f} {scored[i][1]:6.2f}   " + "  ".join(f"{n}={points[i][n]:g}" for n in names))

    # refine around the best grid point with the same hill climb that runs on the robot, on the mean cost
    best_grid = points[int(order[0])]
    tuner = GainTuner(best_grid, t["bounds"], names, t["step"] / 2, t["min_step"] / 2, 0.01, a.refine_evals)
    while (g := tuner.ask()) is not None:
        tuner.tell(cost_on_variants((g, cfg, base_plant, variants))[0])
    best = tuner.result["gains"]
    best = {k: v for k, v in best.items()}
    cur_mean, cur_worst, cur = cost_on_variants((start, cfg, base_plant, variants))
    new_mean, new_worst, new = cost_on_variants((best, cfg, base_plant, variants))

    print(f"\nthe values now in config.yaml:  {config_snippet(start)}")
    print(f"best found by the search:       {config_snippet(best)}\n")
    print(f"{'variant':<20s} {'now':>7s} {'best':>7s}")
    for name in variants:
        print(f"{name:<20s} {cur[name]:7.2f} {new[name]:7.2f}")
    print(f"{'mean':<20s} {cur_mean:7.2f} {new_mean:7.2f}")
    print(f"{'worst':<20s} {cur_worst:7.2f} {new_worst:7.2f}")
    print("\n(lower is better; a cost of 2.0 is about 2 cm of real error plus a little steering jitter)")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({
        "tuned": names, "plant": base_plant, "variants": list(variants),
        "now": {"values": {k: round(v, 4) for k, v in start.items()}, "mean": round(cur_mean, 3), "worst": round(cur_worst, 3), "per_variant": {k: round(v, 3) for k, v in cur.items()}},
        "best": {"values": {k: round(v, 4) for k, v in best.items()}, "mean": round(new_mean, 3), "worst": round(new_worst, 3), "per_variant": {k: round(v, 3) for k, v in new.items()}},
        "paste_in_config": config_snippet(best),
        "top_grid_points": [{**{n: points[i][n] for n in names}, "mean": round(scored[i][0], 3), "worst": round(scored[i][1], 3)} for i in order[:10]],
    }, sort_keys=False))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
