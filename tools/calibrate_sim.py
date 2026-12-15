#!/usr/bin/env python3
"""Does the simulator reproduce a REAL tuning run? And which simulated robot fits it best?

The log of ros/tune_node.py (for example results/tune_full.log) holds, for every evaluation, the gains that were tried and
the error (rms distance to the path, cm) and steering jitter measured on the robot for each shape. Here the same gains
are driven in the simulator, for several simulated robots (pose noise, command delay, angular acceleration limit), and the
numbers are compared. The best robot is the one whose errors and jitter are closest to the real ones.

    python3 tools/calibrate_sim.py results/tune_full.log
    python3 tools/calibrate_sim.py results/tune_full.log --quick          # a coarser grid, about a third of the time

It scores the error the CONTROLLER saw (the odometry's belief), exactly like the robot does. Result: printed, and saved
in outputs/sim_calibration.yaml (the best robot, how good the fit is, the runner-ups).
What a good fit means: the simulator ranks the gains like the robot does (Spearman close to 1) and the errors differ by
a modest percentage. Then a search in the simulator (tools/sim_search.py) is worth something on the robot.
"""
import argparse
import itertools
import multiprocessing
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
from common.config import load_config
from common.sim_eval import evaluate, tuning_shapes, with_plant

EFFORT_FLOOR = 0.15          # added to the effort before comparing ratios: tiny efforts would otherwise dominate


def parse_log(path):
    """[{n, gains{kp, ki, kd}, shapes{name: (rmse_cm, effort)}}] from a tune_node log."""
    text = pathlib.Path(path).read_text()
    gains = {int(n): {"kp": float(a), "ki": float(b), "kd": float(c)}
             for n, a, b, c in re.findall(r"evaluation (\d+): heading: \{kp: ([\d.]+), ki: ([\d.]+), kd: ([\d.]+)\}", text)}
    out = []
    for n, body in re.findall(r"evaluation (\d+): cost [\d.]+\s+\((.*?)\)\s*$", text, flags=re.M):
        shapes = {name: (float(r), float(e)) for name, r, e in re.findall(r"(\w+): rmse ([\d.]+) cm, effort ([\d.]+)", body)}
        if int(n) in gains and shapes:
            out.append({"n": int(n), "gains": gains[int(n)], "shapes": shapes})
    return out


def simulate(args):
    """One simulated robot against all real evaluations. Returns (plant, per-evaluation sim results)."""
    plant, cfg, real, v_ref = args
    c = with_plant(cfg, **plant)
    shapes = tuning_shapes(c)
    state = {"pose": [0.0, 0.0, 0.0], "seed": 1000}
    sims = []
    for ev in real:
        _, details = evaluate(c, ev["gains"], shapes, state, v_ref=v_ref, score="belief")
        sims.append({d["name"]: (100 * d["rmse_m"], d["effort"]) for d in details if not d["failed"]})
    return plant, sims


def compare(real, sims):
    """(fit error, median relative rmse error, spearman of the total costs, the pairs used)."""
    e_r, e_e, rel, real_cost, sim_cost = [], [], [], [], []
    w = load_config()["tuning"]["weights"]
    for ev, sim in zip(real, sims):
        rc, sc, k = 0.0, 0.0, 0
        for name, (r_rmse, r_eff) in ev["shapes"].items():
            if name not in sim:
                continue
            s_rmse, s_eff = sim[name]
            e_r.append(np.log(max(s_rmse, 0.05) / r_rmse))
            e_e.append(np.log((s_eff + EFFORT_FLOOR) / (r_eff + EFFORT_FLOOR)))
            rel.append(abs(s_rmse - r_rmse) / r_rmse)
            rc += w["cte_cm"] * r_rmse + w["effort"] * r_eff
            sc += w["cte_cm"] * s_rmse + w["effort"] * s_eff
            k += 1
        if k:
            real_cost.append(rc / k)
            sim_cost.append(sc / k)
    err = float(np.sqrt(np.mean(np.square(e_r)) + np.mean(np.square(e_e))))
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    rho = float(np.corrcoef(rank(real_cost), rank(sim_cost))[0, 1]) if len(real_cost) > 2 else float("nan")
    return err, float(np.median(rel)), rho, (np.array(real_cost), np.array(sim_cost))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="the log of a real tuning run (ros/tune_node.py)")
    ap.add_argument("--v-ref", type=float, default=0.15, help="the cruise speed of that run")
    ap.add_argument("--quick", action="store_true", help="a coarser grid of simulated robots")
    ap.add_argument("--out", default="outputs/sim_calibration.yaml")
    a = ap.parse_args()

    real = parse_log(a.log)
    if len(real) < 5:
        sys.exit(f"found only {len(real)} evaluations in {a.log}")
    cfg = load_config()
    base_delay = int(cfg["robot"]["cmd_delay_steps"])
    noises = (0.0, 0.25, 0.5, 1.0) if a.quick else (0.0, 0.1, 0.2, 0.35, 0.5, 1.0)
    delays = (2, 4, 6, 8) if a.quick else (1, 2, 3, 4, 5, 6, 7, 8, 10, 12)
    alphas = (1.5, 3.0, 6.0)
    grid = [{"noise_scale": n, "cmd_delay_steps": d, "alpha_max": al} for n, d, al in itertools.product(noises, delays, alphas)]
    print(f"{len(real)} real evaluations read from {a.log}; trying {len(grid)} simulated robots "
          f"(noise x{noises}, delay {delays} steps, alpha_max {alphas} rad/s^2) ...", flush=True)
    jobs = [(p, cfg, real, a.v_ref) for p in grid]
    with multiprocessing.Pool() as pool:
        results = pool.map(simulate, jobs)
    scored = []
    for plant, sims in results:
        err, rel, rho, _ = compare(real, sims)
        scored.append((err, rel, rho, plant, sims))
    scored.sort(key=lambda t: t[0])

    print(f"\n{'rank':>4s} {'fit error':>9s} {'median rmse error':>18s} {'Spearman':>9s}   simulated robot")
    for i, (err, rel, rho, plant, _) in enumerate(scored[:6]):
        print(f"{i + 1:4d} {err:9.3f} {100 * rel:17.0f} % {rho:9.2f}   noise x{plant['noise_scale']}, delay {plant['cmd_delay_steps']} steps, "
              f"alpha_max {plant['alpha_max']}")
    default = next(t for t in scored if t[3] == {"noise_scale": 1.0, "cmd_delay_steps": base_delay, "alpha_max": cfg["robot"]["alpha_max"]})
    print(f"\n(for comparison, the simulator exactly as assumed in config.yaml: fit error {default[0]:.3f}, "
          f"median rmse error {100 * default[1]:.0f} %, Spearman {default[2]:.2f})")

    err, rel, rho, (rc, sc) = compare(real, scored[0][4])
    print("\nbest simulated robot against the real one, total cost per evaluation (real | simulated):")
    for ev, r_c, s_c in zip(real, rc, sc):
        g = ev["gains"]
        print(f"  eval {ev['n']:2d}  kp {g['kp']:.2f} kd {g['kd']:.3f}   {r_c:5.2f} | {s_c:5.2f}")
    verdict = ("GOOD: the simulator ranks the gains like the robot" if rho > 0.9 and rel < 0.25
               else "MODERATE: usable to find a region, then confirm on the robot" if rho > 0.75
               else "POOR: do not trust a search in the simulator")
    print(f"\n{verdict}  (Spearman {rho:.2f}, median error of the rmse {100 * rel:.0f} %)")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = scored[0]
    out.write_text(yaml.safe_dump({
        "from_log": str(a.log), "evaluations": len(real), "v_ref": a.v_ref,
        "best_plant": best[3], "fit_error": round(best[0], 4), "median_rmse_error": round(best[1], 3), "spearman": round(best[2], 3),
        "verdict": verdict,
        "assumed_plant_fit": {"fit_error": round(default[0], 4), "median_rmse_error": round(default[1], 3), "spearman": round(default[2], 3)},
        "runner_ups": [{"plant": t[3], "fit_error": round(t[0], 4), "spearman": round(t[2], 3)} for t in scored[1:6]],
    }, sort_keys=False))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
