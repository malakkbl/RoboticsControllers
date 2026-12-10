#!/usr/bin/env python3
"""Hardware step 4b: compute the command calibration (controllers/symbolic/calibration.yaml) from move-check results.

    python3 tools/calibrate_moves.py outputs/move_check_A.csv outputs/move_check_B.csv ...   [--extra-settle 0.3]

For every move, over all the runs given:
    measured  = how far the robot really went / turned, counted until it had REALLY stopped
                (= the start of the next move, 1 s later; the last move of a file uses its own end reading)
    predicted = what the model (dynamics.py) says
    new gain  = gain used in those runs  +  (predicted - measured) / predicted
                (what is missing is added on top. Floor friction eats about the SAME amount of every turn on the spot,
                 so "add what is missing" fits better than "multiply by predicted / measured", which overshoots)
So it can be repeated: run the move check with the new file, calibrate again from the new results, and the gains
get closer each time. A gain is capped so that the command never goes above the robot's v_max / w_max.
Writes controllers/symbolic/calibration.yaml (or --out). It does not change the model or the signs.
"""
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from common.config import load_config
from controllers.symbolic.abstraction import Abstraction, load_symbolic_params
from controllers.symbolic.calibration import Calibration, DEFAULT_FILE
from controllers.symbolic.world import GridWorld


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def read(files):
    rows = []
    for f in files:
        d = np.genfromtxt(f, delimiter=",", names=True)
        d = np.atleast_1d(d)
        names = d.dtype.names
        for i in range(len(d)):
            r = {n: float(d[n][i]) for n in names}
            r.setdefault("gain_v", 1.0), r.setdefault("gain_w", 1.0)
            if i + 1 < len(d):                                  # settled pose = start of the next move
                r["set_x"], r["set_y"], r["set_th"] = d["start_x"][i + 1], d["start_y"][i + 1], d["start_th"][i + 1]
            else:
                r["set_x"], r["set_y"], r["set_th"] = r["end_x"], r["end_y"], r["end_th"]
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--extra-settle", type=float, default=0.3, help="s of extra standstill before measuring")
    ap.add_argument("--out", default=str(DEFAULT_FILE))
    a = ap.parse_args()

    cfg = load_config()
    abst = Abstraction(GridWorld.from_yaml(), load_symbolic_params(cfg), cfg)
    v_max, w_max = cfg["robot"]["v_max"], cfg["robot"]["w_max"]
    rows = read(a.files)
    gv, gw = np.ones(abst.P), np.ones(abst.P)
    print(f"{len(rows)} measured moves from {len(a.files)} file(s)\n")
    print(" move          turn: model  measured  gain        distance: model  measured  gain")
    for p, (v, w) in enumerate(abst.inputs):
        R = [r for r in rows if int(r["move"]) == p]
        if not R:
            print(f" v={v:.1f} w={w:+.1f}   not measured: gain 1")
            continue
        mt = np.array([wrap(r["set_th"] - r["start_th"]) for r in R])
        pt = np.array([wrap(r["pred_th"] - r["start_th"]) for r in R])
        md = np.array([np.hypot(r["set_x"] - r["start_x"], r["set_y"] - r["start_y"]) for r in R])
        pd = np.array([np.hypot(r["pred_x"] - r["start_x"], r["pred_y"] - r["start_y"]) for r in R])
        old_v, old_w = np.mean([r["gain_v"] for r in R]), np.mean([r["gain_w"] for r in R])
        line = f" v={v:.1f} w={w:+.1f}   "
        if w != 0:
            want = old_w + (np.mean(pt) - np.mean(mt)) / np.mean(pt)
            gw[p] = min(want, w_max / abs(w))
            line += f"     {np.mean(pt):+.3f}    {np.mean(mt):+.3f}   {gw[p]:.3f}"
            if gw[p] < want:
                line += f"  CAPPED (needs {want:.2f}, w_max {w_max})"
        else:
            line += f"     {'-':>6}    {np.mean(mt):+.3f}   1"
        if v != 0:
            want = old_v + (np.mean(pd) - np.mean(md)) / np.mean(pd)
            gv[p] = min(want, v_max / abs(v))
            line += f"           {100 * np.mean(pd):5.1f} cm  {100 * np.mean(md):5.1f} cm  {gv[p]:.3f}"
            if gv[p] < want:
                line += f"  CAPPED (needs {want:.2f}, v_max {v_max})"
        print(line)
    cal = Calibration(abst.inputs, gv, gw, a.extra_settle, source=a.out)
    cal.save(a.out, header=(f"Command calibration of the real robot (hardware step 4b), written by tools/calibrate_moves.py\n"
                            f"on {time.strftime('%Y-%m-%d %H:%M')} from: {', '.join(pathlib.Path(f).name for f in a.files)}\n"
                            "Only what is SENT to the motors changes; the model and the signs do not."))
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
