#!/usr/bin/env python3
"""Compare the runs of study_pid_node.py with each other and with the simulator (on the laptop, no ROS).

    python controllers/pid_study/on_robot/compare_runs.py outputs               # every run with a _meta.json in the folder
    python controllers/pid_study/on_robot/compare_runs.py --predict             # what the simulator expects for the test plan
    python controllers/pid_study/on_robot/compare_runs.py outputs --any-run     # old runs too (pid_node.py logs): delay only

For each run: the error (to the path line, after the first 3 s), the simulator's prediction for the same controller, path,
speed and starting pose, and the delay between the commanded and the measured turn rate.
The robot's error comes from its own corrected odometry: it is what the robot BELIEVES. Only a LiDAR or a tape shows the truth.
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]

import numpy as np
from choices import CONTROLLERS, SPEEDS, make_tracker, planned_time
from common.config import load_config
from common.paths import Path, load_waypoints
from common.runner import run
from common.sim_eval import with_plant


def errors(t, x, y, path, skip_s=3.0):
    """RMS and largest distance to the path line in cm, after skip_s."""
    P, a, d = np.column_stack([x, y])[np.asarray(t) >= skip_s], path.xy[:-1], np.diff(path.xy, axis=0)
    out = []
    for p in np.array_split(P, max(1, len(P) // 500)):
        u = np.clip(((p[:, None] - a) * d).sum(-1) / (d ** 2).sum(-1), 0, 1)
        out.append(np.sqrt((((p[:, None] - a) - u[..., None] * d) ** 2).sum(-1)).min(1))
    e = 100 * np.concatenate(out)
    return float(np.sqrt(np.mean(e ** 2))), float(e.max())


def simulate(controller, v, path, start, delay=10, tau=0.33):
    cfg = with_plant(load_config(), noise_scale=0.0, cmd_delay_steps=delay, alpha_max=6.0)
    cfg["controllers"]["pid"]["v_ref"] = v
    tracker = make_tracker(cfg, controller, tau)
    tracker.reset(path, 1 / 30)
    cfg["sim"]["max_time"] = 1.6 * planned_time(tracker, path, v) + 20
    return run(tracker, path, cfg, start_pose=list(start))


def turn_delay(t, w_cmd, th):
    """Shift in s that best aligns the commanded with the measured turn rate. Checked on the simulator: about 0.02 s off.
    None if the turn rate hardly varies (a circle, a line): then there is nothing to align."""
    if t[-1] < 8:
        return None
    g, b = np.arange(1, t[-1] - 1, 0.01), np.ones(15) / 15
    om = np.convolve(np.gradient(np.interp(g, t, np.unwrap(th)), 0.01), b, "same")
    w = np.convolve(np.interp(g, t, w_cmd), b, "same")
    if np.std(w) < 0.15:
        return None
    return 0.01 * int(np.argmin([np.mean((om[k:] - w[:len(w) - k])[20:-20] ** 2) for k in range(90)]))


def predict():
    print("Simulator, starting on the path and facing along it. RMS / largest error [cm], time [s]\n")
    for f in sorted((HERE / "paths").glob("*.csv")):
        path = Path(load_waypoints(f), corner_radius=load_config()["smoothing"]["corner_radius"])
        print(f"{f.stem} ({path.length:.1f} m)")
        for c in CONTROLLERS:
            cells = []
            for v in SPEEDS[1:]:
                log = simulate(c, v, path, (0, 0, 0))
                r, m = errors(log["t"], log["x"], log["y"], path)
                cells.append(f"{v:.2f} m/s: {r:4.1f} / {m:4.1f}, {log['t'][-1]:3.0f} s")
            print(f"  {c:10s} " + "   ".join(cells))


def read(csv):
    d = np.genfromtxt(csv, delimiter=",", names=True).reshape(-1)
    p = np.genfromtxt(csv.with_name(csv.stem + "_path.csv"), delimiter=",", names=True).reshape(-1)
    return d, Path(np.column_stack([p["x"], p["y"]]))


def old_runs(folder):
    for csv in sorted(folder.glob("*.csv")):
        if not csv.with_name(csv.stem + "_path.csv").exists():
            continue
        d, path = read(csv)
        r, m = errors(d["t"], d["x"], d["y"], path)
        k = turn_delay(d["t"], d["w_cmd"], d["th"])
        print(f"{csv.name:36s} rms {r:4.1f}  max {m:4.1f} cm   turn delay " + ("-" if k is None else f"{k:.2f} s = {30 * k:.0f} steps"))


def compare(folder, plot):
    rows, delays = [], []
    print(f"{'path':16s} {'controller':10s} {'v':>5s} | {'robot rms':>9s} {'max':>5s} {'time':>5s} | {'sim rms':>7s} {'max':>5s} {'time':>5s} | delay")
    for f in sorted(folder.glob("*_meta.json")):
        m = json.loads(f.read_text())
        if m["dry_run"]:
            continue
        d, path = read(f.with_name(m["log"]))
        r, big = errors(d["t"], d["x"], d["y"], path)
        s = simulate(m["controller"], m["v_ref"], path, (d["x"][0], d["y"][0], d["th"][0]), tau=m["tau"])
        sr, sbig = errors(s["t"], s["x"], s["y"], path)
        k = turn_delay(d["t"], d["w_cmd"], d["th"])
        delays += [k] if k is not None else []
        rows.append((m["path"], m["controller"], m["v_ref"], r, sr))
        print(f"{m['path']:16s} {m['controller']:10s} {m['v_ref']:5.2f} | {r:9.2f} {big:5.1f} {d['t'][-1]:5.0f} | {sr:7.2f} {sbig:5.1f} {s['t'][-1]:5.0f} | "
              + ("-" if k is None else f"{k:.2f} s") + ("" if m["reached"] else "   DID NOT FINISH"))
    if not rows:
        sys.exit(f"no *_meta.json in {folder}: copy the outputs folder of the Pi first (ROBOT_TESTS.md)")
    if delays:
        k = float(np.median(delays))
        print(f"\nturn delay, median of {len(delays)} runs: {k:.2f} s = {30 * k:.0f} control steps (the simulator uses 10)")
        if k > 0.40:
            print("Longer than the 8 to 12 steps of the study: the certificate does not cover this robot. Do not raise kp.")
    if plot:
        import matplotlib.pyplot as plt
        names = sorted({r[0] for r in rows})
        fig, axs = plt.subplots(1, len(names), figsize=(4.5 * len(names), 3.8), squeeze=False, sharey=True, constrained_layout=True)
        for ax, n in zip(axs[0], names):
            for c, col in zip(CONTROLLERS, ("#f47230", "#008a17", "#00b894", "#257de0")):
                q = sorted((v, a, b) for p, cc, v, a, b in rows if p == n and cc == c)
                if q:
                    v, a, b = zip(*q)
                    ax.plot(v, a, "o", color=col, ms=8, label=CONTROLLERS[c]); ax.plot(v, b, "--_", color=col, lw=1.2)
            ax.set(title=n, xlabel="top speed [m/s]", ylim=(0, None)); ax.grid(alpha=0.3)
        axs[0][0].set_ylabel("RMS error [cm]"); axs[0][0].legend(title="dots: robot (believed), dashes: simulator", fontsize=8)
        fig.savefig(folder / "study_comparison.png", dpi=130)
        print(f"figure: {folder / 'study_comparison.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="outputs", type=pathlib.Path)
    ap.add_argument("--predict", action="store_true"); ap.add_argument("--any-run", action="store_true"); ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    if a.predict:
        predict()
    elif a.any_run:
        old_runs(a.folder)
    else:
        compare(a.folder, not a.no_plot)


if __name__ == "__main__":
    main()
