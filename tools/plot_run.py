#!/usr/bin/env python3
"""Plot a run recorded by ros/pid_node.py: the path the robot followed against the reference path.

    python3 tools/plot_run.py                         # the newest outputs/run_*.csv
    python3 tools/plot_run.py outputs/run_XXX.csv     # a given run
    python3 tools/plot_run.py a.csv b.csv --show      # several runs, and open the windows

A .png is saved next to each csv. Copy the files from the robot to this laptop first (run this ON THE MAC, in the project folder):
    rsync -av <user>@<address>:~/malak_pid/outputs/ outputs/
Needs numpy and matplotlib (pip install numpy matplotlib).
Positions come from the robot's own pose estimate (wheel odometry for the CC robot), not from the floor.
"""
import argparse
import pathlib
import sys

try:
    import matplotlib  # noqa: F401  (checked here so that the message below comes first)
    import numpy as np
except ImportError:
    sys.exit("this script needs numpy and matplotlib, which this Python does not have. Either use a Python that has them (for example conda's: `python tools/plot_run.py ...`), or make a small environment once: `python3 -m venv ~/pid_plot_env && ~/pid_plot_env/bin/pip install numpy matplotlib`, then run `~/pid_plot_env/bin/python tools/plot_run.py ...`")

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(csv):
    d = np.genfromtxt(csv, delimiter=",", names=True)
    d = d.reshape(-1)                                              # a one-row file would otherwise be 0-d
    ref_file = csv.with_name(csv.stem + "_path.csv")
    ref = None
    if ref_file.exists():
        r = np.genfromtxt(ref_file, delimiter=",", names=True).reshape(-1)
        ref = np.column_stack([r["x"], r["y"]])
    return d, ref


def plot(csv, show):
    import matplotlib.pyplot as plt
    d, ref = load(csv)
    fig = plt.figure(figsize=(12, 6.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[:, 0])
    if ref is not None:
        ax.plot(ref[:, 0], ref[:, 1], "k--", lw=1.5, label="reference path")
    ax.plot(d["x"], d["y"], "C0", lw=2, label="robot")
    ok = np.isfinite(d["target_x"])
    ax.plot(d["target_x"][ok][::15], d["target_y"][ok][::15], ".", color="C1", ms=3, alpha=.6, label="aim point (every 0.5 s)")
    ax.plot(d["x"][0], d["y"][0], "go", ms=9, label="start")
    ax.plot(d["x"][-1], d["y"][-1], "rs", ms=8, label="last pose")
    if ref is not None:
        ax.plot(*ref[-1], "r*", ms=14, label="path end")
    ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    cte = d["cte"]
    end_err = float(np.hypot(*(ref[-1] - [d["x"][-1], d["y"][-1]]))) if ref is not None else float("nan")
    ax.set_title(f"{csv.name}\ndistance to the path: rms {100 * np.sqrt(np.mean(cte ** 2)):.1f} cm, max {100 * cte.max():.1f} cm\n"
                 f"{d['t'][-1]:.1f} s, mean speed {np.mean(d['v_cmd']):.2f} m/s, last pose {100 * end_err:.1f} cm from the end",
                 fontsize=9)
    for i, (key, label, scale) in enumerate([("cte", "distance to path [cm]", 100), ("v_cmd", "v command [m/s]", 1), ("w_cmd", "w command [rad/s]", 1)]):
        a = fig.add_subplot(gs[i, 1], sharex=None if i == 0 else fig.axes[1])
        a.plot(d["t"], scale * d[key], "C0"); a.set_ylabel(label); a.grid(alpha=.3)
        if i == 2:
            a.set_xlabel("t [s]")
    fig.tight_layout()
    out = csv.with_suffix(".png")
    fig.savefig(out, dpi=130)
    print(f"saved {out}")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="run csv files (default: the newest outputs/run_*.csv)")
    ap.add_argument("--show", action="store_true", help="open the plot window(s)")
    a = ap.parse_args()
    import matplotlib
    if not a.show:
        matplotlib.use("Agg")
    files = [pathlib.Path(f) for f in a.files]
    if not files:
        runs = sorted(f for f in (ROOT / "outputs").glob("run_*.csv") if not f.name.endswith("_path.csv"))
        if not runs:
            sys.exit("no outputs/run_*.csv found: copy them from the robot first (see the top of this file)")
        files = [runs[-1]]
    for f in files:
        plot(f, a.show)
    if a.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
