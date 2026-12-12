#!/usr/bin/env python3
"""Live picture of the robot's path while ros/pid_node.py is running. RUN THIS ON THE MAC (not on the Pi).

    python3 tools/live_plot.py <user>@<address>          # opens a window; asks for the SSH password once

The node writes ~/malak_pid/outputs/live.csv on the Pi (the reference path, then one line per control step). This script
follows that file through ONE ssh connection (`tail -F`) and redraws it a few times a second: the dashed reference path,
the robot's trace, an arrow for the robot and a dot for the point it is aiming at. A new run clears the picture. Start it
before or after the run; if it starts between runs it first shows the previous run. Close the window to stop.
Needs numpy and matplotlib with a window backend (check: python3 -c "import matplotlib; print(matplotlib.get_backend())").
Positions are the robot's own pose estimate (wheel odometry for the CC robot).

Options:
    --remote-file F   the file on the Pi (default ~/malak_pid/outputs/live.csv)
    --replay FILE     draw a live.csv that is already on this computer instead of using ssh
    --command CMD     any shell command that prints the stream (instead of ssh)
    --png OUT         do not open a window: read the stream to its end, save the final picture as OUT and exit
                      (use with --replay or --command; this is how the script is tested)
"""
import argparse
import queue
import subprocess
import sys
import threading
import time

try:
    import matplotlib  # noqa: F401  (checked here so that the message below comes first)
    import numpy as np
except ImportError:
    sys.exit("this script needs numpy and matplotlib, which this Python does not have. Either use a Python that has them (for example conda's: `python tools/live_plot.py ...`), or make a small environment once: `python3 -m venv ~/pid_plot_env && ~/pid_plot_env/bin/pip install numpy matplotlib`, then run `~/pid_plot_env/bin/python tools/live_plot.py ...`")


class Run:
    """Everything received so far for the current run."""

    def __init__(self):
        self.name, self.ref, self.rows = "", [], []

    def feed(self, line):
        """Return True if the line was understood."""
        parts = line.strip().split(",")
        try:
            if parts[0] == "RUN":
                self.name, self.ref, self.rows = parts[1] if len(parts) > 1 else "", [], []
                return True
            if parts[0] == "P" and len(parts) == 3:
                self.ref.append((float(parts[1]), float(parts[2])))
                return True
            if parts[0] == "T" and len(parts) == 11:                       # t,x,y,th,v,w,heading_err,tx,ty,cte
                self.rows.append([float(v) for v in parts[1:]])
                return True
        except ValueError:
            pass
        return False


def make_figure():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    art = {
        "ref": ax.plot([], [], "k--", lw=1.5, label="reference path")[0],
        "trail": ax.plot([], [], "C0", lw=2, label="robot")[0],
        "aim": ax.plot([], [], "o", color="C1", ms=7, label="aim point")[0],
        "robot": ax.plot([], [], "-", color="C3", lw=2.5)[0],
        "start": ax.plot([], [], "go", ms=9, label="start")[0],
        "end": ax.plot([], [], "r*", ms=14, label="path end")[0],
    }
    ax.set_aspect("equal"); ax.grid(alpha=.3)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7, frameon=False, columnspacing=1.0)
    fig.subplots_adjust(bottom=0.14)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    return fig, ax, art


def draw(run, ax, art):
    """Update the picture from `run`."""
    ref = np.array(run.ref).reshape(-1, 2)
    rows = np.array(run.rows).reshape(-1, 10)
    art["ref"].set_data(ref[:, 0], ref[:, 1])
    art["trail"].set_data(rows[:, 1], rows[:, 2])
    if len(ref):
        art["start"].set_data([ref[0, 0]], [ref[0, 1]])
        art["end"].set_data([ref[-1, 0]], [ref[-1, 1]])
    title = run.name or "waiting for a run..."
    pts = [ref] if len(ref) else []
    if len(rows):
        t, x, y, th, v, w, _, tx, ty, cte = rows[-1]
        size = 0.06                                                        # robot drawn as an arrow-shaped triangle
        tri = np.array([[1.0, 0.0], [-0.6, 0.5], [-0.3, 0.0], [-0.6, -0.5], [1.0, 0.0]]) * size
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        tri = tri @ rot.T + [x, y]
        art["robot"].set_data(tri[:, 0], tri[:, 1])
        art["aim"].set_data([tx], [ty]) if np.isfinite(tx) else art["aim"].set_data([], [])
        title += f"\nt = {t:.1f} s   distance to path {100 * cte:.1f} cm   v = {v:.2f} m/s   w = {w:+.2f} rad/s"
        pts.append(rows[:, 1:3])
    else:
        art["robot"].set_data([], []); art["aim"].set_data([], [])
    ax.set_title(title, fontsize=10)
    if pts:
        allp = np.vstack(pts)
        lo, hi = allp.min(axis=0), allp.max(axis=0)
        pad = max(0.15, 0.1 * float(np.max(hi - lo)))
        ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad)


def reader(cmd, shell, out):
    """Put every line the command prints into `out`; None at the end."""
    proc = subprocess.Popen(cmd, shell=shell, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, bufsize=1)
    for line in proc.stdout:
        out.put(line)
    out.put(None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="<user>@<address> of the Pi")
    ap.add_argument("--remote-file", default="~/malak_pid/outputs/live.csv")
    ap.add_argument("--replay", help="a live.csv on this computer")
    ap.add_argument("--command", help="a shell command that prints the stream")
    ap.add_argument("--png", help="save the final picture here instead of opening a window")
    a = ap.parse_args()

    if a.replay:
        cmd, shell = f"cat '{a.replay}'", True
    elif a.command:
        cmd, shell = a.command, True
    elif a.target:
        cmd, shell = ["ssh", "-o", "ServerAliveInterval=5", a.target, f"tail -n +1 -F {a.remote_file} 2>/dev/null"], False
    else:
        sys.exit("give <user>@<address>, or --replay FILE, or --command CMD (see --help)")

    import matplotlib
    if a.png:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = queue.Queue()
    threading.Thread(target=reader, args=(cmd, shell, q), daemon=True).start()
    run, fig_ax_art = Run(), make_figure()
    fig, ax, art = fig_ax_art
    ended = False

    def drain():
        nonlocal ended
        changed = False
        while True:
            try:
                line = q.get_nowait()
            except queue.Empty:
                return changed
            if line is None:
                ended = True
                return changed
            changed |= run.feed(line)

    if a.png:
        while not ended:                                                   # read everything, then draw once
            try:
                line = q.get(timeout=30)
            except queue.Empty:
                sys.exit("nothing received for 30 s")
            if line is None:
                break
            run.feed(line)
        draw(run, ax, art)
        fig.savefig(a.png, dpi=130)
        print(f"saved {a.png} ({len(run.ref)} path points, {len(run.rows)} steps)")
        return

    plt.ion()
    plt.show(block=False)
    print("window open. If ssh asks for the password, type it in this terminal. Close the window (or Ctrl+C) to stop.")
    t_start, got, hinted = time.time(), False, False
    while plt.fignum_exists(fig.number):
        if drain():
            if not got:
                got = True
                print("receiving data from the robot")
            draw(run, ax, art)
        elif not got and not hinted and time.time() - t_start > 8:
            hinted = True
            print("no data yet. This is normal until a run starts on the Pi: the node only writes outputs/live.csv "
                  "when a run begins (a dry run, -p dry_run:=true, is enough). If a run is going and nothing appears: "
                  "check that the new code was copied to the Pi (Step 1), and that the file exists there.")
        if ended:
            print("the stream ended (ssh closed or file command finished); the last picture stays open")
            plt.ioff()
            draw(run, ax, art)
            plt.show()
            break
        plt.pause(0.15)


if __name__ == "__main__":
    main()
