"""Draw a map and the robot's path."""
import numpy as np
from matplotlib.patches import Circle, Polygon


def plot_map(ax, world, trace=None, title=""):
    for cx, cy, hx, hy, a in world.boxes:
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        ax.add_patch(Polygon(np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) @ R.T + [cx, cy], color="0.4"))
    for cx, cy, r, *_ in world.movers:                  # where the moving discs are at the END of the run
        ax.add_patch(Circle((cx, cy), r, color="tab:orange"))
    if trace is not None:
        ax.plot(*np.asarray(trace)[:, :2].T, "tab:blue")
    ax.plot(*world.start_pose[:2], "ks")
    for j, t in enumerate(world.targets):
        ax.plot(*t, "r.")
        ax.annotate("goal" if j == len(world.targets) - 1 else str(j + 1), t, color="tab:red", weight="bold")
    ax.set(xlim=world.bounds[::2], ylim=world.bounds[1::2], aspect="equal", title=title)
