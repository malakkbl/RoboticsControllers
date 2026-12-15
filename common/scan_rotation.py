"""How much did the robot turn between two LiDAR scans? (used by ros/odom_check.py)

The robot stands still for both scans. Seen from the robot, the room (walls, furniture) is the same, only rotated:
if the robot turned by +a (to the left), a wall that was at angle phi is now at angle phi - a.
So we try every rotation a and keep the one where the two scans line up best (smallest median distance difference).
No SLAM, no map: only two scans. Works best when the robot turns on the spot (it does not move).
"""
import numpy as np

STEP_DEG = 0.25     # resolution of the search


def scan_to_grid(ranges, angle_min, angle_increment, range_min=0.05, range_max=12.0):
    """Range for every STEP_DEG on 0..360 deg (NaN where the LiDAR saw nothing)."""
    r = np.asarray(ranges, float)
    ang = np.degrees(angle_min + angle_increment * np.arange(len(r))) % 360.0
    ok = np.isfinite(r) & (r > range_min) & (r < range_max)
    grid = np.arange(0.0, 360.0, STEP_DEG)
    out = np.full(len(grid), np.nan)
    if ok.sum() < 20:
        return out
    a, v = ang[ok], r[ok]
    order = np.argsort(a)
    a, v = a[order], v[order]
    a2, v2 = np.r_[a - 360.0, a, a + 360.0], np.r_[v, v, v]       # wrap around
    out = np.interp(grid, a2, v2)
    # no interpolation across big holes (> 3 deg without a reading)
    gap = np.diff(np.r_[a2, a2[0] + 1080.0])
    idx = np.searchsorted(a2, grid) - 1
    out[gap[np.clip(idx, 0, len(gap) - 1)] > 3.0] = np.nan
    return out


def average_grids(grids):
    g = np.array(grids)
    with np.errstate(all="ignore"):
        return np.nanmedian(g, axis=0)


def rotation_between(start_grid, end_grid):
    """Turn (deg, + = left, in -180..180) that best maps the start scan onto the end scan, and a quality number
    (median range mismatch in m at the best angle; < 0.05 is a clean match)."""
    n = len(start_grid)
    costs = np.full(n, np.inf)
    for k in range(n):
        # robot turned by a = k*STEP: end(theta) = start(theta + a)
        d = np.abs(end_grid - np.roll(start_grid, -k))
        d = d[np.isfinite(d)]
        if len(d) > n // 4:
            costs[k] = np.median(d)
    k = int(np.argmin(costs))
    c0, cm, cp = costs[k], costs[k - 1], costs[(k + 1) % n]
    frac = 0.0
    if np.isfinite(cm) and np.isfinite(cp) and (cm - 2 * c0 + cp) > 0:
        frac = 0.5 * (cm - cp) / (cm - 2 * c0 + cp)              # parabola through the 3 best points
    a = (k + frac) * STEP_DEG
    a = (a + 180.0) % 360.0 - 180.0
    return a, float(c0)
