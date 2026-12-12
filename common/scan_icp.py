"""Where did the robot REALLY end, compared with where it started? (used by ros/scan_truth.py)

Two LiDAR scans, both taken while the robot stands still: one on the start spot, one at the end.
The room (walls, furniture) did not move, only the robot did. So we look for the move (x, y, turn) that lays
the end scan on top of the start scan: that move IS the robot's real end pose, measured from its start pose.
Method: ICP (iterative closest point): guess a move, pair every end point with the nearest start point,
compute the best move for those pairs, repeat. Pairs that are too far apart (people, things that changed,
parts of the room only one scan saw) are left out. numpy only, no SLAM, no map.
The LiDAR sits exactly above the robot centre, not turned (URDF base_laser_joint: xyz 0 0 0.19, rpy 0 0 0),
so the LiDAR move is the robot move.
"""
import numpy as np

from common.scan_rotation import average_grids, scan_to_grid, STEP_DEG

KEEP = 0.7          # use the best 70 % of the pairs in each ICP step
INLIER_M = 0.05     # a pair closer than 5 cm counts as "the scans agree here"


def grid_to_points(grid, every=4):
    """Averaged range grid (scan_rotation.scan_to_grid / average_grids) -> N x 2 points (m) in the robot frame."""
    ang = np.radians(np.arange(len(grid)) * STEP_DEG)[::every]
    r = np.asarray(grid)[::every]
    ok = np.isfinite(r)
    return np.c_[r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok])]


def _move(pts, pose):
    x, y, th = pose
    c, s = np.cos(th), np.sin(th)
    return pts @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def _nearest(a, b):
    """For every point of a: distance to, and index of, the nearest point of b."""
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    i = np.argmin(d2, axis=1)
    return np.sqrt(d2[np.arange(len(a)), i]), i


def score(start_pts, end_pts, pose):
    """(median distance of the best 70 % of pairs in m, share of end points within 5 cm of the start scan)."""
    d, _ = _nearest(_move(end_pts, pose), start_pts)
    d = np.sort(d)
    return float(np.median(d[: max(int(KEEP * len(d)), 3)])), float(np.mean(d < INLIER_M))


def icp(start_pts, end_pts, guess, iters=40):
    pose = np.array(guess, float)
    for _ in range(iters):
        moved = _move(end_pts, pose)
        d, i = _nearest(moved, start_pts)
        keep = np.argsort(d)[: max(int(KEEP * len(d)), 3)]
        a, b = moved[keep], start_pts[i[keep]]
        ca, cb = a.mean(0), b.mean(0)
        h = (a - ca).T @ (b - cb)
        dth = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])      # best 2D rotation (Kabsch)
        c, s = np.cos(dth), np.sin(dth)
        r = np.array([[c, -s], [s, c]])
        t = cb - r @ ca
        # compose: new = R * (old move) + t
        x, y, th = pose
        nx, ny = r @ np.array([x, y]) + t
        step = np.array([nx - x, ny - y, dth])
        pose = np.array([nx, ny, (th + dth + np.pi) % (2 * np.pi) - np.pi])
        if np.abs(step[:2]).max() < 1e-4 and abs(dth) < 1e-4:
            break
    return pose


def locate(start_pts, end_pts, guess, search_xy=0.5, search_th=0.6):
    """Real end pose (x, y, theta) in the START frame, plus (match in m, inlier share).
    guess = the odometry's idea; we also try starts up to +-search_xy m and +-search_th rad around it,
    so a wrong odometry cannot trap the answer."""
    gx, gy, gth = guess
    tries = []
    for dth in np.arange(-search_th, search_th + 1e-9, 0.1):
        for dx in np.arange(-search_xy, search_xy + 1e-9, 0.1):
            for dy in np.arange(-search_xy, search_xy + 1e-9, 0.1):
                p = (gx + dx, gy + dy, gth + dth)
                tries.append((score(start_pts, end_pts, p)[0], p))
    tries.sort(key=lambda t: t[0])
    best = None
    for _, p in tries[:12]:                       # refine the 12 most promising starts
        pose = icp(start_pts, end_pts, p)
        # walls look alike: ICP can slide far away along them. Only accept answers near the odometry's idea
        far = np.hypot(pose[0] - gx, pose[1] - gy) > search_xy + 0.2 or \
            abs((pose[2] - gth + np.pi) % (2 * np.pi) - np.pi) > search_th + 0.2
        if far:
            continue
        sc = score(start_pts, end_pts, pose)
        if best is None or sc[0] < best[1][0]:
            best = (pose, sc)
    if best is None:                              # no ICP answer stayed near: keep the best coarse try
        p = np.array(tries[0][1])
        best = (p, score(start_pts, end_pts, p))
    return best


def scans_to_points(scans):
    """list of (ranges, angle_min, angle_increment, range_min, range_max) -> averaged points."""
    return grid_to_points(average_grids([scan_to_grid(*s) for s in scans]))


def rotate_points(pts, deg):
    """LiDAR points -> robot frame, for a LiDAR mounted turned by `deg` (+ = left) on the robot."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return pts @ np.array([[c, s], [-s, c]])


def lidar_yaw_from_straight(start_pts, end_pts, odom_move):
    """Mounting angle of the LiDAR (deg) from a short straight drive (heading ~unchanged).
    odom_move = (ahead, left, turn) from the odometry, in the robot frame (straight distance is reliable).
    We find the move in the LiDAR's own frame (any direction, same length), then compare directions."""
    ahead, left, turn = odom_move
    d = float(np.hypot(ahead, left))
    tries = []
    for b in np.radians(np.arange(0, 360, 5)):
        for th in (turn - 0.1, turn, turn + 0.1):
            p = (d * np.cos(b), d * np.sin(b), th)
            tries.append((score(start_pts, end_pts, p)[0], p))
    tries.sort(key=lambda t: t[0])
    best = None
    for _, p in tries[:8]:
        pose = icp(start_pts, end_pts, p)
        if abs(np.hypot(pose[0], pose[1]) - d) > 0.15:
            continue
        sc = score(start_pts, end_pts, pose)
        if best is None or sc[0] < best[1][0]:
            best = (pose, sc)
    if best is None:
        return None
    pose, sc = best
    yaw = np.degrees(np.arctan2(left, ahead) - np.arctan2(pose[1], pose[0]))
    return float((yaw + 180) % 360 - 180), float(np.hypot(pose[0], pose[1])), sc
