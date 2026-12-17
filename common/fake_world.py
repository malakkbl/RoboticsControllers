"""A made-up room and a made-up LiDAR, to test the LiDAR tools without a robot (ros/fake_robot.py, tests/).
The room is a rectangle with two boxes in it, so it is not symmetric (a symmetric room cannot be matched uniquely)."""
import math

import numpy as np

ROOM = [  # wall segments ((x1, y1), (x2, y2)): an outer room 4.5 x 3.4 m and two boxes
    ((-1.5, -1.2), (3.0, -1.2)), ((3.0, -1.2), (3.0, 2.2)), ((3.0, 2.2), (-1.5, 2.2)), ((-1.5, 2.2), (-1.5, -1.2)),
    ((1.0, 0.5), (1.5, 0.5)), ((1.5, 0.5), (1.5, 1.0)), ((1.5, 1.0), (1.0, 1.0)), ((1.0, 1.0), (1.0, 0.5)),
    ((-0.8, -0.9), (-0.5, -0.9)), ((-0.5, -0.9), (-0.5, -0.4)), ((-0.5, -0.4), (-0.8, -0.4)), ((-0.8, -0.4), (-0.8, -0.9)),
]


def cast(pose, angles):
    """Distance from pose = (x, y, theta) along each ray (angle in the ROBOT frame, 0 = ahead, + = left) to the nearest wall."""
    x, y, th = pose
    a = th + np.asarray(angles, float)
    dx, dy = np.cos(a), np.sin(a)
    best = np.full(len(a), np.inf)
    for (x1, y1), (x2, y2) in ROOM:
        ex, ey = x2 - x1, y2 - y1
        det = -dx * ey + ex * dy                              # solve  [dx -ex; dy -ey] [t; u] = [x1-x; y1-y]
        ok = np.abs(det) > 1e-12
        safe = np.where(ok, det, 1.0)
        rx, ry = x1 - x, y1 - y
        t = (rx * -ey + ex * ry) / safe
        u = (dx * ry - dy * rx) / safe
        hit = ok & (t > 0.05) & (u >= 0) & (u <= 1) & (t < best)
        best = np.where(hit, t, best)
    return best


def lidar_ranges(pose, rng, n=360, noise=0.004, yaw_deg=0.0):
    """n ranges, one per 360/n degrees, starting at the LiDAR's own angle 0 (like the real LD19 scan).
    yaw_deg: how the LiDAR is turned on the robot (+ = left): the ray at LiDAR angle phi points along robot angle phi + yaw."""
    phi = np.arange(n) * 2 * math.pi / n
    r = cast(pose, phi + math.radians(yaw_deg))
    return r + rng.normal(0.0, noise, n)


def lidar_points(pose, rng, n=360, noise=0.004, yaw_deg=0.0):
    """The same scan as N x 2 points in the LiDAR frame."""
    r = lidar_ranges(pose, rng, n, noise, yaw_deg)
    phi = np.arange(n) * 2 * math.pi / n
    return np.c_[r * np.cos(phi), r * np.sin(phi)]
