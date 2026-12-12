"""LiDAR position fix for the wheel odometry (used by ros/symbolic_node.py, param lidar_localize).

The wheel odometry drifts (~15 cm over a 7.7 m run, measured with ros/scan_truth.py). The room does not move, so:
  - at the start (robot standing on the start spot) we keep a LiDAR scan of the room = the "map"
  - every time the robot stands still between two moves, we lay the current scan on the map (ICP,
    common/scan_icp.py) starting from where the odometry thinks it is. The answer is where it REALLY is.
  - we keep that as an offset:  real pose = offset * odometry pose, and use it until the next stop.
  - when the robot is far (> 0.8 m) from every place it already added, the current scan (put in the start frame)
    is added to the map, so the far end of the grid has its own walls to match against.
A fix is only accepted when the match is clean (< 4 cm, > 35 % of points agree) and small (< 25 cm, < 0.2 rad);
otherwise the odometry is kept as it is. No SLAM, numpy only, ROS-free (tested with the simulator).
"""
import math
import threading

import numpy as np

from common.scan_icp import grid_to_points, icp, rotate_points, score
from common.scan_rotation import average_grids

STILL_S = 0.15          # the robot must be still this long before a scan counts (no motion blur)
N_SCANS = 3             # scans averaged for one fix
MAX_MATCH, MIN_AGREE = 0.04, 0.35
MAX_JUMP, MAX_TURN = 0.25, 0.20
KEYFRAME_DIST = 0.8
VOXEL = 0.04            # map thinned to one point per 4 cm square


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(a, b):
    """pose a, then pose b expressed in a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], _wrap(a[2] + b[2]))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


def _place(pts, pose):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return pts @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def _thin(pts):
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / VOXEL).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


class LidarLocalizer:
    def __init__(self, lidar_yaw_deg, threaded=True):
        self.yaw = float(lidar_yaw_deg)
        self.threaded = threaded
        self.offset = (0.0, 0.0, 0.0)
        self.map_pts = None
        self.keyframes = []                 # real poses where scans were added
        self.still_since, self.last_odom, self.last_t = None, None, None
        self.buf, self.buf_odom = [], None
        self.done_this_stop = False
        self.busy = False
        self.lock = threading.Lock()
        self.events = []                    # texts for the node to log
        self.n_fix = self.n_reject = 0

    # ---- inputs ---------------------------------------------------------------------
    def pose(self, odom, t):
        """odometry pose (after heading correction) -> corrected pose. Also tracks standstill."""
        odom = tuple(float(v) for v in odom)
        if self.last_odom is not None:
            moved = math.hypot(odom[0] - self.last_odom[0], odom[1] - self.last_odom[1]) > 0.0015 or \
                abs(_wrap(odom[2] - self.last_odom[2])) > 0.003
            if moved:
                self.still_since, self.buf, self.done_this_stop = None, [], False
            elif self.still_since is None:
                self.still_since = t
        self.last_odom, self.last_t = odom, t
        with self.lock:
            return compose(self.offset, odom)

    def scan(self, grid, t):
        """grid = scan_rotation.scan_to_grid of one LiDAR scan."""
        if self.last_odom is None or self.still_since is None or t - self.still_since < STILL_S:
            return
        if self.done_this_stop or self.busy:
            return
        self.buf.append(grid)
        self.buf_odom = self.last_odom
        if len(self.buf) < N_SCANS:
            return
        pts = rotate_points(grid_to_points(average_grids(self.buf)), self.yaw)
        odom, self.buf, self.done_this_stop = self.buf_odom, [], True
        if len(pts) < 80:
            return
        if self.map_pts is None:                     # first standstill = the start spot: this is the map
            with self.lock:
                real = compose(self.offset, odom)
            self.map_pts, self.keyframes = _thin(_place(pts, real)), [real]
            self.events.append(f"lidar: map started with {len(self.map_pts)} points")
            return
        if self.threaded:
            self.busy = True
            threading.Thread(target=self._fix, args=(pts, odom), daemon=True).start()
        else:
            self._fix(pts, odom)

    @property
    def ready(self):
        return self.map_pts is not None

    # ---- the fix --------------------------------------------------------------------
    def _fix(self, pts, odom):
        try:
            with self.lock:
                guess = compose(self.offset, odom)
                map_pts = self.map_pts
            real = tuple(icp(map_pts, pts, guess, iters=25))
            match, agree = score(map_pts, pts, real)
            jump = math.hypot(real[0] - guess[0], real[1] - guess[1])
            turn = _wrap(real[2] - guess[2])
            if match > MAX_MATCH or agree < MIN_AGREE or jump > MAX_JUMP or abs(turn) > MAX_TURN:
                self.n_reject += 1
                self.events.append(f"lidar: fix rejected (match {100 * match:.1f} cm, {100 * agree:.0f} % agree, "
                                   f"jump {100 * jump:.0f} cm / {turn:+.2f} rad): keeping the odometry")
                return
            with self.lock:
                self.offset = compose(real, inverse(odom))
                if min(math.hypot(real[0] - k[0], real[1] - k[1]) for k in self.keyframes) > KEYFRAME_DIST:
                    self.map_pts = _thin(np.vstack([self.map_pts, _place(pts, real)]))
                    self.keyframes.append(real)
            self.n_fix += 1
            self.events.append(f"lidar: fix {100 * (real[0] - guess[0]):+.1f} cm x, {100 * (real[1] - guess[1]):+.1f} "
                               f"cm y, {turn:+.3f} rad (match {100 * match:.1f} cm, {100 * agree:.0f} % agree)")
        finally:
            self.busy = False

    def take_events(self):
        ev, self.events = self.events, []
        return ev
