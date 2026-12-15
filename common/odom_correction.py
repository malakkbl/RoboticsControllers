"""Turn correction of the wheel odometry (measured with ros/odom_check.py + the LiDAR, 2026-12-12).

On our floor the robot REALLY turns about 4.5 % less than the wheel odometry says, in every kind of turn
(on the spot, both directions, both speeds, and while driving): real / odometry = 0.949 ... 0.963.
Straight driving is fine. So the odometry is re-integrated here with every heading change multiplied by
`heading_scale` (0.955); the distance driven is kept, but laid along the corrected heading.

    corr = HeadingCorrection(0.955)
    pose_used_by_the_controller = corr.update(pose_from_odometry)

heading_scale 1.0 = no change. The first pose is passed through unchanged, so the start stays (0, 0, 0).
"""
import math


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class HeadingCorrection:
    def __init__(self, heading_scale=1.0):
        self.k = float(heading_scale)
        self.raw = None        # last odometry pose
        self.pose = None       # corrected pose

    def update(self, pose):
        x, y, th = (float(v) for v in pose)
        if self.raw is None or self.k == 1.0:
            self.raw, self.pose = (x, y, th), (x, y, th)
            return self.pose
        x0, y0, th0 = self.raw
        cx, cy, cth = self.pose
        dth = _wrap(th - th0)
        mid = th0 + 0.5 * dth                                  # odometry heading during this small step
        ahead = (x - x0) * math.cos(mid) + (y - y0) * math.sin(mid)
        side = -(x - x0) * math.sin(mid) + (y - y0) * math.cos(mid)
        cmid = cth + 0.5 * self.k * dth                        # corrected heading during this small step
        cx += ahead * math.cos(cmid) - side * math.sin(cmid)
        cy += ahead * math.sin(cmid) + side * math.cos(cmid)
        cth = _wrap(cth + self.k * dth)
        self.raw, self.pose = (x, y, th), (cx, cy, cth)
        return self.pose
