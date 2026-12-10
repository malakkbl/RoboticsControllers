"""HARDWARE STEP 1: odometry frame <-> grid frame.

The problem.
  - The robot measures its pose with wheel odometry (/odometry/filtered, see Hardware.md section 0).
    Its (0, 0, heading 0) is wherever the robot stood, and the way it faced, when the EKF was started.
  - Our grid (problem.yaml) has its own (0, 0): the bottom-left corner of cell [0, 0].
    In the grid, the robot starts at start_pose = (0.16 m, 0.16 m, 0.1 rad).

The fix: we place the robot ON the start pose of the grid taped on the floor, then start the EKF there.
From then on, odometry (0, 0, 0) = grid start_pose, and every other pose follows by
"turn by the start heading, then shift by the start position" (a rigid move, nothing is stretched).

    grid  = odom_to_grid(odom, start)      what the symbolic controller must be given
    odom  = grid_to_odom(grid, start)      the reverse (to draw the grid in the robot's own frame)

Example (start = (0.16, 0.16, 0.1)):
    odometry (0, 0, 0)       -> grid (0.16, 0.16, 0.1)        the robot has not moved
    odometry (0.10, 0, 0)    -> grid (0.26, 0.17, 0.1)        10 cm straight ahead = along its 0.1 rad nose
"""
import numpy as np


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def odom_to_grid(pose_odom, start):
    """pose_odom = [x, y, theta] from /odometry/filtered  ->  [x, y, theta] in the grid of problem.yaml."""
    x, y, th = map(float, pose_odom)
    x0, y0, th0 = map(float, start)
    c, s = np.cos(th0), np.sin(th0)
    return np.array([x0 + c * x - s * y, y0 + s * x + c * y, _wrap(th0 + th)])


def grid_to_odom(pose_grid, start):
    """The reverse of odom_to_grid."""
    x, y, th = map(float, pose_grid)
    x0, y0, th0 = map(float, start)
    c, s = np.cos(th0), np.sin(th0)
    dx, dy = x - x0, y - y0
    return np.array([c * dx + s * dy, -s * dx + c * dy, _wrap(th - th0)])
