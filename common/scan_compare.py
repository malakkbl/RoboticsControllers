"""What the robot BELIEVES it did, against what the LiDAR says it REALLY did (used by ros/pid_scan_truth.py).

Two LiDAR scans, both taken while the robot stands still (one before a run, one after) are laid on top of each
other (common/scan_icp.py). That gives the robot's real move, measured from its start pose. We compare it with
the move the robot believed it made (the wheel odometry, or the pose the PID used). No ROS in this file.

A "move" is (ahead, left, turn): metres along the START heading, metres to the left of it, and radians.
"""
import math

from common.scan_icp import locate, rotate_points


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def move_in_start_frame(p0, p1):
    """Pose p1 seen from pose p0 as a move (ahead, left, turn). Both are (x, y, theta) in the same frame."""
    c, s = math.cos(p0[2]), math.sin(p0[2])
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    return (c * dx + s * dy, -s * dx + c * dy, wrap(p1[2] - p0[2]))


def real_move(start_pts, end_pts, guess, lidar_yaw_deg=0.0):
    """The robot's real move (ahead, left, turn), from the two scans.
    start_pts, end_pts : N x 2 LiDAR points of the scan before / after (common/scan_icp.scans_to_points)
    guess              : the move the robot believes it made (the search starts there; +-0.5 m and +-0.6 rad are tried)
    lidar_yaw_deg      : how the LiDAR is turned on the robot (+ = left), 0 if it is not turned
    Returns (move, match, inliers): match = median distance of the matched points in m (good if < 0.05),
    inliers = share of points that agree within 5 cm (good if > 0.3)."""
    if lidar_yaw_deg:
        start_pts, end_pts = rotate_points(start_pts, lidar_yaw_deg), rotate_points(end_pts, lidar_yaw_deg)
    pose, (match, inliers) = locate(start_pts, end_pts, tuple(guess))
    return (float(pose[0]), float(pose[1]), float(pose[2])), float(match), float(inliers)


def difference(a, b):
    """How far apart two moves are: (position difference in m, heading difference in rad, wrapped to +-pi)."""
    return math.hypot(a[0] - b[0], a[1] - b[1]), wrap(a[2] - b[2])


def turn_ratio(real, believed, turns=0.0):
    """real turn / believed turn, or None when the robot turned too little to say (< 0.5 rad).
    The moves only hold the turn wrapped to +-pi, so `turns` = how many WHOLE turns the robot made on top of it
    (+ = counter-clockwise): 1.0 for one counter-clockwise circle, 0 for a figure-8. It is assumed that the real
    robot made the same number of whole turns as it believes."""
    total_believed = turns * 2 * math.pi + believed[2]
    total_real = total_believed + wrap(real[2] - believed[2])
    if abs(total_believed) < 0.5:
        return None
    return total_real / total_believed
