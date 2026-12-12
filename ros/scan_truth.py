#!/usr/bin/env python3
"""Did the robot REALLY end in the target? Check a grid run with the LiDAR, without the taped grid.

Before the run (robot standing on the start spot):
    python3 ros/scan_truth.py --ros-args --params-file ros/cc_symbolic_params.yaml -p mode:=start
    -> saves the start scan to outputs/scan_truth_start.npz
After TASK DONE (robot standing still where it stopped):
    python3 ros/scan_truth.py --ros-args --params-file ros/cc_symbolic_params.yaml -p mode:=end
    -> lays the end scan on the start scan (common/scan_icp.py) = where the robot REALLY is, measured from its
       start, then puts that into the grid of problem.yaml (start spot = start_pose) and says if it is in the target.
Compare with the "TASK DONE ... grid pose" line of the symbolic node (= where the controller BELIEVED it was).
Nobody should walk in the room during the two scans (a person close to the robot hides walls).
The robot does not move in this node: it only listens to /scan and /odometry/filtered.
"""
import collections
import importlib
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import warnings

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan

from common.pose_utils import POSE_MSG_TYPES, extract_pose
from common.scan_icp import lidar_yaw_from_straight, locate, rotate_points, scans_to_points
from controllers.symbolic.frames import odom_to_grid

warnings.filterwarnings("ignore", "All-NaN slice")
N_SCANS = 10            # 1 s of LiDAR (10 Hz), averaged
START_FILE = ROOT / "outputs" / "scan_truth_start.npz"
END_FILE = ROOT / "outputs" / "scan_truth_end.npz"
PROBLEM = ROOT / "controllers" / "symbolic" / "problem.yaml"


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class ScanTruth(Node):
    def __init__(self):
        super().__init__("scan_truth")
        p = lambda name, default: self.declare_parameter(name, default).value
        self.mode = str(p("mode", "start"))
        if self.mode not in ("start", "end", "calib"):
            raise ValueError("mode must be start, end or calib")
        self.lidar_yaw = float(p("lidar_yaw", 0.0))     # deg, how the LiDAR is turned on the robot (mode calib measures it)
        pose_topic, self.pose_type = p("pose_topic", "/odometry/filtered"), p("pose_type", "Odometry")
        scan_topic = str(p("scan_topic", "/scan"))
        module, cls = POSE_MSG_TYPES[self.pose_type]
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        self.create_subscription(getattr(importlib.import_module(module), cls), pose_topic, self._on_pose, qos)
        self.create_subscription(LaserScan, scan_topic, self._on_scan, qos)
        self.pose, self.scans, self.finished = None, collections.deque(maxlen=N_SCANS), False
        self.poses = collections.deque(maxlen=60)
        self.create_timer(0.2, self._tick)
        self.get_logger().info(f"scan truth: {self.mode}. Stay still and out of the room for 2 s...")

    def _on_pose(self, msg):
        self.pose = extract_pose(msg, self.pose_type)
        self.poses.append(self.pose)

    def _on_scan(self, msg):
        self.scans.append((list(msg.ranges), msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max))

    def _tick(self):
        if self.pose is None or len(self.scans) < N_SCANS:
            self.get_logger().info(f"waiting: pose {'ok' if self.pose else 'none'}, scans {len(self.scans)}/{N_SCANS}",
                                   throttle_duration_sec=2.0)
            return
        ps = np.array(self.poses)
        if np.ptp(ps[:, 0]) > 0.005 or np.ptp(ps[:, 1]) > 0.005:
            self.get_logger().warn("the robot is still moving, waiting until it stands still", throttle_duration_sec=2.0)
            self.scans.clear()
            return
        pts = scans_to_points(list(self.scans))
        if len(pts) < 100:
            self.get_logger().error(f"only {len(pts)} LiDAR points: is the LiDAR on (window 2 without lidar:=false)?")
            self.finished = True
            return
        if self.mode == "start":
            START_FILE.parent.mkdir(exist_ok=True)
            np.savez(START_FILE, points=pts, odom=np.array(self.pose))
            self.get_logger().info(f"START saved: {len(pts)} LiDAR points, odometry ({self.pose[0]:.3f}, "
                                   f"{self.pose[1]:.3f}, {self.pose[2]:.3f}) -> {START_FILE.relative_to(ROOT)}")
        elif self.mode == "calib":
            self._calib(pts)
        else:
            self._report(pts)
        self.finished = True

    def _calib(self, end_pts):
        log = self.get_logger()
        saved = np.load(START_FILE)
        (ox, oy, oth), (x, y, th) = saved["odom"], self.pose
        c, s = math.cos(oth), math.sin(oth)
        move = (c * (x - ox) + s * (y - oy), -s * (x - ox) + c * (y - oy), _wrap(th - oth))
        np.savez(ROOT / "outputs" / "scan_truth_calib_end.npz", points=end_pts, odom=np.array(self.pose))
        log.info(f"odometry: moved {100 * move[0]:+.1f} cm ahead, {100 * move[1]:+.1f} cm left, turned {move[2]:+.3f} rad")
        out = lidar_yaw_from_straight(saved["points"], end_pts, move)
        if out is None:
            log.error("no clean match found: send me outputs/scan_truth_start.npz and outputs/scan_truth_calib_end.npz")
            return
        yaw, dist, (match, inl) = out
        log.info(f"LIDAR MOUNT ANGLE: {yaw:+.1f} deg  (LiDAR saw a move of {100 * dist:.1f} cm; match {100 * match:.1f} cm, "
                 f"{100 * inl:.0f} % agree)")

    def _report(self, end_pts):
        log = self.get_logger()
        if not START_FILE.exists():
            log.error("no start scan: run with -p mode:=start on the start spot BEFORE the grid run")
            return
        np.savez(END_FILE, points=end_pts, odom=np.array(self.pose))
        saved = np.load(START_FILE)
        start_pts, (ox, oy, oth) = rotate_points(saved["points"], self.lidar_yaw), saved["odom"]
        end_pts = rotate_points(end_pts, self.lidar_yaw)
        x, y, th = self.pose
        c, s = math.cos(oth), math.sin(oth)                     # odometry move, seen from the start pose
        guess = (c * (x - ox) + s * (y - oy), -s * (x - ox) + c * (y - oy), _wrap(th - oth))
        log.info("matching the end scan to the start scan (about 30 s on the Pi)...")
        real, (match, inliers) = locate(start_pts, end_pts, guess)
        prob = yaml.safe_load(PROBLEM.read_text())
        start_pose, size = prob["start_pose"], prob["grid"]["cell_size"]
        cols, rows = prob["grid"]["cols"], prob["grid"]["rows"]
        real_g = odom_to_grid(real, start_pose)
        odom_g = odom_to_grid(guess, start_pose)
        col, row = int(real_g[0] // size), int(real_g[1] // size)
        region = [name for name, cells in prob["regions"].items() if [col, row] in [list(cc) for cc in cells]]
        inside = 0 <= real_g[0] <= cols * size and 0 <= real_g[1] <= rows * size
        edge = min(real_g[0], cols * size - real_g[0], real_g[1], rows * size - real_g[1])
        log.info("RESULT (grid frame of problem.yaml, start spot = start_pose):")
        log.info(f"  REAL end (LiDAR)      ({real_g[0]:.2f}, {real_g[1]:.2f}) m, heading {real_g[2]:+.2f} rad  "
                 f"-> cell [{col}, {row}] {'= ' + '/'.join(region) if region else '(no region)'}")
        log.info(f"  raw wheel odometry    ({odom_g[0]:.2f}, {odom_g[1]:.2f}) m, heading {odom_g[2]:+.2f} rad "
                 f"(without the 0.955 fix)")
        log.info(f"  robot centre {'INSIDE' if inside else 'OUTSIDE'} the grid, {100 * edge:.0f} cm from the nearest "
                 f"edge (the robot body sticks out ~10 cm around its centre)")
        log.info(f"  match quality {100 * match:.1f} cm (good if < 5), {100 * inliers:.0f} % of points agree "
                 f"(good if > 30 %)")
        jump = math.hypot(real[0] - guess[0], real[1] - guess[1])
        if jump > 0.3 or match > 0.05:
            log.warn(f"  NOT TRUSTWORTHY: LiDAR and odometry differ by {100 * jump:.0f} cm or the match is poor; "
                     "send me outputs/scan_truth_start.npz and outputs/scan_truth_end.npz")
        log.info("  compare with the symbolic node's 'TASK DONE ... grid pose' line = where it BELIEVED it was")


def main():
    rclpy.init()
    node = ScanTruth()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
