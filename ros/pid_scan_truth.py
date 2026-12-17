#!/usr/bin/env python3
"""Where did the robot REALLY end after a PID run, compared with where it BELIEVED it was? (needs the LiDAR)

The PID only knows the pose from the wheel odometry. The odometry drifts (and overestimates turns by about 4.5 %
on the CC robot), so the robot can believe it drove a closed shape while it did not. Two LiDAR scans, both taken
with the robot standing still, tell the truth: the room did not move, only the robot did (common/scan_compare.py).

    1. robot standing on the start spot, nobody walking in the room:
       python3 ros/pid_scan_truth.py --ros-args --params-file ros/cc_robot_params.yaml -p mode:=start
    2. the run, with a run log:
       python3 ros/pid_node.py --ros-args --params-file ros/cc_robot_params.yaml -p path_name:=circle -p v_ref:=0.15 \\
           -p log_file:=outputs/truth_circle.csv
    3. robot standing still where it stopped:
       python3 ros/pid_scan_truth.py --ros-args --params-file ros/cc_robot_params.yaml -p mode:=end \\
           -p run_log:=outputs/truth_circle.csv -p turns:=1.0

If you doubt the LiDAR mounting angle (it was remounted, or the position numbers look wrong), measure it:
    python3 ros/pid_scan_truth.py ... -p mode:=start
    python3 ros/odom_check.py --ros-args -p mode:=line -p distance:=1.0        # drives 1 m straight (the distance is reliable)
    python3 ros/pid_scan_truth.py ... -p mode:=calib                            # prints LIDAR MOUNT ANGLE: put it in lidar_yaw

Parameters (`-p name:=value`):
    mode       start | end | calib
    run_log    ""     the run log of ros/pid_node.py: its first and last pose = what the PID believed (with the heading
                      correction, if it was on). Empty = compare with the raw odometry only.
    turns      0.0    whole turns the robot made, + = counter-clockwise: 1.0 for one counter-clockwise circle, 0 for a
                      figure-8. Only used for the line "real turn / believed turn".
    lidar_yaw  0.0    how the LiDAR is turned on the robot, in degrees (the CC robot: -94.9, ros/cc_robot_params.yaml)
    still_tol  0.005  m. The robot counts as standing still when its odometry moves less than this over the last 2 s
    pose_topic, pose_type, scan_topic   as in the other nodes (the raw odometry is read from here)
The robot does not move in this node: it only listens. The matching takes up to about 30 s on the Pi.
"""
import collections
import importlib
import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan

from common.pose_utils import POSE_MSG_TYPES, extract_pose
from common.scan_compare import difference, move_in_start_frame, real_move, turn_ratio
from common.scan_icp import lidar_yaw_from_straight, scans_to_points

N_SCANS = 10                                    # 1 s of LiDAR (10 Hz), averaged
START_FILE = ROOT / "outputs" / "pid_scan_start.npz"


def _fmt(move):
    return f"ahead {100 * move[0]:+6.1f} cm, left {100 * move[1]:+6.1f} cm, turned {math.degrees(move[2]):+7.1f} deg"


class PidScanTruth(Node):
    def __init__(self):
        super().__init__("pid_scan_truth")
        p = lambda name, default: self.declare_parameter(name, default).value
        pf = lambda name, default: float(self.declare_parameter(name, default, ParameterDescriptor(dynamic_typing=True)).value)
        self.mode = str(p("mode", "start"))
        if self.mode not in ("start", "end", "calib"):
            raise ValueError("mode must be start, end or calib")
        self.run_log, self.turns, self.lidar_yaw = str(p("run_log", "")), pf("turns", 0.0), pf("lidar_yaw", 0.0)
        self.still_tol = pf("still_tol", 0.005)
        pose_topic, self.pose_type = p("pose_topic", "/odometry/filtered"), p("pose_type", "Odometry")
        scan_topic = str(p("scan_topic", "/scan"))
        module, cls = POSE_MSG_TYPES[self.pose_type]
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        self.create_subscription(getattr(importlib.import_module(module), cls), pose_topic, self._on_pose, qos)
        self.create_subscription(LaserScan, scan_topic, self._on_scan, qos)
        self.pose, self.finished = None, False
        self.scans = collections.deque(maxlen=N_SCANS)
        self.poses = collections.deque(maxlen=60)
        self.create_timer(0.2, self._tick)
        self.get_logger().info(f"pid scan truth: {self.mode}. Stay still and keep out of the room for 2 s...")

    def _on_pose(self, msg):
        self.pose = extract_pose(msg, self.pose_type)
        self.poses.append(self.pose)

    def _on_scan(self, msg):
        self.scans.append((list(msg.ranges), msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max))

    def _tick(self):
        log = self.get_logger()
        if self.pose is None or len(self.scans) < N_SCANS:
            log.info(f"waiting: pose {'ok' if self.pose else 'none'}, scans {len(self.scans)}/{N_SCANS}", throttle_duration_sec=2.0)
            return
        ps = np.array(self.poses)
        if np.ptp(ps[:, 0]) > self.still_tol or np.ptp(ps[:, 1]) > self.still_tol:
            log.warn("the robot is still moving: waiting until it stands still", throttle_duration_sec=2.0)
            self.scans.clear()
            return
        pts = scans_to_points(list(self.scans))
        if len(pts) < 100:
            log.error(f"only {len(pts)} LiDAR points: is the LiDAR on (hardware launch WITHOUT lidar:=false) and /scan publishing?")
            self.finished = True
            return
        if self.mode == "start":
            START_FILE.parent.mkdir(exist_ok=True)
            np.savez(START_FILE, points=pts, odom=np.array(self.pose), taken=time.time())
            log.info(f"START saved: {len(pts)} LiDAR points, odometry ({self.pose[0]:.3f}, {self.pose[1]:.3f}, "
                     f"{self.pose[2]:.3f}) -> {START_FILE.relative_to(ROOT)}")
        elif self.mode == "calib":
            self._calib(pts)
        else:
            self._report(pts)
        self.finished = True

    def _calib(self, end_pts):
        """The LiDAR's mounting angle, from a straight drive: the odometry says how far (reliable), the LiDAR in which
        direction it saw the move; the difference of the two directions is how the LiDAR is turned on the robot."""
        log = self.get_logger()
        if not START_FILE.exists():
            log.error("no start scan: run with -p mode:=start BEFORE the straight drive")
            return
        saved = np.load(START_FILE)
        move = move_in_start_frame(tuple(saved["odom"]), tuple(self.pose))
        log.info(f"odometry: moved {100 * move[0]:+.1f} cm ahead, {100 * move[1]:+.1f} cm left, turned {move[2]:+.3f} rad")
        if math.hypot(move[0], move[1]) < 0.4:
            log.error("the robot moved less than 40 cm: drive about 1 m straight between the two scans")
            return
        out = lidar_yaw_from_straight(saved["points"], end_pts, move)
        if out is None:
            log.error("no clean match found: keep outputs/pid_scan_start.npz and try again with the room empty")
            return
        yaw, dist, (match, inliers) = out
        log.info(f"LIDAR MOUNT ANGLE: {yaw:+.1f} deg  (the LiDAR saw a move of {100 * dist:.1f} cm; match {100 * match:.1f} cm, "
                 f"{100 * inliers:.0f} % agree)")
        log.info("  put it in `lidar_yaw` of the pid_scan_truth block of ros/cc_robot_params.yaml")

    def _report(self, end_pts):
        log = self.get_logger()
        if not START_FILE.exists():
            log.error("no start scan: run with -p mode:=start on the start spot BEFORE the run")
            return
        saved = np.load(START_FILE)
        age_min = (time.time() - float(saved["taken"])) / 60 if "taken" in saved.files else None
        if age_min is not None:
            (log.warn if age_min > 60 else log.info)(f"start scan taken {age_min:.0f} min ago" +
                                                    (": is it from THIS run? (run mode:=start before the run)" if age_min > 60 else ""))
        odom0, odom1 = tuple(saved["odom"]), tuple(self.pose)
        raw = move_in_start_frame(odom0, odom1)
        belief, label = raw, "raw odometry"
        if self.run_log:
            rows = np.genfromtxt(self.run_log, delimiter=",", names=True)
            first, last = rows[0], rows[-1]
            belief = move_in_start_frame((first["x"], first["y"], first["th"]), (last["x"], last["y"], last["th"]))
            label = f"PID belief ({pathlib.Path(self.run_log).name})"
        log.info("matching the end scan to the start scan (up to 30 s on the Pi)...")
        real, match, inliers = real_move(saved["points"], end_pts, belief, self.lidar_yaw)
        dpos, dth = difference(real, belief)
        log.info("RESULT (measured from the start pose; ahead = along the start heading, left = to its left):")
        log.info(f"  REAL (LiDAR)            {_fmt(real)}")
        log.info(f"  {label:<23} {_fmt(belief)}")
        if self.run_log:
            dpos_raw, dth_raw = difference(real, raw)
            log.info(f"  raw odometry            {_fmt(raw)}")
            log.info(f"  REAL - raw odometry:    position {100 * dpos_raw:.1f} cm, heading {math.degrees(dth_raw):+.1f} deg")
        log.info(f"  REAL - {label.split(' (')[0]}: position {100 * dpos:.1f} cm, heading {math.degrees(dth):+.1f} deg")
        ratio = turn_ratio(real, belief, self.turns)
        if ratio is not None:
            log.info(f"  real turn / believed turn = {ratio:.3f}  (for {self.turns:g} whole turn(s) counter-clockwise)")
        log.info(f"  match quality {100 * match:.1f} cm (good if < 5), {100 * inliers:.0f} % of points agree (good if > 30 %)")
        if math.hypot(real[0] - belief[0], real[1] - belief[1]) > 0.3 or match > 0.05 or inliers < 0.3:
            log.warn("  NOT TRUSTWORTHY: the scans match badly or LiDAR and belief differ by more than 30 cm. "
                     "Was someone in the room, or was the robot moved by hand? Keep outputs/pid_scan_start.npz.")


def main():
    rclpy.init()
    node = PidScanTruth()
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
