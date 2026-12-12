#!/usr/bin/env python3
"""ROS 2 node: runs the symbolic controller (controllers/symbolic/) on a real robot. Built like ros/pid_node.py.

    /odometry/filtered (pose)  ->  odom_to_grid  ->  SymbolicController.step()  ->  /cmd_vel (Twist)

All the decisions are in controllers/symbolic/hardware.py (SymbolicDriver), tested without ROS by
tests/check_symbolic_hw2.py. This file only receives poses, calls the driver 30 times a second and publishes (v, w).

Run (on the robot, settings of the CC robot):
    python3 ros/symbolic_node.py --ros-args --params-file ros/cc_symbolic_params.yaml -p dry_run:=true

Before a run: the robot stands on the start spot of the taped grid (problem.yaml start_pose), and the EKF was
(re)started there, so the odometry reads about (0, 0, 0). See controllers/symbolic/frames.py.

Parameters (all optional; set with `-p name:=value`):
    pose_topic    /robot_pose      topic with the robot pose (the CC robot: /odometry/filtered, see the params file)
    pose_type     PoseStamped      PoseStamped | Pose | PoseWithCovarianceStamped | Odometry | Pose2D
    cmd_topic     /cmd_vel         topic the robot listens to
    cmd_stamped   false            true -> publish TwistStamped instead of Twist
    dry_run       false            decide and log everything but publish ZERO speed (the robot does not move)
    pose_timeout  0.3              s without a new pose before the robot is stopped
    max_time      300.0            s, safety stop (the simulator needs about 70 s for the task)
    calibration_file ""            step 4b gains. Empty = controllers/symbolic/calibration.yaml (if it exists), "off" = none
    log_file      ""               trajectory csv (grid frame). Empty = outputs/symbolic_<date>_<time>.csv, "off" = none
    live_file     ""               stream for tools/live_plot.py. Empty = outputs/live.csv, "off" = none
    config_file   ""               other config yaml (default: the project's config.yaml)

Safety: zero speed when the pose is stale, when the task is done, when the robot is lost (no sign), after max_time,
and on Ctrl+C.
"""
import importlib
import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))     # project root -> `common`, `controllers`

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from common.config import load_config
from common.odom_correction import HeadingCorrection
from common.lidar_localizer import LidarLocalizer
from common.scan_rotation import scan_to_grid
from common.pose_utils import POSE_MSG_TYPES, extract_pose
from controllers.symbolic.hardware import SymbolicDriver


def _calibration_path(value, log):
    """'' -> controllers/symbolic/calibration.yaml if it exists, 'off' -> none, else that file (step 4b)."""
    if value is False or str(value).lower() in ("off", "none", "false"):
        return None
    if isinstance(value, str) and value:
        p = pathlib.Path(value)
        return p if p.is_absolute() else ROOT / p
    p = ROOT / "controllers" / "symbolic" / "calibration.yaml"
    if not p.exists():
        log.warn("no controllers/symbolic/calibration.yaml: commands are NOT calibrated")
        return None
    return p


def _off(value):
    return value is False or str(value).lower() in ("off", "none", "false")


def _out_path(value, default_name):
    if isinstance(value, str) and value:
        p = pathlib.Path(value)
        return p if p.is_absolute() else ROOT / p
    return ROOT / "outputs" / default_name


class SymbolicNode(Node):
    def __init__(self):
        super().__init__("symbolic_controller")
        p = lambda name, default: self.declare_parameter(name, default).value
        pose_topic, self.pose_type = p("pose_topic", "/robot_pose"), p("pose_type", "PoseStamped")
        # turn correction of the wheel odometry (common/odom_correction.py); 1.0 = none
        self.heading_corr = HeadingCorrection(float(p("heading_scale", 1.0)))
        # LiDAR position fix at every stop (common/lidar_localizer.py); lidar_yaw = how the LiDAR is turned on the robot
        self.loc = LidarLocalizer(float(p("lidar_yaw", 0.0)), threaded=bool(p("lidar_threaded", True))) \
            if bool(p("lidar_localize", False)) else None
        scan_topic = str(p("scan_topic", "/scan"))
        self.wait_map_since = None
        cmd_topic, self.cmd_stamped = p("cmd_topic", "/cmd_vel"), p("cmd_stamped", False)
        self.pose_timeout, self.dry_run = p("pose_timeout", 0.3), p("dry_run", False)
        max_time, config_file = p("max_time", 300.0), p("config_file", "")
        # dynamic typing: ROS reads `-p log_file:=off` as the boolean False, so accept text and booleans
        log_file = self.declare_parameter("log_file", "", ParameterDescriptor(dynamic_typing=True)).value
        live_file = self.declare_parameter("live_file", "", ParameterDescriptor(dynamic_typing=True)).value
        cal_file = self.declare_parameter("calibration_file", "", ParameterDescriptor(dynamic_typing=True)).value
        if self.pose_type not in POSE_MSG_TYPES:
            raise ValueError(f"pose_type must be one of {list(POSE_MSG_TYPES)}, got {self.pose_type!r}")

        cfg = load_config(config_file or None)
        self.get_logger().info("loading the signs (a few minutes on the Pi if outputs/symbolic_cache/ is empty)...")
        t = time.time()
        cal_path = _calibration_path(cal_file, self.get_logger())
        self.driver = SymbolicDriver(cfg, max_time=max_time, verbose=False, calibration_file=cal_path)
        self.get_logger().info(f"command calibration: {cal_path or 'none'}")
        self.get_logger().info(f"signs ready in {time.time() - t:.1f} s")
        self.dt = self.driver.dt

        module, cls = POSE_MSG_TYPES[self.pose_type]
        msg_type = getattr(importlib.import_module(module), cls)
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(msg_type, pose_topic, self._on_pose, qos)
        if self.loc is not None:
            from sensor_msgs.msg import LaserScan
            self.create_subscription(LaserScan, scan_topic, self._on_scan, qos)
        self.cmd_pub = self.create_publisher(TwistStamped if self.cmd_stamped else Twist, cmd_topic, 10)

        self.log_path = None if _off(log_file) else _out_path(log_file, time.strftime("symbolic_%Y%m%d_%H%M%S.csv"))
        self.live_path = None if _off(live_file) else _out_path(live_file, "live.csv")
        self.live, self.log_saved = None, False
        self.pose, self.last_pose_time = None, None
        self.finished = False
        self.create_timer(self.dt, self._tick)
        s = self.driver.start
        self.get_logger().info(
            f"symbolic node ready: pose={pose_topic} ({self.pose_type}) cmd={cmd_topic} rate={1 / self.dt:.0f} Hz, "
            f"task {' -> '.join(self.driver.world.spec['visit_in_order'])}, grid start ({s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f})"
            f"{'  ** DRY RUN: publishing zero **' if self.dry_run else ''}")

    # ---- input / output -----------------------------------------------------------------
    def _on_pose(self, msg):
        try:
            pose = extract_pose(msg, self.pose_type)
        except Exception as e:                                        # wrong pose_type for this topic
            self.get_logger().error(f"cannot read pose message: {e}", throttle_duration_sec=2.0)
            return
        if not all(math.isfinite(v) for v in pose):
            self.get_logger().warn("ignoring non-finite pose", throttle_duration_sec=2.0)
            return
        odom = self.heading_corr.update(pose)
        self.last_pose_time = self.get_clock().now()
        if self.loc is not None:
            odom = self.loc.pose(odom, self.last_pose_time.nanoseconds * 1e-9)
        self.pose = np.array(odom)

    def _on_scan(self, msg):
        self.loc.scan(scan_to_grid(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max),
                      self.get_clock().now().nanoseconds * 1e-9)

    def _publish(self, v, w):
        if self.cmd_stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        else:
            msg = Twist()
            msg.linear.x, msg.angular.z = float(v), float(w)
        self.cmd_pub.publish(msg)

    def stop(self):
        """Zero speed, a few times in case a message is lost."""
        for _ in range(3):
            self._publish(0.0, 0.0)

    # ---- control loop -------------------------------------------------------------------
    def _tick(self):
        if self.finished:
            return
        now = self.get_clock().now()
        if self.pose is None:
            self.get_logger().warn("waiting for the first pose on the pose topic...", throttle_duration_sec=2.0)
            return
        if self.loc is not None:
            for e in self.loc.take_events():
                self.get_logger().info(e)
            if not self.loc.ready and self.driver.t0 is None:          # first: a scan of the room on the start spot
                self.wait_map_since = self.wait_map_since or now.nanoseconds * 1e-9
                if now.nanoseconds * 1e-9 - self.wait_map_since < 5.0:
                    self.get_logger().info("lidar: taking the start scan...", throttle_duration_sec=1.0)
                    self._publish(0.0, 0.0)
                    return
                self.get_logger().warn("lidar: no start scan after 5 s (is the LiDAR on?): running on odometry only")
                self.loc = None
        age = (now - self.last_pose_time).nanoseconds * 1e-9
        started, n_rows = self.driver.t0 is not None, len(self.driver.rows)
        v, w, events = self.driver.tick(self.pose, age <= self.pose_timeout, now.nanoseconds * 1e-9)
        for e in events:
            # two separate calls: rclpy refuses one call site that logs at two different levels
            if "WARNING" in e or "lost" in e.lower():
                self.get_logger().warn(e)
            else:
                self.get_logger().info(e)
        if age > self.pose_timeout:
            self.get_logger().warn(f"pose is stale ({age:.2f} s old): publishing zero speed", throttle_duration_sec=1.0)
        if not started and self.driver.t0 is not None:
            self._open_live()
        if len(self.driver.rows) > n_rows and self.live is not None:
            self._live_row(self.driver.rows[-1])
        if self.driver.finished:
            self.finished = True
            if self.loc is not None:
                self.get_logger().info(f"lidar: {self.loc.n_fix} fixes used, {self.loc.n_reject} rejected")
        self._publish(0.0, 0.0) if self.dry_run else self._publish(v, w)

    # ---- files --------------------------------------------------------------------------
    def _open_live(self):
        """Same format as ros/pid_node.py, so tools/live_plot.py works unchanged: the reference line is
        start -> A -> B -> target, the 'heading_err' column holds the mode, 'cte' the distance to that line."""
        if self.live_path is None:
            return
        try:
            self.live_path.parent.mkdir(parents=True, exist_ok=True)
            self.live = open(self.live_path, "w", buffering=1)
            self.live.write(time.strftime("RUN,%Y-%m-%d %H:%M:%S\n"))
            for x, y in list(self.driver.path.xy[::5]) + [self.driver.path.xy[-1]]:
                self.live.write(f"P,{x:.4f},{y:.4f}\n")
        except OSError as e:
            self.get_logger().warn(f"cannot write the live file {self.live_path}: {e}")
            self.live = None

    def _live_row(self, row):
        t, x, y, th, v, w, mode, tx, ty = row[:9]
        cte = self.driver.path.cross_track(np.array([x, y]))
        try:
            self.live.write("T," + ",".join(f"{val:.4f}" for val in (t, x, y, th, v, w, mode, tx, ty, cte)) + "\n")
        except OSError:
            self.live = None

    def save_log(self):
        if self.live is not None:
            self.live.close()
            self.live = None
        if self.log_saved or self.log_path is None or not self.driver.rows:
            return
        self.log_saved = True
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(self.log_path, np.array(self.driver.rows), delimiter=",", header=SymbolicDriver.COLUMNS,
                   comments="", fmt="%.5f")
        self.get_logger().info(f"trajectory saved to {self.log_path} (grid frame)")


def main():
    rclpy.init()
    node = SymbolicNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.save_log()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
