#!/usr/bin/env python3
"""ROS 2 node for hardware steps 3 and 4: plays the symbolic controller's 14 moves one by one and measures each.
All the logic is in controllers/symbolic/move_check.py (tested without ROS by tests/check_symbolic_hw3.py).

    step 3, wheels LIFTED:   python3 ros/symbolic_move_check.py --ros-args --params-file ros/cc_symbolic_params.yaml
    step 4, on the FLOOR:    same command, -p repeats:=3   (needs about 1.2 m clear ahead and to the sides)

Every move: stand still 1 s, play the move (1.5 s), compare the odometry with the end the model predicts.
At the end it prints a SUMMARY and saves outputs/move_check_<date>_<time>.csv.

Parameters (set with `-p name:=value`):
    pose_topic / pose_type / cmd_topic / cmd_stamped    as in ros/symbolic_node.py (the params file sets the CC robot's)
    moves         ""      move numbers to play, e.g. "0,1" (empty = all 14, each turn followed by its mirror)
    repeats       1       how many times the list is played
    pause         1.0     s standing still before each move
    calibration_file ""   step 4b gains. Empty = controllers/symbolic/calibration.yaml (if it exists), "off" = none
    pose_timeout  0.3     s without a new pose -> stop the check
    log_file      ""      results csv. Empty = outputs/move_check_<date>_<time>.csv, "off" = none
    config_file   ""      other config yaml
Ctrl+C stops it at once (zero speed).
"""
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
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from common.config import load_config
from common.odom_correction import HeadingCorrection
from common.pose_utils import POSE_MSG_TYPES, extract_pose
from controllers.symbolic.move_check import MoveChecker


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


class MoveCheckNode(Node):
    def __init__(self):
        super().__init__("symbolic_move_check")
        p = lambda name, default: self.declare_parameter(name, default).value
        pose_topic, self.pose_type = p("pose_topic", "/robot_pose"), p("pose_type", "PoseStamped")
        # turn correction of the wheel odometry (common/odom_correction.py); 1.0 = none
        self.heading_corr = HeadingCorrection(float(p("heading_scale", 1.0)))
        cmd_topic, self.cmd_stamped = p("cmd_topic", "/cmd_vel"), p("cmd_stamped", False)
        moves, repeats, pause = str(p("moves", "")), int(p("repeats", 1)), float(p("pause", 1.0))
        self.pose_timeout, config_file = p("pose_timeout", 0.3), p("config_file", "")
        log_file = self.declare_parameter("log_file", "", ParameterDescriptor(dynamic_typing=True)).value
        cal_file = self.declare_parameter("calibration_file", "", ParameterDescriptor(dynamic_typing=True)).value
        if self.pose_type not in POSE_MSG_TYPES:
            raise ValueError(f"pose_type must be one of {list(POSE_MSG_TYPES)}, got {self.pose_type!r}")

        cfg = load_config(config_file or None)
        order = [int(m) for m in moves.replace(" ", "").split(",") if m] or None
        cal_path = _calibration_path(cal_file, self.get_logger())
        self.chk = MoveChecker(cfg, moves=order, repeats=repeats, pause=pause, calibration_file=cal_path)
        self.get_logger().info(f"command calibration: {cal_path or 'none'}")
        if log_file is False or str(log_file).lower() in ("off", "none", "false"):
            self.log_path = None
        else:
            self.log_path = pathlib.Path(log_file) if isinstance(log_file, str) and log_file else \
                ROOT / "outputs" / time.strftime("move_check_%Y%m%d_%H%M%S.csv")
            if not self.log_path.is_absolute():
                self.log_path = ROOT / self.log_path

        module, cls = POSE_MSG_TYPES[self.pose_type]
        msg_type = getattr(importlib.import_module(module), cls)
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(msg_type, pose_topic, self._on_pose, qos)
        self.cmd_pub = self.create_publisher(TwistStamped if self.cmd_stamped else Twist, cmd_topic, 10)
        self.pose, self.last_pose_time, self.finished, self.saved = None, None, False, False
        self.create_timer(self.chk.dt, self._tick)
        n = len(self.chk.plan)
        self.get_logger().info(f"move check ready: {n} moves, about {n * (1.5 + pause):.0f} s. "
                               f"pose={pose_topic} ({self.pose_type}) cmd={cmd_topic}")

    def _on_pose(self, msg):
        try:
            pose = extract_pose(msg, self.pose_type)
        except Exception as e:
            self.get_logger().error(f"cannot read pose message: {e}", throttle_duration_sec=2.0)
            return
        if all(math.isfinite(v) for v in pose):
            self.pose, self.last_pose_time = np.array(self.heading_corr.update(pose)), self.get_clock().now()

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
        for _ in range(3):
            self._publish(0.0, 0.0)

    def _tick(self):
        if self.finished:
            return
        if self.pose is None:
            self.get_logger().warn("waiting for the first pose on the pose topic...", throttle_duration_sec=2.0)
            return
        age = (self.get_clock().now() - self.last_pose_time).nanoseconds * 1e-9
        v, w, events = self.chk.tick(self.pose, age <= self.pose_timeout)
        for e in events:
            for line in e.splitlines():
                self.get_logger().info(line)
        self._publish(v, w)
        if self.chk.finished:
            self.finished = True

    def save(self):
        if self.saved or self.log_path is None or not self.chk.results:
            return
        self.saved = True
        if not self.chk.finished:
            for line in self.chk.summary().splitlines():
                self.get_logger().info(line)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(self.log_path, np.array(self.chk.rows(), float), delimiter=",", header=MoveChecker.COLUMNS,
                   comments="", fmt="%.5f")
        self.get_logger().info(f"results saved to {self.log_path}")


def main():
    rclpy.init()
    node = MoveCheckNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
