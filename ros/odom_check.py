#!/usr/bin/env python3
"""Odometry check (no grid needed): does the wheel odometry agree with what the robot REALLY did?

The symbolic controller only knows the pose from /odometry/filtered (wheel encoders only). If the odometry
counts turns or distances wrongly, the robot believes it is somewhere it is not, and the error grows over a run.
This node drives a simple motion, stops when the ODOMETRY says it is done, and prints the odometry's numbers.
It also compares the LiDAR scan taken before with the one taken after (common/scan_rotation.py): the room seen
from the robot is rotated by exactly the angle the robot REALLY turned. So no ruler is needed for the turn.

    spin:  turn on the spot until the odometry says `turns` full turns (default 4)
           python3 ros/odom_check.py --ros-args --params-file ros/cc_symbolic_params.yaml -p mode:=spin
    line:  drive straight until the odometry says `distance` m (default 2.0)
           python3 ros/odom_check.py --ros-args --params-file ros/cc_symbolic_params.yaml -p mode:=line

Parameters (`-p name:=value`): mode (spin|line), turns 4.0, distance 2.0, w 0.8 (rad/s, sign = direction),
v 0.15 (m/s), v_spin 0.0 (m/s; e.g. 0.1 = drive in circles while turning), plus pose_topic / pose_type / cmd_topic / cmd_stamped from the params file.
The commands are NOT calibrated (on purpose: we test the odometry, not the moves). Ctrl+C stops at once.
"""
import collections
import importlib
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from sensor_msgs.msg import LaserScan
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from common.pose_utils import POSE_MSG_TYPES, extract_pose
from common.scan_rotation import average_grids, rotation_between, scan_to_grid

DT = 1.0 / 30
SETTLE_S = 2.0          # standstill after the stop, before the final reading
RAMP_S = 0.7            # speed-up time from rest


class OdomCheck(Node):
    def __init__(self):
        super().__init__("odom_check")
        p = lambda name, default: self.declare_parameter(name, default).value
        pose_topic, self.pose_type = p("pose_topic", "/odometry/filtered"), p("pose_type", "Odometry")
        cmd_topic, self.cmd_stamped = p("cmd_topic", "/cmd_vel"), p("cmd_stamped", False)
        self.mode = str(p("mode", "spin"))
        self.turns, self.distance = float(p("turns", 4.0)), float(p("distance", 2.0))
        self.w, self.v = float(p("w", 0.8)), float(p("v", 0.15))
        self.v_spin = float(p("v_spin", 0.0))      # > 0: turn while driving (circles) instead of on the spot
        if self.mode not in ("spin", "line"):
            raise ValueError("mode must be spin or line")
        module, cls = POSE_MSG_TYPES[self.pose_type]
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(getattr(importlib.import_module(module), cls), pose_topic, self._on_pose, qos)
        scan_topic = str(p("scan_topic", "/scan"))             # "" = do not use the LiDAR
        self.scans = collections.deque(maxlen=5)
        self.start_scan = None
        if scan_topic:
            self.create_subscription(LaserScan, scan_topic, self._on_scan, qos)
        self.pub = self.create_publisher(TwistStamped if self.cmd_stamped else Twist, cmd_topic, 10)
        self.pose = None
        self.start = None           # pose when the motion started
        self.turned = 0.0           # unwrapped heading change (rad)
        self.last_th = None
        self.phase, self.t, self.finished = "wait", 0.0, False
        self.create_timer(DT, self._tick)
        goal = f"{self.turns:g} turns at w={self.w:+.2f}" if self.mode == "spin" else f"{self.distance:g} m at v={self.v:.2f}"
        self.get_logger().info(f"odom check ready: {self.mode}, {goal}, pose={pose_topic}")

    def _on_pose(self, msg):
        x, y, th = extract_pose(msg, self.pose_type)
        if self.last_th is not None and self.phase in ("move", "settle"):
            self.turned += math.atan2(math.sin(th - self.last_th), math.cos(th - self.last_th))
        self.last_th = th
        self.pose = (x, y, th)

    def _on_scan(self, msg):
        self.scans.append(scan_to_grid(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max))

    def _send(self, v, w):
        if self.cmd_stamped:
            m = TwistStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        else:
            m = Twist()
            m.linear.x, m.angular.z = float(v), float(w)
        self.pub.publish(m)

    def stop(self):
        for _ in range(3):
            self._send(0.0, 0.0)

    def _progress(self):
        """(done so far, goal) in the odometry: rad for spin, m along the start heading for line."""
        if self.mode == "spin":
            return abs(self.turned), self.turns * 2 * math.pi
        x0, y0, th0 = self.start
        x, y, _ = self.pose
        return (x - x0) * math.cos(th0) + (y - y0) * math.sin(th0), self.distance

    def _tick(self):
        self.t += DT
        if self.pose is None:
            self.get_logger().warn("waiting for the first pose...", throttle_duration_sec=2.0)
            return
        if self.phase == "wait":                          # 1 s standstill, then remember the start
            self._send(0.0, 0.0)
            if self.t > 1.0:
                self.start, self.turned, self.phase, self.t = self.pose, 0.0, "move", 0.0
                if len(self.scans) >= 3:
                    self.start_scan = average_grids(list(self.scans)[-3:])
                self.get_logger().info("start: odometry (%.3f, %.3f, %.3f). Moving now." % self.start)
            return
        if self.phase == "move":
            done, goal = self._progress()
            left = goal - done
            k = min(self.t / RAMP_S, 1.0)                 # gentle start
            if self.mode == "spin":
                slow = 1.0 if left > 0.5 else max(left / 0.5, 0.35)       # slow down over the last 0.5 rad
                self._send(self.v_spin * k * slow, self.w * k * slow)
            else:
                slow = 1.0 if left > 0.15 else max(left / 0.15, 0.4)      # slow down over the last 15 cm
                self._send(self.v * k * slow, 0.0)
            if left <= 0:
                self.stop()
                self.phase, self.t = "settle", 0.0
                self.scans.clear()                     # only scans taken after the stop count
            return
        if self.phase == "settle":
            self._send(0.0, 0.0)
            if self.t >= SETTLE_S and (self.start_scan is None or len(self.scans) >= 3 or self.t > 5.0):
                self._report()
                self.finished = True

    def _report(self):
        x0, y0, th0 = self.start
        x, y, th = self.pose
        ahead = (x - x0) * math.cos(th0) + (y - y0) * math.sin(th0)
        left = -(x - x0) * math.sin(th0) + (y - y0) * math.cos(th0)
        log = self.get_logger()
        log.info("RESULT (what the ODOMETRY believes, counted from the start):")
        log.info(f"  turned  {self.turned:+.3f} rad = {math.degrees(self.turned):+.1f} deg "
                 f"= {self.turned / (2 * math.pi):+.3f} turns")
        log.info(f"  moved   {100 * ahead:+.1f} cm ahead, {100 * left:+.1f} cm to the left")
        if self.start_scan is not None and len(self.scans) >= 3:
            lidar_deg, quality = rotation_between(self.start_scan, average_grids(list(self.scans)[-3:]))
            odom_rest = math.atan2(math.sin(self.turned), math.cos(self.turned))
            diff = math.radians(lidar_deg) - odom_rest
            diff = math.atan2(math.sin(diff), math.cos(diff))
            real = self.turned + diff
            log.info("LIDAR CHECK (scan before vs scan after, no SLAM):")
            log.info(f"  the robot REALLY ends {lidar_deg:+.1f} deg from its start heading "
                     f"(odometry says {math.degrees(odom_rest):+.1f} deg)  [match quality {100 * quality:.1f} cm, "
                     f"good if < 5]")
            log.info(f"  real turn {math.degrees(real):+.1f} deg vs odometry {math.degrees(self.turned):+.1f} deg"
                     + (f"  ->  real / odometry = {real / self.turned:.3f}" if abs(self.turned) > 0.5 else ""))
            return
        log.warn("no LiDAR scans: measure by hand")
        if self.mode == "spin":
            log.info("  NOW MEASURE: angle between the start tape line and the robot's nose now (+ = more to the left).")
        else:
            log.info("  NOW MEASURE: real distance from the start mark to the robot centre, and how far it ended "
                     "to the left/right of the tape line.")


def main():
    rclpy.init()
    node = OdomCheck()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
