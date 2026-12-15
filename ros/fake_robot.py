#!/usr/bin/env python3
"""A pretend robot for testing ros/pid_node.py with no hardware.

Runs the same simulator as the notebook (common/robot.py: limits, latency, noisy pose) behind ROS topics:
    listens   /cmd_vel    (Twist)
    publishes /robot_pose (PoseStamped, noisy like a real pose source)
              or, with pose_type:=Odometry pose_topic:=/odometry/filtered, an Odometry message like the real robot's EKF

Like the real Pi, it zeroes the speed if no command arrives for 0.5 s.

Parameters:  start_pose [x, y, theta] (default [0, 0, 0]);  drop_pose_after seconds (default -1 = never):
after that time it stops publishing the pose, to test the node's stale-pose watchdog.

To test the LiDAR checks (ros/odom_check.py, ros/pid_scan_truth.py) without the robot:
  odo_turn_gain  1.0   the published odometry turns this many times what the robot really turns (the real CC robot
                       turns about 4.5 % less than its wheels say: gain 1 / 0.955 = 1.047). Distances stay right.
  lidar          false publish a made-up LiDAR (/scan, 10 Hz) looking at the room of common/fake_world.py from the TRUE pose
  lidar_yaw      0.0   how that LiDAR is turned on the robot (deg, + = left)
The TRUE pose is always published on /truth_pose (PoseStamped), so a test can compare it with what a tool reports.
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from common.config import load_config
from common.fake_world import lidar_ranges
from common.robot import DiffDriveSim, wrap


class FakeRobot(Node):
    def __init__(self):
        super().__init__("fake_robot")
        start = list(self.declare_parameter("start_pose", [0.0, 0.0, 0.0]).value)
        self.drop_after = self.declare_parameter("drop_pose_after", -1.0).value
        self.sim = DiffDriveSim(load_config(), start)
        self.v_cmd = self.w_cmd = 0.0
        self.last_cmd_time = None
        self.t0 = self.get_clock().now()
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self.odom = self.declare_parameter("pose_type", "PoseStamped").value == "Odometry"
        topic = self.declare_parameter("pose_topic", "/robot_pose").value
        self.pose_pub = self.create_publisher(Odometry if self.odom else PoseStamped, topic, 10)
        self.odo_gain = float(self.declare_parameter("odo_turn_gain", 1.0, ParameterDescriptor(dynamic_typing=True)).value)
        self.odo = [float(v) for v in start]                              # the odometry's own pose (only used if the gain != 1)
        self.truth_pub = self.create_publisher(PoseStamped, "/truth_pose", 10)
        self.lidar_yaw = float(self.declare_parameter("lidar_yaw", 0.0, ParameterDescriptor(dynamic_typing=True)).value)
        if self.declare_parameter("lidar", False).value:
            self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
            self.create_timer(0.1, self._scan_tick)
        self.create_timer(self.sim.dt, self._tick)
        self.get_logger().info(f"fake robot at {start}" + (f", odometry turns x{self.odo_gain:.3f}" if self.odo_gain != 1.0 else ""))

    def _on_cmd(self, msg):
        self.v_cmd, self.w_cmd = msg.linear.x, msg.angular.z
        self.last_cmd_time = self.get_clock().now()

    def _tick(self):
        now = self.get_clock().now()
        if self.last_cmd_time is None or (now - self.last_cmd_time).nanoseconds * 1e-9 > 0.5:
            self.v_cmd = self.w_cmd = 0.0                                  # the Pi's 0.5 s command timeout
        before = self.sim.true_pose
        self.sim.step(self.v_cmd, self.w_cmd)
        after = self.sim.true_pose
        self._truth(now, after)
        if self.odo_gain != 1.0:                                           # odometry that over/under-reports turns
            dth = wrap(after[2] - before[2])
            mid = before[2] + dth / 2
            ds = (after[0] - before[0]) * math.cos(mid) + (after[1] - before[1]) * math.sin(mid)
            g = self.odo_gain * dth
            self.odo[0] += ds * math.cos(self.odo[2] + g / 2)
            self.odo[1] += ds * math.sin(self.odo[2] + g / 2)
            self.odo[2] = wrap(self.odo[2] + g)
        if self.drop_after >= 0 and (now - self.t0).nanoseconds * 1e-9 > self.drop_after:
            return                                                         # simulate a dead pose source
        if self.odo_gain != 1.0:
            rng, s = self.sim.rng, self.sim
            x, y, th = (self.odo[0] + rng.normal(0, s.pos_std), self.odo[1] + rng.normal(0, s.pos_std),
                        wrap(self.odo[2] + rng.normal(0, s.yaw_std)))
        else:
            x, y, th = self.sim.measure()
        msg = Odometry() if self.odom else PoseStamped()
        msg.header.stamp, msg.header.frame_id = now.to_msg(), "odom" if self.odom else "map"
        pose = msg.pose.pose if self.odom else msg.pose
        pose.position.x, pose.position.y = float(x), float(y)
        pose.orientation.z, pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        self.pose_pub.publish(msg)

    def _truth(self, now, pose):
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = now.to_msg(), "world"
        msg.pose.position.x, msg.pose.position.y = float(pose[0]), float(pose[1])
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
        self.truth_pub.publish(msg)

    def _scan_tick(self):
        n = 360
        msg = LaserScan()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), "base_laser"
        msg.angle_min, msg.angle_max, msg.angle_increment = 0.0, 2 * math.pi * (n - 1) / n, 2 * math.pi / n
        msg.range_min, msg.range_max = 0.05, 12.0
        msg.ranges = [float(r) for r in lidar_ranges(self.sim.true_pose, self.sim.rng, n, yaw_deg=self.lidar_yaw)]
        self.scan_pub.publish(msg)


def main():
    rclpy.init()
    node = FakeRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
