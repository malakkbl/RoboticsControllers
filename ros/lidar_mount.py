#!/usr/bin/env python3
"""Measure how the LiDAR is mounted and save it, in one command. Run it each time the LiDAR was taken off.

    python3 ros/lidar_mount.py --ros-args --params-file ros/cc_symbolic_params.yaml

THE ROBOT DRIVES 1 m STRAIGHT AHEAD: keep 1.5 m free in front of its nose. Windows 1 and 2 must run (LiDAR on).
What it does: scan the room, drive 1 m, scan again, compare (common/lidar_mount.py), then write the angle in both
lidar_yaw lines of ros/cc_symbolic_params.yaml. If the result is doubtful it says NOT SAVED and changes nothing.
Afterwards: put the robot on the start spot and restart windows 1 and 2, as before any grid run.

Parameters (`-p name:=value`): distance 1.0 (m), v 0.15 (m/s), save true (false = only show the angle).
The robot stops by itself if something comes within 25 cm of the LiDAR, if the pose or the scans stop arriving,
if it is not moving, or on Ctrl+C. The LiDAR does not see things lower than itself (cables, feet of chairs).
"""
import collections
import importlib
import math
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan

from common.lidar_mount import measure, save_yaw
from common.pose_utils import POSE_MSG_TYPES, extract_pose
from common.scan_icp import grid_to_points
from common.scan_rotation import average_grids, scan_to_grid

warnings.filterwarnings("ignore", "All-NaN slice")
PARAMS = ROOT / "ros" / "cc_symbolic_params.yaml"
SCANS_FILE = ROOT / "outputs" / "lidar_mount_scans.npz"      # kept to look at a failed measurement
DT = 1.0 / 30
N_SCANS = 10            # 1 s of LiDAR, averaged
STILL_S = 1.0           # standstill before a scan counts
RAMP_S = 0.7            # speed-up time
STALE_S = 0.5           # s without a pose or a scan: stop
STOP_M = 0.25           # something new this close to the LiDAR: stop
WAIT_S = 20.0           # give up if pose or LiDAR never come


class LidarMount(Node):
    def __init__(self):
        super().__init__("lidar_mount")
        p = lambda name, default: self.declare_parameter(name, default).value
        # defaults = the CC robot, so the program also works without a section of its own in the params file
        pose_topic, self.pose_type = p("pose_topic", "/odometry/filtered"), p("pose_type", "Odometry")
        cmd_topic, self.cmd_stamped = p("cmd_topic", "/cmd_vel"), p("cmd_stamped", False)
        self.distance, self.v, self.save = float(p("distance", 1.0)), float(p("v", 0.15)), bool(p("save", True))
        if not (0.5 <= self.distance <= 2.0 and 0.05 <= self.v <= 0.2):
            raise ValueError("distance must be 0.5 to 2.0 m and v 0.05 to 0.2 m/s")
        module, cls = POSE_MSG_TYPES[self.pose_type]
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        self.create_subscription(getattr(importlib.import_module(module), cls), pose_topic, self._on_pose, qos)
        self.create_subscription(LaserScan, str(p("scan_topic", "/scan")), self._on_scan, qos)
        self.pub = self.create_publisher(TwistStamped if self.cmd_stamped else Twist, cmd_topic, 10)
        self.pose = self.pose_t = self.scan_t = self.still_pose = None
        self.scans = collections.deque(maxlen=N_SCANS)
        self.phase, self.phase_t, self.still_t = "first scan", self._now(), self._now()
        self.start_pose = self.start_grid = None
        self.finished, self.ok = False, False
        self.create_timer(DT, self._tick)
        self.get_logger().info(f"measuring the LiDAR angle: the robot will drive {self.distance:g} m STRAIGHT AHEAD. "
                               "Keep the way free and stand still.")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pose(self, msg):
        pose = extract_pose(msg, self.pose_type)
        if all(math.isfinite(c) for c in pose):
            self.pose, self.pose_t = pose, self._now()

    def _on_scan(self, msg):
        self.scan_t = self._now()
        self.scans.append(scan_to_grid(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max))

    def _send(self, v):
        msg = TwistStamped() if self.cmd_stamped else Twist()
        if self.cmd_stamped:
            msg.header.stamp = self.get_clock().now().to_msg()
        (msg.twist if self.cmd_stamped else msg).linear.x = float(v)
        self.pub.publish(msg)

    def stop(self):
        for _ in range(3):
            self._send(0.0)

    def _fail(self, why):
        self.stop()
        self.get_logger().error(f"NOT SAVED: {why}. The old angle is still in {PARAMS.name}.")
        self.finished = True

    def _next(self, phase):
        self.phase, self.phase_t, self.still_t, self.still_pose = phase, self._now(), self._now(), None
        self.scans.clear()

    def _standing_scan(self):
        """Averaged scan once the robot has stood still long enough, else None."""
        now, (x, y, th) = self._now(), self.pose
        if self.still_pose is None or math.hypot(x - self.still_pose[0], y - self.still_pose[1]) > 0.003 \
                or abs(math.remainder(th - self.still_pose[2], 2 * math.pi)) > 0.01:
            self.still_pose, self.still_t = self.pose, now
        if now - self.still_t < STILL_S:
            self.scans.clear()                               # only scans taken at standstill count
        return average_grids(list(self.scans)) if len(self.scans) == N_SCANS else None

    def _moved(self):
        """(ahead, left, turn) since the start, from the wheels, seen from the start pose."""
        (x0, y0, th0), (x, y, th) = self.start_pose, self.pose
        c, s = math.cos(th0), math.sin(th0)
        return c * (x - x0) + s * (y - y0), -s * (x - x0) + c * (y - y0), math.remainder(th - th0, 2 * math.pi)

    def _blocked(self):
        """Something new close to the LiDAR, in any direction (we do not know yet where the nose is)."""
        if not self.scans:
            return False
        near = self.scans[-1] < STOP_M
        seen_before = self.start_grid < STOP_M + 0.05        # e.g. a cable of the robot itself
        return int(np.sum(near & ~seen_before)) >= 8         # 8 x 0.25 deg = 2 deg wide

    def _tick(self):
        if self.finished:
            return
        now, log = self._now(), self.get_logger()
        t = now - self.phase_t
        fresh = self.pose_t is not None and self.scan_t is not None and \
            now - self.pose_t < STALE_S and now - self.scan_t < STALE_S
        if self.phase == "drive":
            self._drive(t, fresh)
            return
        self._send(0.0)
        grid = self._standing_scan() if fresh else None
        if grid is None:
            if t > WAIT_S:
                missing = [n for n, s in (("position (window 1)", self.pose_t), ("LiDAR (window 2)", self.scan_t))
                           if s is None or now - s > STALE_S]
                self._fail("no data from the " + " and the ".join(missing) if missing else "the robot never stood still")
            return
        if np.isfinite(grid).sum() < 400:                    # 100 deg of walls seen, out of 360
            self._fail("the LiDAR sees too few walls here")
        elif self.phase == "first scan":
            self.start_grid, self.start_pose = grid, self.pose
            log.info("first scan done. DRIVING NOW.")
            self._next("drive")
        else:
            self._finish(grid)

    def _drive(self, t, fresh):
        if not fresh:
            self._fail("the position or the LiDAR stopped arriving during the drive")
            return
        if self._blocked():
            self._fail(f"something came within {100 * STOP_M:.0f} cm of the LiDAR, so the robot stopped")
            return
        ahead, left, turn = self._moved()
        if t > 3.0 and ahead < 0.05:
            self._fail("the wheels are not turning (motor power on? windows 1 and 2 running?)")
        elif t > 3 * self.distance / self.v:
            self._fail("the drive took too long")
        elif abs(turn) > 0.3 or abs(left) > 0.2:
            self._fail("the robot is not driving straight")
        elif ahead >= self.distance:
            self.stop()
            self.get_logger().info("drive done. Second scan...")
            self._next("second scan")
        else:
            rest = self.distance - ahead
            slow = 1.0 if rest > 0.15 else max(rest / 0.15, 0.4)
            self._send(self.v * min(t / RAMP_S, 1.0) * slow)

    def _finish(self, end_grid):
        log = self.get_logger()
        self.finished = True
        move = self._moved()
        start, end = grid_to_points(self.start_grid), grid_to_points(end_grid)
        try:                                                 # a full disk must not cost us the measurement
            SCANS_FILE.parent.mkdir(exist_ok=True)
            np.savez(SCANS_FILE, start=start, end=end, move=np.array(move))
        except OSError as e:
            log.warn(f"could not keep the scans: {e}")
        log.info("comparing the two scans (up to half a minute)...")
        yaw, info, problems = measure(start, end, move)
        if yaw is not None:
            log.info(f"LIDAR MOUNT ANGLE: {yaw:+.1f} deg  (match {100 * info['match']:.1f} cm, "
                     f"{100 * info['agree']:.0f} % agree, LiDAR saw {100 * info['dist']:.1f} cm, "
                     f"wheels {100 * math.hypot(move[0], move[1]):.1f} cm)")
        if problems:
            self._fail("; ".join(problems))
            return
        if not self.save:
            log.info("save is false: nothing written")
            self.ok = True
            return
        try:
            old = save_yaw(PARAMS, yaw)
        except (OSError, ValueError, AttributeError, KeyError, TypeError) as e:
            self._fail(f"could not write the angle: {e}")
            return
        log.info(f"SAVED: lidar_yaw {', '.join(old)} -> {yaw:.1f} in ros/{PARAMS.name}. Now put the robot on the "
                 "start spot and restart windows 1 and 2.")
        self.ok = True


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # so Ctrl+C can still send zero speed
    node = LidarMount()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        node.get_logger().warn("stopped by Ctrl+C: NOT SAVED")
    finally:
        if rclpy.ok():
            node.stop()
        ok = node.ok
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
