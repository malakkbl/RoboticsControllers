#!/usr/bin/env python3
"""ROS 2 node: runs controllers/pid.py on a real robot.

    /robot_pose (pose message)  ->  PIDPathTracker.step()  ->  /cmd_vel (Twist)

Run from anywhere (it finds the project root itself):
    python3 ros/pid_node.py --ros-args -p path_file:=paths/line_1m.csv -p v_ref:=0.08 -p dry_run:=true

Parameters (all optional; set with `-p name:=value`):
    pose_topic    /robot_pose      topic that publishes the robot pose            TO CONFIRM on the robot
    pose_type     PoseStamped      PoseStamped | Pose | PoseWithCovarianceStamped | Odometry | Pose2D
    cmd_topic     /cmd_vel         topic the robot listens to                     TO CONFIRM on the robot
    cmd_stamped   false            true -> publish TwistStamped instead of Twist
    path_file     ""               waypoint file (.csv/.yaml). Empty -> use the preset `path_name` from config.yaml
    path_name     line             preset used when path_file is empty
    path_frame    absolute         absolute: path coordinates are in the pose frame, used as they are
                                   robot_start: the path is shifted so its first point is where the robot is now
                                   (translation only, the path is not rotated)
    corner_radius -1               rounding radius for sharp path corners, in m. -1 = use smoothing.corner_radius from
                                   config.yaml, 0 = off (follow the corners as given)
    v_ref         0.0              cruise speed override in m/s (0 = use config.yaml). Use a low value for first tests
    dry_run       false            compute and log commands but publish ZERO speed (safe check of the whole chain)
    log_file      ""               where to save the trajectory of the run (csv; the reference path goes to <name>_path.csv).
                                   Empty = outputs/run_<date>_<time>.csv, "off" = do not save. Plot it with tools/plot_run.py
    live_file     ""               a text stream of the run for tools/live_plot.py (reference path + one line per control step,
                                   rewritten at the start of every run). Empty = outputs/live.csv, "off" = do not write it
    heading_scale 1.0              multiply every heading CHANGE of the odometry by this before the controller sees the pose
    heading_scale_right            own factor for right turns (heading_scale is then the left one); not set = the same
                                   (common/odom_correction.py; distances are kept). The CC robot really turns about 4.5 % less
                                   than its wheels say: measure it with ros/odom_check.py (Hardware.md, "LiDAR check"), then 0.955.
                                   1.0 = off. The log, the live picture and /pid/target then use the corrected pose.
    pose_timeout  0.3              s without a new pose before the robot is stopped
    config_file   ""               other config yaml (default: the project's config.yaml)

For live viewers (Foxglove, RViz) it also publishes the path it follows on /pid/path (nav_msgs/Path, latched, frame of the
pose) and the point it is aiming at on /pid/target (geometry_msgs/PointStamped, every control step).

Safety behaviour: zero speed is published when the pose is stale, when the goal is reached, when
max_time (config sim.max_time) is exceeded, and on shutdown (Ctrl+C).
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
from geometry_msgs.msg import PointStamped, PoseStamped, Twist, TwistStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from common.config import load_config
from common.odom_correction import HeadingCorrection
from common.paths import make_path, path_from_file, translate_path
from common.pose_utils import POSE_MSG_TYPES, extract_pose
from controllers.pid import PIDPathTracker


class PIDNode(Node):
    def __init__(self):
        super().__init__("pid_path_tracker")
        p = lambda name, default: self.declare_parameter(name, default).value
        pose_topic, self.pose_type = p("pose_topic", "/robot_pose"), p("pose_type", "PoseStamped")
        cmd_topic, self.cmd_stamped = p("cmd_topic", "/cmd_vel"), p("cmd_stamped", False)
        self.path_file, path_name = p("path_file", ""), p("path_name", "line")
        self.path_frame = p("path_frame", "absolute")
        self.pose_timeout, self.dry_run = p("pose_timeout", 0.3), p("dry_run", False)
        v_ref, config_file = p("v_ref", 0.0), p("config_file", "")
        corner_radius = p("corner_radius", -1.0)
        heading_scale = float(self.declare_parameter("heading_scale", 1.0, ParameterDescriptor(dynamic_typing=True)).value)   # `1` or `1.0`
        right = float(self.declare_parameter("heading_scale_right", -1.0, ParameterDescriptor(dynamic_typing=True)).value)
        heading_scale_right = right if right > 0 else heading_scale              # not given: same factor both ways
        # dynamic typing: ROS reads `-p log_file:=off` as the boolean False, so accept text and booleans
        log_file = self.declare_parameter("log_file", "", ParameterDescriptor(dynamic_typing=True)).value
        live_file = self.declare_parameter("live_file", "", ParameterDescriptor(dynamic_typing=True)).value

        if self.pose_type not in POSE_MSG_TYPES:
            raise ValueError(f"pose_type must be one of {list(POSE_MSG_TYPES)}, got {self.pose_type!r}")
        if self.path_frame not in ("absolute", "robot_start"):
            raise ValueError("path_frame must be 'absolute' or 'robot_start'")

        self.cfg = load_config(config_file or None)
        if v_ref > 0:
            self.cfg["controllers"]["pid"]["v_ref"] = float(v_ref)
        self.dt = 1.0 / self.cfg["robot"]["control_rate_hz"]
        self.max_time = float(self.cfg["sim"]["max_time"])
        self.ctrl = PIDPathTracker(self.cfg)

        # build the path now so a bad file fails at startup, not in the middle of a run
        radius = float(self.cfg.get("smoothing", {}).get("corner_radius", 0.0)) if corner_radius < 0 else corner_radius
        self.base_path = (path_from_file(self.path_file, corner_radius=radius) if self.path_file
                          else make_path(self.cfg["paths"][path_name], corner_radius=radius))

        module, cls = POSE_MSG_TYPES[self.pose_type]
        msg_type = getattr(importlib.import_module(module), cls)
        # best-effort + small queue: compatible with both reliable and best-effort publishers, and never replays old poses
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(msg_type, pose_topic, self._on_pose, qos)
        self.cmd_pub = self.create_publisher(TwistStamped if self.cmd_stamped else Twist, cmd_topic, 10)
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)      # late subscribers still get the path
        self.path_pub = self.create_publisher(PathMsg, "/pid/path", latched)
        self.target_pub = self.create_publisher(PointStamped, "/pid/target", 10)
        self.frame_id = "odom"        # replaced by the frame name in the pose messages; a label only, the path is in the pose's own frame
        self.rows, self.path_used, self.log_saved = [], None, False
        self.live, self.live_path = None, None
        if not (live_file is False or str(live_file).lower() in ("off", "none", "false")):
            self.live_path = pathlib.Path(live_file) if isinstance(live_file, str) and live_file else ROOT / "outputs" / "live.csv"
            if not self.live_path.is_absolute():
                self.live_path = ROOT / self.live_path
        if log_file is False or str(log_file).lower() in ("off", "none", "false"):
            self.log_path = None
        else:
            self.log_path = pathlib.Path(log_file) if isinstance(log_file, str) and log_file else ROOT / "outputs" / time.strftime("run_%Y%m%d_%H%M%S.csv")
            if not self.log_path.is_absolute():
                self.log_path = ROOT / self.log_path

        self.corr = HeadingCorrection(heading_scale, heading_scale_right) if (heading_scale, heading_scale_right) != (1.0, 1.0) else None
        self.pose = None            # latest [x, y, theta]
        self.last_pose_time = None
        self.t0 = None              # set when the run starts (first fresh pose)
        self.stale = False
        self.finished = False
        self.create_timer(self.dt, self._tick)
        self.get_logger().info(
            f"pid node ready: pose={pose_topic} ({self.pose_type}) cmd={cmd_topic} "
            f"rate={1 / self.dt:.0f} Hz v_ref={self.cfg['controllers']['pid']['v_ref']} "
            f"path={'file ' + self.path_file if self.path_file else 'preset ' + path_name} "
            f"frame={self.path_frame}{'  ** DRY RUN: publishing zero **' if self.dry_run else ''}"
            f"{f'  heading correction left x{heading_scale:g} right x{heading_scale_right:g}' if self.corr else ''}")

    # ---- input -------------------------------------------------------------------------
    def _on_pose(self, msg):
        try:
            pose = extract_pose(msg, self.pose_type)
        except Exception as e:                                        # wrong pose_type for this topic
            self.get_logger().error(f"cannot read pose message: {e}", throttle_duration_sec=2.0)
            return
        if not all(math.isfinite(v) for v in pose):
            self.get_logger().warn("ignoring non-finite pose", throttle_duration_sec=2.0)
            return
        if self.corr is not None:
            pose = self.corr.update(pose)
        self.pose = np.array(pose)
        self.last_pose_time = self.get_clock().now()
        header = getattr(msg, "header", None)
        if header is not None and header.frame_id:
            self.frame_id = header.frame_id

    # ---- output ------------------------------------------------------------------------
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

    # ---- control loop ------------------------------------------------------------------
    def _start(self, pose):
        path = self.base_path
        if self.path_frame == "robot_start":
            path = translate_path(path, pose[:2])
        else:
            d0 = float(np.hypot(*(path.xy[0] - pose[:2])))
            if d0 > 0.5:
                self.get_logger().warn(
                    f"robot is {d0:.2f} m from the path start: is the path in the same frame as the pose? "
                    "(use path_frame:=robot_start to start the path where the robot is)")
        self.ctrl.reset(path, self.dt)
        self.path_used = path
        self._publish_path(path)
        self._open_live(path)
        self.t0 = self.get_clock().now()
        self.get_logger().info(
            f"run started: pose=({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f} rad), path {path.length:.2f} m, "
            f"from ({path.xy[0][0]:.2f}, {path.xy[0][1]:.2f}) to ({path.end[0]:.2f}, {path.end[1]:.2f})")

    def _publish_path(self, path):
        msg = PathMsg()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), self.frame_id
        pts = list(path.xy[::5]) + [path.xy[-1]]                             # one pose every 5 cm is plenty for a viewer
        for x, y in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.orientation.w = float(x), float(y), 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def _open_live(self, path):
        """Start the live stream of this run: `RUN,<time>`, then `P,x,y` for the reference path, later one `T,...` line per step."""
        if self.live_path is None:
            return
        try:
            self.live_path.parent.mkdir(parents=True, exist_ok=True)
            self.live = open(self.live_path, "w", buffering=1)             # line buffered: every line is visible at once
            self.live.write(time.strftime("RUN,%Y-%m-%d %H:%M:%S\n"))
            for x, y in list(path.xy[::5]) + [path.xy[-1]]:
                self.live.write(f"P,{x:.4f},{y:.4f}\n")
        except OSError as e:
            self.get_logger().warn(f"cannot write the live file {self.live_path}: {e}")
            self.live = None

    def _live_row(self, row):
        if self.live is not None:
            try:
                self.live.write("T," + ",".join(f"{v:.4f}" for v in row) + "\n")
            except OSError:
                self.live = None

    def save_log(self):
        """Close the live stream, then write the trajectory (and the reference path next to it) once, at the end of the run."""
        if self.live is not None:
            self.live.close()
            self.live = None
        if self.log_saved or self.log_path is None or not self.rows or self.path_used is None:
            return
        self.log_saved = True
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        cols = "t,x,y,th,v_cmd,w_cmd,heading_err,target_x,target_y,cte"
        np.savetxt(self.log_path, np.array(self.rows), delimiter=",", header=cols, comments="", fmt="%.5f")
        path_file = self.log_path.with_name(self.log_path.stem + "_path.csv")
        np.savetxt(path_file, self.path_used.xy, delimiter=",", header="x,y", comments="", fmt="%.5f")
        self.get_logger().info(f"trajectory saved to {self.log_path} (path: {path_file.name}); plot it with tools/plot_run.py")

    def _tick(self):
        if self.finished:
            return
        now = self.get_clock().now()
        if self.pose is None:
            self.get_logger().warn(f"waiting for the first pose on the pose topic...", throttle_duration_sec=2.0)
            return
        age = (now - self.last_pose_time).nanoseconds * 1e-9
        if age > self.pose_timeout:
            self.stale = True
            self._publish(0.0, 0.0)
            self.get_logger().warn(f"pose is stale ({age:.2f} s old): publishing zero speed", throttle_duration_sec=1.0)
            return
        if self.t0 is None:
            self._start(self.pose)
        if self.stale:                                                # pose is back: drop the filter/integral memory
            self.stale = False
            self.ctrl.pid_h.reset()
            self.ctrl.pid_x.reset()
            self.get_logger().info("pose is back, resuming")

        t = (now - self.t0).nanoseconds * 1e-9
        if t > self.max_time:
            self.get_logger().warn(f"max_time {self.max_time:.0f} s exceeded: stopping")
            self.finished = True
            return
        v, w = self.ctrl.step(self.pose, t)
        if self.ctrl.done:
            self.get_logger().info(f"goal reached at t={t:.1f} s, pose=({self.pose[0]:.2f}, {self.pose[1]:.2f})")
            self.finished = True
            return
        d = self.ctrl.debug or {}
        tgt = d.get("target", (float("nan"), float("nan")))
        self.rows.append([t, *self.pose, v, w, d.get("heading_err", float("nan")), tgt[0], tgt[1],
                          self.ctrl.path.cross_track(self.pose[:2])])
        self._live_row(self.rows[-1])
        pt = PointStamped()
        pt.header.stamp, pt.header.frame_id = now.to_msg(), self.frame_id
        pt.point.x, pt.point.y = float(tgt[0]), float(tgt[1])
        self.target_pub.publish(pt)
        self.get_logger().info(
            f"t={t:5.1f}  pose=({self.pose[0]:.2f}, {self.pose[1]:.2f}, {self.pose[2]:+.2f})  "
            f"heading_err={d.get('heading_err', float('nan')):+.2f}  cmd v={v:.3f} w={w:+.3f}",
            throttle_duration_sec=1.0)
        if self.dry_run:
            self._publish(0.0, 0.0)
        else:
            self._publish(v, w)


def main():
    # Python (not rclpy) handles Ctrl+C: rclpy would close ROS first, and the final zero speed and the log would be lost
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = PIDNode()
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
