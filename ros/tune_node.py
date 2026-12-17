#!/usr/bin/env python3
"""ROS 2 node: online (lap-by-lap) tuning of the heading PID gains ON THE REAL ROBOT.

The robot drives the shapes of `tuning.paths` (config.yaml: circle, square, figure-8) again and again with different
gains. Each time it is scored (tracking error + steering jitter), and common/tuning.py decides which gains to try
next. At the end it prints and saves the best gains: paste them into config.yaml under controllers.pid.

    python3 ros/tune_node.py --ros-args -p plan_only:=true               # 1. see the plan, robot does not move
    python3 ros/tune_node.py --ros-args -p v_ref:=0.08 -p max_evals:=4   # 2. short first try at low speed
    python3 ros/tune_node.py                                             # 3. the real tuning

Every shape starts where the robot is (the shape is shifted there, not rotated), so you do not have to put the robot
back. The robot always stops a few cm short of the end of a path, in the same direction every time, so left alone it
would creep across the room. Therefore the node remembers where the robot started and, whenever it has drifted more
than `tuning.home_tolerance` (10 cm) away, drives it back in a straight line (with the starting gains, not scored)
before the next shape. Leave about 1.5 m x 1.5 m free around the starting position.

Parameters (`-p name:=value`):
    plan_only     false            print the plan (shapes, gains, time needed) and exit without moving
    v_ref         0.0              cruise speed override in m/s (0 = config.yaml). Low speed = safer, but slower
    max_evals     0                override tuning.max_evals (0 = config.yaml)
    shapes        ""               comma-separated subset of tuning.paths to drive, e.g. "circle,square" (empty = all)
    live_file     ""               stream for tools/live_plot.py: every shape (and every return trip) is drawn there as it is driven.
                                   Empty = outputs/live.csv, "off" = do not write it
    result_file   ""               where to save the result (empty = outputs/tuning_<date>_<time>.yaml)
    pose_topic    /robot_pose      \\
    pose_type     PoseStamped       |  same meaning as in ros/pid_node.py
    cmd_topic     /cmd_vel          |
    cmd_stamped   false            /
    corner_radius -1               path corner rounding in m (-1 = smoothing.corner_radius, 0 = off)
    heading_scale 1.0              multiply every heading CHANGE of the odometry by this before the controller sees the pose
    heading_scale_right            own factor for right turns (heading_scale is then the left one); not set = the same
                                   (common/odom_correction.py; distances are kept). The CC robot really turns about 4.5 % less
                                   than its wheels say: measure it with ros/odom_check.py (Hardware.md, "LiDAR check"), then 0.955.
                                   1.0 = off. The live picture and the scores then use the corrected pose.
    pose_timeout  0.3              s without a new pose before the robot is stopped
    config_file   ""               other config yaml (default: the project's config.yaml)

Safety: the gains never leave `tuning.bounds`. A shape is stopped at once (zero speed) and counted as a failed
evaluation if the robot gets further than `tuning.abort_cte` from the path, takes too long, or the pose is lost.
After `tuning.max_failures` failed evaluations in a row, or if the pose is lost for 2 s, or on Ctrl+C, the tuning
stops, the robot is stopped, and the best gains found so far (or the starting gains, if nothing beat them) are saved.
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
from geometry_msgs.msg import Twist, TwistStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from common.config import load_config
from common.odom_correction import HeadingCorrection
from common.paths import goal_path, make_path, translate_path
from common.pose_utils import POSE_MSG_TYPES, extract_pose
from common.tuning import GainTuner, config_snippet, get_params, save_result, trial_cost, trial_metrics, with_gains
from controllers.pid import PIDPathTracker


class TuneNode(Node):
    def __init__(self):
        super().__init__("pid_tuner")
        p = lambda name, default: self.declare_parameter(name, default).value
        pose_topic, self.pose_type = p("pose_topic", "/robot_pose"), p("pose_type", "PoseStamped")
        cmd_topic, self.cmd_stamped = p("cmd_topic", "/cmd_vel"), p("cmd_stamped", False)
        self.plan_only, self.pose_timeout = p("plan_only", False), p("pose_timeout", 0.3)
        v_ref, max_evals, shapes = p("v_ref", 0.0), p("max_evals", 0), p("shapes", "")
        result_file, corner_radius, config_file = p("result_file", ""), p("corner_radius", -1.0), p("config_file", "")
        live_file = self.declare_parameter("live_file", "", ParameterDescriptor(dynamic_typing=True)).value   # `off` reads as False
        heading_scale = float(self.declare_parameter("heading_scale", 1.0, ParameterDescriptor(dynamic_typing=True)).value)
        right = float(self.declare_parameter("heading_scale_right", -1.0, ParameterDescriptor(dynamic_typing=True)).value)
        heading_scale_right = right if right > 0 else heading_scale              # not given: same factor both ways
        self.corr = HeadingCorrection(heading_scale, heading_scale_right) if (heading_scale, heading_scale_right) != (1.0, 1.0) else None
        if self.pose_type not in POSE_MSG_TYPES:
            raise ValueError(f"pose_type must be one of {list(POSE_MSG_TYPES)}, got {self.pose_type!r}")

        self.cfg = load_config(config_file or None)
        self.tc = self.cfg["tuning"]
        self.dt = 1.0 / self.cfg["robot"]["control_rate_hz"]
        self.v_ref = float(v_ref) if v_ref > 0 else float(self.cfg["controllers"]["pid"]["v_ref"])
        radius = float(self.cfg.get("smoothing", {}).get("corner_radius", 0.0)) if corner_radius < 0 else corner_radius
        names = [s.strip() for s in shapes.split(",") if s.strip()] or list(self.tc["paths"])
        unknown = [n for n in names if n not in self.tc["paths"]]
        if unknown:
            raise ValueError(f"unknown shape(s) {unknown}; tuning.paths has {list(self.tc['paths'])}")
        self.names = names
        self.shapes = {n: make_path(self.tc["paths"][n], corner_radius=radius) for n in names}
        self.start_gains = get_params(self.cfg, self.tc["tune"])
        self.tuner = GainTuner(self.start_gains, self.tc["bounds"], self.tc["tune"], self.tc["step"], self.tc["min_step"],
                               self.tc["min_improve"], int(max_evals) or int(self.tc["max_evals"]))
        self.home_tol = max(float(self.tc.get("home_tolerance", 0.10)), 0.06)   # must stay above the 5 cm goal tolerance
        self.live, self.live_path = None, None
        if not (live_file is False or str(live_file).lower() in ("off", "none", "false")):
            self.live_path = pathlib.Path(live_file) if isinstance(live_file, str) and live_file else ROOT / "outputs" / "live.csv"
            if not self.live_path.is_absolute():
                self.live_path = ROOT / self.live_path
        self.result_file = pathlib.Path(result_file) if result_file else ROOT / "outputs" / time.strftime("tuning_%Y%m%d_%H%M%S.yaml")
        if not self.result_file.is_absolute():
            self.result_file = ROOT / self.result_file

        per_eval = sum(1.3 * s.length / self.v_ref + self.tc["settle_s"] for s in self.shapes.values())
        n_eval = self.tuner.max_evals + 2
        self.get_logger().info(
            f"PLAN: tune {self.tc['tune']} starting from {config_snippet(self.start_gains)}; bounds {self.tc['bounds']}\n"
            f"      shapes: {', '.join(f'{n} ({s.length:.1f} m)' for n, s in self.shapes.items())} at v_ref={self.v_ref} m/s, corner radius {radius} m\n"
            f"      up to {n_eval} evaluations of about {per_eval:.0f} s each = up to {n_eval * per_eval / 60:.0f} min (often fewer)\n"
            f"      abort a shape if > {100 * self.tc['abort_cte']:.0f} cm from the path; stop after {self.tc['max_failures']} failed evaluations in a row\n"
            f"      drives back to the starting position whenever it is more than {100 * self.home_tol:.0f} cm away from it\n"
            f"      {f'heading correction left x{heading_scale:g} right x{heading_scale_right:g} on the odometry' if self.corr else 'no heading correction (heading_scale 1.0)'}\n"
            f"      result file: {self.result_file}")
        self.finished = self.plan_only
        self.state = "DONE" if self.plan_only else "WAIT"
        if self.plan_only:
            self.get_logger().info("plan_only: not moving. Run again without plan_only to tune.")

        module, cls = POSE_MSG_TYPES[self.pose_type]
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(getattr(importlib.import_module(module), cls), pose_topic, self._on_pose, qos)
        self.cmd_pub = self.create_publisher(TwistStamped if self.cmd_stamped else Twist, cmd_topic, 10)

        self.pose, self.last_pose_s, self.stale_since = None, None, None
        self.cand, self.shape_i, self.round_costs, self.round_info = None, 0, [], []
        self.fails, self.n_eval, self.settle_until = 0, 0, 0.0
        self.ctrl = self.path = None
        self.home, self.returning, self.just_returned = None, False, False
        self.create_timer(self.dt, self._tick)

    # ---- helpers -----------------------------------------------------------------------
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pose(self, msg):
        try:
            pose = extract_pose(msg, self.pose_type)
        except Exception as e:
            self.get_logger().error(f"cannot read pose message: {e}", throttle_duration_sec=2.0)
            return
        if all(math.isfinite(v) for v in pose):
            if self.corr is not None:
                pose = self.corr.update(pose)
            self.pose, self.last_pose_s = np.array(pose), self._now()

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

    # ---- the tuning loop (a small state machine: WAIT -> SETTLE -> RUN -> SETTLE -> RUN ... -> DONE) ----
    def _tick(self):
        if self.state == "DONE":
            return
        now = self._now()
        if self.pose is None:
            self.get_logger().warn("waiting for the first pose...", throttle_duration_sec=2.0)
            return
        if now - self.last_pose_s > self.pose_timeout:                       # pose lost: stop and wait for it
            self._publish(0.0, 0.0)
            self.stale_since = self.stale_since or now
            self.get_logger().warn("pose is stale: robot stopped", throttle_duration_sec=1.0)
            if self.state == "RUN":
                self._end_trial(now, "pose lost")
            if now - self.stale_since > 2.0:
                self._finish("pose lost for more than 2 s")
            return
        self.stale_since = None
        if self.state == "WAIT":
            self.state, self.settle_until = "SETTLE", now + self.tc["settle_s"]
            self.home = self.pose[:2].copy()
            self.get_logger().info(f"pose received: tuning starts; start position ({self.home[0]:.2f}, {self.home[1]:.2f})")
        elif self.state == "SETTLE":
            self._publish(0.0, 0.0)
            if now >= self.settle_until:
                self._start_trial(now)
        elif self.state == "RUN":
            self._trial_step(now)

    def _live_open(self, label, path):
        """Start a new picture for tools/live_plot.py: `RUN,<label>`, `P,x,y` for the path, later one `T,...` line per step."""
        if self.live_path is None:
            return
        try:
            self._live_close()
            self.live_path.parent.mkdir(parents=True, exist_ok=True)
            self.live = open(self.live_path, "w", buffering=1)
            self.live.write(f"RUN,{label.replace(',', ';')}\n")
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

    def _live_close(self):
        if self.live is not None:
            self.live.close()
            self.live = None

    def _start_return(self, now, dist):
        """Drive back to where the tuning started: a straight line, starting gains, not scored."""
        self.path = goal_path(self.pose[:2], self.home)
        self.ctrl = PIDPathTracker(with_gains(self.cfg, self.start_gains, self.v_ref))
        self.ctrl.reset(self.path, self.dt)
        self.t0, self.log = now, {"t": [], "cte": [], "w": []}
        self.trial_max = 3.0 * dist / self.v_ref + 10.0
        self.returning, self.state = True, "RUN"
        self._live_open("returning to the start position", self.path)
        self.get_logger().info(f"  returning to the start position ({100 * dist:.0f} cm away)")

    def _start_trial(self, now):
        dist_home = float(np.hypot(*(self.pose[:2] - self.home)))
        if dist_home > self.home_tol:
            if self.just_returned:                                           # we just drove back and are still far away
                self._finish("could not return to the starting position")
                return
            self._start_return(now, dist_home)
            return
        self.just_returned = False
        if self.cand is None:                                                # begin a new evaluation
            self.cand = self.tuner.ask()
            if self.cand is None:
                self._finish(None)
                return
            self.shape_i, self.round_costs, self.round_info = 0, [], []
            self.get_logger().info(f"evaluation {self.n_eval + 1}: {config_snippet(self.cand)}")
        name = self.names[self.shape_i]
        self.path = translate_path(self.shapes[name], self.pose[:2])
        self.ctrl = PIDPathTracker(with_gains(self.cfg, self.cand, self.v_ref))
        self.ctrl.reset(self.path, self.dt)
        self.t0, self.log = now, {"t": [], "cte": [], "w": []}
        self.trial_max = 3.0 * self.path.length / self.v_ref + 10.0
        self.state = "RUN"
        self._live_open(f"tuning evaluation {self.n_eval + 1}: {name} (kp {self.cand['kp']:.2f} kd {self.cand['kd']:.2f}"
                        + (f" lookahead {self.cand['lookahead']:.2f}" if "lookahead" in self.cand else "")
                        + (f" xkp {self.cand['xkp']:.2f}" if "xkp" in self.cand else "") + ")", self.path)
        self.get_logger().info(f"  shape {self.shape_i + 1}/{len(self.names)}: {name}")

    def _trial_step(self, now):
        t = now - self.t0
        cte = self.path.cross_track(self.pose[:2])
        if cte > self.tc["abort_cte"]:
            self._end_trial(now, f"{100 * cte:.0f} cm from the path")
            return
        if t > self.trial_max:
            self._end_trial(now, f"not finished after {t:.0f} s")
            return
        v, w = self.ctrl.step(self.pose, t)
        if self.ctrl.done:
            self._end_trial(now, None)
            return
        self.log["t"].append(t), self.log["cte"].append(cte), self.log["w"].append(w)
        d = self.ctrl.debug or {}
        tgt = d.get("target", (float("nan"), float("nan")))
        self._live_row([t, *self.pose, v, w, d.get("heading_err", float("nan")), tgt[0], tgt[1], cte])
        self._publish(v, w)

    def _end_trial(self, now, failure):
        self._publish(0.0, 0.0)
        if self.returning:                                                   # a return trip is not scored
            self.returning = False
            self.state, self.settle_until = "SETTLE", now + self.tc["settle_s"]
            if failure is None:
                self.just_returned = True
            elif failure != "pose lost":                                     # (a lost pose is retried when it is back)
                self._finish(f"could not return to the starting position ({failure})")
            return
        name, tc = self.names[self.shape_i], self.tc
        if failure is None and len(self.log["t"]) < 5:
            failure = "run too short to score"
        self.state, self.settle_until = "SETTLE", now + tc["settle_s"]
        if failure == "pose lost":
            # not the gains' fault: throw this evaluation away and start it again when the pose is back
            self.shape_i, self.round_costs, self.round_info = 0, [], []
            self.get_logger().warn("  pose lost during a shape: this evaluation is discarded and will be repeated")
            return
        if failure is None:
            m = trial_metrics(self.log["t"], self.log["cte"], self.log["w"], tc["skip_s"])
            self.round_costs.append(trial_cost(m, tc["weights"]))
            self.round_info.append(f"{name}: rmse {100 * m['rmse_m']:.1f} cm, effort {m['effort']:.1f}")
            self.shape_i += 1
            if self.shape_i < len(self.names):
                return                                                       # next shape of the same evaluation
            cost, self.fails = float(np.mean(self.round_costs)), 0
        else:
            cost, self.fails = float(tc["fail_cost"]), self.fails + 1
            self.round_info.append(f"{name}: FAILED ({failure})")
            self.get_logger().warn(f"  {name} failed: {failure}. The evaluation counts as failed.")
            self.settle_until = now + tc["settle_s"] + 3.0
        self.n_eval += 1
        self.tuner.tell(cost)
        self.cand = None
        self.get_logger().info(f"  evaluation {self.n_eval}: cost {cost:.2f}   ({'; '.join(self.round_info)})")
        if self.n_eval == 1 and cost >= tc["fail_cost"]:
            # the starting gains are the safe ones: if they fail, the setup is wrong, not the gains
            self._finish("the starting gains already failed on the first evaluation: check the pose frame, "
                         "the free space around the robot and v_ref")
        elif self.fails >= tc["max_failures"]:
            self._finish(f"{self.fails} failed evaluations in a row")
        elif self.tuner.done:
            self._finish(None)

    def _finish(self, reason):
        """reason None = the tuner finished by itself; otherwise the tuning is cut short."""
        if self.state == "DONE":                                             # already finished (e.g. two causes at once)
            return
        self.stop()
        self._live_close()
        self.state, self.finished = "DONE", True
        if reason is None:
            result = self.tuner.result
        elif self.tuner.history:
            result = self.tuner.partial_result(reason)
        else:
            self.get_logger().error(f"tuning stopped ({reason}) before anything was measured: nothing to report")
            return
        f = save_result(result, self.tuner.history, self.result_file,
                        extra={"mode": "robot", "shapes": self.names, "v_ref": self.v_ref, "weights": self.tc["weights"]})
        log = self.get_logger().info if result["complete"] else self.get_logger().warn
        log(f"\n{'TUNING FINISHED' if result['complete'] else 'TUNING STOPPED EARLY'} ({result['reason']})\n"
            f"  start  {config_snippet(result['start_gains'])}   cost {result['baseline_cost']}\n"
            f"  best   {config_snippet(result['gains'])}   cost {result['tuned_cost']}\n"
            f"  paste under controllers.pid in config.yaml:   {config_snippet(result['gains'])}\n"
            f"  saved to {f}")


def main():
    rclpy.init()
    node = TuneNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if not node.finished:
            node._finish("interrupted (Ctrl+C)")
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
