#!/usr/bin/env python3
"""ROS 2 node: online (lap-by-lap) tuning of the heading PID gains ON THE REAL ROBOT.

The robot drives the shapes of `tuning.paths` (config.yaml: circle, square, figure-8) again and again with different
gains. Each time it is scored (tracking error + steering jitter), and common/tuning.py decides which gains to try
next. At the end it prints and saves the best gains: paste them into config.yaml under controllers.pid.

    python3 ros/tune_node.py --ros-args -p plan_only:=true               # 1. see the plan, robot does not move
    python3 ros/tune_node.py --ros-args -p v_ref:=0.08 -p max_evals:=4   # 2. short first try at low speed
    python3 ros/tune_node.py                                             # 3. the real tuning

Every shape starts where the robot is (the shape is shifted there, not rotated), so you do not have to put the robot
back: just leave about 1.5 m x 1.5 m free around it (the shapes are ~1 m wide; the robot drifts a little between them).

Parameters (`-p name:=value`):
    plan_only     false            print the plan (shapes, gains, time needed) and exit without moving
    v_ref         0.0              cruise speed override in m/s (0 = config.yaml). Low speed = safer, but slower
    max_evals     0                override tuning.max_evals (0 = config.yaml)
    shapes        ""               comma-separated subset of tuning.paths to drive, e.g. "circle,square" (empty = all)
    result_file   ""               where to save the result (empty = outputs/tuning_<date>_<time>.yaml)
    pose_topic    /robot_pose      \\
    pose_type     PoseStamped       |  same meaning as in ros/pid_node.py
    cmd_topic     /cmd_vel          |
    cmd_stamped   false            /
    corner_radius -1               path corner rounding in m (-1 = smoothing.corner_radius, 0 = off)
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
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from common.config import load_config
from common.paths import make_path, translate_path
from common.pose_utils import POSE_MSG_TYPES, extract_pose
from common.tuning import GainTuner, config_snippet, get_gains, save_result, trial_cost, trial_metrics, with_gains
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
        self.start_gains = get_gains(self.cfg)
        self.tuner = GainTuner(self.start_gains, self.tc["bounds"], self.tc["tune"], self.tc["step"], self.tc["min_step"],
                               self.tc["min_improve"], int(max_evals) or int(self.tc["max_evals"]))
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
            self.get_logger().info("pose received: tuning starts")
        elif self.state == "SETTLE":
            self._publish(0.0, 0.0)
            if now >= self.settle_until:
                self._start_trial(now)
        elif self.state == "RUN":
            self._trial_step(now)

    def _start_trial(self, now):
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
        self._publish(v, w)

    def _end_trial(self, now, failure):
        self._publish(0.0, 0.0)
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
