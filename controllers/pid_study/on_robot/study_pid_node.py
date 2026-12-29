#!/usr/bin/env python3
"""ros/pid_node.py with a choice of controller. Same topics, parameters, logs and safety stops; use it the same way:

    python3 controllers/pid_study/on_robot/study_pid_node.py --ros-args --params-file ros/cc_robot_params.yaml \\
        -p path_file:=controllers/pid_study/on_robot/paths/small_square.csv -p path_frame:=robot_start \\
        -p controller:=rule -p v_ref:=0.15

Extra parameters:
    controller   current    current | rule | rule_slow | ff_slow (choices.py). "current" is exactly what ros/pid_node.py does
    tau          0.33       s of delay that rule_slow and ff_slow look ahead for
    path_label   ""         a name for the path, only for the summary

Differences from ros/pid_node.py: the time limit follows the planned duration (1.6 x + 20 s, at most 300 s) because
the slowing controllers need longer than 120 s on long paths, and <log>_meta.json is written next to the run log.
The file name must keep ending in "pid_node.py": the dashboard's STOP and status light look for that name.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "ros"), str(HERE)]

import numpy as np
import pid_node                                        # ros/pid_node.py
from rcl_interfaces.msg import ParameterDescriptor
from choices import CONTROLLERS, describe, make_tracker, planned_time


class StudyPIDNode(pid_node.PIDNode):
    def __init__(self):
        super().__init__()
        # dynamic typing: ROS would read a label such as 12 or off as a number or a boolean
        p = lambda name, default: self.declare_parameter(name, default, ParameterDescriptor(dynamic_typing=True)).value
        self.controller, self.tau, self.label = str(p("controller", "current")), float(p("tau", 0.33)), str(p("path_label", ""))
        self.meta_saved = False
        self.v_ref = min(float(self.cfg["controllers"]["pid"]["v_ref"]), float(self.cfg["robot"]["v_max"]))
        self.ctrl = make_tracker(self.cfg, self.controller, self.tau)
        self.get_logger().info(f"controller: {CONTROLLERS[self.controller]} ({describe(self.cfg, self.controller)}), top speed {self.v_ref:g} m/s")

    def _start(self, pose):
        super()._start(pose)
        planned = planned_time(self.ctrl, self.path_used, self.v_ref)
        self.max_time = min(300.0, 1.6 * planned + 20.0)
        self.get_logger().info(f"about {planned:.0f} s expected, stops by itself after {self.max_time:.0f} s")

    def save_log(self):
        super().save_log()
        if self.meta_saved or not self.log_saved:
            return
        self.meta_saved = True
        d = np.array(self.rows)
        t, cte = d[:, 0], d[:, 9]
        late = cte[t >= 3.0] if (t >= 3.0).any() else cte
        meta = {"controller": self.controller, "v_ref": self.v_ref, "tau": self.tau, "path": self.label or pathlib.Path(self.path_file).stem or "preset",
                "log": self.log_path.name, "reached": bool(self.ctrl.done), "dry_run": bool(self.dry_run), "time_s": round(float(t[-1]), 1),
                "rms_cm": round(float(100 * np.sqrt(np.mean(late ** 2))), 2), "max_cm": round(float(100 * late.max()), 2)}
        self.log_path.with_name(self.log_path.stem + "_meta.json").write_text(json.dumps(meta) + "\n")
        self.get_logger().info(f"summary: {meta['rms_cm']} cm RMS, {meta['max_cm']} cm at most (after 3 s, as the robot believes)")


def main():
    pid_node.PIDNode = StudyPIDNode                    # main() of ros/pid_node.py then runs this class, with its own stop logic
    pid_node.main()


if __name__ == "__main__":
    main()
