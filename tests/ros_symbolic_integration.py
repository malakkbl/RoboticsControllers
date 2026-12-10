"""Hardware step 2, on the Pi: ros/symbolic_node.py against the FAKE robot (ros/fake_robot.py), with real ROS 2.
Nothing physical moves: the fake robot is the simulator of common/robot.py behind ROS topics.

SAFETY: run it with the robot's two halves STOPPED (Hardware.md terminals 1 and 2), because the fake robot and the node
use /cmd_vel, which twist_mux would forward to the motors. The script checks this and refuses to run if twist_mux is up.

    source ros/env.sh
    python3 tests/ros_symbolic_integration.py          (about 2 minutes)

Scenarios
  A  full task: the node reaches A, B, then the target, exits by itself, commands within limits, last command zero
  C  dry run: the node publishes only zero speed for 10 s
"""
import pathlib
import signal
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.config import load_config

CFG = load_config()
V_MAX, W_MAX = CFG["robot"]["v_max"], CFG["robot"]["w_max"]
POSE = ["pose_topic:=/fake_odom", "pose_type:=Odometry"]           # a separate topic: never the real EKF's


class Recorder(Node):
    def __init__(self):
        super().__init__("recorder")
        self.cmds = []
        self.create_subscription(Twist, "/cmd_vel", lambda m: self.cmds.append((time.monotonic(), m.linear.x, m.angular.z)), 10)


def start(script, params, log):
    args = [sys.executable, str(ROOT / "ros" / script), "--ros-args"]
    for p in params:
        args += ["-p", p]
    return subprocess.Popen(args, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


def spin_for(rec, seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end and (until is None or not until()):
        rclpy.spin_once(rec, timeout_sec=0.05)


def check(cond, msg, failures, log=None):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)
        if log:
            print("       --- node log (tail) ---")
            for line in pathlib.Path(log).read_text().splitlines()[-12:]:
                print("       " + line)


def scenario(rec, name, node_params, seconds):
    rec.cmds.clear()
    fake = start("fake_robot.py", [*POSE, "start_pose:=[0.0, 0.0, 0.0]"], f"/tmp/sym_{name}_fake.log")
    time.sleep(2.0)
    log = f"/tmp/sym_{name}_node.log"
    node = start("symbolic_node.py", [*POSE, "log_file:=off", "live_file:=off", *node_params], log)
    spin_for(rec, seconds, until=lambda: node.poll() is not None)
    exited, code = node.poll() is not None, node.returncode
    stop(node); stop(fake)
    spin_for(rec, 0.3)
    return exited, code, log


def main():
    rclpy.init()
    rec = Recorder()
    spin_for(rec, 2.0)
    if any(n == "twist_mux" for n in rec.get_node_names()):
        sys.exit("twist_mux is running: stop the robot's two halves (terminals 1 and 2) first. "
                 "Otherwise /cmd_vel would reach the motors.")
    failures = []

    print("A: full task against the fake robot (up to 3 minutes)")
    exited, code, log = scenario(rec, "A", [], 180)
    text = pathlib.Path(log).read_text()
    cmds = [(v, w) for _, v, w in rec.cmds]
    check(exited and code == 0, "node exited by itself", failures, log)
    check("TASK DONE" in text, "log says TASK DONE (A, then B, then target)", failures, log)
    check("reached A" in text and "reached B" in text and text.index("reached A") < text.index("reached B"),
          "A was reached before B", failures, log)
    check(bool(cmds) and max(abs(v) for v, _ in cmds) <= V_MAX + 1e-9 and max(abs(w) for _, w in cmds) <= W_MAX + 1e-9,
          "commands within the robot's limits", failures)
    check(bool(cmds) and cmds[-1] == (0.0, 0.0), "last command is zero speed", failures)
    for line in text.splitlines():
        if "reached" in line or "TASK DONE" in line or "signs ready" in line:
            print("       " + line.split("]: ")[-1])

    print("C: dry run for 10 s")
    exited, code, log = scenario(rec, "C", ["dry_run:=true"], 10)
    cmds = [(v, w) for _, v, w in rec.cmds]
    check(len(cmds) > 100 and all(c == (0.0, 0.0) for c in cmds), f"only zero speed published ({len(cmds)} messages)", failures, log)
    check("move 1:" in pathlib.Path(log).read_text(), "it still decided (move 1 logged)", failures, log)

    rec.destroy_node()
    rclpy.shutdown()
    print("\n" + ("All ROS checks passed." if not failures else f"{len(failures)} check(s) FAILED"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
