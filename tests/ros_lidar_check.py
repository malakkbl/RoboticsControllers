"""End-to-end test of the LiDAR odometry check, with the fake robot (needs ROS 2: run it in Docker, about 3 minutes).
Run: python3 tests/ros_lidar_check.py

The fake robot has the flaw of the real one: its odometry turns 1 / 0.955 times what the robot really turns, and it
has a (made-up) LiDAR looking at a room, turned by -94.9 degrees on the robot like the real one. We drive the PID on
a circle, with and without `heading_scale`, and check what ros/pid_scan_truth.py reports against the TRUE pose that
the fake robot publishes on /truth_pose. Then the spin test ros/odom_check.py on the same circle motion, both directions, and the LiDAR mounting-angle calibration."""
import math
import pathlib
import re
import signal
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARAMS = str(ROOT / "ros" / "cc_robot_params.yaml")
GAIN = 1 / 0.955                                  # the odometry turns this much more than the robot really does


class Truth(Node):
    def __init__(self):
        super().__init__("truth_recorder")
        self.pose = None
        self.create_subscription(PoseStamped, "/truth_pose", self._on, 10)

    def _on(self, m):
        q = m.pose.orientation
        self.pose = (m.pose.position.x, m.pose.position.y, 2 * math.atan2(q.z, q.w))


def spawn(script, *params, log):
    args = [sys.executable, str(ROOT / "ros" / script), "--ros-args"]
    for p in params:
        args += ["--params-file", p[1:]] if p.startswith("@") else ["-p", p]
    return subprocess.Popen(args, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def wait(rec, proc, timeout):
    end = time.monotonic() + timeout
    while proc.poll() is None and time.monotonic() < end:
        rclpy.spin_once(rec, timeout_sec=0.05)
    return proc.poll()


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def one_phase(rec, name, heading_scale):
    """Fresh fake robot -> start scan -> PID circle -> end scan. Returns what the tool printed and the true end pose."""
    out = {}
    fake = spawn("fake_robot.py", "start_pose:=[0.0, 0.0, 0.0]", "pose_type:=Odometry", "pose_topic:=/odometry/filtered",
                 f"odo_turn_gain:={GAIN}", "lidar:=true", "lidar_yaw:=-94.9", log=f"/tmp/lc_{name}_fake.log")
    try:
        time.sleep(2.0)
        tool = ["@" + PARAMS, "still_tol:=0.05"]                       # (the fake odometry is noisy, the real EKF is not)
        code = wait(rec, spawn("pid_scan_truth.py", *tool, "mode:=start", log=f"/tmp/lc_{name}_start.log"), 60)
        out["start_ok"] = code == 0 and "START saved" in pathlib.Path(f"/tmp/lc_{name}_start.log").read_text()
        run_log = f"/tmp/lc_{name}_run.csv"
        code = wait(rec, spawn("pid_node.py", "@" + PARAMS, "path_name:=circle", "v_ref:=0.15", f"log_file:={run_log}",
                               "live_file:=off", f"heading_scale:={heading_scale}", log=f"/tmp/lc_{name}_pid.log"), 90)
        out["pid_ok"] = code == 0
        time.sleep(1.0)
        spin_until = time.monotonic() + 1.0
        while time.monotonic() < spin_until:
            rclpy.spin_once(rec, timeout_sec=0.05)
        out["truth"] = rec.pose
        code = wait(rec, spawn("pid_scan_truth.py", *tool, "mode:=end", f"run_log:={run_log}", "turns:=1.0",
                               log=f"/tmp/lc_{name}_end.log"), 120)
        out["end_ok"] = code == 0
        out["text"] = pathlib.Path(f"/tmp/lc_{name}_end.log").read_text()
    finally:
        fake.send_signal(signal.SIGINT)
        try:
            fake.wait(5)
        except subprocess.TimeoutExpired:
            fake.kill()
    return out


def odom_check_phase(rec, w):
    """The symbolic team's spin test on the PID's own circle motion (0.15 m/s, w = +-0.375 rad/s, one turn)."""
    fake = spawn("fake_robot.py", "start_pose:=[0.0, 0.0, 0.0]", "pose_type:=Odometry", "pose_topic:=/odometry/filtered",
                 f"odo_turn_gain:={GAIN}", "lidar:=true", "lidar_yaw:=-94.9", log="/tmp/lc_spin_fake.log")
    try:
        time.sleep(2.0)
        code = wait(rec, spawn("odom_check.py", "mode:=spin", "turns:=1.0", f"w:={w}", "v_spin:=0.15", log="/tmp/lc_spin.log"), 120)
        text = pathlib.Path("/tmp/lc_spin.log").read_text()
    finally:
        fake.send_signal(signal.SIGINT)
        try:
            fake.wait(5)
        except subprocess.TimeoutExpired:
            fake.kill()
    m = re.search(r"real / odometry = ([\d.]+)", text)
    return code, (float(m.group(1)) if m else None), text


def calib_phase(rec, yaw):
    """The mounting angle of a LiDAR turned by `yaw` degrees, measured from a straight 1 m drive."""
    fake = spawn("fake_robot.py", "start_pose:=[0.0, 0.0, 0.0]", "pose_type:=Odometry", "pose_topic:=/odometry/filtered",
                 "lidar:=true", f"lidar_yaw:={yaw}", log="/tmp/lc_calib_fake.log")
    try:
        time.sleep(2.0)
        tool = ["still_tol:=0.05"]
        wait(rec, spawn("pid_scan_truth.py", *tool, "mode:=start", log="/tmp/lc_calib_start.log"), 60)
        wait(rec, spawn("odom_check.py", "mode:=line", "distance:=1.0", log="/tmp/lc_calib_line.log"), 90)
        code = wait(rec, spawn("pid_scan_truth.py", *tool, "mode:=calib", log="/tmp/lc_calib_end.log"), 120)
        text = pathlib.Path("/tmp/lc_calib_end.log").read_text()
    finally:
        fake.send_signal(signal.SIGINT)
        try:
            fake.wait(5)
        except subprocess.TimeoutExpired:
            fake.kill()
    m = re.search(r"LIDAR MOUNT ANGLE: ([+-][\d.]+) deg", text)
    return code, (float(m.group(1)) if m else None), text


def parse(text, key):
    m = re.search(key + r"\s+ahead\s*([+-][\d.]+) cm, left\s*([+-][\d.]+) cm, turned\s*([+-][\d.]+) deg", text)
    return (float(m.group(1)) / 100, float(m.group(2)) / 100, math.radians(float(m.group(3)))) if m else None


def check(cond, msg, failures, text=None):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)
        if text:
            print("       --- tool output ---\n" + "\n".join("       " + l for l in text.splitlines()[-14:]))


def main():
    rclpy.init()
    rec, failures = Truth(), []
    results = {}
    for name, scale in (("plain", 1.0), ("fixed", 0.955)):
        print(f"{name}: the PID drives the circle with heading_scale {scale}")
        r = one_phase(rec, name, scale)
        results[name] = r
        t = r["text"]
        check(r["start_ok"] and r["pid_ok"] and r["end_ok"], "start scan, PID run and end scan all finished", failures, t)
        truth = r["truth"]
        real = parse(t, r"REAL \(LiDAR\)")
        check(truth is not None and real is not None, "the tool printed the real move, and the true pose was recorded", failures, t)
        if truth is None or real is None:
            continue
        gap = math.hypot(truth[0], truth[1])                        # the robot started at the origin: how far from closing the circle
        dpos, dth = math.hypot(real[0] - truth[0], real[1] - truth[1]), wrap(real[2] - truth[2])
        check(dpos < 0.03 and abs(dth) < math.radians(3), f"the tool's REAL move matches the true one (off by {100 * dpos:.1f} cm, "
              f"{math.degrees(abs(dth)):.1f} deg; true end {100 * truth[0]:+.0f}, {100 * truth[1]:+.0f} cm, {math.degrees(truth[2]):+.1f} deg)", failures, t)
        ratio = re.search(r"real turn / believed turn = ([\d.]+)", t)
        ratio = float(ratio.group(1)) if ratio else None
        diff = re.search(r"REAL - PID belief: position ([\d.]+) cm, heading ([+-][\d.]+) deg", t)
        if name == "plain":
            check(gap > 0.12, f"without the correction the real robot does NOT close the circle (true gap {100 * gap:.0f} cm)", failures, t)
            check(ratio is not None and 0.94 < ratio < 0.97, f"the tool finds the turn ratio, about 0.955 (printed {ratio})", failures, t)
        else:
            check(gap < 0.09, f"with heading_scale 0.955 the real robot closes the circle (true gap {100 * gap:.0f} cm, "
                  f"without it {100 * math.hypot(*results['plain']['truth'][:2]):.0f} cm)", failures, t)
            check(diff is not None and float(diff.group(1)) < 7 and abs(float(diff.group(2))) < 4,
                  f"what the PID believes now matches reality ({diff.group(0) if diff else 'no line'})", failures, t)
            check(ratio is not None and 0.98 < ratio < 1.02, f"the remaining turn ratio is about 1.0 (printed {ratio})", failures, t)
    for w in (0.375, -0.375):
        print(f"odom_check: one turn of the PID's circle motion, 0.15 m/s with w = {w:+.3f} rad/s")
        code, ratio, text = odom_check_phase(rec, w)
        check(code == 0 and ratio is not None and 0.93 < ratio < 0.98,
              f"odom_check measures real / odometry about 0.955 (printed {ratio}, exit code {code})", failures, text)
    for yaw in (30.0, -94.9):
        print(f"mount angle: a straight 1 m drive with the LiDAR turned by {yaw:+.1f} degrees")
        code, got, text = calib_phase(rec, yaw)
        err = abs(wrap(math.radians((got if got is not None else 999) - yaw))) if got is not None else None
        check(code == 0 and err is not None and math.degrees(err) < 4.0,
              f"pid_scan_truth mode:=calib finds the mounting angle (printed {got}, true {yaw:+.1f})", failures, text)
    rec.destroy_node()
    rclpy.shutdown()
    print("\nALL LIDAR-CHECK ROS TESTS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
