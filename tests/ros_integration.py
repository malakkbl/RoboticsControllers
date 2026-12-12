"""End-to-end check of ros/pid_node.py against a fake robot, inside a ROS 2 environment (see Hardware.md, Docker).
Run: python3 tests/ros_integration.py

Scenarios
  A  normal run on paths/line_1m.csv: the node must reach the goal, exit by itself, respect the speed limits
  B  the pose stops arriving: the node must command zero speed (watchdog)
  C  dry_run: the node must publish only zero speed, so the robot does not move
  D  tuning (ros/tune_node.py) on a tiny shape: finishes by itself, saves a result, respects limits and bounds
  E  tuning where the very first evaluation fails (abort distance impossible to meet): stops at once, start gains kept
  F  tuning with plan_only: prints the plan, exits, publishes nothing
  G  tuning when the pose stops arriving: robot stopped, tuning ends by itself, partial result saved
  H  the settings for the real CC robot (ros/cc_robot_params.yaml: pose from /odometry/filtered as Odometry): goal reached
"""
import math
import pathlib
import tempfile
import signal
import subprocess
import sys
import time

import rclpy
import yaml
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.config import load_config

CFG = load_config()
V_MAX, W_MAX = CFG["robot"]["v_max"], CFG["robot"]["w_max"]


class Recorder(Node):
    def __init__(self):
        super().__init__("recorder")
        self.cmds, self.poses = [], []                        # (time, v, w) / (time, x, y)
        self.paths, self.targets = [], []                     # /pid/path messages, /pid/target messages
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(PathMsg, "/pid/path", self.paths.append, latched)
        self.create_subscription(PointStamped, "/pid/target", self.targets.append, 10)
        self.create_subscription(Twist, "/cmd_vel", lambda m: self.cmds.append((time.monotonic(), m.linear.x, m.angular.z)), 10)
        self.create_subscription(PoseStamped, "/robot_pose",
                                 lambda m: self.poses.append((time.monotonic(), m.pose.position.x, m.pose.position.y)), 10)


def start(script, *params, log):
    args = [sys.executable, str(ROOT / "ros" / script), "--ros-args"]
    for p in params:
        args += ["--params-file", p[1:]] if p.startswith("@") else ["-p", p]     # "@file" = a ROS parameter file
    return subprocess.Popen(args, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()


def spin_for(rec, seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end and (until is None or not until()):
        rclpy.spin_once(rec, timeout_sec=0.05)


def tail(path, n=12):
    return "\n".join(pathlib.Path(path).read_text().splitlines()[-n:])


def scenario(rec, name, fake_params, node_params, seconds, until_node_exit=False, script="pid_node.py"):
    rec.cmds.clear(); rec.poses.clear(); rec.paths.clear(); rec.targets.clear()
    if script == "pid_node.py" and not any(q.startswith("log_file") for q in node_params):
        node_params = [*node_params, "log_file:=off"]                       # do not write run files into outputs/ during tests
    if not any(q.startswith("live_file") for q in node_params):             # neither node: no stream into outputs/ during tests
        node_params = [*node_params, "live_file:=off"]
    fake = start("fake_robot.py", *fake_params, log=f"/tmp/{name}_fake.log")
    time.sleep(1.5)                                                         # let the fake robot start publishing
    node = start(script, *node_params, log=f"/tmp/{name}_node.log")
    t_start = time.monotonic()
    spin_for(rec, seconds, until=(lambda: node.poll() is not None) if until_node_exit else None)
    exited_by_itself = node.poll() is not None
    exit_code = node.returncode
    stop(node); stop(fake)
    spin_for(rec, 0.3)
    return dict(t_start=t_start, exited=exited_by_itself, code=exit_code, node_log=f"/tmp/{name}_node.log")


def check(cond, msg, failures, log=None):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)
        if log:
            print("       --- node log (tail) ---\n" + "\n".join("       " + l for l in tail(log).splitlines()))


def main():
    rclpy.init()
    rec = Recorder()
    failures = []

    print("A: normal run to the goal")
    r = scenario(rec, "A", ["start_pose:=[0.0, 0.1, 0.0]"], ["path_file:=" + str(ROOT / "paths/line_1m.csv"), "log_file:=/tmp/A_run.csv", "live_file:=/tmp/A_live.csv"],
                 60, until_node_exit=True)
    nz = [(v, w) for _, v, w in rec.cmds]
    end_err = math.hypot(rec.poses[-1][1] - 1.0, rec.poses[-1][2] - 0.0) if rec.poses else 9
    check(r["exited"] and r["code"] == 0, "node reached the goal and exited cleanly", failures, r["node_log"])
    check(end_err < 0.1, f"robot stopped near the goal (end error {100 * end_err:.1f} cm)", failures, r["node_log"])
    check(bool(nz) and max(abs(v) for v, _ in nz) <= V_MAX + 1e-9 and max(abs(w) for _, w in nz) <= W_MAX + 1e-9,
          f"commands within limits (max v {max((abs(v) for v, _ in nz), default=0):.3f}, max w {max((abs(w) for _, w in nz), default=0):.3f})", failures)
    check(any(v > 0.05 for v, _ in nz), "it actually drove (commanded v > 0.05 m/s at some point)", failures)
    check(nz[-1] == (0.0, 0.0), "last command is zero speed", failures)
    run_csv, path_csv = pathlib.Path("/tmp/A_run.csv"), pathlib.Path("/tmp/A_run_path.csv")
    rows = run_csv.read_text().splitlines() if run_csv.exists() else []
    check(bool(rows) and rows[0] == "t,x,y,th,v_cmd,w_cmd,heading_err,target_x,target_y,cte" and len(rows) > 100,
          f"trajectory file saved with the expected columns ({max(len(rows) - 1, 0)} rows)", failures, r["node_log"])
    prow = path_csv.read_text().splitlines() if path_csv.exists() else []
    check(len(prow) > 50 and prow[0] == "x,y" and abs(float(prow[1].split(",")[0])) < 1e-3 and abs(float(prow[-1].split(",")[0]) - 1.0) < 1e-3,
          f"reference path file saved, from x=0 to x=1 ({max(len(prow) - 1, 0)} points)", failures, r["node_log"])
    check(len(rec.paths) >= 1 and rec.paths[0].header.frame_id == "map" and len(rec.paths[0].poses) >= 10
          and abs(rec.paths[0].poses[-1].pose.position.x - 1.0) < 1e-3,
          "path published on /pid/path (latched, frame of the pose, ends at x=1)", failures)
    check(len(rec.targets) > 50, f"aim point published on /pid/target ({len(rec.targets)} messages)", failures)
    live = pathlib.Path("/tmp/A_live.csv").read_text().splitlines() if pathlib.Path("/tmp/A_live.csv").exists() else []
    n_p, n_t = sum(l.startswith("P,") for l in live), sum(l.startswith("T,") for l in live)
    check(bool(live) and live[0].startswith("RUN,") and 20 <= n_p <= 25 and n_t == len(rows) - 1 and all(len(l.split(",")) == 11 for l in live if l.startswith("T,")),
          f"live stream written: RUN line, {n_p} path points, {n_t} step lines (same as the run log)", failures, r["node_log"])

    print("B: pose stops arriving after 4 s")
    r = scenario(rec, "B", ["start_pose:=[0.0, 0.0, 0.0]", "drop_pose_after:=4.0"],
                 ["path_file:=" + str(ROOT / "paths/line_1m.csv"), "v_ref:=0.05"], 9)
    t_last_pose = rec.poses[-1][0]
    after = [(v, w) for t, v, w in rec.cmds if t > t_last_pose + 0.6]
    check(any(v > 0 for t, v, w in rec.cmds if t < t_last_pose), "it was driving before the pose stopped", failures, r["node_log"])
    check(len(after) > 10 and all(v == 0.0 and w == 0.0 for v, w in after),
          f"zero speed commanded while the pose is stale ({len(after)} commands checked)", failures, r["node_log"])
    check("pose is stale" in pathlib.Path(r["node_log"]).read_text(), "node logged the stale-pose warning", failures, r["node_log"])

    print("C: dry run publishes only zero speed")
    r = scenario(rec, "C", ["start_pose:=[0.0, 0.0, 0.5]"], ["path_file:=" + str(ROOT / "paths/line_1m.csv"), "dry_run:=true"], 5)
    moved = math.hypot(rec.poses[-1][1] - rec.poses[0][1], rec.poses[-1][2] - rec.poses[0][2]) if rec.poses else 9
    check(len(rec.cmds) > 20 and all(v == 0.0 and w == 0.0 for _, v, w in rec.cmds),
          f"all {len(rec.cmds)} commands are zero", failures, r["node_log"])
    check(moved < 0.03, f"robot did not move ({100 * moved:.1f} cm of pose noise at most)", failures)

    # ---- tuning ------------------------------------------------------------------------------------------
    tmp = pathlib.Path(tempfile.mkdtemp())
    tcfg = yaml.safe_load(open(ROOT / "config.yaml"))                         # a tiny tuning set so the test is short
    tcfg["tuning"].update({"tune": ["kp"], "paths": {"short": {"type": "line", "length": 0.5}},
                           "skip_s": 0.5, "settle_s": 0.5, "max_evals": 3})
    tfile = tmp / "tune_config.yaml"
    tfile.write_text(yaml.safe_dump(tcfg))
    start_kp = tcfg["controllers"]["pid"]["heading"]["kp"]
    lo, hi = tcfg["tuning"]["bounds"]["kp"]

    print("D: tuning on a tiny shape")
    res = tmp / "D.yaml"
    r = scenario(rec, "D", ["start_pose:=[0.0, 0.0, 0.0]"], [f"config_file:={tfile}", f"result_file:={res}", "live_file:=/tmp/D_live.csv"], 200,
                 until_node_exit=True, script="tune_node.py")
    nz = [(v, w) for _, v, w in rec.cmds]
    check(r["exited"] and r["code"] == 0, "tuning node finished by itself and exited cleanly", failures, r["node_log"])
    out = yaml.safe_load(res.read_text()) if res.exists() else {}
    check(out.get("complete") is True and lo <= out.get("gains", {}).get("kp", -1) <= hi,
          f"result saved, complete, kp within bounds (kp {out.get('gains', {}).get('kp')}, start {start_kp})", failures, r["node_log"])
    check(len(out.get("history", [])) >= 3 and "heading:" in out.get("config_snippet", ""),
          f"history ({len(out.get('history', []))} evaluations) and config snippet saved", failures)
    check(bool(nz) and max(abs(v) for v, _ in nz) <= V_MAX + 1e-9 and max(abs(w) for _, w in nz) <= W_MAX + 1e-9,
          "commands within limits during tuning", failures)
    check(rec.poses and math.hypot(rec.poses[-1][1] - rec.poses[0][1], rec.poses[-1][2] - rec.poses[0][2]) > 0.3
          or max((x for _, x, _ in rec.poses), default=0) > 0.4, "the robot really drove the shapes", failures)
    n_eval = len(out.get("history", []))
    furthest = max((math.hypot(x, y) for _, x, y in rec.poses), default=9)
    check(furthest < 0.8, f"the robot did not creep away: furthest {furthest:.2f} m from the start "
          f"(a 0.5 m line repeated {n_eval} times would reach about {0.5 * n_eval:.1f} m without the return trips)", failures, r["node_log"])
    check("returning to the start position" in pathlib.Path(r["node_log"]).read_text(), "it drove back to the start position between shapes", failures, r["node_log"])
    dlive = pathlib.Path("/tmp/D_live.csv").read_text().splitlines() if pathlib.Path("/tmp/D_live.csv").exists() else []
    check(bool(dlive) and dlive[0].startswith("RUN,") and any(l.startswith("P,") for l in dlive) and any(l.startswith("T,") for l in dlive),
          f"live stream written by the tuning node (last picture: {dlive[0] if dlive else 'none'})", failures)
    check(nz[-1] == (0.0, 0.0), "last command is zero speed", failures)

    print("E: the starting gains fail on the first evaluation")
    ecfg = yaml.safe_load(tfile.read_text()); ecfg["tuning"]["abort_cte"] = 0.001; ecfg["tuning"]["settle_s"] = 0.3
    (tmp / "E_cfg.yaml").write_text(yaml.safe_dump(ecfg))
    res = tmp / "E.yaml"
    r = scenario(rec, "E", ["start_pose:=[0.0, 0.0, 0.0]"], [f"config_file:={tmp / 'E_cfg.yaml'}", f"result_file:={res}"], 60,
                 until_node_exit=True, script="tune_node.py")
    out = yaml.safe_load(res.read_text()) if res.exists() else {}
    check(r["exited"] and r["code"] == 0, "node stopped by itself after the failures", failures, r["node_log"])
    check(out.get("complete") is False and out.get("gains", {}).get("kp") == start_kp and "starting gains already failed" in out.get("reason", ""),
          f"partial result keeps the starting gains ({out.get('reason')})", failures, r["node_log"])
    check(all(v == 0.0 and w == 0.0 for _, v, w in rec.cmds), "the robot was never commanded to move", failures)

    print("F: plan_only")
    r = scenario(rec, "F", ["start_pose:=[0.0, 0.0, 0.0]"], ["plan_only:=true"], 15, until_node_exit=True, script="tune_node.py")
    log_text = pathlib.Path(r["node_log"]).read_text()
    check(r["exited"] and r["code"] == 0 and "PLAN:" in log_text, "plan printed and node exited", failures, r["node_log"])
    check(len(rec.cmds) == 0 or all(v == 0.0 and w == 0.0 for _, v, w in rec.cmds), "nothing was commanded", failures)

    print("G: pose lost during tuning")
    res = tmp / "G.yaml"
    r = scenario(rec, "G", ["start_pose:=[0.0, 0.0, 0.0]", "drop_pose_after:=12.0"], [f"config_file:={tfile}", f"result_file:={res}"], 40,
                 until_node_exit=True, script="tune_node.py")
    t_last_pose = rec.poses[-1][0]
    after = [(v, w) for t, v, w in rec.cmds if t > t_last_pose + 0.6]
    check(r["exited"] and r["code"] == 0, "node ended by itself after the pose was lost", failures, r["node_log"])
    check(len(after) > 20 and all(v == 0.0 and w == 0.0 for v, w in after), f"zero speed after the pose was lost ({len(after)} commands checked)", failures, r["node_log"])
    out = yaml.safe_load(res.read_text()) if res.exists() else {}
    check(out.get("complete") is False and "pose lost" in out.get("reason", "") and out.get("baseline_cost") is not None,
          f"partial result saved with the cost measured so far ({out.get('reason')})", failures, r["node_log"])

    print("H: the CC robot's parameter file (Odometry on /odometry/filtered)")
    rec.poses.clear()
    r = scenario(rec, "H", ["start_pose:=[0.0, 0.0, 0.0]", "pose_type:=Odometry", "pose_topic:=/odometry/filtered"],
                 ["@" + str(ROOT / "ros" / "cc_robot_params.yaml"), "path_file:=" + str(ROOT / "paths/line_1m.csv")], 60, until_node_exit=True)
    log_text = pathlib.Path(r["node_log"]).read_text()
    check("/odometry/filtered (Odometry)" in log_text, "node read the settings from the parameter file", failures, r["node_log"])
    check(r["exited"] and r["code"] == 0, "node reached the goal using the Odometry message and exited cleanly", failures, r["node_log"])

    rec.destroy_node(); rclpy.shutdown()
    print("\nALL ROS CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
