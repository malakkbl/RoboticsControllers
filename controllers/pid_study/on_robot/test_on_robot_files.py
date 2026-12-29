#!/usr/bin/env python3
"""Checks of the robot files WITHOUT ROS, Docker or a robot:   python controllers/pid_study/on_robot/test_on_robot_files.py

1. the node: ros/pid_node.py runs with a stand-in for rclpy, connected to the simulator of common/robot.py;
2. the dashboard add-on: the real web app with a stand-in for the SSH connection.
What this cannot show: real ROS timing, the network, the motors. For ROS itself use the pretend Pi (ROBOT_TESTS.md, step 0).
"""
import json
import os
import pathlib
import sys
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "ros"), str(HERE)]
os.environ.setdefault("DASH_KNOWN_HOSTS", str(pathlib.Path(tempfile.gettempdir()) / "study_known_hosts"))

import numpy as np
from common.config import load_config
from common.robot import DiffDriveSim


def check(ok, what, extra=""):
    print(("  ok   " if ok else "  FAIL ") + what + ("" if ok else f"   {extra}"))
    if not ok:
        sys.exit(1)


# ---- a stand-in for the few parts of ROS that ros/pid_node.py uses -----------------------------------------
class Clock:
    ns = 0

    def now(self):
        return types.SimpleNamespace(nanoseconds=Clock.ns, to_msg=lambda: None, __sub__=None)


class Time:
    def __init__(self, ns): self.nanoseconds = ns
    def __sub__(self, o): return Time(self.nanoseconds - o.nanoseconds)
    def to_msg(self): return None


Clock.now = lambda self: Time(Clock.ns)
PARAMS, SENT, LOGS = {}, [], []


class Node:
    def __init__(self, name): self.name = name
    def declare_parameter(self, n, default, *_): return types.SimpleNamespace(value=PARAMS.get(n, default))
    def create_subscription(self, *a): pass
    def create_publisher(self, _type, topic, _qos): return types.SimpleNamespace(publish=lambda m: SENT.append((topic, m)))
    def create_timer(self, *a): pass
    def get_clock(self): return Clock()
    def destroy_node(self): pass

    def get_logger(self):
        f = lambda text, **_: LOGS.append(text)
        return types.SimpleNamespace(info=f, warn=f, error=f)


class Msg:
    """Any ROS message: attributes appear when they are used."""
    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        v = [] if n == "poses" else Msg()
        setattr(self, n, v)
        return v


def fake_ros():
    def mod(name, **k):
        m = types.ModuleType(name); m.__dict__.update(k); sys.modules[name] = m
    any_ = types.SimpleNamespace
    mod("rclpy"); mod("rcl_interfaces"); mod("rcl_interfaces.msg", ParameterDescriptor=lambda **k: None)
    mod("geometry_msgs"); mod("geometry_msgs.msg", **{n: Msg for n in ("PointStamped", "PoseStamped", "Twist", "TwistStamped")})
    mod("nav_msgs"); mod("nav_msgs.msg", Path=Msg, Odometry=Msg)
    mod("rclpy.node", Node=Node); mod("rclpy.signals", SignalHandlerOptions=any_(NO=0))
    mod("rclpy.qos", DurabilityPolicy=any_(TRANSIENT_LOCAL=0), HistoryPolicy=any_(KEEP_LAST=0), QoSProfile=lambda **k: None,
        ReliabilityPolicy=any_(BEST_EFFORT=0, RELIABLE=0))


def drive(folder, controller, v, path, dropout=None):
    """One run of the node against the simulator. dropout = (from, to) in s: no pose arrives in between."""
    from study_pid_node import StudyPIDNode
    PARAMS.clear(); SENT.clear(); LOGS.clear(); Clock.ns = 10 ** 9
    PARAMS.update(pose_topic="/odometry/filtered", pose_type="Odometry", path_file=str(HERE / "paths" / path), path_frame="robot_start", v_ref=v,
                  controller=controller, path_label=path[:-4], log_file=str(folder / f"dash_{controller}.csv"), live_file=str(folder / "live.csv"))
    cfg = load_config()
    cfg["robot"]["cmd_delay_steps"] = 10
    sim, node, dt = DiffDriveSim(cfg, [0.3, -0.2, 0.0]), StudyPIDNode(), 1 / 30
    k = stale_cmds = 0
    while not node.finished and k < 30 * 310:
        t = k * dt
        if dropout is None or not dropout[0] <= t < dropout[1]:
            x, y, th = sim.measure()
            m = Msg(); o = m.pose.pose
            o.position.x, o.position.y, o.position.z = float(x), float(y), 0.0
            o.orientation.x = o.orientation.y = 0.0
            o.orientation.z, o.orientation.w = float(np.sin(th / 2)), float(np.cos(th / 2))
            m.header.frame_id = "odom"
            node._on_pose(m)
        node._tick()
        cmd = [m for topic, m in SENT if topic == "/cmd_vel"]
        v_c, w_c = (cmd[-1].linear.x, cmd[-1].angular.z) if cmd else (0.0, 0.0)
        if dropout and dropout[0] + 0.4 < t < dropout[1]:
            stale_cmds += abs(v_c) + abs(w_c)
        assert abs(v_c) <= v + 1e-9 and abs(w_c) <= cfg["robot"]["w_max"] + 1e-9, "a command above the limits"
        SENT[:] = SENT[-3:]
        sim.step(v_c, w_c)
        Clock.ns += int(1e9 * dt); k += 1
    node.stop(); last = SENT[-1][1]
    node.save_log()
    meta = json.loads((folder / f"dash_{controller}_meta.json").read_text())
    return node, meta, (last.linear.x, last.angular.z), stale_cmds


def test_node():
    from choices import CONTROLLERS
    print("node, with the simulator instead of the robot")
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for path in ("small_circle.csv", "small_square.csv", "small_figure8.csv", "course_one_box.csv", "course_slalom.csv"):
            for c in CONTROLLERS:
                node, meta, last, _ = drive(d, c, 0.25 if c != "current" else 0.15, path)
                check(meta["reached"] and meta["max_cm"] < 12 and last == (0.0, 0.0), f"{path[:-4]:16s} {c:10s} finishes and stops ({meta['time_s']:.0f} s, rms {meta['rms_cm']} cm)", (meta, last))
        for c in CONTROLLERS:
            node, meta, last, stale = drive(d, c, 0.15, "small_square.csv", dropout=(5.0, 6.5))
            check(meta["reached"] and stale == 0, f"pose lost for 1.5 s, {c}: zero speed, then it resumes", (meta, stale))
        ref = (d / "dash_current_path.csv").exists() and (d / "live.csv").read_text().startswith("RUN,")
        check(ref, "the run log, the path and the live file are written")


# ---- the dashboard ---------------------------------------------------------------------------------------------
def test_dashboard():
    print("dashboard add-on, with a stand-in for the SSH connection")
    import study_dashboard as sd
    from fastapi.testclient import TestClient
    started = []

    class Channel:
        def __init__(self): self.n = 0
        def recv_ready(self): return False
        def exit_status_ready(self): return True
        def close(self): pass
        def send(self, _): pass

    r = sd.robot
    r.status = lambda: {"desktop": True, "hardware": True, "pid": False}
    r.read_pose = lambda timeout=12: (0.0, 0.0, 0.0)
    r.put_text, r.halt = (lambda *_: None), (lambda: None)
    r.run = lambda script, **k: (0, '{"path": "x", "controller": "rule"}\nnot json\n' if "_meta.json" in script else "")
    sd._stream = lambda script, pty=False: started.append(script) or Channel()
    type(r).connected = property(lambda self: True)
    web = TestClient(sd.app, base_url="http://localhost:8080")
    H = {"X-Dashboard": "1"}

    def wait():
        import time
        for _ in range(100):
            if sd.server.state["run"] == "idle":
                return
            time.sleep(0.05)
        check(False, "the run ends")

    up = [f for n in sd.robot_module.UPLOAD for p in [ROOT / n] for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file()]
    names, size = {f.relative_to(ROOT).as_posix() for f in up}, sum(f.stat().st_size for f in up) / 1e6
    need = {"config.yaml", "controllers/pid.py", "ros/pid_node.py", "common/paths.py", "controllers/pid_study/trackers.py", "controllers/pid_study/__init__.py",
            "controllers/pid_study/on_robot/study_pid_node.py", "controllers/pid_study/on_robot/choices.py"}
    check(need <= names and not any("/docs/" in n or "pid_study/results" in n for n in names), f"connecting copies the code but not the papers ({len(names)} files, {size:.1f} MB)")

    html = web.get("/").text
    check("study.js" in html and "app.js" in html, "the page is the normal one plus study.js")
    check(web.get("/app.js").status_code == 200 and web.get("/study.js").status_code == 200, "static files are served")
    check(web.post("/api/study", json={"controller": "rule", "speed": 0.2}).status_code == 403, "a POST without the dashboard header is refused")
    check(web.post("/api/study", json={"controller": "ff", "speed": 0.2}, headers=H).status_code == 400, "an unknown controller is refused")
    check(web.post("/api/study", json={"controller": "rule", "speed": 0.5}, headers=H).status_code == 400, "a speed that is not in the list is refused")
    square = {"type": "points", "points": [[0, 0], [0.8, 0], [0.8, 0.8], [0, 0.8], [0, 0]], "name": "small; square"}
    for c in sd.CONTROLLERS:
        for v in sd.SPEEDS:
            check(web.post("/api/study", json={"controller": c, "speed": v}, headers=H).status_code == 200, f"choose {c} {v}")
            p = web.post("/api/preview", json=square, headers=H).json()
            started.clear()
            ok = web.post("/api/run", json=square, headers=H).status_code == 200
            wait()
            cmd = [s for s in started if "pid_node.py" in s]
            check(p["reached"] and ok and len(cmd) == 1 and "on_robot/study_pid_node.py" in cmd[0] and "ros/pid_node.py" not in cmd[0]
                  and f"-p v_ref:={v} " in cmd[0] and f"-p controller:={c} " in cmd[0] and "-p path_label:=small__square" in cmd[0]
                  and "--params-file ros/cc_robot_params.yaml" in cmd[0], f"  preview ({p['rmse_cm']} cm, {p['duration']} s) and run command", cmd)
    sd.server.state["run"] = "running"
    check(web.post("/api/study", json={"controller": "current", "speed": 0.15}, headers=H).status_code == 400, "no change of controller during a run")
    sd.server.state["run"] = "idle"
    check(web.get("/api/study/results").json()["rows"] == [{"path": "x", "controller": "rule"}], "results are read, broken lines skipped")
    try:
        sd.robot.stream("exec python3 ros/pid_node.py --something-new")
        check(False, "a changed start command is refused")
    except sd.RobotError:
        check(True, "if dashboard/server.py ever changes its start command, the run is refused")
    import re
    pattern = re.findall(r"\[p\]id_node\.py", (ROOT / "dashboard" / "robot.py").read_text())
    check(len(pattern) >= 2 and re.search("[p]id_node.py", "python3 -u controllers/pid_study/on_robot/study_pid_node.py"), "STOP and the status light find our node by its name")


if __name__ == "__main__":
    fake_ros()
    test_node()
    test_dashboard()
    print("ALL CHECKS PASSED")
