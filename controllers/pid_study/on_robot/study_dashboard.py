"""The PID dashboard with a choice of controller and speed. It wraps dashboard/server.py, which stays as it is:
the connection, the robot's software, the live picture, STOP and "stop when the page is closed" are the same code.
Start it as described in ROBOT_TESTS.md. With "Current gains" at 0.15 m/s it drives like the normal dashboard.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "dashboard"), str(HERE)]

import numpy as np
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

import robot as robot_module
import server
from choices import CONTROLLERS, SPEEDS, describe, make_tracker, planned_time
from common.runner import run
from common.sim_eval import with_plant
from robot import REMOTE, RobotError

app, paths, robot = server.app, server.paths, server.robot
NODE, STUDY_NODE = "exec python3 -u ros/pid_node.py ", "exec python3 -u controllers/pid_study/on_robot/study_pid_node.py "
choice = {"controller": "current", "speed": 0.15}
running = {"label": "path"}
paths.V_REF = choice["speed"]


def needed_on_pi():
    """What is copied when connecting: like the normal dashboard, but from this study only its code, not the papers and results (60 MB)."""
    c, s = ROOT / "controllers", ROOT / "controllers" / "pid_study"
    keep = [p for p in sorted(c.iterdir()) if p.name not in ("pid_study", "__pycache__")] + sorted(s.glob("*.py")) + [s / "on_robot"]
    return tuple(n for n in robot_module.UPLOAD if n != "controllers") + tuple(p.relative_to(ROOT).as_posix() for p in keep)


robot_module.UPLOAD = needed_on_pi()


def config():
    cfg = paths.load_config()
    cfg["controllers"]["pid"]["v_ref"] = choice["speed"]
    return cfg


def info():
    return {**choice, "controllers": CONTROLLERS, "speeds": SPEEDS, "details": describe(config(), choice["controller"])}


class Choice(BaseModel):
    controller: str
    speed: float


def set_choice(body: Choice):
    if body.controller not in CONTROLLERS or body.speed not in SPEEDS:
        raise ValueError("unknown controller or speed")
    with server.state_lock:                             # the same lock as the start of a run
        if server.state["run"] != "idle":
            raise RobotError("A run is going on. Press STOP first.")
        choice.update(controller=body.controller, speed=body.speed)
        paths.V_REF = body.speed                        # the speed dashboard/server.py passes to the node
    server.log(f"Next run: {CONTROLLERS[body.controller]}, top speed {body.speed:g} m/s.")
    return info()


# ---- the run: the same command as the normal dashboard, with our node ----------------------------------
_stream, _drive, _resolve = robot.stream, server.drive, paths.resolve


def stream(script, pty=False):
    if "pid_node.py" in script:
        if script.count(NODE) != 1 or f"-p v_ref:={choice['speed']} " not in script:      # dashboard/server.py has changed
            raise RobotError("The study add-on no longer fits dashboard/server.py: the run was not started.")
        script = script.replace(NODE, STUDY_NODE) + f" -p controller:={choice['controller']} -p path_label:={running['label']}"
    return _stream(script, pty)


def resolve(spec):
    path = _resolve(spec)
    path.label = re.sub(r"[^A-Za-z0-9_-]", "_", str(spec.get("name") or "drawing"))[:40]
    return path


def drive(path):
    running["label"] = getattr(path, "label", "path")
    server.log(f"Controller: {CONTROLLERS[choice['controller']]}, top speed {choice['speed']:g} m/s.")
    _drive(path)


def simulate(path):
    """Preview with the chosen controller: the calibrated simulated robot, from the start of the path."""
    cfg = with_plant(config(), noise_scale=0, cmd_delay_steps=10, alpha_max=6.0)
    tracker = make_tracker(cfg, choice["controller"])
    tracker.reset(path, 1.0 / cfg["robot"]["control_rate_hz"])
    cfg["sim"]["max_time"] = min(300.0, 1.6 * planned_time(tracker, path, choice["speed"]) + 20.0)
    log = run(tracker, path, cfg, start_pose=[0.0, 0.0, 0.0])
    rows = [[round(float(log[k][i]), 3) for k in ("t", "x", "y", "th", "v", "w", "tx", "ty", "cte")] for i in range(0, len(log["t"]), 3)]
    late = log["cte"][log["t"] >= 3.0] if log["t"][-1] > 3.0 else log["cte"]      # like the summary of a real run
    return {"rows": rows, "reached": bool(log["reached"]), "rmse_cm": round(float(100 * np.sqrt(np.mean(late ** 2))), 1),
            "duration": round(float(log["t"][-1]), 1)}


robot.stream, server.drive, paths.resolve, paths.simulate = stream, drive, resolve, simulate


# ---- pages ------------------------------------------------------------------------------------------------
def results():
    """The summaries that the node saved on the Pi, newest last."""
    _, out = robot.run(f"cat ~/{REMOTE}/outputs/dash_*_meta.json 2>/dev/null | tail -n 40; true")
    rows = []
    for line in out.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return {"rows": rows}


def page():
    html = (ROOT / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("</body>", '<script src="/study.js"></script>\n</body>'), headers={"Cache-Control": "no-store"})


mount = app.router.routes.pop()                         # dashboard/server.py ends with the static files at "/", which would hide ours
assert getattr(mount, "name", "") == "static", "dashboard/server.py has changed: its last route is not the static files"
app.add_api_route("/", page, methods=["GET"])
app.add_api_route("/study.js", lambda: FileResponse(HERE / "study.js", media_type="text/javascript", headers={"Cache-Control": "no-store"}), methods=["GET"])
app.add_api_route("/api/study", info, methods=["GET"])
app.add_api_route("/api/study", set_choice, methods=["POST"])
app.add_api_route("/api/study/results", results, methods=["GET"])
app.router.routes.append(mount)
