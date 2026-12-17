"""PID dashboard: the web server. Run with docker compose (see README.md)."""
import asyncio
import json
import pathlib
import queue
import sys
import threading
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths
from robot import REMOTE, Robot, RobotError

robot = Robot()
app = FastAPI()
clients = []                 # one queue per open browser page
busy = threading.Lock()      # one start/stop of the robot software at a time
state = {"run": "idle", "channel": None, "cancel": False}
state_lock = threading.Lock()


def emit(kind, **data):
    for q in list(clients):
        q.put({"kind": kind, **data})


def log(text):
    emit("log", text=text)


def set_run(value):
    state["run"] = value
    emit("run", state=value)


@app.middleware("http")
async def local_only(request: Request, call_next):
    # the server moves a real robot: refuse other host names (DNS rebinding) and cross-site form posts
    host = (request.headers.get("host") or "").split(":")[0]
    if host not in ("localhost", "127.0.0.1"):
        return JSONResponse({"error": "open the dashboard as http://localhost:8080"}, 403)
    if request.method == "POST" and request.headers.get("x-dashboard") != "1":
        return JSONResponse({"error": "forbidden"}, 403)
    return await call_next(request)


@app.exception_handler(RobotError)
@app.exception_handler(ValueError)
async def nice_errors(_, exc):
    return JSONResponse({"error": str(exc)}, 400)


class Login(BaseModel):
    host: str
    user: str
    password: str


@app.post("/api/connect")
def connect(body: Login):
    host, _, port = body.host.strip().partition(":")
    robot.connect(host, int(port or 22), body.user.strip(), body.password)
    n = robot.upload_code()
    log(f"Connected to {robot.who}. Copied {n} files of your PID code to ~/{REMOTE} on the Pi.")
    return {"ok": True}


@app.post("/api/disconnect")
def disconnect():
    if state["run"] != "idle":
        stop()
    robot.close()
    return {"ok": True}


@app.get("/api/state")
def get_state():
    halves = {"desktop": False, "hardware": False, "pid": False}
    if robot.connected:
        try:
            halves = robot.status()
        except RobotError:
            pass
    return {"connected": robot.connected, "who": robot.who, "run": state["run"], **halves}


def exclusive(fn):
    if state["run"] != "idle":
        raise RobotError("A run is going on. Press STOP first.")
    if not busy.acquire(blocking=False):
        raise RobotError("Still busy with the previous command.")
    try:
        return fn()
    finally:
        busy.release()


def wait_for_odometry():
    log("Waiting for the odometry...")
    x, y, th = robot.read_pose(timeout=25)
    log(f"Robot ready (odometry x={x:.2f} y={y:.2f}).")


@app.post("/api/robot/{action}")
def robot_action(action: str):
    def go():
        if action == "start":
            for name in ("desktop", "hardware"):
                log(f"{name} half: {robot.start_half(name)}")
            wait_for_odometry()
        elif action == "stop":
            robot.stop_half("hardware")
            robot.stop_half("desktop")
            log("Robot software stopped.")
        elif action == "reset":
            log("Restarting the desktop half to reset the odometry...")
            robot.stop_half("desktop")
            robot.start_half("desktop")
            wait_for_odometry()
        else:
            raise ValueError("unknown action")
        return {"ok": True}
    return exclusive(go)


@app.get("/api/log/{name}")
def half_log(name: str):
    if name not in ("desktop", "hardware"):
        raise ValueError("unknown log")
    return {"text": robot.half_log(name, 40) or "(empty)"}


@app.get("/api/paths")
def list_paths():
    return paths.listing()


class Spec(BaseModel):
    type: str
    name: str = ""
    points: list = []


@app.post("/api/path")
def show_path(spec: Spec):
    return paths.describe(paths.resolve(spec.model_dump()))


@app.post("/api/preview")
def preview(spec: Spec):
    return paths.simulate(paths.resolve(spec.model_dump()))


class NewPath(BaseModel):
    name: str
    points: list | None = None
    text: str | None = None


@app.post("/api/paths")
def save_path(body: NewPath):
    paths.save(body.name, body.points, body.text)
    return paths.listing()


@app.post("/api/run")
def start_run(spec: Spec):
    path = paths.resolve(spec.model_dump())
    status = robot.status()
    if not (status["desktop"] and status["hardware"]):
        raise RobotError("The robot software is not running. Press 'Start robot' first.")
    if status["pid"]:
        raise RobotError("A PID node is already running on the Pi (from a terminal?). Press STOP first.")
    if busy.locked():
        raise RobotError("Still busy with the previous command.")
    with state_lock:
        if state["run"] != "idle":
            raise RobotError("A run is already going on.")
        state["cancel"] = False
        set_run("preparing")
    threading.Thread(target=drive, args=(path,), daemon=True).start()
    return {"ok": True}


def drive(path):
    """One run: read where the robot is, put the path in front of it, start ros/pid_node.py, forward what it does."""
    channel = tail = None
    try:
        start = robot.read_pose()
        world = paths.to_world(path.xy, start)
        robot.put_text(f"{REMOTE}/outputs/dashboard_path.csv", "".join(f"{x:.4f},{y:.4f}\n" for x, y in world))
        robot.run(f"rm -f ~/{REMOTE}/outputs/live.csv")     # before tail starts: never show the last run
        stamp = time.strftime("%Y%m%d_%H%M%S")
        env = f"source ~/{REMOTE}/ros/env.sh; cd ~/{REMOTE}; "
        cmd = (env + "exec python3 -u ros/pid_node.py --ros-args --params-file ros/cc_robot_params.yaml "
               f"-p path_file:=outputs/dashboard_path.csv -p corner_radius:=0.0 -p path_frame:=absolute "
               f"-p v_ref:={paths.V_REF} -p log_file:=outputs/dash_{stamp}.csv")
        with state_lock:                        # STOP may have been pressed while we were preparing
            if state["cancel"]:
                log("Run cancelled.")
                return
            channel = state["channel"] = robot.stream(cmd, pty=True)
            set_run("running")
        emit("start", path=paths.thin(path.xy))
        tail = robot.stream(f"tail -n +1 -F ~/{REMOTE}/outputs/live.csv 2>/dev/null", pty=True)
        buffers = {channel: b"", tail: b""}
        ended = None
        while True:
            moved = False
            for ch in (channel, tail):
                while ch.recv_ready():
                    data = ch.recv(65536)
                    if not data:
                        break
                    moved = True
                    *lines, buffers[ch] = (buffers[ch] + data).split(b"\n")
                    for line in lines:
                        text = line.decode(errors="replace").strip()
                        if ch is tail:
                            forward(text, start)
                        elif text and "heading_err" not in text:
                            log(text.split("]: ", 1)[-1])
            if channel.exit_status_ready() and ended is None:
                ended = time.time()
            if ended and time.time() - ended > 1.0:          # let the last live lines arrive
                break
            if not robot.connected:
                raise RobotError("Lost the connection to the Pi.")
            if not moved:
                time.sleep(0.05)
        log(f"Run finished. Trajectory saved on the Pi: ~/{REMOTE}/outputs/dash_{stamp}.csv")
    except Exception as e:                       # whatever goes wrong: make sure the robot is stopped
        log(f"RUN FAILED: {e}")
        emit("error", text=str(e))
        try:
            robot.halt()
        except RobotError:
            log("Could not send the stop command. If the robot still moves, SWITCH IT OFF.")
    finally:
        for ch in (channel, tail):
            if ch:
                ch.close()
        state["channel"] = None
        set_run("idle")


def forward(line, start):
    """A line of the node's live file (odometry frame) -> an event in the frame of the robot at the start."""
    parts = line.split(",")
    if parts[0] != "T" or len(parts) != 11:
        return
    try:
        t, x, y, th, v, w, _, tx, ty, cte = (float(p) for p in parts[1:])
    except ValueError:
        return
    x, y = paths.to_robot(x, y, start)
    tx, ty = paths.to_robot(tx, ty, start)
    emit("pose", row=[round(float(n), 3) for n in (t, x, y, th - start[2], v, w, tx, ty, cte)])


@app.post("/api/stop")
def stop():
    with state_lock:
        state["cancel"] = True
        channel = state["channel"]
    if channel:
        try:
            channel.send("\x03")                 # Ctrl+C: the node publishes zero speed on exit
        except OSError:
            pass
    robot.halt()
    log("STOP sent.")
    return {"ok": True}


def watch_clients():
    """A robot must not drive unwatched: stop the run if no page has been open for a few seconds."""
    alone = None
    while True:
        time.sleep(1)
        if state["run"] == "idle" or clients:
            alone = None
        elif alone is None:
            alone = time.time()
        elif time.time() - alone > 5:
            try:
                stop()
            except RobotError:
                pass
            alone = None


threading.Thread(target=watch_clients, daemon=True).start()


@app.get("/api/events")
async def events(request: Request):
    q = queue.Queue()
    clients.append(q)

    async def stream():
        last = time.time()
        try:
            while not await request.is_disconnected():
                sent = False
                while not q.empty():
                    yield f"data: {json.dumps(q.get())}\n\n"
                    sent = True
                if sent or time.time() - last > 1:
                    if not sent:
                        yield ": still here\n\n"
                    last = time.time()
                await asyncio.sleep(0.05)
        finally:
            clients.remove(q)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")
