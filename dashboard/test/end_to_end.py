"""Drives the dashboard's API against the pretend Pi. Run (with both containers up):
    docker compose -f dashboard/docker-compose.yml -f dashboard/test/docker-compose.test.yml exec dashboard python /project/dashboard/test/end_to_end.py"""
import json
import threading
import time
import urllib.error
import urllib.request

BASE = "http://localhost:8080"
events = []


def call(url, body=None, header=True):
    headers = {"Content-Type": "application/json", **({"X-Dashboard": "1"} if header else {})}
    req = urllib.request.Request(BASE + url, None if body is None else json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def listen():
    with urllib.request.urlopen(BASE + "/api/events") as r:
        for line in r:
            if line.startswith(b"data: "):
                events.append(json.loads(line[6:]))


def check(ok, what, info=""):
    print(("  ok  " if ok else "  FAIL ") + what + ("" if ok else f"  {info}"))
    assert ok


def wait_for(cond, seconds):
    end = time.time() + seconds
    while time.time() < end and not cond():
        time.sleep(0.2)
    return cond()


def idle():
    return call("/api/state")[1]["run"] == "idle"


threading.Thread(target=listen, daemon=True).start()
time.sleep(1)
check(call("/api/disconnect", {}, header=False)[0] == 403, "a request without the dashboard header is refused")
code, d = call("/api/connect", {"host": "fakepi", "user": "x", "password": "wrong"})
check(code == 400 and "password" in d["error"], "wrong password gives a clear message", d)
code, d = call("/api/connect", {"host": "fakepi", "user": "x", "password": "fake-pi"})
check(code == 200, "connects and copies the code", d)
code, d = call("/api/run", {"type": "preset", "name": "line"})
check(code == 400 and "Start robot" in d["error"], "no run before the robot software is started", d)
import paramiko
pi = paramiko.SSHClient()
pi.set_missing_host_key_policy(paramiko.AutoAddPolicy())
pi.connect("fakepi", username="x", password="fake-pi", look_for_keys=False, allow_agent=False)


def on_pi(cmd):
    out = pi.exec_command(cmd)[1]
    return out.channel.recv_exit_status()


on_pi("tmux kill-server")                                                   # so the dashboard starts the tmux server
code, d = call("/api/robot/start", {})
check(code == 200, "starts both halves and sees the odometry", d)
s = call("/api/state")[1]
check(s["desktop"] and s["hardware"] and not s["pid"], "status lights", s)

code, d = call("/api/preview", {"type": "preset", "name": "square"})
check(code == 200 and d["reached"], "simulator preview of the square", d.get("error"))

code, d = call("/api/run", {"type": "points", "points": [[0, 0], [0.6, 0], [0.6, 0.4]]})
check(code == 200, "starts a run of a drawn path", d)
check(wait_for(idle, 40), "the run ends by itself")
poses = [e["row"] for e in events if e["kind"] == "pose"]
check(len(poses) > 30, "live poses arrive", [e for e in events if e["kind"] in ("log", "error")][-5:])
check(abs(poses[-1][1] - 0.6) < 0.1 and abs(poses[-1][2] - 0.4) < 0.1, "ends at the drawn end point", poses[-1])

# the robot now faces left: a second path must still start at the robot and go the way it faces
events.clear()
call("/api/run", {"type": "points", "points": [[0, 0], [0.5, 0]]})
check(wait_for(idle, 40), "second run ends")
poses = [e["row"] for e in events if e["kind"] == "pose"]
check(abs(poses[0][1]) < 0.05 and abs(poses[-1][1] - 0.5) < 0.1 and abs(poses[-1][2]) < 0.08,
      "second path is relative to where the robot is and faces", (poses[0], poses[-1]))

events.clear()
call("/api/run", {"type": "preset", "name": "circle"})
check(wait_for(lambda: any(e["kind"] == "pose" for e in events), 30), "circle running")
check(call("/api/robot/reset", {})[0] == 400, "no odometry reset during a run")
time.sleep(2)
t0 = time.time()
check(call("/api/stop", {})[0] == 200, "STOP accepted")
check(wait_for(idle, 10), f"run stopped ({time.time() - t0:.1f} s after STOP)")
time.sleep(0.5)
logs = [e["text"] for e in events if e["kind"] == "log"]
check(any("trajectory saved" in t for t in logs) and not any("Traceback" in t for t in logs), "the stopped run is saved, without errors", logs[-5:])
check(not call("/api/state")[1]["pid"], "no PID node left on the Pi")

events.clear()
call("/api/run", {"type": "preset", "name": "circle"})
call("/api/stop", {})
check(wait_for(idle, 30), "STOP while preparing")
time.sleep(3)
check(not any(e["kind"] == "pose" for e in events) and not call("/api/state")[1]["pid"], "... and the robot never started")

on_pi("tmux new-session -d -s mine 'sleep 600'")                            # a session of the user's own
check(call("/api/robot/reset", {})[0] == 200, "odometry reset restarts the desktop half")
check(call("/api/robot/stop", {})[0] == 200, "stops the robot software")
s = call("/api/state")[1]
check(not s["desktop"] and not s["hardware"], "both halves stopped", s)
check(on_pi("tmux has-session -t mine") == 0, "stopping leaves other tmux sessions alone")
print("ALL DASHBOARD CHECKS PASSED")
