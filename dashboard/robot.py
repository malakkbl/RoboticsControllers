"""Everything that happens on the Pi, over one SSH connection. No web code here."""
import os
import pathlib
import shlex
import threading
import time

import paramiko
import yaml

PROJECT = pathlib.Path(__file__).resolve().parents[1]
REMOTE = os.environ.get("DASH_REMOTE_DIR", "malak_pid")                  # our folder in the Pi user's home
UPLOAD = ("common", "controllers", "ros", "paths", "config.yaml")        # what the Pi needs to run the PID
KNOWN_HOSTS = pathlib.Path(os.environ.get("DASH_KNOWN_HOSTS", "/data/known_hosts"))

# The two halves of the robot's software, as in Hardware.md (Run 3 and Run 4).
DESKTOP_CMD = os.environ.get("DASH_DESKTOP_CMD", (
    "cd ~/cc_desktop/CC_ros2_ws && source install/local_setup.bash && "
    "ros2 launch articubot_one desktop.launch.py slam:=false rviz:=false joy:=false"))
HARDWARE_CMD = os.environ.get("DASH_HARDWARE_CMD", (
    "source ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws/install/setup.bash && "
    "if [ -e /dev/ttyUSB0 ]; then ros2 launch articubot_one hardware.launch.py; "
    "else ros2 launch articubot_one hardware.launch.py lidar:=false; fi"))
HALVES = {                        # name: (tmux session, pgrep pattern that does not match itself, command)
    "desktop": ("dash_desktop", "[d]esktop.launch.py", DESKTOP_CMD),
    "hardware": ("dash_hardware", "[h]ardware.launch.py", HARDWARE_CMD),
}
LEFTOVERS = "[e]kf_node|[t]wist_mux|[r]obot_state_publisher|[t]f_to_pose|[r]os2_control_node"


class RobotError(Exception):
    pass


class Robot:
    def __init__(self):
        self.client = None
        self.who = ""

    @property
    def connected(self):
        t = self.client.get_transport() if self.client else None
        return bool(t and t.is_active())

    def connect(self, host, port, user, password):
        self.close()
        c = paramiko.SSHClient()
        KNOWN_HOSTS.parent.mkdir(parents=True, exist_ok=True)
        KNOWN_HOSTS.touch(exist_ok=True)
        c.load_host_keys(str(KNOWN_HOSTS))
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())          # trusted on first use, checked afterwards
        try:
            c.connect(host, port=port, username=user, password=password, timeout=10,
                      look_for_keys=False, allow_agent=False)
        except paramiko.AuthenticationException:
            raise RobotError("Wrong user name or password.")
        except paramiko.BadHostKeyException:
            raise RobotError("This address answers with a different SSH fingerprint than before. If the Pi was "
                             "reinstalled, run: docker compose -f dashboard/docker-compose.yml down -v")
        except (OSError, paramiko.SSHException) as e:
            raise RobotError(f"Cannot reach {host}: {e}. Is the Pi on, and on the same network as this computer?")
        c.get_transport().set_keepalive(5)
        self.client, self.who = c, f"{user}@{host}"

    def close(self):
        if self.client:
            self.client.close()
        self.client, self.who = None, ""

    def run(self, script, timeout=30, ros=False):
        """Run a bash script on the Pi, return (exit status, output)."""
        if not self.connected:
            raise RobotError("Not connected to the Pi.")
        if ros:
            script = f"source ~/{REMOTE}/ros/env.sh; cd ~/{REMOTE}; {script}"
        try:
            _, out, err = self.client.exec_command("bash -c " + shlex.quote(script), timeout=timeout)
            text = out.read().decode(errors="replace") + err.read().decode(errors="replace")
            return out.channel.recv_exit_status(), text
        except (OSError, paramiko.SSHException) as e:
            raise RobotError(f"SSH command failed: {e or 'timed out'}")

    def stream(self, script, pty=False):
        """Start a long-running command; returns its channel. With a pty, Ctrl+C can be sent and a lost
        connection ends the command."""
        if not self.connected:
            raise RobotError("Not connected to the Pi.")
        ch = self.client.get_transport().open_session()
        if pty:
            ch.get_pty(width=200)
        ch.exec_command("bash -c " + shlex.quote(script))
        return ch

    def put_text(self, remote_path, text):
        with self.client.open_sftp() as s:
            with s.open(remote_path, "w") as f:
                f.write(text)

    def upload_code(self):
        """Copy the PID code of this project to ~/malak_pid on the Pi (like the rsync of Hardware.md, Run 1)."""
        files = []
        for name in UPLOAD:
            p = PROJECT / name
            found = [p] if p.is_file() else sorted(p.rglob("*"))
            files += [f for f in found if f.is_file() and "__pycache__" not in f.parts and f.name != ".DS_Store"]
        dirs = {REMOTE, f"{REMOTE}/outputs"}
        for f in files:
            for parent in f.relative_to(PROJECT).parents:
                if str(parent) != ".":
                    dirs.add(f"{REMOTE}/{parent.as_posix()}")
        status, out = self.run("mkdir -p " + " ".join(shlex.quote(d) for d in sorted(dirs)))
        if status:
            raise RobotError(f"Cannot create folders on the Pi: {out}")
        with self.client.open_sftp() as s:
            for f in files:
                s.put(str(f), f"{REMOTE}/{f.relative_to(PROJECT).as_posix()}")
        return len(files)

    # ---- the robot's software ----------------------------------------------------------
    def status(self):
        script = "".join(f"pgrep -f '{pat}' >/dev/null && echo {name}; " for name, (_, pat, _) in HALVES.items())
        script += "pgrep -f '[p]id_node.py' >/dev/null && echo pid; true"
        _, out = self.run(script, timeout=10)
        found = out.split()
        return {name: name in found for name in ("desktop", "hardware", "pid")}

    def start_half(self, name):
        """Start one half in its own tmux session (it keeps running if this computer disconnects)."""
        session, pattern, cmd = HALVES[name]
        if self.run(f"pgrep -f '{pattern}' >/dev/null")[0] == 0:
            return "already running"
        # The command goes into a script file: if it were on tmux's own command line, the tmux server would match
        # `pkill -f` below and stopping one half would kill every tmux session on the Pi.
        script = f"{REMOTE}/outputs/{session}.sh"
        self.run(f"mkdir -p ~/{REMOTE}/outputs")
        self.put_text(script, f"source ~/{REMOTE}/ros/env.sh\n{{ {cmd} ; }} 2>&1 | tee ~/{REMOTE}/outputs/{session}.log\n")
        status, out = self.run(f"tmux kill-session -t {session} 2>/dev/null; tmux new-session -d -s {session} 'bash ~/{script}'")
        if status:
            raise RobotError(f"Could not start the {name} half: {out.strip()} (is tmux installed on the Pi?)")
        time.sleep(3)
        if self.run(f"pgrep -f '{pattern}' >/dev/null")[0] != 0:
            raise RobotError(f"The {name} half stopped right away:\n{self.half_log(name)}")
        return "started"

    def stop_half(self, name):
        session, pattern, _ = HALVES[name]
        script = (f"tmux send-keys -t {session} C-c 2>/dev/null; pkill -INT -f '{pattern}'; "
                  f"for i in $(seq 1 20); do pgrep -f '{pattern}' >/dev/null || break; sleep 0.5; done; "
                  f"pkill -KILL -f '{pattern}'; tmux kill-session -t {session} 2>/dev/null; ")
        if name == "desktop":      # nodes left behind would fight a second EKF / mux after the restart
            script += f"sleep 1; pkill -INT -f '{LEFTOVERS}'; sleep 1; pkill -KILL -f '{LEFTOVERS}'; "
        self.run(script + "true", timeout=40)

    def half_log(self, name, lines=15):
        session = HALVES[name][0]
        return self.run(f"tail -n {lines} ~/{REMOTE}/outputs/{session}.log 2>/dev/null")[1]

    def read_pose(self, timeout=12):
        """(x, y, theta) of /odometry/filtered right now."""
        status, out = self.run(f"timeout {timeout} ros2 topic echo /odometry/filtered --once --field pose.pose",
                               timeout=timeout + 8, ros=True)
        try:
            d = next(x for x in yaml.safe_load_all(out[out.index("position:"):]) if x)
            q = d["orientation"]
            th = __import__("math").atan2(2 * (q["w"] * q["z"] + q["x"] * q["y"]), 1 - 2 * (q["y"] ** 2 + q["z"] ** 2))
            return float(d["position"]["x"]), float(d["position"]["y"]), th
        except (ValueError, KeyError, StopIteration, TypeError, yaml.YAMLError):
            raise RobotError("No odometry from the robot (/odometry/filtered). Press 'Start robot' first; "
                             "if it is started, look at the robot log.")

    def halt(self):
        """Stop the PID node and send zero speed."""
        self.run("pkill -INT -f '[p]id_node.py'; true", timeout=10)
        self.run("timeout 8 ros2 topic pub -r 10 -t 5 /cmd_vel geometry_msgs/msg/Twist '{}' >/dev/null 2>&1; true",
                 timeout=15, ros=True)
