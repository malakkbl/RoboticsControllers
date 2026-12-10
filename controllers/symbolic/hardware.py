"""HARDWARE STEP 2: what the ROS node does at every control step, WITHOUT any ROS code.

ros/symbolic_node.py only moves messages around (pose in, (v, w) out). All the decisions are here, so they can be
tested on a laptop with the simulator (tests/check_symbolic_hw2.py), exactly like they will run on the robot.

At every control step (30 times per second), the node calls  driver.tick(odom_pose, fresh, t)  and gets (v, w):
  1. no fresh pose (older than pose_timeout)  -> (0, 0): the robot stops and we wait
     when the pose comes back                  -> the current move is dropped; the robot stands still for 0.5 s,
                                                  takes new readings and decides again from where it really is
  2. first fresh pose                          -> the run starts (warning if the odometry is not near (0, 0, 0):
                                                  the EKF was not restarted on the start spot, see frames.py)
  3. odometry pose -> grid pose (frames.py)    -> SymbolicController.step  (the decide / drive / listen cycle)
  4. the run ends when the task is done (A -> B -> target), when the robot is "lost" (no sign where it is: it stops,
     it never guesses), or after max_time.
"""
import numpy as np

from .calibration import Calibration
from .controller import SymbolicController, task_path
from .frames import odom_to_grid

SETTLE_STEPS = 15     # control steps (0.5 s) standing still after a pose dropout, before taking new readings


class SymbolicDriver:
    def __init__(self, cfg, max_time=300.0, problem_path=None, verbose=True, calibration_file=None):
        """calibration_file: controllers/symbolic/calibration.yaml for the real robot (step 4b); None = no calibration."""
        dt = 1.0 / cfg["robot"]["control_rate_hz"]
        self.ctrl = SymbolicController(cfg, problem_path=problem_path, verbose=verbose)
        self.cal = Calibration.load(self.ctrl.abst.inputs, calibration_file) if calibration_file else None
        if self.cal is not None:
            self.ctrl.n += self.cal.settle_steps(dt)        # extra standstill before each measurement
        self._p = None                                     # number of the move being driven
        self.world = self.ctrl.world
        self.start = np.array(self.world.start_pose, float)
        self.path = task_path(self.world)                  # start -> A -> B -> target, only for logs and plots
        self.dt = dt
        self.max_time = float(max_time)
        self.t0 = None
        self.stale = False
        self.finished = False
        self.reason = None                                 # why the run ended: done / lost / max_time
        self.rows = []                                     # one row per control step, see COLUMNS
        self.n_decisions = 0

    COLUMNS = "t,x,y,th,v_cmd,w_cmd,mode,target_x,target_y,odom_x,odom_y,odom_th"

    @property
    def mode_name(self):
        return self.ctrl.aut.names[self.ctrl.runner.mode]

    def tick(self, odom_pose, fresh, t):
        """odom_pose = latest [x, y, theta] from the odometry (or None), fresh = is it recent enough,
        t = node time in s. Returns (v, w, events): events = list of short texts for the node to log."""
        events = []
        if self.finished:
            return 0.0, 0.0, events
        if odom_pose is None or not fresh:
            if not self.stale and self.t0 is not None:
                events.append("pose lost: stopping")
            self.stale = True
            return 0.0, 0.0, events
        odom_pose = np.asarray(odom_pose, float)

        if self.t0 is None:                                # ---- first fresh pose: the run starts
            self.ctrl.reset(self.path, self.dt)
            self.t0 = t
            d = float(np.hypot(odom_pose[0], odom_pose[1]))
            if d > 0.05 or abs(odom_pose[2]) > 0.1:
                events.append(f"WARNING: odometry is ({odom_pose[0]:.2f}, {odom_pose[1]:.2f}, {odom_pose[2]:.2f}), "
                              "not (0, 0, 0). Was the EKF restarted with the robot on the start spot? (Hardware.md Run 7)")
            g = odom_to_grid(odom_pose, self.start)
            events.append(f"run started: grid pose ({g[0]:.3f}, {g[1]:.3f}, {g[2]:.3f}), looking for {self.mode_name}")
            self.stale = False
        elif self.stale:                                   # ---- pose is back after a dropout
            self.stale = False
            self.ctrl.move, self.ctrl.readings = None, []
            self.ctrl.k = self.ctrl.n - self.ctrl.abst.n_avg - SETTLE_STEPS
            events.append("pose is back: standing still, then deciding again from here")

        tt = t - self.t0
        if tt > self.max_time:
            return self._finish("max_time", f"max_time {self.max_time:.0f} s exceeded: stopping", events)

        grid = odom_to_grid(odom_pose, self.start)
        mode_before, moves_before = self.ctrl.runner.mode, len(self.ctrl.move_log)
        v, w = self.ctrl.step(grid, tt)
        if self.ctrl.runner.mode != mode_before:
            events.append(f"reached {self.ctrl.aut.names[mode_before].replace('go to ', '')}: "
                          f"now {self.mode_name}")
        if self.ctrl.done:
            return self._finish("done", f"TASK DONE at t={tt:.1f} s, grid pose ({grid[0]:.2f}, {grid[1]:.2f}), "
                                        f"{len(self.ctrl.move_log)} moves", events)
        if self.ctrl.status == "lost":
            q = self.ctrl.abst.quantize(grid)
            return self._finish("lost", f"LOST at grid pose ({grid[0]:.3f}, {grid[1]:.3f}, {grid[2]:.2f}): "
                                        f"no sign in this cell (state {q}). Stopping, not guessing.", events)
        if len(self.ctrl.move_log) > moves_before:
            self.n_decisions += 1
            _, u, _ = self.ctrl.move_log[-1]
            self._p = self.ctrl.abst.inputs.index(u)
            events.append(f"move {self.n_decisions}: at ({grid[0]:.2f}, {grid[1]:.2f}, {grid[2]:+.2f}) "
                          f"{self.mode_name}, command v={u[0]:.1f} w={u[1]:+.1f}")
        if self.cal is not None and self.ctrl.move is not None and self._p is not None:
            v, w = self.cal.command(self._p, v, w)         # step 4b: what the motors need to really do the move
        tgt = (self.ctrl.debug or {}).get("target", (np.nan, np.nan))
        self.rows.append([tt, *grid, v, w, self.ctrl.runner.mode, tgt[0], tgt[1], *odom_pose])
        return float(v), float(w), events

    def _finish(self, reason, text, events):
        self.finished, self.reason = True, reason
        events.append(text)
        return 0.0, 0.0, events
