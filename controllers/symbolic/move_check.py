"""HARDWARE STEPS 3 and 4: does the real robot do the 14 moves the way dynamics.py (Move) predicts?

The signs are only "sure" if every real move ends within the disturbance of config_symbolic.yaml
(±1 cm in x, ±1 cm in y, ±0.02 rad) around the end that the model predicts. This checker measures it.

For each move, one after the other (driven by ros/symbolic_move_check.py, 30 times a second):
  1. stand still for `pause` s, then average n_average odometry readings  -> the start pose
  2. play the move's speed profile (ramp up, cruise, ramp down, stop)     -> same commands as the real controller
  3. average n_average readings at the end, while stopped                  -> the end pose
  4. compare with Move.end(start), the end the model predicts. The error is given in the robot's own frame at the
     start: "ahead" = along its nose, "left" = sideways, "turn" = heading.

  step 3 (wheels lifted): the encoders still count, so the odometry still moves. Question: does EVERY move turn the
          wheels? Some moves start from rest with slow wheels (3.5 cm/s for turning on the spot at 0.4 rad/s).
  step 4 (on the floor):  question: is every error within the disturbance?

No ROS here, so it is tested on a laptop by tests/check_symbolic_hw3.py.
"""
import numpy as np

from .abstraction import Abstraction, load_symbolic_params
from .calibration import Calibration
from .dynamics import wrap
from .world import GridWorld

PAUSE_S = 1.0


def default_order(inputs):
    """All moves, each turn followed by its mirror (left then right), so the robot's heading comes back
    and it stays in a small area."""
    order = []
    for v in sorted({u[0] for u in inputs}):
        ws = sorted({u[1] for u in inputs if u[0] == v and u[1] >= 0})
        for w in ws:
            for s in ((w,) if w == 0 else (w, -w)):
                if (v, s) in inputs:
                    order.append(inputs.index((v, s)))
    return order


class MoveChecker:
    def __init__(self, cfg, moves=None, repeats=1, pause=PAUSE_S, problem_path=None, calibration_file=None):
        world = GridWorld.from_yaml(problem_path)
        self.abst = Abstraction(world, load_symbolic_params(cfg), cfg)
        self.dt = self.abst.dt
        # step 4b: the commands sent are calibrated exactly like in ros/symbolic_node.py
        self.cal = (Calibration.load(self.abst.inputs, calibration_file) if calibration_file
                    else Calibration.none(self.abst.inputs))
        self.n_extra = self.cal.settle_steps(self.dt)
        self.W = self.abst.W                                       # disturbance [x, y, theta]
        order = default_order(self.abst.inputs) if moves is None else list(moves)
        self.plan = [p for _ in range(repeats) for p in order]
        self.n_avg = self.abst.n_avg
        self.n_pause = max(int(round(pause / self.dt)), 1)
        self.results = []
        self.finished, self.reason = False, None
        self._i, self._phase, self._k, self._buf, self._start = 0, "pause", 0, [], None

    def _avg(self):
        R = np.array(self._buf)
        return np.array([R[:, 0].mean(), R[:, 1].mean(), np.arctan2(np.sin(R[:, 2]).mean(), np.cos(R[:, 2]).mean())])

    def tick(self, pose, fresh):
        """pose = odometry [x, y, theta], fresh = recent enough. Returns (v, w, events)."""
        events = []
        if self.finished:
            return 0.0, 0.0, events
        if pose is None or not fresh:
            self.finished, self.reason = True, "pose lost"
            return 0.0, 0.0, ["pose lost: stopping the move check"]
        pose = np.asarray(pose, float)
        p = self.plan[self._i]
        mv = self.abst.moves[p]
        if self._phase == "pause":                                 # stand still, then read the start pose
            self._k += 1
            if self._k > self.n_pause - self.n_avg:
                self._buf.append(pose)
            if self._k >= self.n_pause:
                self._start, self._buf, self._phase, self._k = self._avg(), [], "play", 0
                if self.results:                           # did the previous move keep going after its reading?
                    r = self.results[-1]
                    r["drift"] = np.array([*(self._start[:2] - r["end"][:2]), wrap(self._start[2] - r["end"][2])])
                v, w = self.abst.inputs[p]
                events.append(f"move {self._i + 1}/{len(self.plan)}: v={v:.1f} w={w:+.1f} ...")
            return 0.0, 0.0, events
        # play the profile (+ the extra standstill of the calibration); the last n_avg steps are zero: the robot is
        # stopped, read the end pose
        n = len(mv.vs) + self.n_extra
        v, w = self.cal.command(p, mv.vs[self._k], mv.ws[self._k]) if self._k < len(mv.vs) else (0.0, 0.0)
        if self._k >= n - self.n_avg:
            self._buf.append(pose)
        self._k += 1
        if self._k == n:
            self._record(p, mv, self._avg(), events)
            self._buf, self._phase, self._k = [], "pause", 0
            self._i += 1
            if self._i == len(self.plan):
                self.finished, self.reason = True, "done"
                events.append(self.summary())
        return float(v), float(w), events

    def _record(self, p, mv, end, events):
        s = self._start
        pred = np.asarray(mv.end(s), float)
        c, si = np.cos(s[2]), np.sin(s[2])
        d_real, d_pred = end[:2] - s[:2], pred[:2] - s[:2]
        e = end[:2] - pred[:2]
        err = np.array([c * e[0] + si * e[1], -si * e[0] + c * e[1], wrap(end[2] - pred[2])])   # ahead, left, turn
        moved_real = np.array([np.hypot(*d_real), abs(wrap(end[2] - s[2]))])
        moved_pred = np.array([np.hypot(*d_pred), abs(wrap(pred[2] - s[2]))])
        big = moved_pred > np.array([0.01, 0.05])                  # which parts of the move are not ~zero
        moved = bool(np.all(moved_real[big] >= 0.5 * moved_pred[big]))
        within = bool(np.all(np.abs(err) <= self.W))
        r = dict(move=p, v=self.abst.inputs[p][0], w=self.abst.inputs[p][1], start=s, end=end, pred=pred,
                 gain_v=self.cal.gain_v[p], gain_w=self.cal.gain_w[p], drift=np.full(3, np.nan),
                 err=err, dist_pred=moved_pred[0], dist_real=moved_real[0], turn_pred=moved_pred[1],
                 turn_real=moved_real[1], moved=moved, within=within)
        self.results.append(r)
        events.append(f"   predicted {100 * r['dist_pred']:4.1f} cm / {r['turn_pred']:.2f} rad, "
                      f"measured {100 * r['dist_real']:4.1f} cm / {r['turn_real']:.2f} rad  -> "
                      f"error ahead {100 * err[0]:+.1f} cm, left {100 * err[1]:+.1f} cm, turn {err[2]:+.3f} rad   "
                      f"{'' if moved else 'NO/TOO LITTLE MOTION  '}{'within' if within else 'OUTSIDE'} the margin")

    def summary(self):
        if not self.results:
            return "no move finished"
        E = np.array([r["err"] for r in self.results])
        worst = np.abs(E).max(axis=0)
        stuck = [f"v={r['v']:.1f} w={r['w']:+.1f}" for r in self.results if not r["moved"]]
        D = np.array([r["drift"] for r in self.results])
        drift = np.nanmax(np.abs(D[:, 2])) if np.isfinite(D[:, 2]).any() else float("nan")
        outside = sum(not r["within"] for r in self.results)
        lines = [f"SUMMARY of {len(self.results)} moves (calibration: {self.cal.source})",
                 f"  step 3 (wheels): {'every move turned the wheels' if not stuck else 'NO/TOO LITTLE MOTION for ' + ', '.join(stuck)}",
                 f"  step 4 (margin): worst error ahead {100 * worst[0]:.1f} cm, left {100 * worst[1]:.1f} cm, "
                 f"turn {worst[2]:.3f} rad;  margin is ±{100 * self.W[0]:.1f} cm, ±{100 * self.W[1]:.1f} cm, "
                 f"±{self.W[2]:.3f} rad  -> {outside} move(s) outside",
                 f"  after the reading, the robot still turned at most {drift:.3f} rad (should be ~0)"]
        return "\n".join(lines)

    COLUMNS = ("move,v,w,start_x,start_y,start_th,end_x,end_y,end_th,pred_x,pred_y,pred_th,"
               "err_ahead,err_left,err_turn,moved,within,gain_v,gain_w,drift_x,drift_y,drift_th")

    def rows(self):
        return [[r["move"], r["v"], r["w"], *r["start"], *r["end"], *r["pred"], *r["err"], r["moved"], r["within"],
                 r["gain_v"], r["gain_w"], *r["drift"]] for r in self.results]
