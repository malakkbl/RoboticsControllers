"""Smooth driving: follow the same signs, without stopping after every move. ROS-free, used by ros/symbolic_smooth.py.

The stop-and-go version (controller.py, anywhere.py) is not touched. The model, the menu of moves and the signs are the same
too. Three things change:
  1. THE PATH IS THE SAME, THE SPEED IS NOT. A move (v, w) is a piece of circle of 14 cm (v = 0.2) or 9 cm (v = 0.1). Here
     the robot drives that piece of circle without braking at its end, and it steers back when it is beside it.
     Turns on the spot are chained in the same way when they go in the same direction.
  2. THE NEXT SIGN IS READ WHILE DRIVING, about 8 cm before the end of the move. There the robot does not know its position as
     well as when it stands still, so one cell is not enough: we take a BOX of cells around the place where it will be (BOX_*
     below, from the real runs), and keep driving only if the next move is safe from ALL the cells of that box:
         - its swept area touches no obstacle, no C, no edge       (same check as in the synthesis)
         - every cell where it can land has a sign                 (same check as in the synthesis)
         - these signs are closer to the goal than the sign read at the last stop, so it always makes progress
     Of the moves that pass, it takes the one that gets there soonest without wiggling. If none passes, the robot stops.
  3. IT STILL STOPS: when no move passes the check, in B, in A and in the target, between turning on the spot and driving, and
     after MAX_CHAIN moves. At a stop it waits for the LiDAR fix, then reads the sign exactly like the stop-and-go version.

What this does to the guarantee: with stop-and-go it needs "each move ends within the disturbance, measured standing still".
Here it needs in addition "while driving, the robot is inside the box around where it thinks it is". The box is measured on
3 real runs, it is not proven.
"""
import math

import numpy as np

from .anywhere import AnywhereDriver, AnywhereRunner
from .controller import SymbolicController
from .dynamics import wrap
from .synthesis import allowed_moves, avoid_map, default_avoid

MAX_CHAIN = 4                       # moves without a stop, at most
# half size of the box after k moves without a LiDAR fix, from the fixes of the real runs of 26 Dec: 2 stop-and-go runs (added
# up over k moves in a row, 95 % of the cases) and the first smooth run (after 4 moves: 3.4 cm at most, along x or y)
BOX_XY = (0.0, 0.020, 0.025, 0.032, 0.036)
BOX_XY_TURN = (0.0, 0.030, 0.045, 0.055, 0.060)     # turning on the spot shifts it more: 5.5 cm once, after 3 turns in a row
BOX_TH = (0.0, 0.040, 0.050, 0.060, 0.065)      # with 0.02 rad more: from one curve to the next it turns a little late

V_MAX, W_DRIVE, W_TURN = 0.20, 0.70, 0.80      # m/s and rad/s; in a tight curve the robot slows down to keep w <= W_DRIVE
A_UP, A_DOWN, ALPHA_DOWN = 0.40, 0.40, 2.0     # m/s^2, m/s^2, rad/s^2: gentler than the limits of config.yaml
V_MIN, W_MIN = 0.04, 0.35                      # the motors do not move below this
DELAY = 0.10                                   # s between a command and its effect
LEAD = 0.17                                    # s, same but for a change of curve (the turn rate also needs time to change)
K_TH, K_Y = 2.2, 15.0                          # steering back: rad/s per rad, 1/m^2 (times v)
OFF_XY, OFF_TH = 0.04, 0.35                    # further than this from its path: stop and look again
STILL_S, FIX_WAIT_S = 0.2, 1.8                 # s standing still before reading; longest wait for the LiDAR fix
N_READ = 3                                     # positions averaged after the fix (standing still, the wheels do not count)
NEAR = 0.07                                    # m from the middle of T: good enough, no extra move
PASS = 0.015                                   # m, an extra move may not end further than this beyond the middle
FAR = 10 ** 6                                  # "ring" of a cell without a sign
WIGGLE = 0.5                                   # a move that changes the curve must save this many moves per 0.4 rad/s of change


class SmoothController(SymbolicController):
    def __init__(self, base, cal=None, fix_ready=None):
        """base = the controller that is already built (same signs); cal = calibration.yaml gains or None;
        fix_ready() = True when the LiDAR fix of this stop is done (None = no LiDAR: only wait STILL_S)."""
        self.__dict__.update(base.__dict__)
        self.cal, self.fix_ready, self.max_chain = cal, fix_ready, MAX_CHAIN
        a = self.abst
        self.allowed = allowed_moves(a, avoid_map(a, default_avoid(a)))
        # rings[mode][i, j, k] = ring of the sign the robot finds if it lands there (heading twice: 31 is next to 0)
        self.rings = []
        for m in range(self.aut.n_modes):
            nxt = self.aut.next_mode_all(a, m)
            q = np.arange(a.N)
            r = np.where(self.res["win"][nxt, q], self.res["ring"][nxt, q], FAR).reshape(a.nx, a.ny, a.nth)
            self.rings.append(np.concatenate([r, r], 2).astype(np.int32))
        # each move as (length, angle): piece of circle with the same end as the move
        self.arcs = [(v / abs(v) * float(np.abs(m.vs).sum() * a.dt) if v else 0.0, float(m.pts[-1, 2]))
                     for (v, _), m in zip(a.inputs, a.moves)]

    # ---------------------------------------------------------------- Controller interface
    def reset(self, path, dt):
        super().reset(path, dt)
        self.v = self.w = 0.0
        self.n_stops, self.chain, self.next = 0, 0, None
        self.why = []                                  # texts for the log
        self.log = []                                  # (k, planned pose at the end of a move, box): for the tests
        self._stop(0.0)

    def halt(self):
        """Stop here, look again, decide again (pose lost, or too far from the path)."""
        self._halted = True

    def step(self, pose, t):
        pose = np.asarray(pose, float)
        if self._halted:
            self._stop(t)
        if self.phase == "still":
            self._look(pose, t)
        if self.phase == "drive":
            v, w = self._drive(pose, t)
        elif self.phase == "turn":
            v, w = self._turn(pose, t)
        else:
            v, w = 0.0, 0.0
        self.v, self.w = v, w
        self.mode_log.append(self.runner.mode)
        return v, w

    # ---------------------------------------------------------------- standing still
    def _stop(self, t):
        self.phase, self.t_stop, self.t_ready, self.readings = "still", t, None, []
        self.move, self._halted = None, False
        self.v = self.w = 0.0

    def _look(self, pose, t):
        if t - self.t_stop < STILL_S or self.status == "lost":
            return
        if self.t_ready is None:
            if self.fix_ready is None or self.fix_ready() or t - self.t_stop > FIX_WAIT_S:
                self.t_ready = t
            return                                     # the readings start with the next pose, which has the fix in it
        if t - self.t_ready < self.abst.dt - 1e-6:
            return
        self.readings.append(pose)
        if len(self.readings) < N_READ:
            return
        est = self._estimate()                         # ---- from here on: exactly the stop-and-go decision
        r = self.runner
        before = getattr(r, "extra", 0) + getattr(r, "rescue", 0)
        self.status, u = r.step(est)
        if self.status == "done":
            self._done = True
            return
        if self.status == "lost":
            return
        self.signs = getattr(r, "extra", 0) + getattr(r, "rescue", 0) == before       # else: an extra move, never chained
        self.ring0 = int(self.res["ring"][r.mode, self.abst.quantize(est)]) if self.signs else -1
        self.chain = 0
        self.n_stops += 1
        self._begin(self.abst.inputs.index(u), est, t)

    # ---------------------------------------------------------------- one move
    def _begin(self, p, start, t):
        """Start (or go on with) move p from the pose `start`."""
        self.p, self.start, self.next, self.asked = p, np.asarray(start, float), None, False
        self.length, self.angle = self.arcs[p]
        self.end = self._on_path(1.0)
        self.move, self.t_move, self.chain = self.abst.moves[p], t, self.chain + 1
        self.phase = "drive" if self.length else "turn"
        self.move_log.append((t, self.abst.inputs[p], self.runner.mode))
        self.debug = {"target": self.end[:2], "mode": self.runner.mode}

    def _on_path(self, f):
        """The planned pose after a fraction f of the move (piece of circle)."""
        x, y, th = self.start
        a, L = f * self.angle, f * self.length
        chord = L if abs(a) < 1e-9 else L * math.sin(a / 2) / (a / 2)
        return np.array([x + chord * math.cos(th + a / 2), y + chord * math.sin(th + a / 2), wrap(th + a)])

    def _gain(self):
        return (1.0, 1.0) if self.cal is None else (float(self.cal.gain_v[self.p]), float(self.cal.gain_w[self.p]))

    def _errors(self, pose):
        """(fraction of the move done, distance to the left of the path, heading error)."""
        c, s = math.cos(self.start[2]), math.sin(self.start[2])
        dx, dy = pose[0] - self.start[0], pose[1] - self.start[1]
        x, y = c * dx + s * dy, -s * dx + c * dy
        if abs(self.angle) < 1e-9:
            f, ey = x / self.length, y
        else:
            R = self.length / self.angle               # signed radius: the middle of the circle is at (0, R)
            sg = 1.0 if R > 0 else -1.0
            f = math.atan2(sg * x, sg * (R - y)) / self.angle
            ey = sg * (abs(R) - math.hypot(x, y - R))
        return f, ey, wrap(pose[2] - self.start[2] - f * self.angle)

    def _drive(self, pose, t):
        dt = self.abst.dt
        f, ey, eth = self._errors(pose)
        left = (1 - f) * self.length
        curve = self.angle / self.length
        cruise = min(V_MAX, W_DRIVE / max(abs(curve), 1e-9))
        if not self.asked and left < self.v ** 2 / (2 * A_DOWN) + self.v * (DELAY + 2 * dt) + 0.01 and f > 0.2:
            self.asked = True
            self.next = self._choose(pose, abs(ey), abs(eth))
        if self.next is not None and left <= self.v * dt / 2:
            self._begin(self.next, self.end, t)        # no stop: the next piece starts where this one ends
            return self._drive(pose, t)
        if abs(ey) > OFF_XY or abs(eth) > OFF_TH or t - self.t_move > 4.0:
            self.why.append(f"{100 * abs(ey):.0f} cm / {abs(eth):.2f} rad beside its path: stopping to look again"
                            if t - self.t_move <= 4.0 else "this move takes too long: stopping to look again")
            self._stop(t)
            return 0.0, 0.0
        if self.next is None:
            room = left - self.v * DELAY
            if room <= 0.002:
                self._stop(t)
                return 0.0, 0.0
            cruise = min(cruise, max(V_MIN, math.sqrt(2 * A_DOWN * room)))
        else:                                          # slow down before a tighter curve
            L2, a2 = self.arcs[self.next]
            v2 = min(V_MAX, W_DRIVE / max(abs(a2 / L2), 1e-9))
            cruise = min(cruise, math.sqrt(v2 ** 2 + 2 * A_DOWN * max(left - self.v * DELAY, 0)))
        v = float(np.clip(cruise, self.v - A_DOWN * 1.5 * dt, max(self.v, V_MIN / 2) + A_UP * dt))
        if self.next is not None and left < v * LEAD:          # the wheels react late: start the next curve early
            curve = self.arcs[self.next][1] / self.arcs[self.next][0]
        gv, gw = self._gain()
        w = gw * v * curve - K_TH * eth - K_Y * v * ey
        self._sent = (min(gv * v, 0.25), float(np.clip(w, -1.0, 1.0)))
        return v, w

    def _turn(self, pose, t):
        sg = 1.0 if self.angle > 0 else -1.0
        done = sg * wrap(pose[2] - self.start[2])
        left = abs(self.angle) - done
        if not self.asked and left < self.w ** 2 / (2 * ALPHA_DOWN) + abs(self.w) * (DELAY + 2 * self.abst.dt) + 0.03:
            self.asked = True
            self.next = self._choose(pose, 0.0, 0.0, turn=sg)
        if self.next is not None and left <= 0.02:
            self._begin(self.next, [*pose[:2], self.end[2]], t)
            return self._turn(pose, t)
        off = math.hypot(*(pose[:2] - self.start[:2])) > OFF_XY
        if off or t - self.t_move > 4.0:
            self.why.append("slid away while turning: stopping to look again" if off
                            else "this turn takes too long: stopping to look again")
            self._stop(t)
            return 0.0, 0.0
        peak = W_TURN
        if self.next is None:
            left -= abs(self.w) * DELAY
            if left <= 0.01:
                self._stop(t)
                return 0.0, 0.0
            peak = max(W_MIN, min(peak, math.sqrt(2 * ALPHA_DOWN * left)))
        w = sg * min(peak, abs(self.w) + 2.5 * self.abst.dt)
        self._sent = (0.0, float(np.clip(self._gain()[1] * w, -1.0, 1.0)))
        return 0.0, w

    # ---------------------------------------------------------------- the sign, read while driving
    def _choose(self, pose, ey, eth, turn=0.0):
        """Next move if it is safe to go on without a stop from the end of this one, else None."""
        a, mode = self.abst, self.runner.mode
        if not self.signs or self.chain >= self.max_chain:
            return None
        end = self.end if not turn else np.array([pose[0], pose[1], self.end[2]])
        q = a.quantize(end)
        if q == a.Q_OUT or self.aut.step(mode, a.labels_of(q)["inside"]) != mode or not self.res["win"][mode, q]:
            return None                                # in B, A or T: stop there
        k = self.chain
        hxy, hth = (BOX_XY_TURN if turn else BOX_XY)[min(k, len(BOX_XY) - 1)] + ey / 2, BOX_TH[min(k, len(BOX_TH) - 1)] + eth / 2
        cells = self._box(end, hxy, hth)
        if cells is None:
            return None
        same = [p for p, (v, w) in enumerate(a.inputs) if (v == 0 and w * turn > 0 if turn else v > 0)]
        sign = int(self.res["command"][mode, q])
        if sign not in same:
            return None                                # the sign says turn on the spot (or drive, after turning)
        self.log.append((len(self.move_log), end, hxy, hth))
        now, best = a.inputs[self.p][1], (FAR, 0, None)
        for p in same:
            r = self._worst_ring(cells, p, mode)
            if r < self.ring0:                         # safe, and progress: take the one that gets there soonest, smoothly
                best = min(best, (r + WIGGLE * abs(a.inputs[p][1] - now) / 0.4, -a.inputs[p][0], p))
        return best[2]

    def _box(self, pose, hxy, hth):
        """All the states of the box pose +- (hxy, hxy, hth), or None if it sticks out of the grid."""
        a = self.abst
        h = np.array([hxy, hxy, hth])
        lo, hi = a._to_index_box(np.asarray(pose) - h, np.asarray(pose) + h)
        if lo[0] < 0 or lo[1] < 0 or hi[0] >= a.nx or hi[1] >= a.ny:
            return None
        I, J, K = np.meshgrid(*(np.arange(l, u + 1) for l, u in zip(lo, hi)), indexing="ij")
        return a.index(I, J, K).ravel()

    def _worst_ring(self, cells, p, mode):
        """Largest ring where the robot can land with move p from any of these cells; FAR = not allowed."""
        a = self.abst
        if not self.allowed[cells, p].all():
            return FAR
        worst, R = 0, self.rings[mode]
        for lo, hi in zip(a.succ_lo[cells, p].astype(int), a.succ_hi[cells, p].astype(int)):
            k = lo[2] % a.nth
            worst = max(worst, int(R[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, k:k + hi[2] - lo[2] + 1].max()))
            if worst >= self.ring0:
                return FAR
        return worst


class SmoothRunner(AnywhereRunner):
    """AnywhereRunner with a calmer end in the target: it stops when it is NEAR the middle, an extra move may not pass the
    middle, and it never turns back the way it came (it could swing left and right for ever)."""

    def reset(self):
        super().reset()
        self.turned = None

    def _plan_middle(self, pose):
        if np.hypot(*(pose[:2] - self.middle)) <= NEAR:
            return None
        turns, box = self.turns, self.box
        self.turns = [p for p in turns if self.turned is None or self.abst.inputs[p][1] * self.turned > 0]
        side, m = np.sign(pose[:2] - self.middle), PASS + 0.02            # the parent keeps 2 cm from the sides of the box
        lo, hi = np.array(box[:2]), np.array(box[2:])
        lo, hi = np.where(side > 0, self.middle - m, lo), np.where(side < 0, self.middle + m, hi)
        self.box = (*lo, *hi)
        p = super()._plan_middle(pose)
        self.turns, self.box = turns, box
        self.turned = None if p is None or self.abst.inputs[p][0] > 0 else self.abst.inputs[p][1]
        return p


class SmoothDriver(AnywhereDriver):
    """AnywhereDriver (same safety stops, same log) with the smooth controller inside."""

    def __init__(self, *args, fix_ready=None, **kw):
        super().__init__(*args, **kw)
        old = self.ctrl.runner
        self.ctrl.runner = SmoothRunner(old.abst, old.aut, old.res, old.to_middle)
        self.ctrl = SmoothController(self.ctrl, self.cal, fix_ready)
        self.cal = None                                # the gains are applied by the controller, move by move

    def tick(self, pose, fresh, t):
        if self.stale and pose is not None and fresh and self.t0 is not None:
            self.ctrl.halt()
        c = self.ctrl
        c.why = []
        c._sent = (0.0, 0.0)
        v, w, events = super().tick(pose, fresh, t)
        if (v, w) != (0.0, 0.0):
            v, w = c._sent
            self.rows[-1][4:6] = [v, w]
        if self.finished and self.reason == "done":
            events[-1] += f", {c.n_stops} stops"
        return v, w, events + c.why
