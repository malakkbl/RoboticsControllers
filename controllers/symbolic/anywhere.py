"""Start from any pose of the grid, and stop near the middle of the target. ROS-free, used by ros/symbolic_anywhere.py.

Nothing changes in the model, the signs or the driver: the signs already exist for the whole grid, not only for S.
  - AnywhereDriver : SymbolicDriver that is given grid poses directly (no "odometry (0, 0, 0) = start_pose" any more).
  - AnywhereRunner : reads the signs as before, plus a few extra moves of the SAME menu in two cases:
        1. at the start, when there is no sign where the robot was put down (for example close to an edge, nose to the
           wall): it turns, and drives a little if needed, to the nearest pose that has a sign
        2. at the end, inside the target: it goes closer to the middle
    These extra moves are checked with the model (the robot's centre stays out of the grey zone around the
    obstacle and C), but they do not have the "for sure, whatever the error" guarantee of the signs. Everything between
    the first sign and "reached target" has it, as before.
  - check_start    : can it start here? If not, says what to do.
"""
import math

import numpy as np

from .automaton import SequenceRunner
from .hardware import SymbolicDriver
from .synthesis import avoid_map, default_avoid

GOOD = 0.03             # m, close enough to the middle
MIN_GAIN = 0.015        # m, a plan must bring the robot at least this much closer to be worth it
MAX_EXTRA = 10          # extra moves at most, in the target
MAX_RESCUE = 8          # extra moves at most, before the first sign
EDGE_START = 0.05       # m, it may be put down with its middle this close to the edge of the grid (a line, not a wall)


class AnywhereRunner(SequenceRunner):
    def __init__(self, abst, aut, result, to_middle=True):
        super().__init__(abst, aut, result)
        self.to_middle = to_middle
        r = np.array(abst.world.rects(abst.world.spec["visit_in_order"][-1]))
        self.box = (r[:, 0].min(), r[:, 1].min(), r[:, 2].max(), r[:, 3].max())
        self.middle = np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])
        self.free = ~avoid_map(abst, default_avoid(abst))                 # where the robot's centre may be
        # before the first sign the edge may be closer (the robot was put down there and drives inwards); C and the
        # obstacle keep their full margin
        self.free_start = ~avoid_map(abst, [n for n in default_avoid(abst) if n != "wall"])
        m = int(round(EDGE_START / abst.dx))
        self.free_start[:m] = self.free_start[-m:] = False
        self.free_start[:, :m] = self.free_start[:, -m:] = False
        self.paths = np.stack([m.pts[np.linspace(0, len(m.pts) - 1, 12).astype(int)] for m in abst.moves])   # (P, 12, 3)
        self.turns = [p for p, (v, _) in enumerate(abst.inputs) if v == 0]
        self.drives = [p for p, (v, _) in enumerate(abst.inputs) if v > 0]
        # signs that are still there one small cell and one heading slice further: a safe place to aim for
        self.sure = []
        for w in result["win"]:
            w = w.reshape(abst.nx, abst.ny, abst.nth)
            w = w & np.roll(w, 1, 2) & np.roll(w, -1, 2)
            g = np.zeros_like(w)
            g[1:-1, 1:-1] = np.all([w[1 + i:abst.nx - 1 + i, 1 + j:abst.ny - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
            self.sure.append(g)
        self.extra = self.rescue = 0
        self.signed = False                                               # True once the robot has read its first sign

    def reset(self):
        super().reset()
        self.extra = self.rescue = 0
        self.signed = False

    def step(self, pose):
        status, u = super().step(pose)
        p = None
        if status == "done" and self.to_middle and self.extra < MAX_EXTRA:
            p = self._plan_middle(np.asarray(pose, float))
            self.extra += p is not None
        elif status == "lost" and not self.signed and self.rescue < MAX_RESCUE:
            p = self.plan_rescue(np.asarray(pose, float), self.mode)
            self.rescue += p is not None
        self.signed |= status == "move"
        return (status, u) if p is None else ("move", self.abst.inputs[p])

    # ---- small planner ----------------------------------------------------------------
    def _cells(self, xy):
        ij = np.floor((xy - (self.abst.world.x0, self.abst.world.y0)) / self.abst.dx).astype(int)
        ok = (ij[..., 0] >= 0) & (ij[..., 0] < self.abst.nx) & (ij[..., 1] >= 0) & (ij[..., 1] < self.abst.ny)
        return np.where(ok[..., None], ij, 0), ok

    def _after(self, poses, moves, free):
        """poses (M, 3), moves = list of p -> (end poses (M, len(moves), 3), allowed (M, len(moves)))."""
        path = self.paths[moves]
        c, s = np.cos(poses[:, 2])[:, None, None], np.sin(poses[:, 2])[:, None, None]
        x = poses[:, 0, None, None] + c * path[..., 0] - s * path[..., 1]
        y = poses[:, 1, None, None] + s * path[..., 0] + c * path[..., 1]
        ij, ok = self._cells(np.stack([x, y], -1))
        ok = (ok & free[ij[..., 0], ij[..., 1]]).all(-1)
        return np.stack([x[..., -1], y[..., -1], poses[:, 2, None] + path[:, -1, 2]], -1), ok

    def _options(self, pose, n_drives, free):
        """Turn on the spot 0 to 5 times, then drive 0 to n_drives moves. Yields (end poses, first moves, number of moves)."""
        ends, first, n = [pose], [-1], [0]
        for t in self.turns:
            here = pose[None]
            for k in range(1, 6):
                e, ok = self._after(here, [t], free)
                if not ok[0, 0]:
                    break
                here = e[:, 0]
                ends.append(here[0]); first.append(t); n.append(k)
        ends, first, n = np.array(ends), np.array(first), np.array(n)
        yield ends, first, n
        D = np.array(self.drives)
        for _ in range(n_drives):
            e, ok = self._after(ends, self.drives, free)
            f = np.where(first[:, None] < 0, D[None], first[:, None])
            n = np.broadcast_to(n[:, None] + 1, ok.shape)[ok]
            ends, first = e[ok], f[ok]
            if not len(ends):
                return
            yield ends, first, n

    def _plan_middle(self, pose):
        now = float(np.hypot(*(pose[:2] - self.middle)))
        if now <= GOOD:
            return None
        best, m = (now - MIN_GAIN, None), 0.02
        x0, y0, x1, y1 = self.box
        for ends, first, n in self._options(pose, 2, self.free):
            cost = np.hypot(*(ends[:, :2] - self.middle).T) + 0.002 * n       # at equal distance, fewer moves
            inside = (ends[:, 0] > x0 + m) & (ends[:, 0] < x1 - m) & (ends[:, 1] > y0 + m) & (ends[:, 1] < y1 - m)
            cost = np.where(inside & (first >= 0), cost, np.inf)
            k = int(np.argmin(cost))
            if cost[k] < best[0]:
                best = (float(cost[k]), int(first[k]))
        return best[1]

    def plan_rescue(self, pose, mode):
        """First move of the shortest way to a pose with a sign, or None."""
        best = (np.inf, None)
        for ends, first, n in self._options(pose, 2, self.free_start):
            ij, ok = self._cells(ends[:, :2])
            k = np.floor((ends[:, 2] + np.pi) / self.abst.dth).astype(int) % self.abst.nth
            good = ok & self.sure[mode][ij[:, 0], ij[:, 1], k] & (first >= 0)
            cost = np.where(good, n, np.inf)
            i = int(np.argmin(cost))
            if cost[i] < best[0]:
                best = (float(cost[i]), int(first[i]))
        return best[1]


class AnywhereDriver(SymbolicDriver):
    def __init__(self, *args, to_middle=True, **kw):
        super().__init__(*args, **kw)
        self.start = np.zeros(3)                          # poses arrive in the grid frame already
        c = self.ctrl
        last = self.world.spec["visit_in_order"][-1]
        c.runner = AnywhereRunner(c.abst, c.aut, c.res, to_middle)
        if to_middle:
            c.aut.names[-1] = f"middle of {last}"

    def tick(self, pose, fresh, t):
        v, w, events = super().tick(pose, fresh, t)
        return v, w, [e for e in events if not e.startswith("WARNING: odometry is")]


def _where(world, x, y):
    cell = [int((x - world.x0) // world.cs), int((y - world.y0) // world.cs)]
    names = [n for n in world.names if tuple(cell) in (world.obstacle_cells if n == "obstacle" else world.region_cells[n])]
    if tuple(cell) == (int((world.start_pose[0] - world.x0) // world.cs), int((world.start_pose[1] - world.y0) // world.cs)):
        names.append("S")
    return cell, names


def describe(world, pose):
    """(x, y, heading) -> 'cell [6, 1] = A, nose 90 deg (towards the T side)'."""
    x0, y0, x1, y1 = world.bounds
    if not (x0 <= pose[0] < x1 and y0 <= pose[1] < y1):
        return f"({pose[0]:.2f}, {pose[1]:.2f}) m, OUTSIDE the grid"
    cell, names = _where(world, pose[0], pose[1])
    deg = math.degrees(pose[2])
    side = ["right (along the bottom edge, away from S)", "up (away from the bottom edge)",
            "left (back towards the S side)", "down (towards the bottom edge)"][int(((deg + 45) % 360) // 90)]
    return (f"cell [{cell[0]}, {cell[1]}]{' = ' + '/'.join(names) if names else ''}, at ({pose[0]:.2f}, {pose[1]:.2f}) m, "
            f"nose {deg:+.0f} deg = {side}")


def check_start(ctrl, pose):
    """None if the robot can start from this grid pose, else a sentence that says why not and what to do."""
    a, world = ctrl.abst, ctrl.world
    q = a.quantize(pose)
    if q == a.Q_OUT:
        return "the robot is outside the grid: put its middle inside the grid"
    mode = ctrl.aut.step(0, a.labels_of(q)["inside"])
    win = ctrl.res["win"][mode]
    if mode in ctrl.aut.accepting or win[q] or ctrl.runner.plan_rescue(np.asarray(pose, float), mode) is not None:
        return None
    touched = [n for n in a.labels_of(q)["touches"] if n in default_avoid(a)]
    why = ("too close to " + " and ".join("the edge of the grid" if n == "wall" else "the obstacle" if n == "obstacle"
                                          else n for n in touched)) if touched else "it has no safe first move facing this way"
    # nearest place with a sign, for the best heading
    W = win.reshape(a.nx, a.ny, a.nth).any(2)
    i, j, _ = (int(n) for n in a.ijk(q))
    tips = []
    I, J = np.nonzero(W)
    if len(I):
        n = int(np.argmin((I - i) ** 2 + (J - j) ** 2))
        dx, dy = (I[n] - i) * a.dx, (J[n] - j) * a.dx
        d = math.hypot(dx, dy) + 0.03
        side = " and ".join(([("right" if dx > 0 else "left")] if abs(dx) > 0.012 else []) +
                            ([("up" if dy > 0 else "down")] if abs(dy) > 0.012 else []))
        tips.append(f"move it about {100 * d:.0f} cm {side} on the plan (S = bottom left)")
    return f"{why}. {tips[0][0].upper() + tips[0][1:]}" if tips else why
