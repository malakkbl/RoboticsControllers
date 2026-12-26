"""The room as a map in the frame of the grid, and "where am I in it?" (used by ros/room_setup.py and
ros/symbolic_anywhere.py). No ROS in here, numpy only.

The LiDAR cannot see the marks on the floor, only walls and furniture. So ONCE, with the grid laid out, we scan the
room from the 4 corner cells (fit_grid): that ties the walls to the grid. From then on, one scan is enough to know the
cell and the heading, wherever the robot was put down (RoomMap.locate): we try every place of the grid and every
heading, and keep the one where the scan lies on the walls. If two places fit, or none does, the answer is refused.

Frames
  room frame : metres, origin = bottom-left corner of cell [0, 0], x along the bottom edge. The map is stored in it.
  grid frame : what the controller uses (problem.yaml). grid (x, y) = scale * room (x, y), same heading.
               The scale is there because cells laid by hand are not exactly cell_size (A4 = 29.7 cm, not 30).
  lever      : where the LiDAR sits, seen from the point the robot turns around (ahead, left), in m.
"""
import math
import pathlib

import numpy as np

from common.lidar_localizer import (LidarLocalizer, MAX_JUMP, MAX_MATCH, MAX_TURN, MIN_AGREE, _place, _thin, _wrap,
                                    compose, inverse)
from common.scan_icp import _nearest

FIELD_CELL = 0.03       # m, resolution of the "distance to the nearest wall" picture
FAR = 0.30              # m, a point further than this from every wall counts as "no wall here", not worse
INLIER = 0.06           # m, scan point this close to the map = agrees
START_AGREE = 0.50      # share of the scan that must agree to accept a start position
START_MATCH = 0.04      # m
START_GAP = 0.12        # the best place must beat every other place by this much


def robust_icp(map_pts, pts, guess, iters=40, gate=0.5):
    """ICP that ignores points without a wall nearby (people, moved chairs): the accepted distance shrinks to 10 cm."""
    pose = tuple(float(g) for g in guess)
    for _ in range(iters):
        moved = _place(pts, pose)
        d, i = _nearest(moved, map_pts)
        keep = d < gate
        if keep.sum() < 20:
            return pose
        a, b = moved[keep], map_pts[i[keep]]
        ca, cb = a.mean(0), b.mean(0)
        h = (a - ca).T @ (b - cb)
        dth = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
        c, s = math.cos(dth), math.sin(dth)
        t = cb - np.array([[c, -s], [s, c]]) @ ca
        new = compose((t[0], t[1], dth), pose)
        step = max(abs(new[0] - pose[0]), abs(new[1] - pose[1]), abs(dth))
        pose, last = new, gate
        gate = max(0.7 * gate, 0.10)
        if step < 1e-4 and last <= 0.10:
            break
    return pose


class RoomMap:
    def __init__(self, points, scale=1.0, lever=(0.0, 0.0), size=(2.4, 1.8)):
        """points: N x 2 in the room frame. size = width, height of the grid in m (room frame)."""
        self.pts = np.asarray(points, float)
        self.scale, self.lever, self.size = float(scale), np.asarray(lever, float), tuple(map(float, size))
        self._build_field()

    # ---- file -----------------------------------------------------------------------
    def save(self, path):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():                                 # keep the previous one
            path.replace(path.with_name(path.stem + "_previous.npz"))
        np.savez(path, points=self.pts, scale=self.scale, lever=self.lever, size=np.array(self.size))

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            return cls(d["points"], float(d["scale"]), d["lever"], d["size"])

    def to_grid(self, pose):
        return (self.scale * pose[0], self.scale * pose[1], pose[2])

    # ---- matching -------------------------------------------------------------------
    def _build_field(self):
        """Picture of the room: every pixel holds the distance to the nearest map point (at most FAR)."""
        m = FAR + 2 * FIELD_CELL
        self.lo = self.pts.min(0) - m
        self.n = np.ceil((self.pts.max(0) + m - self.lo) / FIELD_CELL).astype(int) + 1
        f = np.full(self.n[0] * self.n[1], FAR, np.float32)
        k = int(math.ceil(FAR / FIELD_CELL))
        base = np.floor((self.pts - self.lo) / FIELD_CELL).astype(int)
        for di in range(-k, k + 1):
            for dj in range(-k, k + 1):
                ij = base + (di, dj)
                ok = ((ij >= 0) & (ij < self.n)).all(1)
                d = np.hypot(*(self.lo + (ij[ok] + 0.5) * FIELD_CELL - self.pts[ok]).T)
                np.minimum.at(f, ij[ok, 0] * self.n[1] + ij[ok, 1], d.astype(np.float32))
        self.field = f

    def _distance(self, xy):
        ij = np.floor((xy - self.lo) / FIELD_CELL).astype(np.int64)
        ok = ((ij >= 0) & (ij < self.n)).all(-1)
        idx = np.where(ok, ij[..., 0] * self.n[1] + ij[..., 1], 0)
        return np.where(ok, self.field[idx], FAR)

    def quality(self, pts, pose):
        """(match in m, share that agrees, share of rays that would go THROUGH a known wall) for robot points."""
        d, _ = _nearest(_place(pts, pose), self.pts)
        near = d < INLIER
        match = float(np.median(d[near])) if near.any() else 9.9
        # someone standing there makes a ray shorter; nothing makes it longer than the wall it should hit
        n_bins = 120
        seen = _place(self.pts, inverse(pose)) - self.lever
        mb = ((np.arctan2(seen[:, 1], seen[:, 0]) + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
        wall = np.full(n_bins, np.inf)
        np.minimum.at(wall, mb, np.hypot(seen[:, 0], seen[:, 1]))
        ray = pts - self.lever
        rb = ((np.arctan2(ray[:, 1], ray[:, 0]) + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
        r = np.hypot(ray[:, 0], ray[:, 1])
        through = (r > 1.1 * wall[rb] + 0.25) & ~near
        return match, float(near.mean()), float(through.mean())

    def _candidates(self, pts, xs, ys, ths, keep):
        """Coarse search: mean distance scan-to-walls for every (x, y, heading); returns the best distinct ones."""
        sub = pts[:: max(1, len(pts) // 110)]
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        shift = np.c_[gx.ravel(), gy.ravel()]
        cost = np.empty((len(ths), len(shift)), np.float32)
        for a, th in enumerate(ths):
            cost[a] = self._distance(_place(sub, (0.0, 0.0, th))[None] + shift[:, None]).mean(1)
        out = []
        cost = cost.ravel()
        order = np.argsort(cost)[:6000]
        poses = np.c_[shift[order % len(shift)], np.asarray(ths)[order // len(shift)]]
        while len(poses) and len(out) < keep:
            p = poses[0]
            out.append(tuple(p))
            turn = np.abs((poses[:, 2] - p[2] + np.pi) % (2 * np.pi) - np.pi)
            poses = poses[(np.hypot(poses[:, 0] - p[0], poses[:, 1] - p[1]) > 0.25) | (turn > 0.25)]
        return out

    def _refine(self, pts, guesses):
        """ICP on each guess -> distinct answers, best first: list of (value, pose, match, agree, through)."""
        found = []
        for g in guesses:
            pose = robust_icp(self.pts, pts, g)
            match, agree, through = self.quality(pts, pose)
            found.append((agree - through, pose, match, agree, through))
        found.sort(key=lambda f: -f[0])
        out = []
        for f in found:
            if all(math.hypot(f[1][0] - o[1][0], f[1][1] - o[1][1]) > 0.15 or abs(_wrap(f[1][2] - o[1][2])) > 0.2
                   for o in out):
                out.append(f)
        return out

    def locate_near(self, pts, guess, reach=0.25, turn=0.7):
        """Best pose close to a guess (used while building the map)."""
        g = np.arange(-reach, reach + 1e-9, 0.08)
        found = self._refine(pts, self._candidates(pts, guess[0] + g, guess[1] + g,
                                                   guess[2] + np.arange(-turn, turn + 1e-9, 0.05), 8))
        return found[0]

    def locate(self, pts, margin=0.15):
        """Robot points (robot frame) -> (pose in the room frame or None, info dict, problem text or None).
        No idea needed of where the robot is: the whole grid (+ margin) and all headings are tried."""
        if len(pts) < 100:
            return None, {}, f"the LiDAR sees only {len(pts)} points of the room (is something covering it?)"
        found = self._refine(pts, self._candidates(
            pts, np.arange(-margin, self.size[0] + margin + 0.04, 0.08),
            np.arange(-margin, self.size[1] + margin + 0.04, 0.08), np.radians(np.arange(-180, 180, 4.0)), 14))
        inside = [f for f in found if -margin - 0.1 <= f[1][0] <= self.size[0] + margin + 0.1
                  and -margin - 0.1 <= f[1][1] <= self.size[1] + margin + 0.1]
        if not inside:
            return None, {}, "no place in the grid fits what the LiDAR sees"
        value, pose, match, agree, through = inside[0]
        info = dict(match=match, agree=agree, through=through,
                    second=inside[1][0] if len(inside) > 1 else 0.0, second_pose=inside[1][1] if len(inside) > 1 else None,
                    value=value)
        if match > START_MATCH or value < START_AGREE:
            return None, info, (f"only {100 * agree:.0f} % of the scan fits the saved room. People close to the robot, "
                                "furniture moved since the setup, the robot outside the grid, or another room")
        if value - info["second"] < START_GAP:
            s = info["second_pose"]
            return None, info, (f"two places look the same from here: ({pose[0]:.2f}, {pose[1]:.2f}) facing "
                                f"{math.degrees(pose[2]):.0f} deg and ({s[0]:.2f}, {s[1]:.2f}) facing "
                                f"{math.degrees(s[2]):.0f} deg")
        return pose, info, None


# ---------------------------------------------------------------------------- the one-time setup
def merge_scans(scans, guesses, turn=0.7, step=0.05):
    """Scans (robot frame) from known places, with only roughly known headings -> (their poses, qualities).

    The places are known to a few cm (middle of the corner cells), the headings only to +-20 deg or so. A heading error
    at one corner swings everything seen from there by 30 cm at the other end of the grid, so the scans are not chained
    one after the other: we keep the 4 places fixed, and look for the 4 headings that make ALL the pairs of scans agree
    best. Only then ICP finishes the job."""
    rooms = [RoomMap(_thin(s)) for s in scans]
    offs = np.arange(-turn, turn + 1e-9, step)
    K, n = len(offs), len(scans)
    total = np.zeros((K,) * n, np.float32)                # total[a, b, c, d]: how badly headings a, b, c, d fit
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            sub = scans[j][:: max(1, len(scans[j]) // 120)]
            cost = np.empty((K, K), np.float32)
            for a, da in enumerate(offs):
                inv = inverse((guesses[i][0], guesses[i][1], guesses[i][2] + da))
                for b, db in enumerate(offs):
                    rel = compose(inv, (guesses[j][0], guesses[j][1], guesses[j][2] + db))
                    cost[a, b] = rooms[i]._distance(_place(sub, rel)).mean()
            shape = [1] * n
            shape[i] = shape[j] = K
            total += (cost if i < j else cost.T).reshape(shape)
    best = None
    order = np.argsort(total, axis=None)[:4000]
    combos, tried = np.stack(np.unravel_index(order, total.shape), -1), []
    for combo in combos:
        if any(np.abs(combo - t).max() <= 2 for t in tried):
            continue                                      # nearly the same headings as one already tried
        tried.append(combo)
        poses = [(g[0], g[1], g[2] + offs[k]) for g, k in zip(guesses, combo)]
        for gate in (0.4, 0.3, 0.2, 0.15, 0.1, 0.1):      # every scan settles against all the others
            for k in range(n):
                others = _thin(np.vstack([_place(s, p) for j, (s, p) in enumerate(zip(scans, poses)) if j != k]))
                poses[k] = robust_icp(others, scans[k], poses[k], iters=12, gate=gate)
        quality = []
        for k in range(n):
            others = RoomMap(np.vstack([_place(s, p) for j, (s, p) in enumerate(zip(scans, poses)) if j != k]))
            quality.append(others.quality(scans[k], poses[k]))
        value = sum(q[1] for q in quality)
        if best is None or value > best[0]:
            best = (value, poses, quality)
        if len(tried) >= 4:
            break
    return best[1], best[2]


def fit_grid(poses, centres):
    """poses: LiDAR poses at the spots (any common frame). centres: where the middle of the round plate stood (grid, m).
    Finds the grid (turn, shift, scale) and the spot of the plate's middle seen from the LiDAR, all at once (least
    squares). The noses must point one way at some spots and the other way at others, so that a LiDAR that is not in the
    middle of the plate cancels out. Returns dict(turn, shift, scale, plate, errors)."""
    rows, rhs = [], []
    for (x, y, th), (cx, cy) in zip(poses, centres):
        c, s = math.cos(th), math.sin(th)
        rows += [[x, -y, 1, 0, c, -s], [y, x, 0, 1, s, c]]
        rhs += [cx, cy]
    A, b = np.array(rows), np.array(rhs)
    prior = np.zeros((2, 6))                              # the LiDAR is within a few cm of the middle of the plate
    prior[0, 4] = prior[1, 5] = 0.01 / 0.04               # (4 cm, against 1 cm of placement error)
    sol = np.linalg.lstsq(np.vstack([A, prior]), np.r_[b, 0, 0], rcond=None)[0]
    scale = math.hypot(sol[0], sol[1])
    turn = math.atan2(sol[1], sol[0])
    c, s = math.cos(turn), math.sin(turn)
    plate = np.array([c * sol[4] + s * sol[5], -s * sol[4] + c * sol[5]]) / scale
    err = (A @ sol - b).reshape(-1, 2)
    return dict(turn=turn, shift=(sol[2] / scale, sol[3] / scale), scale=scale, plate=plate,
                errors=np.hypot(err[:, 0], err[:, 1]))


def elsewhere(scans, poses, quality, scale, size):
    """Was a scan taken in another place than announced? Each scan is looked for in the WHOLE grid, with a map made of the
    others. A room with two parallel walls can look almost right the wrong way round, so this must be checked.
    -> list of (index, pose where it fits clearly better)."""
    out = []
    for k in range(len(scans)):
        others = RoomMap(_thin(np.vstack([_place(s, p) for j, (s, p) in enumerate(zip(scans, poses)) if j != k])), scale,
                         size=size)
        xs, ys = np.arange(-0.15, size[0] + 0.2, 0.08), np.arange(-0.15, size[1] + 0.2, 0.08)
        best = others._refine(scans[k], others._candidates(scans[k], xs, ys, np.radians(np.arange(-180, 180, 4.0)), 8))[0]
        far = math.hypot(best[1][0] - poses[k][0], best[1][1] - poses[k][1]) > 0.3 or abs(_wrap(best[1][2] - poses[k][2])) > 0.5
        if far and best[0] > quality[k][1] - quality[k][2] + 0.05:
            out.append((k, best[1]))
    return out


def odd_corner(poses, centres):
    """When the 4 spots do not form the grid: is ONE of them the culprit? -> (index, off x, off y in m) or None.
    Each corner in turn is left out; without the culprit, the other three fit."""
    res = []
    for k in range(len(poses)):
        rest = [i for i in range(len(poses)) if i != k]
        p, c = np.array([poses[i][:2] for i in rest]), np.array([centres[i] for i in rest])
        a, b = p - p.mean(0), c - c.mean(0)
        th = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
        r = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])       # row vectors
        left = float(np.hypot(*(a @ r - b).T).max())
        off = (np.array(poses[k][:2]) - p.mean(0)) @ r + c.mean(0) - np.array(centres[k])
        res.append((left, k, float(off[0]), float(off[1])))
    res.sort()
    return res[0][1:] if res[0][0] < 0.07 and res[1][0] > 1.5 * res[0][0] and math.hypot(*res[0][2:]) > 0.10 else None


def fit_lever(poses):
    """LiDAR poses while the robot turned on the spot -> (lever (ahead, left), leftover error in m)."""
    A, b = [], []
    for x, y, th in poses:
        c, s = math.cos(th), math.sin(th)
        A += [[1, 0, c, -s], [0, 1, s, c]]
        b += [x, y]
    A, b = np.array(A), np.array(b)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    return sol[2:], float(np.abs(A @ sol - b).max())


def build_room(scans, guesses, centres, size):
    """The whole setup: scans from the spots -> (RoomMap, fit dict, scan qualities). size in grid metres."""
    poses, quality = merge_scans(scans, guesses)
    fit = fit_grid(poses, centres)
    to_room = (fit["shift"][0], fit["shift"][1], fit["turn"])
    pts = np.vstack([_place(s, compose(to_room, p)) for s, p in zip(scans, poses)])
    fit["poses"] = [compose(to_room, p) for p in poses]
    return RoomMap(_thin(pts), fit["scale"], size=(size[0] / fit["scale"], size[1] / fit["scale"])), fit, quality


# ---------------------------------------------------------------------------- during the run
class RoomLocalizer(LidarLocalizer):
    """LidarLocalizer (fix at every stop) that uses the saved room instead of a scan of the start spot."""

    def __init__(self, lidar_yaw_deg, room, threaded=True):
        super().__init__(lidar_yaw_deg, threaded)
        self.room = room

    def set_start(self, pose, odom):
        """pose = room pose found by RoomMap.locate while the odometry said `odom`."""
        with self.lock:
            self.offset = compose(pose, inverse(odom))
            self.map_pts, self.keyframes = self.room.pts, [pose]

    def scan(self, grid, t):
        if self.map_pts is not None:                      # nothing to correct before the start is known
            super().scan(grid, t)

    def _fix(self, pts, odom):
        try:
            with self.lock:
                guess = compose(self.offset, odom)
            real = robust_icp(self.map_pts, pts + self.room.lever, guess, iters=25, gate=0.25)
            match, agree, _ = self.room.quality(pts + self.room.lever, real)
            jump = math.hypot(real[0] - guess[0], real[1] - guess[1])
            turn = _wrap(real[2] - guess[2])
            text = f"(match {100 * match:.1f} cm, {100 * agree:.0f} % agree"
            if match > MAX_MATCH or agree < MIN_AGREE or jump > MAX_JUMP or abs(turn) > MAX_TURN:
                self.n_reject += 1
                self.events.append(f"lidar: fix rejected {text}, jump {100 * jump:.0f} cm / {turn:+.2f} rad): "
                                   "keeping the odometry")
                return
            with self.lock:
                self.offset = compose(real, inverse(odom))
            self.n_fix += 1
            self.events.append(f"lidar: fix {100 * (real[0] - guess[0]):+.1f} cm x, "
                               f"{100 * (real[1] - guess[1]):+.1f} cm y, {turn:+.3f} rad {text})")
        finally:
            self.busy = False
