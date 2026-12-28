"""Random maps: an arena with static boxes, moving discs, a start, checkpoints and a goal.

  Map        geometry: collision distance, ray casting (a simulated LiDAR), moving the discs
  Router     shortest distance to a target AROUND the static boxes. Used for the reward, to reject impossible maps,
             and by the planner baseline. The policy never sees it.
  random_map draws a map that is always solvable (ignoring the moving discs)
"""
from itertools import permutations
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


class Map:
    """bounds = (xmin, ymin, xmax, ymax). boxes = rows of (cx, cy, half_x, half_y, angle).
    movers = rows of (cx, cy, radius, vx, vy). targets = checkpoints in visiting order, then the goal."""

    def __init__(self, bounds, boxes, movers, start_pose, targets):
        self.bounds = tuple(map(float, bounds))
        self.boxes = np.asarray(boxes, float).reshape(-1, 5)
        self.movers = np.asarray(movers, float).reshape(-1, 5).copy()
        self.start_pose = np.asarray(start_pose, float)
        self.targets = np.asarray(targets, float).reshape(-1, 2)

    def static_distance(self, pts):
        """Distance from each point to the nearest box or wall (0 or less = inside a box / outside the arena)."""
        pts = np.atleast_2d(pts)
        x0, y0, x1, y1 = self.bounds
        d = np.min([pts[:, 0] - x0, x1 - pts[:, 0], pts[:, 1] - y0, y1 - pts[:, 1]], axis=0)
        if len(self.boxes):
            c, s = np.cos(self.boxes[:, 4]), np.sin(self.boxes[:, 4])
            rel = pts[:, None, :] - self.boxes[None, :, :2]
            qx = np.abs(c * rel[..., 0] + s * rel[..., 1]) - self.boxes[:, 2]      # in each box's own frame
            qy = np.abs(-s * rel[..., 0] + c * rel[..., 1]) - self.boxes[:, 3]
            outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
            d = np.minimum(d, (outside + np.minimum(np.maximum(qx, qy), 0)).min(axis=1))
        return d

    def distance(self, pos):
        """Distance from one point to the nearest obstacle of any kind."""
        d = float(self.static_distance(pos)[0])
        if len(self.movers):
            d = min(d, float((np.hypot(*(self.movers[:, :2] - pos).T) - self.movers[:, 2]).min()))
        return d

    def cast(self, pose, angles, max_range):
        """Distance seen along each angle (relative to the robot's heading), capped at max_range."""
        x, y, th = pose
        dirs = np.column_stack([np.cos(th + angles), np.sin(th + angles)])
        dirs = np.where(np.abs(dirs) < 1e-9, 1e-9, dirs)
        x0, y0, x1, y1 = self.bounds
        tx = np.where(dirs[:, 0] > 0, x1 - x, x0 - x) / dirs[:, 0]
        ty = np.where(dirs[:, 1] > 0, y1 - y, y0 - y) / dirs[:, 1]
        r = np.minimum(tx, ty)
        if len(self.boxes):                                   # slab test, in each box's own frame
            c, s = np.cos(self.boxes[:, 4]), np.sin(self.boxes[:, 4])
            rx, ry = x - self.boxes[:, 0], y - self.boxes[:, 1]
            ox, oy = c * rx + s * ry, -s * rx + c * ry
            dx = dirs[:, :1] * c + dirs[:, 1:] * s
            dy = -dirs[:, :1] * s + dirs[:, 1:] * c
            dx, dy = np.where(np.abs(dx) < 1e-9, 1e-9, dx), np.where(np.abs(dy) < 1e-9, 1e-9, dy)
            ax, bx = (-self.boxes[:, 2] - ox) / dx, (self.boxes[:, 2] - ox) / dx
            ay, by = (-self.boxes[:, 3] - oy) / dy, (self.boxes[:, 3] - oy) / dy
            near = np.maximum(np.minimum(ax, bx), np.minimum(ay, by))
            far = np.minimum(np.maximum(ax, bx), np.maximum(ay, by))
            r = np.minimum(r, np.where((far >= near) & (far >= 0), np.maximum(near, 0), np.inf).min(axis=1))
        if len(self.movers):
            rel = self.movers[:, :2] - [x, y]
            along = dirs @ rel.T
            h2 = self.movers[:, 2] ** 2 - ((rel ** 2).sum(axis=1) - along ** 2)
            t = along - np.sqrt(np.maximum(h2, 0))
            hit = (h2 >= 0) & (along + np.sqrt(np.maximum(h2, 0)) >= 0)
            r = np.minimum(r, np.where(hit, np.maximum(t, 0), np.inf).min(axis=1))
        return np.clip(r, 0.0, max_range)

    def move(self, dt):
        """Advance the discs. They turn back at boxes and walls, and do NOT avoid the robot."""
        for m in self.movers:
            new = m[:2] + m[3:] * dt
            if self.static_distance(new)[0] > m[2]:
                m[:2] = new
            else:
                m[3:] *= -1


class Router:
    """Shortest distances on a grid of points that keep `clearance` metres from boxes and walls."""

    def __init__(self, world, clearance, res=0.05):
        self.world, self.res = world, res
        x0, y0, x1, y1 = world.bounds
        xs, ys = np.arange(x0 + res / 2, x1, res), np.arange(y0 + res / 2, y1, res)
        self.shape = (len(xs), len(ys))
        self.pts = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)
        self.free = world.static_distance(self.pts) >= clearance
        idx, free = np.arange(len(self.pts)).reshape(self.shape), self.free.reshape(self.shape)
        a, b, w = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            p = (slice(0, self.shape[0] - di), slice(max(0, -dj), self.shape[1] - max(0, dj)))
            q = (slice(di, None), slice(max(0, dj), self.shape[1] - max(0, -dj)))
            ok = free[p] & free[q]
            a.append(idx[p][ok]); b.append(idx[q][ok]); w.append(np.full(ok.sum(), res * np.hypot(di, dj)))
        self.edges = np.concatenate(a), np.concatenate(b), np.concatenate(w)

    def _near(self, pos, radius, allowed=None):
        d = np.hypot(*(self.pts - pos).T)
        near = np.flatnonzero((self.free if allowed is None else allowed) & (d <= radius))
        return near, d[near]

    def _entry(self, pos, allowed):
        """Grid points from which a route can start: the allowed ones close to pos, else the closest allowed one."""
        near, d = self._near(pos, 2 * self.res, allowed)
        if len(near) == 0 and allowed.any():                  # squeezed against an obstacle
            points = np.flatnonzero(allowed)
            d_all = np.hypot(*(self.pts[points] - pos).T)
            near, d = points[[d_all.argmin()]], d_all[[d_all.argmin()]]
        return near, d

    def connected(self, field, pos):
        """Is there really a route from pos to the target?"""
        near, _ = self._entry(pos, self.free)
        return bool(np.isfinite(field["dist"][near]).any())

    def field(self, target):
        """(distance to `target`, next grid point on the way) for every grid point."""
        n = len(self.pts)                                     # node n = the exact target position
        near, d = self._near(target, 2 * self.res)
        a, b, w = self.edges
        graph = coo_matrix((np.r_[w, np.maximum(d, 1e-6)], (np.r_[a, near], np.r_[b, np.full(len(near), n)])),
                           shape=(n + 1, n + 1)).tocsr()
        dist, parent = dijkstra(graph, directed=False, indices=n, return_predecessors=True)
        return {"target": np.asarray(target, float), "dist": dist, "parent": parent}

    def distance(self, field, pos):
        """Route length from any position to the field's target. Always finite on a solvable map: boxes can enclose
        pockets of free points cut off from the target, so only points that do reach it are used (an infinite
        distance here would give a nan reward and destroy the networks)."""
        direct = float(np.hypot(*(field["target"] - pos)))
        if direct <= 2 * self.res:
            return direct
        near, d = self._entry(pos, self.free & np.isfinite(field["dist"][:-1]))
        return float((d + field["dist"][near]).min()) if len(near) else np.inf

    def route(self, field, pos):
        """Way-points from pos to the target (needs to know the whole map: only for the planner baseline)."""
        near, d = self._near(pos, 2 * self.res)
        if len(near) == 0:
            near, d = self._near(pos, 6 * self.res)
        if len(near) == 0 or not np.isfinite(field["dist"][near]).any():
            return np.array([pos, field["target"]])
        k, out = near[(d + field["dist"][near]).argmin()], [np.asarray(pos, float)]
        while k != len(self.pts):
            out.append(self.pts[k])
            k = field["parent"][k]
        return np.array(out + [field["target"]])


def shortest_order(start, checkpoints, goal):
    """Best visiting order by straight-line distance (obstacles may be unknown). The goal always stays last."""
    cps = [np.asarray(c, float) for c in checkpoints]
    length = lambda order: sum(np.hypot(*(b - a)) for a, b in zip([np.asarray(start, float), *order], [*order, np.asarray(goal, float)]))
    if len(cps) <= 7:
        return list(min(permutations(cps), key=length))
    order, pos = [], np.asarray(start, float)                 # too many to try them all: always take the nearest
    while cps:
        k = int(np.argmin([np.hypot(*(c - pos)) for c in cps]))
        pos = cps.pop(k)
        order.append(pos)
    return order


def random_map(rng, rl, level, max_tries=200):
    """A random solvable map. Returns (map, router, one distance field per target)."""
    m, lv = rl["map"], rl["levels"][level]
    clearance = rl["robot_radius"] + m["margin"]
    count = lambda key: int(rng.integers(lv[key][0], lv[key][1] + 1))
    n_boxes, n_movers, n_targets = count("boxes"), count("movers"), count("checkpoints") + 1
    for _ in range(max_tries):
        W, H = rng.uniform(*m["width"]), rng.uniform(*m["height"])
        boxes = [[rng.uniform(0, W), rng.uniform(0, H), *(rng.uniform(*m["box_size"], 2) / 2), rng.uniform(0, np.pi)]
                 for _ in range(n_boxes)]
        world = Map((0, 0, W, H), boxes, [], [0, 0, 0], [])

        spots = []                                            # start, then targets: free and far enough apart
        for p in rng.uniform([0, 0], [W, H], (300, 2)):
            if world.static_distance(p)[0] >= clearance and all(np.hypot(*(p - q)) >= m["min_separation"] for q in spots):
                spots.append(p)
                if len(spots) == n_targets + 1:
                    break
        if len(spots) < n_targets + 1:
            continue
        start, checkpoints, goal = spots[0], spots[1:-1], spots[-1]
        if not rl["targets"]["ordered"]:
            checkpoints = shortest_order(start, checkpoints, goal)
        targets = [*checkpoints, goal]
        router = Router(world, clearance)
        fields = [router.field(t) for t in targets]
        if not all(router.connected(f, start) for f in fields):
            continue

        movers = []
        for p in rng.uniform([0, 0], [W, H], (300, 2)):
            if len(movers) == n_movers:
                break
            r, speed, a = rng.uniform(*m["mover_radius"]), rng.uniform(*m["mover_speed"]), rng.uniform(0, 2 * np.pi)
            if world.static_distance(p)[0] > r + 0.02 and np.hypot(*(p - start)) > 0.5 + r:
                movers.append([*p, r, speed * np.cos(a), speed * np.sin(a)])
        if len(movers) < n_movers:
            continue
        world.movers = np.array(movers, float).reshape(-1, 5)
        world.start_pose = np.array([*start, rng.uniform(-np.pi, np.pi)])
        world.targets = np.array(targets)
        return world, router, fields
    raise RuntimeError(f"no solvable map found in {max_tries} tries: fewer/smaller boxes or a bigger arena needed")


def map_from_grid(grid, rl):
    """The prof's grid (symbolic GridWorld, problem.yaml) as a Map. Avoid regions become boxes.
    A target region is replaced by the centre of its first cell."""
    rects = grid.rects("obstacle") + [r for n in grid.spec.get("always_avoid", []) for r in grid.rects(n)]
    boxes = [[(a + c) / 2, (b + d) / 2, (c - a) / 2, (d - b) / 2, 0.0] for a, b, c, d in rects]
    centre = lambda r: [(r[0] + r[2]) / 2, (r[1] + r[3]) / 2]
    targets = [centre(grid.rects(n)[0]) for n in grid.spec["visit_in_order"]]
    world = Map(grid.bounds, boxes, [], grid.start_pose, targets)
    router = Router(world, rl["robot_radius"] + rl["map"]["margin"])
    return world, router, [router.field(t) for t in targets]
