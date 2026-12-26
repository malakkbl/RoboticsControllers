"""Start-anywhere check, WITHOUT ROS and without the robot: a pretend room with walls and table legs, a pretend LiDAR,
wheels that count 4.5 % too much turning, moves that are up to 4 % wrong, marks laid by hand (cells of 29.7 cm, robot placed
about 1 cm wrong), a LiDAR 2 cm behind the point the robot turns around, people and moved chairs.

  1. room setup from the 4 corners
  2. the robot is put down anywhere, facing any way: it must find its place (or refuse), then do the whole task

Run from the repo root:  python tests/check_symbolic_anywhere.py [runs] [seed]     (default 6 runs, about a minute)
"""
import math
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from common.config import load_config
from common.odom_correction import HeadingCorrection
from common.robot import DiffDriveSim
from common.room_map import RoomLocalizer, build_room
from common.scan_icp import grid_to_points, rotate_points
from common.scan_rotation import average_grids, scan_to_grid
from controllers.symbolic.anywhere import AnywhereDriver, check_start

warnings.filterwarnings("ignore")
CELL = 0.297                                              # real cell on the floor (problem.yaml: 0.30)
YAW, LEVER, PLATE = 0.5, (-0.02, 0.008), (0.03, 0.01)     # LiDAR angle (deg), LiDAR and plate middle seen from the axle


def box(x0, y0, x1, y1):
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


WALLS = box(-1.2, -2.5, 4.6, 2.45) + [(-1.2, 0.6, -0.7, 0.6), (-0.7, 0.6, -0.7, 1.6), (-0.7, 1.6, -1.2, 1.6),
                                      (3.6, -2.5, 3.6, -1.2), (3.6, -1.2, 4.6, -1.2)]
GLASS = 2                                                 # this wall is seen only 1 time out of 5
ROUND = [(3.2, 0.2, 0.03), (3.2, 0.9, 0.03), (4.0, 0.2, 0.03), (4.0, 0.9, 0.03), (1.0, -1.6, 0.2), (-0.6, -1.2, 0.03)]


def lidar(robot, circles, rng, n=1):
    """n averaged scans as the real pipeline makes them, for the robot (axle) at this true pose on the floor."""
    c, s = math.cos(robot[2]), math.sin(robot[2])
    o = np.array([robot[0] + c * LEVER[0] - s * LEVER[1], robot[1] + s * LEVER[0] + c * LEVER[1]])
    ang = robot[2] + math.radians(YAW) + np.radians(np.arange(360))
    d = np.c_[np.cos(ang), np.sin(ang)]
    r, hit = np.full(360, np.inf), np.full(360, -1)
    with np.errstate(all="ignore"):
        for k, (x0, y0, x1, y1) in enumerate(WALLS):
            e, w = np.array([x1 - x0, y1 - y0]), np.array([x0, y0]) - o
            den = d[:, 0] * e[1] - d[:, 1] * e[0]
            t, u = (w[0] * e[1] - w[1] * e[0]) / den, (w[0] * d[:, 1] - w[1] * d[:, 0]) / den
            ok = (t > 0) & (u >= 0) & (u <= 1) & (t < r)
            r[ok], hit[ok] = t[ok], k
        for cx, cy, rad in circles:
            w = np.array([cx, cy]) - o
            b = d @ w
            disc = b * b - w @ w + rad * rad
            t = b - np.sqrt(np.maximum(disc, 0))
            ok = (disc > 0) & (t > 0) & (t < r)
            r[ok], hit[ok] = t[ok], -2
    grids = []
    for _ in range(n):
        m = r + rng.normal(0, 0.01, 360)
        m[(hit == GLASS) & (rng.random(360) < 0.8)] = np.inf
        grids.append(scan_to_grid(m, 0.0, math.radians(1)))
    return average_grids(grids) if n > 1 else grids[0]


def to_points(grid):
    return rotate_points(grid_to_points(grid), YAW)


def make_room(rng):
    scans, centres, guesses = [], [], []
    for (c, r), h in zip([(0, 0), (7, 0), (7, 5), (0, 5)], [0, 0, math.pi, math.pi]):
        th = h + rng.normal(0, 0.12)
        px, py = (c + 0.5) * CELL + rng.normal(0, 0.008), (r + 0.5) * CELL + rng.normal(0, 0.008)
        cs, sn = math.cos(th), math.sin(th)
        scans.append(to_points(lidar((px - cs * PLATE[0] + sn * PLATE[1], py - sn * PLATE[0] - cs * PLATE[1], th),
                                     ROUND, rng, 10)))
        centres.append(((c + 0.5) * 0.3, (r + 0.5) * 0.3))
        guesses.append((*centres[-1], h))
    room, fit, _ = build_room(scans, guesses, centres, (2.4, 1.8))
    room.lever = np.array(LEVER) + rng.normal(0, 0.004, 2)
    return room, fit


def run(driver, room, rng, start, circles, to_middle=True):
    """One start pose (true floor pose) -> dict with what really happened."""
    pose, info, problem = room.locate(to_points(lidar(start, circles, rng, 10)) + room.lever)
    if problem:
        return dict(status="not sure", why=problem)
    err = math.hypot(pose[0] - start[0], pose[1] - start[1])
    if err > 0.10:
        return dict(status="WRONG PLACE", why=f"{100 * err:.0f} cm off")
    problem = check_start(driver.ctrl, room.to_grid(pose))
    if problem:
        return dict(status="no sign", why=problem)

    sim = DiffDriveSim(driver_cfg, start)
    loc, corr = RoomLocalizer(YAW, room, threaded=False), HeadingCorrection(0.955)
    # fresh driver state, same signs
    driver.ctrl.runner.reset()
    driver.t0, driver.finished, driver.stale, driver.rows, driver.n_decisions = None, False, False, [], 0
    gain = {p: rng.uniform(0.96, 1.04, 2) for p in range(driver.ctrl.abst.P)}       # each move a bit wrong
    ox = oy = oth = 0.0
    loc.pose(corr.update((0, 0, 0)), -1.0)
    loc.set_start(pose, loc.last_odom)
    world, trace, cmds = driver.world, [], []
    for k in range(int(300 / driver.dt)):
        t = k * driver.dt
        g = np.array(room.to_grid(loc.pose(corr.update((ox, oy, oth)), t)))
        v, w, _ = driver.tick(g, True, t)
        cmds.append((v, w))
        if driver.finished:
            break
        gv, gw = gain[driver._p] if driver._p is not None else (1, 1)
        x, y, th = sim.x, sim.y, sim.th
        sim.step(v * gv, w * gw)
        dth, dist = math.remainder(sim.th - th, 2 * math.pi), math.hypot(sim.x - x, sim.y - y)
        ox, oy, oth = ox + dist * math.cos(oth + dth / 1.91), oy + dist * math.sin(oth + dth / 1.91), oth + dth / 0.955
        trace.append((sim.x / CELL * 0.3, sim.y / CELL * 0.3, driver.ctrl.runner.signed))
        if k % 3 == 0:
            loc.scan(scan_once(sim, circles, rng), t)
    P = np.array(trace)
    bad = world.rects("obstacle") + world.rects("C")
    clear = min(np.hypot(np.maximum(np.maximum(a - P[:, 0], P[:, 0] - c), 0),
                         np.maximum(np.maximum(b - P[:, 1], P[:, 1] - d), 0)).min() for a, b, c, d in bad)
    x0, y0, x1, y1 = world.bounds
    Q, P = P[P[:, 2] > 0], P[:, :2]                       # Q: once it follows the signs
    Q = Q if len(Q) else P
    edge = min(Q[:, 0].min() - x0, x1 - Q[:, 0].max(), Q[:, 1].min() - y0, y1 - Q[:, 1].max())
    seen = [n for n in ("B", "A") if any(((P[:, 0] > a) & (P[:, 0] < c) & (P[:, 1] > b) & (P[:, 1] < d)).any()
                                         for a, b, c, d in world.rects(n))]
    a, b, c, d = world.rects("target")[0]
    end = P[-1]
    return dict(status=driver.reason, clear=clear, edge=edge, seen=seen, in_target=a < end[0] < c and b < end[1] < d,
                off=math.hypot(end[0] - (a + c) / 2, end[1] - (b + d) / 2), fixes=loc.n_fix, rejected=loc.n_reject,
                moves=driver.n_decisions, extra=driver.ctrl.runner.extra, rescue=driver.ctrl.runner.rescue, last=cmds[-1], time=t)


def scan_once(sim, circles, rng):
    if abs(sim.v) > 1e-3 or abs(sim.w) > 1e-3:            # not used while moving, so do not compute it
        return np.full(1440, np.nan)
    return lidar((sim.x, sim.y, sim.th), circles, rng)


driver_cfg = load_config()

if __name__ == "__main__":
    n, seed = (int(a) for a in (sys.argv[1:] + ["6", "0"][len(sys.argv) - 1:])[:2])
    rng = np.random.default_rng(seed)
    driver = AnywhereDriver(driver_cfg, verbose=False)
    room, fit = make_room(rng)
    print(f"room setup: cells {100 * 0.3 / fit['scale']:.1f} cm (true 29.7), corners off by {np.round(100 * fit['errors'], 1)} cm")
    done, fails, tried = 0, 0, 0
    while done < n and tried < 6 * n:
        tried += 1
        start = (rng.uniform(0.05, 2.32), rng.uniform(0.05, 1.73), rng.uniform(-math.pi, math.pi))
        circles = list(ROUND)
        if tried % 2 == 0:                                # every other run: 2 chairs gone, 2 people standing around
            circles = circles[:4]
            for _ in range(2):
                a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.0)
                circles.append((1.19 + (1.5 + d) * math.cos(a), 0.89 + (1.2 + d) * math.sin(a), 0.17))
        r = run(driver, room, rng, start, circles)
        head = f"start ({start[0]:.2f}, {start[1]:.2f}, {math.degrees(start[2]):+4.0f} deg)"
        if r["status"] in ("not sure", "no sign"):
            print(f"  --   {head}: {r['status']}: {r['why']}")
            continue
        done += 1
        ok = r["status"] == "done" and r["in_target"] and r["clear"] > 0.09 and r["edge"] > 0.09 and \
            len(r["seen"]) == 2 and r["last"] == (0.0, 0.0)
        fails += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {head}: " + (r["why"] if "why" in r else
              f"{r['status']}, really {100 * r['off']:.0f} cm from the middle of T, {r['moves']} moves ({r['rescue']} to find a sign, {r['extra']} for the middle), "
              f"obstacle/C {100 * r['clear']:.0f} cm, edge {100 * r['edge']:.0f} cm, fixes {r['fixes']}/{r['rejected']} rejected, "
              f"{r['time']:.0f} s"), flush=True)
    print("ALL OK" if not fails and done == n else f"{fails} FAILED of {done}")
    sys.exit(1 if fails or done < n else 0)
