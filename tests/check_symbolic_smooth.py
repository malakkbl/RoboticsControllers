"""Smooth driving against stop-and-go, WITHOUT ROS and without the robot. Same pretend room and LiDAR as
tests/check_symbolic_anywhere.py. The pretend robot is made worse here, because smooth driving leans on the wheels for longer:
  - the wheels drift between two LiDAR fixes like in the 2 real runs of 26 Dec (heading, distance, sideways)
  - the motors do up to 12 % more or less than asked, differently in each run (the gains were measured for stop-and-go moves)

From the same random starts, both versions do the whole task. For each run: is it done, does it end in T, how close to the
obstacle / C / edge, how many stops, how long. For smooth driving, also: how often was the robot really inside the box that the
safety check assumes when a stop is skipped?

Run from the repo root:  python tests/check_symbolic_smooth.py [runs] [seed]     (default 6 runs, under a minute)
"""
import math
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import numpy as np

from check_symbolic_anywhere import CELL, ROUND, YAW, driver_cfg, lidar, make_room, scan_once, to_points
from common import lidar_localizer
from common.odom_correction import HeadingCorrection
from common.robot import DiffDriveSim
from common.room_map import RoomLocalizer
from controllers.symbolic.anywhere import AnywhereDriver, check_start
from controllers.symbolic.smooth import SmoothDriver

warnings.filterwarnings("ignore")


def run(driver, room, rng, start, circles, trace_out=None):
    pose, _, problem = room.locate(to_points(lidar(start, circles, rng, 10)) + room.lever)
    problem = problem or check_start(driver.ctrl, room.to_grid(pose))
    if problem:
        return dict(status="refused", why=problem)
    smooth = isinstance(driver, SmoothDriver)
    sim = DiffDriveSim(driver_cfg, start)
    loc, corr = RoomLocalizer(YAW, room, threaded=False), HeadingCorrection(0.955)
    if smooth:
        driver.ctrl.fix_ready = lambda: loc.done_this_stop and not loc.busy
    driver.ctrl.runner.reset()
    driver.t0, driver.finished, driver.stale, driver.rows, driver.n_decisions = None, False, False, [], 0
    motor = rng.uniform(0.88, 1.12, 2) if smooth else None
    gain = {p: rng.uniform(0.96, 1.04, 2) for p in range(driver.ctrl.abst.P)}       # stop-and-go: calibrated move by move
    ox = oy = oth = way = 0.0
    slip = np.zeros(3)
    loc.pose(corr.update((0, 0, 0)), -1.0)
    loc.set_start(pose, loc.last_odom)
    world, trace, stops, moving, err, dt = driver.world, [], 0, False, [], driver.dt
    checked = 0
    for k in range(int(300 / dt)):
        t = k * dt
        g = np.array(room.to_grid(loc.pose(corr.update((ox, oy, oth)), t)))
        v, w, _ = driver.tick(g, True, t)
        true = np.array([sim.x / CELL * 0.3, sim.y / CELL * 0.3, sim.th])
        if smooth and len(driver.ctrl.log) > checked and len(driver.ctrl.move_log) > driver.ctrl.log[checked][0]:
            n, end, hxy, hth = driver.ctrl.log[checked]    # a stop was skipped: where is the robot really?
            if driver.ctrl.phase != "still":
                e = true - end
                a = end[2]                                 # along / beside the path: it switches a few mm early or late
                err.append((abs(-math.sin(a) * e[0] + math.cos(a) * e[1]), abs(math.cos(a) * e[0] + math.sin(a) * e[1]),
                            abs(math.remainder(e[2], 2 * math.pi)), hxy, hth))
            checked = len(driver.ctrl.log)
        elif smooth and driver.ctrl.phase == "still":
            checked = len(driver.ctrl.log)
        if driver.finished:
            break
        gv, gw = motor if smooth else gain[driver._p] if driver._p is not None else (1.0, 1.0)
        x, y, th = sim.x, sim.y, sim.th
        sim.step(v * gv, w * gw)
        dth, dist = math.remainder(sim.th - th, 2 * math.pi), math.hypot(sim.x - x, sim.y - y)
        way += dist + 0.2 * abs(dth)
        if way > 0.13:                                     # about once per move: new wheel errors
            way, slip = 0.0, np.array([rng.normal(1.0, 0.05), rng.normal(0, 0.03), rng.normal(-0.04, 0.06)])
        sc = slip[0] or 1.0
        oth2 = oth + dth / 0.955 - slip[2] * dist / 0.955
        mid = (oth + oth2) / 2
        ox += sc * dist * math.cos(mid) - slip[1] * dist * math.sin(mid)
        oy += sc * dist * math.sin(mid) + slip[1] * dist * math.cos(mid)
        oth = oth2
        is_moving = abs(sim.v) > 1e-3 or abs(sim.w) > 1e-3
        stops += moving and not is_moving
        moving = is_moving
        trace.append((*true[:2], driver.ctrl.runner.signed))
        lidar_localizer.STILL_S, lidar_localizer.N_SCANS = (0.12, 2) if smooth else (0.15, 3)     # as in ros/symbolic_smooth.py
        if smooth and driver.ctrl.phase != "still":
            loc.still_since, loc.buf, loc.done_this_stop = None, [], False
        elif k % 3 == 0:
            loc.scan(scan_once(sim, circles, rng), t)
    P = np.array(trace)
    if trace_out is not None:
        trace_out.append(P)
    bad = world.rects("obstacle") + world.rects("C")
    clear = min(np.hypot(np.maximum(np.maximum(a - P[:, 0], P[:, 0] - c), 0),
                         np.maximum(np.maximum(b - P[:, 1], P[:, 1] - d), 0)).min() for a, b, c, d in bad)
    x0, y0, x1, y1 = world.bounds
    Q = P[P[:, 2] > 0] if (P[:, 2] > 0).any() else P
    edge = min(Q[:, 0].min() - x0, x1 - Q[:, 0].max(), Q[:, 1].min() - y0, y1 - Q[:, 1].max())
    seen = all(any(((P[:, 0] > a) & (P[:, 0] < c) & (P[:, 1] > b) & (P[:, 1] < d)).any() for a, b, c, d in world.rects(n))
               for n in ("B", "A"))
    a, b, c, d = world.rects("target")[0]
    end = P[-1]
    in_t = a < end[0] < c and b < end[1] < d
    fixes = [e for e in loc.events if "fix " in e]
    return dict(status=driver.reason, ok=driver.reason == "done" and in_t and seen and clear > 0.09 and edge > 0.09,
                clear=clear, edge=edge, in_t=in_t, off=math.hypot(end[0] - (a + c) / 2, end[1] - (b + d) / 2),
                stops=stops, time=t, err=err, fixes=fixes, moves=driver.n_decisions)


if __name__ == "__main__":
    n, seed = (int(a) for a in (sys.argv[1:] + ["6", "0"][len(sys.argv) - 1:])[:2])
    rng = np.random.default_rng(seed)
    drivers = {"stop-and-go": AnywhereDriver(driver_cfg, verbose=False), "smooth": SmoothDriver(driver_cfg, verbose=False)}
    drivers["stop-and-go"].ctrl.n += 9                     # like calibration.yaml on the robot: 0.3 s more at every stop
    room, _ = make_room(rng)
    R, done = {k: [] for k in drivers}, 0
    while done < n:
        start = (rng.uniform(0.05, 2.32), rng.uniform(0.05, 1.73), rng.uniform(-math.pi, math.pi))
        s = int(rng.integers(1 << 30))
        two = {k: run(d, room, np.random.default_rng(s), start, ROUND) for k, d in drivers.items()}
        if any(r["status"] == "refused" for r in two.values()):
            continue
        done += 1
        print(f"start ({start[0]:.2f}, {start[1]:.2f}, {math.degrees(start[2]):+4.0f} deg)")
        for k, r in two.items():
            R[k].append(r)
            print(f"   {'ok  ' if r['ok'] else 'FAIL'} {k:12s} {r['status']}, {r['stops']:3d} stops, {r['time']:4.0f} s, really "
                  f"{100 * r['off']:.0f} cm from the middle of T, obstacle/C {100 * r['clear']:.0f} cm, edge {100 * r['edge']:.0f} cm",
                  flush=True)
    print()
    for k, r in R.items():
        print(f"{k:12s} {sum(a['ok'] for a in r)}/{n} ok, on average {np.mean([a['stops'] for a in r]):.0f} stops and "
              f"{np.mean([a['time'] for a in r]):.0f} s; closest to obstacle/C {100 * min(a['clear'] for a in r):.0f} cm, "
              f"to the edge {100 * min(a['edge'] for a in r):.0f} cm")
    E = np.array([e for r in R["smooth"] for e in r["err"]])
    if len(E):
        inside = (np.maximum(E[:, 0], E[:, 1]) < E[:, 3]) & (E[:, 2] < E[:, 4])
        print(f"smooth: {len(E)} stops skipped, robot really inside the assumed box in {100 * inside.mean():.0f} % "
              f"(95 % of the errors below {100 * np.percentile(np.maximum(E[:, 0], E[:, 1]), 95):.1f} cm, "
              f"{np.percentile(E[:, 2], 95):.3f} rad)")
    sys.exit(0 if all(a["ok"] for r in R.values() for a in r) else 1)
