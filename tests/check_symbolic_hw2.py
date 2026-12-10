"""Hardware step 2 check: what ros/symbolic_node.py decides, tested WITHOUT ROS (laptop or Pi).

The node only moves messages; every decision is in controllers/symbolic/hardware.py (SymbolicDriver).
Here the simulator (common/robot.py: acceleration limits, command delay, noisy pose) plays the robot and its odometry,
which starts at (0, 0, 0) like the real EKF. 30 times per simulated second: odometry -> driver.tick -> (v, w) -> robot.

Scenarios
  A  normal run: task done (A, then B, then target), never touching anything, commands within the robot's limits,
     the last command is zero
  B  the pose stops arriving for 1 s in the middle of a move: zero speed during the gap, then it carries on
     and still finishes safely
  C  dry run (the robot gets zero): it never moves, and the node keeps deciding without crashing
  D  the EKF was not restarted on the start spot (odometry starts at (0.5, 0, 0)): a WARNING is printed
  E  max_time 10 s: the run stops by itself with zero speed

Run from the repo root:  python tests/check_symbolic_hw2.py     (about 1 minute)
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from common.config import load_config
from common.robot import DiffDriveSim
from controllers.symbolic.frames import odom_to_grid
from controllers.symbolic.hardware import SymbolicDriver

cfg = load_config()
V_MAX, W_MAX = cfg["robot"]["v_max"], cfg["robot"]["w_max"]
failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def drive(seconds, odom_start=(0, 0, 0), max_time=300.0, gap=None, dry_run=False, seed=0):
    """Plays the node + robot for `seconds`. gap = (t_from, t_to): no pose arrives in that window."""
    driver = SymbolicDriver(cfg, max_time=max_time, verbose=False)
    sim = DiffDriveSim(dict(cfg, noise=dict(cfg["noise"], seed=seed)), list(odom_start))
    world, abst = driver.world, driver.ctrl.abst
    forbidden = world.rects("obstacle") + [r for n in world.spec.get("always_avoid", []) for r in world.rects(n)]
    cmds, events, worst, true_xy = [], [], np.inf, []
    for k in range(int(seconds / driver.dt)):
        t = k * driver.dt
        fresh = not (gap and gap[0] <= t < gap[1])
        v, w, ev = driver.tick(sim.measure(), fresh, t)
        events += [(t, e) for e in ev]
        cmds.append((t, v, w))
        sim.step(0.0, 0.0) if dry_run else sim.step(v, w)
        x, y, _ = odom_to_grid(sim.true_pose, driver.start)
        true_xy.append((x, y))
        d = [x - world.bounds[0], y - world.bounds[1], world.bounds[2] - x, world.bounds[3] - y]
        d += [np.hypot(max(a - x, 0, x - c), max(b - y, 0, y - e)) for (a, b, c, e) in forbidden]
        worst = min(worst, min(d) - abst.r_robot)
        if driver.finished:
            break
    return driver, cmds, events, worst, np.array(true_xy)


print("A: normal run")
drv, cmds, ev, worst, _ = drive(300)
modes = [r[6] for r in drv.rows]
check(drv.reason == "done", f"task done ({drv.reason}) in {cmds[-1][0]:.1f} s, {drv.n_decisions} moves")
check(all(b >= a for a, b in zip(modes, modes[1:])) and set(modes) == {0, 1, 2},
      "modes went go to A -> go to B -> go to target, never backwards")
check(worst >= 0, f"never touched an obstacle, C or a wall (smallest clearance {100 * worst:.1f} cm)")
check(max(abs(v) for _, v, _ in cmds) <= V_MAX + 1e-9 and max(abs(w) for _, _, w in cmds) <= W_MAX + 1e-9,
      f"commands within the limits (max v {max(abs(v) for _, v, _ in cmds):.2f}, max w {max(abs(w) for _, _, w in cmds):.2f})")
check(cmds[-1][1:] == (0.0, 0.0), "last command is zero speed")
print("     what the node would log:")
for t, e in ev[:3] + [x for x in ev if "reached" in x[1]] + ev[-1:]:
    print(f"       t={t:5.1f}  {e}")

print("B: pose missing for 1 s, from t = 20 s")
drv, cmds, ev, worst, _ = drive(300, gap=(20.0, 21.0))
in_gap = [(v, w) for t, v, w in cmds if 20.0 <= t < 21.0]
check(all(c == (0.0, 0.0) for c in in_gap), "zero speed during the gap")
check(any("pose lost" in e for _, e in ev) and any("pose is back" in e for _, e in ev), "gap noticed and recovery logged")
check(drv.reason == "done" and worst >= 0,
      f"then finished safely ({drv.reason}, smallest clearance {100 * worst:.1f} cm)")

print("C: dry run (robot never moves) for 20 s")
drv, cmds, ev, worst, xy = drive(20, dry_run=True)
moved = float(np.max(np.hypot(*(xy - xy[0]).T)))
check(moved < 1e-9, f"the robot did not move ({100 * moved:.2f} cm)")
check(drv.n_decisions >= 10 and not drv.finished, f"kept deciding without crashing ({drv.n_decisions} decisions)")

print("D: odometry not reset on the start spot")
drv, cmds, ev, worst, _ = drive(1, odom_start=(0.5, 0.0, 0.0))
check(any("WARNING" in e for _, e in ev), "a WARNING about the EKF start is printed")

print("E: max_time 10 s")
drv, cmds, ev, worst, _ = drive(30, max_time=10.0)
check(drv.reason == "max_time" and cmds[-1][1:] == (0.0, 0.0) and cmds[-1][0] < 10.5,
      f"stopped by itself at t={cmds[-1][0]:.1f} s with zero speed")

print("\n" + ("All hardware step 2 checks passed." if not failures else f"{len(failures)} check(s) FAILED"))
sys.exit(1 if failures else 0)
