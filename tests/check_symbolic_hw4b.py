"""Hardware step 4b check: the command calibration (controllers/symbolic/calibration.py), tested WITHOUT ROS.

A simulated robot that LOSES part of every move, like ours on the floor (turns on the spot lose 18-35 %,
moving turns about 10 %, distances about 5 %):
  A  move check without calibration -> turns outside the margin (what we saw on the floor)
  B  tools/calibrate_moves.py on those results -> a calibration file
  C  move check WITH that file -> every move back within the margin
  D  the full task (A -> B -> target) on the same lazy robot with the calibration: done, no collision

Run from the repo root:  python tests/check_symbolic_hw4b.py      (about a minute)
"""
import subprocess, sys, pathlib, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from common.config import load_config
from common.robot import DiffDriveSim
from controllers.symbolic.frames import odom_to_grid
from controllers.symbolic.hardware import SymbolicDriver
from controllers.symbolic.move_check import MoveChecker

cfg = load_config()
failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


class LazyRobot(DiffDriveSim):
    """Does less than it is told, about like ours on the floor: turning on the spot, 0.12 rad/s of every command
    is lost to friction (so a slow turn loses about a third, a fast one about a sixth); 90 % of a turn while
    driving, 95 % of the distance."""
    def step(self, v, w):
        if abs(v) < 1e-3:
            w = np.sign(w) * max(abs(w) - 0.12, 0.0)
        else:
            w = 0.90 * w
        super().step(0.95 * v, w)


def move_check(cal_file=None):
    chk = MoveChecker(cfg, calibration_file=cal_file)
    sim = LazyRobot(cfg, [0.0, 0.0, 0.0])
    for _ in range(100000):
        v, w, _ = chk.tick(sim.measure(), True)
        sim.step(v, w)
        if chk.finished:
            break
    return chk


def worst(chk):
    e = np.array([r["err"] for r in chk.results])
    return np.abs(e).max(axis=0)


tmp = pathlib.Path(tempfile.mkdtemp())
print("A: lazy robot, no calibration")
chk = move_check()
wa = worst(chk)
chk0 = chk
n_out = sum(not r["within"] for r in chk.results)
check(n_out > 0, f"{n_out} of 14 moves outside the margin (worst turn {wa[2]:.3f} rad), like on the floor")
csv = tmp / "lazy.csv"

def calibrate(csvs, out):
    r = subprocess.run([sys.executable, str(ROOT / "tools/calibrate_moves.py"), *map(str, csvs), "--out", str(out)],
                       capture_output=True, text=True)
    return r.returncode == 0 and out.exists()


def save_csv(chk, path):
    path.write_text(MoveChecker.COLUMNS + "\n" +
                    "\n".join(",".join(str(float(x)) for x in r) for r in chk.rows()) + "\n")


print("B: calibrate from those results, check again, and calibrate a 2nd time (friction is not a fixed %)")
cal = tmp / "calibration.yaml"
save_csv(chk0, csv)
check(calibrate([csv], cal), "tools/calibrate_moves.py wrote a calibration file (round 1)")
chk = move_check(cal)
w1 = worst(chk)
print(f"     after round 1: worst turn {w1[2]:.3f} rad, {sum(not r['within'] for r in chk.results)} move(s) outside")
csv2 = tmp / "round1.csv"
save_csv(chk, csv2)
check(calibrate([csv2], cal), "round 2 file written (gains start from those of round 1)")
print("     " + "\n     ".join(l for l in cal.read_text().splitlines() if "v: 0.0" in l))

print("C: lazy robot, WITH the round-2 calibration")
chk = move_check(cal)
wc = worst(chk)
check(all(r["moved"] for r in chk.results), "every move turned the wheels")
check(all(r["within"] for r in chk.results),
      f"every move within the margin (worst ahead {100 * wc[0]:.1f} cm, left {100 * wc[1]:.1f} cm, turn {wc[2]:.3f} rad)")

print("D: full task on the lazy robot, with the calibration")
drv = SymbolicDriver(cfg, verbose=False, calibration_file=cal)
sim = LazyRobot(cfg, [0.0, 0.0, 0.0])
world, abst = drv.world, drv.ctrl.abst
forbidden = world.rects("obstacle") + [r for n in world.spec.get("always_avoid", []) for r in world.rects(n)]
clear, vmax, wmax, t = np.inf, 0.0, 0.0, 0.0
for k in range(int(300 / drv.dt)):
    t = k * drv.dt
    v, w, _ = drv.tick(sim.measure(), True, t)
    vmax, wmax = max(vmax, abs(v)), max(wmax, abs(w))
    sim.step(v, w)
    x, y, _ = odom_to_grid(sim.true_pose, drv.start)
    d = [x - world.bounds[0], y - world.bounds[1], world.bounds[2] - x, world.bounds[3] - y]
    d += [np.hypot(max(a - x, 0, x - c), max(b - y, 0, y - e)) for (a, b, c, e) in forbidden]
    clear = min(clear, min(d) - abst.r_robot)
    if drv.finished:
        break
check(drv.reason == "done", f"task done ({drv.reason}) in {t:.1f} s, {drv.n_decisions} moves")
check(clear >= 0, f"never touched an obstacle, C or a wall (smallest clearance {100 * clear:.1f} cm)")
check(vmax <= cfg["robot"]["v_max"] + 1e-9 and wmax <= cfg["robot"]["w_max"] + 1e-9,
      f"commands within the limits (max v {vmax:.2f}, max w {wmax:.2f})")

print("\n" + ("All hardware step 4b checks passed." if not failures else f"{len(failures)} check(s) FAILED"))
sys.exit(1 if failures else 0)
