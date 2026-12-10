"""Hardware steps 3-4 check: the move checker (controllers/symbolic/move_check.py), tested WITHOUT ROS.

  A  simulated robot (common/robot.py): every move turns the wheels, every error is within the margin
  B  a simulated robot with WEAK MOTORS (a wheel asked for less than 5 cm/s does not turn, like the real robot when
     lifted: 0.05 m/s did not turn the wheels): the checker must point out the moves that did not happen

Run from the repo root:  python tests/check_symbolic_hw3.py      (a few seconds)
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from common.config import load_config
from common.robot import DiffDriveSim
from controllers.symbolic.move_check import MoveChecker

cfg = load_config()
failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


class WeakMotors(DiffDriveSim):
    """Each wheel ignores commands slower than `min_wheel` m/s."""
    min_wheel = 0.05

    def step(self, v, w):
        h = self.wheel_sep / 2
        wl, wr = v - w * h, v + w * h
        wl, wr = [0.0 if abs(s) < self.min_wheel else s for s in (wl, wr)]
        super().step((wl + wr) / 2, (wr - wl) / (2 * h))


def run(sim_cls, quiet=False):
    chk = MoveChecker(cfg)
    sim = sim_cls(cfg, [0.0, 0.0, 0.0])
    for _ in range(100000):
        v, w, ev = chk.tick(sim.measure(), True)
        for e in ev:
            if not quiet or "SUMMARY" in e or "step" in e:
                print("     " + e)
        sim.step(v, w)
        if chk.finished:
            break
    return chk, sim


print("A: simulated robot")
chk, sim = run(DiffDriveSim)
check(chk.reason == "done" and len(chk.results) == 14, f"all {len(chk.results)} moves played")
check(all(r["moved"] for r in chk.results), "every move turned the wheels")
check(all(r["within"] for r in chk.results), "every error within the margin")
print(f"     the robot ended {100 * np.hypot(*sim.true_pose[:2]):.0f} cm from where it started "
      f"(space needed on the floor), {len(chk.results) * (1.5 + 1.0):.0f} s in total")

print("B: weak motors (a wheel slower than 5 cm/s does not turn)")
chk, _ = run(WeakMotors, quiet=True)
stuck = [(r["v"], r["w"]) for r in chk.results if not r["moved"]]
check((0.0, 0.4) in stuck and (0.0, -0.4) in stuck, f"the slow turns on the spot are flagged: {stuck}")

print("\n" + ("All hardware step 3 checks passed." if not failures else f"{len(failures)} check(s) FAILED"))
sys.exit(1 if failures else 0)
