"""Hardware step 1 check: is the symbolic controller ready to be put on the robot?

Three checks, no ROS and no robot needed (runs on the laptop AND on the Pi):
  1. versions: Python and numpy are new enough (the Pi has Ubuntu 22.04: Python 3.10, numpy 1.21)
  2. frames:   odometry -> grid conversion (controllers/symbolic/frames.py) gives the expected numbers
  3. signs:    loaded from outputs/symbolic_cache/, or written now (and timed, so we know how long the Pi takes)
  4. closed loop: the simulated robot believes it starts at odometry (0, 0, 0), like the real one after the EKF starts.
     Every pose goes through odom_to_grid before the controller sees it. The task must still finish,
     A -> B -> target, without touching anything forbidden.

Run from the repo root:  python tests/check_symbolic_hw1.py      (or python3 on the Pi)
"""
import sys, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

# ---------------------------------------------------------------- 1. versions
print(f"1. Python {sys.version.split()[0]}, numpy {np.__version__}")
if sys.version_info < (3, 9):
    sys.exit("   Python 3.9 or newer is needed (the code uses dict | dict).")
if tuple(int(v) for v in np.__version__.split(".")[:2]) < (1, 21):
    sys.exit("   numpy 1.21 or newer is needed.")
print("   OK")

# ---------------------------------------------------------------- 2. frames
from common.config import load_config
from common.robot import DiffDriveSim
from controllers.symbolic.frames import odom_to_grid, grid_to_odom
from controllers.symbolic.controller import SymbolicController

cfg = load_config()
t0 = time.time()
ctrl = SymbolicController(cfg)                    # 3. loads the signs, or writes them
t_signs = time.time() - t0
world, abst = ctrl.world, ctrl.abst
start = np.array(world.start_pose, float)

print(f"2. Frames, with the grid start {start.tolist()}")
g = odom_to_grid([0, 0, 0], start)
assert np.allclose(g, start), g
print(f"   odometry (0, 0, 0)    -> grid ({g[0]:.3f}, {g[1]:.3f}, {g[2]:.3f})   (= the start: the robot has not moved)")
g = odom_to_grid([0.10, 0, 0], start)
assert np.allclose(g, [start[0] + 0.1 * np.cos(start[2]), start[1] + 0.1 * np.sin(start[2]), start[2]]), g
print(f"   odometry (0.10, 0, 0) -> grid ({g[0]:.3f}, {g[1]:.3f}, {g[2]:.3f})   (10 cm straight ahead, along its nose)")
rng = np.random.default_rng(1)
for _ in range(1000):
    p = np.array([rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-np.pi, np.pi)])
    back = grid_to_odom(odom_to_grid(p, start), start)
    assert np.allclose(back[:2], p[:2]) and abs(np.angle(np.exp(1j * (back[2] - p[2])))) < 1e-9
print("   1000 random poses: odometry -> grid -> odometry gives the same pose back. OK")

# ---------------------------------------------------------------- 3. signs
cache = sorted((ROOT / "outputs" / "symbolic_cache").glob("signs_*.npz"))
print(f"3. Signs ready in {t_signs:.1f} s  (file: outputs/symbolic_cache/{cache[-1].name if cache else '?'})")
try:
    import resource                                     # Linux / Mac only (not on Windows)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 1024 if sys.platform != "darwin" else peak / 1024 ** 2
    print(f"   memory used at most: {peak_mb:.0f} MB")
except ImportError:
    pass

# ---------------------------------------------------------------- 4. closed loop through the frame
forbidden = world.rects("obstacle") + [r for n in world.spec.get("always_avoid", []) for r in world.rects(n)]


def clearance(x, y):
    d = [x - world.bounds[0], y - world.bounds[1], world.bounds[2] - x, world.bounds[3] - y]
    for (a, b, c, e) in forbidden:
        d.append(np.hypot(max(a - x, 0, x - c), max(b - y, 0, y - e)))
    return min(d) - abst.r_robot


print("4. Closed loop: the robot believes it starts at odometry (0, 0, 0)")
order = world.spec["visit_in_order"]
for seed in range(3):
    c = dict(cfg, noise=dict(cfg["noise"], seed=seed))
    sim = DiffDriveSim(c, [0.0, 0.0, 0.0])               # odometry frame: starts at (0, 0, 0)
    ctrl.reset(None, sim.dt)
    worst, n = np.inf, int(300 / sim.dt)
    for k in range(n):
        v, w = ctrl.step(odom_to_grid(sim.measure(), start), k * sim.dt)
        sim.step(v, w)
        x, y, _ = odom_to_grid(sim.true_pose, start)     # where the robot really is, on the grid
        worst = min(worst, clearance(x, y))
        if ctrl.done:
            break
    modes = [m for i, m in enumerate(ctrl.mode_log) if i == 0 or m != ctrl.mode_log[i - 1]]
    ok = ctrl.done and modes == list(range(len(order) + 1)) and worst >= 0
    print(f"   seed {seed}: done={ctrl.done}  time {k * sim.dt:5.1f} s  moves {len(ctrl.move_log)}  "
          f"smallest clearance {100 * worst:.1f} cm  -> {'OK' if ok else 'FAILED'}")
    assert ok, "the task did not finish safely through the odometry frame"
print("\nAll hardware step 1 checks passed.")
