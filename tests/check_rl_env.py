"""Checks the RL environment BEFORE any training: if this fails, training cannot work.

  1. geometry: simulated LiDAR against a slow, independent method; every map solvable
  2. Gymnasium / Stable-Baselines3 rules, same seed = same episode, test maps fixed
  3. a planner + PID that knows the whole map (static boxes) drives it: must do far better than random actions
Saves outputs/rl_env_maps.png

Run from the repo root:  .venv/bin/python tests/check_rl_env.py [episodes per level]
"""
import sys, pathlib, copy, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from stable_baselines3.common.env_checker import check_env

from common.paths import Path
from controllers.pid import PIDPathTracker
from controllers.rl.env import NavEnv
from controllers.rl.maps import map_from_grid, shortest_order
from controllers.rl.observation import pool_scan, scale_action, unscale_action
from controllers.symbolic.world import GridWorld

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30


class PlannerPID:
    """Shortest route around the static boxes, followed by the PID. Cheats: it knows the map. Ignores moving discs."""
    def __init__(self, env):
        cfg = copy.deepcopy(env.cfg)
        cfg["controllers"]["pid"]["lookahead"] = 0.15         # the default 0.30 cuts corners too much between boxes
        cfg["controllers"]["pid"]["heading"] = {"kp": 2.0, "ki": 0.0, "kd": 0.0}
        self.env, self.pid, self.k = env, PIDPathTracker(cfg), None

    def __call__(self, obs):
        e = self.env
        if self.k != e.k:
            self.k = e.k
            self.pid.reset(Path(e.router.route(e.fields[e.k], e.pose[:2])), e.sim.dt * e.rl["decision_every"])
        return unscale_action(*self.pid.step(e.pose, e.t), e.rl, e.w_max)


def episode(env, policy, **reset):
    obs, info = env.reset(**reset)
    total, steps, trace, end = 0.0, 0, [info["true_pose"]], False
    while not end:
        obs, r, term, trunc, info = env.step(policy(obs))
        assert env.observation_space.contains(obs) and np.isfinite(r)
        total, steps, end = total + r, steps + 1, term or trunc
        trace.append(info["true_pose"])
    return total, steps, info, np.array(trace)


# 1. geometry ---------------------------------------------------------------------------------------------------------
env = NavEnv(level=3)
worst = 0.0
for i in range(20):
    env.reset(seed=i)
    p, a = env.map.start_pose, env.angles[::10]
    fast = env.map.cast(p, a, 2.0)
    for ang, r in zip(a, fast):                               # walk along the ray in 2 mm steps until something is hit
        s = np.arange(0, 2.0, 0.002)
        pts = p[:2] + s[:, None] * [np.cos(p[2] + ang), np.sin(p[2] + ang)]
        d = np.minimum(env.map.static_distance(pts),
                       np.min([np.hypot(*(pts - m[:2]).T) - m[2] for m in env.map.movers] or [np.full(len(s), 9.0)], axis=0))
        slow = s[np.argmax(d <= 0)] if (d <= 0).any() else 2.0
        worst = max(worst, abs(slow - r))
    assert env.clearance() > 0 and np.isfinite(env.route_length)
assert worst < 0.01, f"ray casting is off by {worst:.3f} m"
print(f"1. LiDAR agrees with the slow method (largest difference {1000 * worst:.1f} mm)")

assert pool_scan([0.0, np.pi / 2, -np.pi / 2], [0.5, 0.7, np.inf], 4, 2.0).tolist() == [0.5, 0.7, 2.0, 2.0]
assert np.allclose(scale_action(unscale_action(0.1, -0.4, env.rl, 1.0), env.rl, 1.0), (0.1, -0.4))
assert [c[0] for c in shortest_order([0, 0], [[2, 0], [1, 0]], [3, 0])] == [1, 2]

# 2. rules and seeds --------------------------------------------------------------------------------------------------
check_env(NavEnv(level=4), warn=True)
acts = np.random.default_rng(0).uniform(-1, 1, (40, 2))
def rollout(**reset):
    e = NavEnv(level=4); out = [e.reset(**reset)[0]]
    for a in acts:
        o, _, term, trunc, _ = e.step(a); out.append(o)
        if term or trunc:
            break
    return np.array(out)
assert np.array_equal(rollout(seed=5), rollout(seed=5)), "same seed, different episode"
assert not np.array_equal(rollout(seed=5)[0], rollout(seed=6)[0])
assert np.array_equal(rollout(seed=1, options={"test_map": 3}), rollout(seed=2, options={"test_map": 3})), "test map changed"
print("2. Gymnasium/SB3 rules respected, seeds reproducible, test maps fixed")

# 3. drive it ---------------------------------------------------------------------------------------------------------
print(f"3. {N} test maps per level (planner = knows the boxes, ignores moving discs)")
print(f"{'level':>5s} {'policy':>8s} {'success':>8s} {'collision':>9s} {'timeout':>8s} {'return':>7s} {'steps/s':>8s}")
rates = {}
fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
for level in range(len(env.rl["levels"])):
    env = NavEnv(level=level)
    rng = np.random.default_rng(0)
    for name, policy in (("planner", None), ("random", lambda obs: rng.uniform(-1, 1, 2))):
        res, t0 = [], time.time()
        for i in range(N):
            res.append(episode(env, policy or PlannerPID(env), options={"test_map": i}))
            if name == "planner" and i == 0:
                ax, m = axes[level], env.map
                for cx, cy, hx, hy, a in m.boxes:
                    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                    ax.add_patch(Polygon(np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) @ R.T + [cx, cy], color="0.4"))
                for cx, cy, r, *_ in m.movers:
                    ax.add_patch(Circle((cx, cy), r, color="tab:orange"))
                ax.plot(*res[0][3][:, :2].T, "tab:blue"); ax.plot(*m.start_pose[:2], "ks")
                for j, t in enumerate(m.targets):
                    ax.annotate("goal" if j == len(m.targets) - 1 else str(j + 1), t, color="tab:red", weight="bold")
                    ax.plot(*t, "r.")
                ax.set(xlim=m.bounds[::2], ylim=m.bounds[1::2], aspect="equal", title=f"level {level}, test map 0")
        speed = sum(r[1] for r in res) / (time.time() - t0)
        ok, hit = np.mean([r[2]["is_success"] for r in res]), np.mean([r[2]["collision"] for r in res])
        rates[level, name] = ok
        print(f"{level:5d} {name:>8s} {100 * ok:7.0f}% {100 * hit:8.0f}% {100 * abs(1 - ok - hit):7.0f}% "
              f"{np.mean([r[0] for r in res]):7.1f} {speed:8.0f}")
(ROOT / "outputs").mkdir(exist_ok=True)
fig.savefig(ROOT / "outputs" / "rl_env_maps.png", dpi=90, bbox_inches="tight")

env = NavEnv(level=0)
total, _, info, _ = episode(env, PlannerPID(env), seed=0, options={"map": map_from_grid(GridWorld.from_yaml(), env.rl)})
print(f"The prof's problem.yaml as an RL map: success={info['is_success']} in {info['t']:.0f} s, return {total:.1f}")
assert info["is_success"]
for level in (0, 1, 2):
    assert rates[level, "planner"] >= 0.9, f"level {level}: the planner should solve at least 90 % of static maps"
    assert rates[level, "planner"] > rates[level, "random"] + 0.5
print("\nOK: the environment is ready for training.")
