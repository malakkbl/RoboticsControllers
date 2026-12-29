"""A dense table of simulated trials, shared by the reproductions of the search papers.

One entry = one trial = eval_chained-style run of the three tuning shapes with one (kp, L) at one speed on one simulated robot.
The search algorithms then "run a trial" by reading the table, so ten seeds and hundreds of trials cost nothing, every method
sees the same numbers, and the TRUE safe set and the TRUE optimum are known. The algorithms never see more than what they ask for.
Grid: 31 values of kp (logarithmic) x 41 values of L (steps of 1 cm, the resolution at which the tracker reads L).
"""
import numpy as np

from controllers.pid_study.study_env import *          # noqa: F403
from controllers.pid_study.optimizers import from_unit, unit_grid

NK, NL = 31, 41
U = unit_grid(NK, NL)                                  # (kp, L) of every table entry, scaled to [0, 1]
KP, LL = from_unit(U)
E_FAIL = 0.4

# name -> (speed, changes to the simulated robot). turn_gain: the robot turns this fraction of what is commanded.
ROBOTS = {**{f"nominal {v:g}": (v, dict(delay=10)) for v in TUNE_SPEEDS},
          **{f"ideal {v:g}": (v, dict(delay=0, alpha=1e3)) for v in TUNE_SPEEDS},
          **{f"slow {v:g}": (v, dict(delay=14, noise=0.4)) for v in TUNE_SPEEDS},
          **{f"drift {d}": (0.20, dict(delay=d)) for d in (8, 9, 11, 12, 13, 14)},
          **{f"context d{d} g{g:g}": (0.20, dict(delay=d, gain=g)) for d in (8, 14) for g in (1.0, 0.7)}}


def trial(kp, L, v, delay=10, gain=1.0, noise=0.0, alpha=6.0, keep=False):
    """study_env.eval_chained, plus a turn gain (applied to the command) and optionally the logs."""
    from common.tuning import trial_cost, trial_metrics
    from common.paths import translate_path
    cfg = plant_cfg(cmd_delay_steps=int(delay), noise_scale=float(noise), alpha_max=alpha)
    pose, out, logs = [0.0, 0.0, 0.0], [], []
    for i, base in enumerate(tuning_paths(cfg).values()):
        path = translate_path(base, pose[:2])
        c = with_gains(cfg, dict(kp=kp, ki=0.0, kd=0.0, lookahead=L), v)
        c["noise"]["seed"] = 1 + i
        c["sim"]["max_time"] = 3.0 * path.length / v + 10.0
        ctl = PIDPathTracker(c)
        if gain != 1.0:
            inner = ctl.step
            ctl.step = lambda p, t, f=inner: (lambda a: (a[0], gain * a[1]))(f(p, t))
        log = run(ctl, path, c, start_pose=list(pose))
        pose = [log["x"][-1], log["y"][-1], log["th"][-1]]
        t = c["tuning"]
        m = trial_metrics(log["t"], log["cte"], log["w_cmd"] / gain, t["skip_s"])
        logs.append(log)
        if not log["reached"] or m["max_cte_m"] > t["abort_cte"]:
            r = {"cost": float(t["fail_cost"]), "max_e": E_FAIL, "effort": np.nan, "failed": True}
            return (r, logs) if keep else r
        out.append((trial_cost(m, t["weights"]), m["max_cte_m"], m["effort"]))
    a = np.array(out)
    r = {"cost": float(a[:, 0].mean()), "max_e": float(a[:, 1].max()), "effort": float(a[:, 2].mean()), "failed": False}
    return (r, logs) if keep else r


def _task(a):
    name, i = a
    v, plant = ROBOTS[name]
    return {"robot": name, "i": i, **trial(float(KP[i]), float(LL[i]), v, **plant)}


def compute():
    return pd.DataFrame(pmap(_task, [(n, i) for n in ROBOTS for i in range(len(U))], chunk=40))


_tables = {}


def table(name):
    """dict of arrays over the grid: J = log cost (cost capped at 20), g = 6 cm - largest error [cm] (>= 0: safe), cost, failed."""
    if not _tables:
        d = cached("paper_landscape", compute)
        for n, x in d.groupby("robot"):
            x = x.sort_values("i")
            _tables[n] = {"cost": x.cost.to_numpy(), "J": np.log(np.minimum(x.cost.to_numpy(), 20.0)),
                          "g": np.clip(100 * (E_LIM - x.max_e.to_numpy()), -6, 6), "effort": x.effort.to_numpy(), "failed": x.failed.to_numpy(bool)}
        for d10 in ("drift 10",):
            _tables[d10] = _tables["nominal 0.2"]
    return _tables[name]


def nearest(u):
    """Index of the table entry closest to scaled parameters u."""
    u = np.clip(np.atleast_2d(u), 0, 1)
    return (np.rint(u[:, 0] * (NK - 1)) * NL + np.rint(u[:, 1] * (NL - 1))).astype(int)


SAFE_INDEX = int(nearest(np.array([[np.log(1.2 / KP_BOUNDS[0]) / np.log(KP_BOUNDS[1] / KP_BOUNDS[0]), (0.23 - L_BOUNDS[0]) / (L_BOUNDS[1] - L_BOUNDS[0])]]))[0])
