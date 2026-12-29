"""Plant, speeds, paths, evaluation protocols, parallel map and result cache of the study. Simulation only.

Two protocols, NEVER mixed in one table:
  chained : what common.sim_eval.evaluate does (each shape starts where the previous one ended). Used for TUNING.
  aligned : every path starts on the path, aligned with it, with a longer time limit. Used to COMPARE controllers.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # the parallelism is one process per run, not threads inside numpy
import copy
import json
import multiprocessing
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from common.config import load_config
from common.paths import Path, make_path
from common.runner import run
from common.sim_eval import evaluate, tuning_shapes, with_plant
from common.tuning import trial_cost, trial_metrics, with_gains
from controllers.pid import PIDPathTracker

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
WORKERS = max(1, min(10, (os.cpu_count() or 2) - 2))

DT = 1 / 30
DELAY = 10                                      # calibrated command delay, control steps
TUNE_SPEEDS = (0.10, 0.15, 0.20, 0.25)
HELD_SPEEDS = (0.125, 0.175, 0.225)
ALL_SPEEDS = tuple(sorted(TUNE_SPEEDS + HELD_SPEEDS))
E_LIM = 0.06                                    # m, the error limit of the safe learning methods
KP_BOUNDS, L_BOUNDS = (0.5, 6.0), (0.10, 0.50)  # tuning.bounds of config.yaml
CURRENT = (2.125, 0.15)                         # kp, lookahead of the reference table (config.yaml rounds kp to 2.12)
RULE_KP, RULE_T = 1.73, 1.0                     # simple rule: kp, look-ahead time in s


def plant_cfg(**over):
    """The calibrated simulated robot (outputs/sim_calibration.yaml), with optional changes."""
    return with_plant(load_config(), **{**dict(noise_scale=0.0, cmd_delay_steps=DELAY, alpha_max=6.0), **over})


PLANTS = {"nominal": {}, "delay 8": {"cmd_delay_steps": 8}, "delay 12": {"cmd_delay_steps": 12},
          "pose noise": {"noise_scale": 1.0}, "odometry turn 1.047": {"odo_turn_gain": 1.047}}


# ---- paths -------------------------------------------------------------------------------------
def tuning_paths(cfg):
    return tuning_shapes(cfg)


def heldout_paths(cfg):
    r = cfg["smoothing"]["corner_radius"]
    out = {n: make_path(cfg["paths"][n], corner_radius=r) for n in ("waypoints", "figure8", "square")}
    out["circle0.8"] = make_path({"type": "circle", "radius": 0.8})
    return out


# ---- protocol 1: chained (tuning) ----------------------------------------------------------------
def eval_chained(kp, L, v, delay=DELAY, ki=0.0, kd=0.0):
    """One tuning evaluation = one gain set, one speed, the three tuning shapes. Uses common.sim_eval.evaluate as it is.
    max_e is the largest true error over the three shapes, first 3 s included. A failure has cost 200 and max_e = 0.4 m."""
    cfg = plant_cfg(cmd_delay_steps=int(delay))
    cost, det = evaluate(cfg, dict(kp=kp, ki=ki, kd=kd, lookahead=L), tuning_shapes(cfg),
                         {"pose": [0, 0, 0], "seed": 1}, v_ref=v, score="true")
    failed = any(d["failed"] for d in det)
    ok = [d for d in det if not d["failed"]]
    return {"cost": cost, "failed": failed, "max_e": 0.4 if failed else max(d["max_cte_m"] for d in ok),
            "rmse": np.nan if failed else float(np.mean([d["rmse_m"] for d in ok])),
            "effort": np.nan if failed else float(np.mean([d["effort"] for d in ok]))}


# ---- protocol 2: aligned (comparison) --------------------------------------------------------------
def make_controller(cfg, spec, v):
    """spec = {"kind": "pid", "gains": {"0.1": [kp, L], ...}} or {"kind": "carrot" | "ff", "slowing": bool, ...}."""
    from controllers.pid_study.trackers import FeedforwardTracker, ScheduledCarrotTracker
    if spec["kind"] == "pid":
        kp, L = spec["gains"][f"{v:g}"]
        return PIDPathTracker(with_gains(cfg, dict(kp=kp, ki=0.0, kd=0.0, lookahead=L), v))
    cls = {"carrot": ScheduledCarrotTracker, "ff": FeedforwardTracker}[spec["kind"]]
    return cls(with_gains(cfg, {}, v), **{k: x for k, x in spec.items() if k != "kind"})


def eval_aligned(spec, v, path_set, path_name, plant="nominal", seed=0, keep_log=False):
    cfg = plant_cfg(**PLANTS[plant])
    path = (tuning_paths(cfg) if path_set == "tuning" else heldout_paths(cfg))[path_name]
    cfg["noise"]["seed"] = 1000 + seed
    cfg["sim"]["max_time"] = 6.0 * path.length / v + 20.0
    d = path.xy[1] - path.xy[0]
    log = run(make_controller(cfg, spec, v), path, cfg,
              start_pose=[*path.xy[0], float(np.arctan2(d[1], d[0]))])
    t = cfg["tuning"]
    m = trial_metrics(log["t"], log["cte"], log["w_cmd"], t["skip_s"])
    failed = (not log["reached"]) or m["max_cte_m"] > t["abort_cte"]
    late = log["cte"][log["t"] >= t["skip_s"]]
    row = {"v": v, "path_set": path_set, "path": path_name, "plant": plant, "seed": seed, "failed": bool(failed),
           "cost": float(t["fail_cost"]) if failed else trial_cost(m, t["weights"]), "rmse_cm": 100 * m["rmse_m"],
           "max_after3s_cm": 100 * float(late.max()), "effort": m["effort"], "time_s": float(log["t"][-1])}
    return (row, log, path) if keep_log else row


TUNE_NAMES, HELD_NAMES = ("circle", "square", "figure8"), ("waypoints", "figure8", "square", "circle0.8")


def conditions(robust=True, noise_seeds=3):
    """All (group, v, path_set, path, plant, seed) of the final comparison."""
    out = [("tuning", v, "tuning", p, "nominal", 0) for v in TUNE_SPEEDS for p in TUNE_NAMES]
    out += [("held-out speeds", v, "tuning", p, "nominal", 0) for v in HELD_SPEEDS for p in TUNE_NAMES]
    out += [("held-out paths", v, "heldout", p, "nominal", 0) for v in TUNE_SPEEDS for p in HELD_NAMES]
    out += [("held-out both", v, "heldout", p, "nominal", 0) for v in HELD_SPEEDS for p in HELD_NAMES]
    if robust:                                   # the robustness tests use the hardest set: unseen speeds on unseen paths
        for plant in PLANTS:
            if plant != "nominal":
                for s in range(noise_seeds if plant == "pose noise" else 1):
                    out += [(plant, v, "heldout", p, plant, s) for v in HELD_SPEEDS for p in HELD_NAMES]
    return out


def _aligned_task(a):
    method, run_id, spec, (group, v, ps, p, plant, seed) = a
    return {"method": method, "run": run_id, "group": group, **eval_aligned(spec, v, ps, p, plant, seed)}


def compare(specs, conds):
    """specs: list of (method, run id, spec). Every spec on every condition, in parallel -> DataFrame."""
    return pd.DataFrame(pmap(_aligned_task, [(m, r, s, c) for m, r, s in specs for c in conds], chunk=8))


# ---- helpers ---------------------------------------------------------------------------------------
def pmap(fn, tasks, chunk=1):
    tasks = list(tasks)
    if len(tasks) < 4 or WORKERS == 1:
        return [fn(t) for t in tasks]
    with multiprocessing.get_context("spawn").Pool(min(WORKERS, len(tasks))) as pool:
        return pool.map(fn, tasks, chunksize=chunk)


def cached(name, fn, quick=False, recompute=False):
    """Result of fn() from results/ (results/quick/ for a QUICK run). DataFrame <-> .csv, anything else <-> .json."""
    folder = RESULTS / "quick" if quick else RESULTS
    folder.mkdir(parents=True, exist_ok=True)
    csv, js = folder / f"{name}.csv", folder / f"{name}.json"
    if not recompute:
        if csv.exists():
            return pd.read_csv(csv)
        if js.exists():
            return json.loads(js.read_text())
    out = fn()
    if isinstance(out, pd.DataFrame):
        out.to_csv(csv, index=False, float_format="%.6g")
        return pd.read_csv(csv)
    js.write_text(json.dumps(out, indent=1, default=float))
    return json.loads(js.read_text())


def fixed_policy(kp, L):
    return {f"{v:g}": [kp, L] for v in ALL_SPEEDS}


def rule_policy(kp=RULE_KP, T=RULE_T):
    return {f"{v:g}": [kp, T * v] for v in ALL_SPEEDS}


def interp_policy(by_speed):
    """Rule fixed in advance for M6, M7 and the per-speed grid: (log kp, L) linear in the speed between tuned speeds."""
    vs = sorted(by_speed)
    lk, ls = [np.log(by_speed[v][0]) for v in vs], [by_speed[v][1] for v in vs]
    return {f"{v:g}": [float(np.exp(np.interp(v, vs, lk))), float(np.interp(v, vs, ls))] for v in ALL_SPEEDS}
