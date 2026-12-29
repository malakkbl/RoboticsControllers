#!/usr/bin/env python3
"""Run every experiment of the study and fill results/. Simulation only.

    python controllers/pid_study/run_study.py                  # what is missing in results/
    python controllers/pid_study/run_study.py --recompute      # everything again
    python controllers/pid_study/run_study.py --quick          # short run, into results/quick/
    python controllers/pid_study/run_study.py --only final     # one block (names: see BLOCKS)
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from controllers.pid_study.study_env import *          # noqa: F403  (sets the thread limits before numpy is loaded)
from controllers.pid_study import optimizers as opt, scenarios as scen, stability

QUICK, RECOMPUTE = False, False                         # the notebook sets these too
SEEDS, QUICK_SEEDS = 10, 2
_fresh = set()                                          # recomputed once per session, not at every use


def get(name, fn):
    out = cached(name, fn, QUICK, RECOMPUTE and name not in _fresh)
    _fresh.add(name)
    return out


def _chained(a):
    tag, kw = a
    return {**tag, **kw, **eval_chained(**kw)}


# ---- section 2 table ---------------------------------------------------------------------------------
REF = {"current": (1.259, 0.743, 1.291, 2.834), "simple rule": (0.485, 0.668, 1.014, 1.596)}


def reference():
    def f():
        t = [({"gains": n, "expected": REF[n][i]}, dict(kp=kp, L=T * v if T else 0.15, v=v))
             for n, kp, T in (("current", 2.125, None), ("simple rule", 1.73, 1.0)) for i, v in enumerate(TUNE_SPEEDS)]
        d = pd.DataFrame(pmap(_chained, t))
        d["difference"] = d.cost - d.expected
        return d
    return get("reference", f)


# ---- M0 ------------------------------------------------------------------------------------------------
def ki_kd():
    """Does ki or kd help in the simulator?"""
    def f():
        var = [(0, 0), (0.1, 0), (0.3, 0), (0, 0.0375), (0, 0.1), (0, 0.2), (0, 0.4)]
        t = [({"gains": n}, dict(kp=kp, L=T * v if T else 0.15, v=v, ki=ki, kd=kd))
             for n, kp, T in (("current", 2.125, None), ("simple rule", 1.73, 1.0)) for ki, kd in var for v in TUNE_SPEEDS]
        return pd.DataFrame(pmap(_chained, t))
    return get("ki_kd", f)


# ---- grids: reference for the best achievable cost ------------------------------------------------------
def grid():
    def f():
        kps = np.geomspace(*KP_BOUNDS, 6 if QUICK else 15)
        Ls = (0.1, 0.15, 0.2, 0.25, 0.35, 0.5) if QUICK else (*np.arange(0.10, 0.301, 0.02), 0.35, 0.40, 0.50)
        return pd.DataFrame(pmap(_chained, [({}, dict(kp=float(k), L=round(float(L), 2), v=v)) for k in kps for L in Ls for v in TUNE_SPEEDS], 4))
    return get("grid", f)


def grid_time():
    """Grid over (kp, T) with L = T v. L may fall below the 0.10 m bound at low speed (T < 1 s at 0.10 m/s)."""
    def f():
        kps = (1.2, 1.73, 2.4) if QUICK else (1.0, 1.2, 1.4, 1.6, 1.73, 1.9, 2.1, 2.4, 2.8, 3.3)
        Ts = (0.8, 1.0, 1.3) if QUICK else (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.7)
        return pd.DataFrame(pmap(_chained, [({"T": T}, dict(kp=k, L=T * v, v=v)) for k in kps for T in Ts for v in TUNE_SPEEDS], 4))
    return get("grid_time", f)


def grid_policies():
    g, gt = grid(), grid_time()
    m = g.groupby(["kp", "L"]).cost.mean()
    mt = gt.groupby(["kp", "T"]).cost.mean()
    per = g.loc[g.groupby("v").cost.idxmin()]
    return {"Grid: best fixed": fixed_policy(*map(float, m.idxmin())),
            "Grid: best per speed": interp_policy({float(r.v): (float(r.kp), float(r.L)) for r in per.itertuples()}),
            "Grid: best (kp, T)": rule_policy(*map(float, mt.idxmin()))}


# ---- M4 -------------------------------------------------------------------------------------------------
M4 = {"Simple rule": {"kind": "carrot", "slowing": False}, "Simple rule, slowing": {"kind": "carrot", "slowing": True},
      "Feedforward": {"kind": "ff", "slowing": False}, "Feedforward, slowing": {"kind": "ff", "slowing": True}}


def m4_table():
    """Top speed 0.25 m/s, starting on the path; plus the two implementation details that explain the reference values."""
    def f():
        specs = [("Current gains", 0, {"kind": "pid", "gains": fixed_policy(*CURRENT)})] + [(n, 0, s) for n, s in M4.items()]
        for s in (False, True):
            specs.append(("Feedforward" + (", slowing" if s else "") + " [snapped, no align]", 0, {"kind": "ff", "slowing": s, "snap": True, "align": False}))
        return compare(specs, [c for c in conditions(False) if c[1] == 0.25])
    return get("m4_top_speed", f)


def _true_distance(log, path, skip_s=3.0):
    """RMS distance in cm to the path LINE. common.paths.Path.cross_track measures to the nearest 1 cm sample instead."""
    P, a, d = np.column_stack([log["x"], log["y"]])[log["t"] >= skip_s], path.xy[:-1], np.diff(path.xy, axis=0)
    u = np.clip(((P[:, None] - a) * d).sum(-1) / (d ** 2).sum(-1), 0, 1)
    dist = np.sqrt((((P[:, None] - a) - u[..., None] * d) ** 2).sum(-1)).min(1)
    return 100 * float(np.sqrt(np.mean(dist ** 2))), 100 * float(dist.max())


def _resolution(a):
    from controllers.pid_study.trackers import PathProfile
    name, spec, ps, p = a
    row, log, path = eval_aligned(spec, 0.25, ps, p, keep_log=True)
    rms, mx = _true_distance(log, path)
    k = float(np.abs(PathProfile(path, 0.25, False).kappa).max())
    return {"method": name, "path": p + (" (tuning)" if ps == "tuning" else ""), "rms_scored_cm": row["rmse_cm"], "rms_to_line_cm": rms,
            "max_scored_cm": row["max_after3s_cm"], "max_to_line_cm": mx, "turn_rate_needed": 0.25 * k,
            "time_at_limit_%": 100 * float(np.mean(np.abs(log["w_cmd"]) > 0.999))}


def m4_resolution():
    """At 0.25 m/s: the error to the path line instead of its 1 cm samples, and how often the turn rate is at its limit."""
    def f():
        t = [(n, M4[n], ps, p) for n in ("Simple rule", "Feedforward", "Feedforward, slowing")
             for ps, names in (("tuning", TUNE_NAMES), ("heldout", HELD_NAMES)) for p in names]
        return pd.DataFrame(pmap(_resolution, t))
    return get("m4_resolution", f)


# ---- M5 -------------------------------------------------------------------------------------------------
CERTS = {"rule, constant speed": dict(kp=1.73, T=1.0, rate=0.0), "rule, |v'/v| <= 0.2": dict(kp=1.73, T=1.0, rate=0.2),
         "current gains at 0.15 m/s": dict(kp=2.125, T=1.0, rate=0.0), "current gains at 0.25 m/s": dict(kp=2.125, T=0.6, rate=0.0)}


def _certify(a):
    return a[0], stability.certify(**a[1])


def certificates():
    return get("certificates", lambda: dict(pmap(_certify, CERTS.items())))


def _validate(a):
    return stability.validate_certificate(a[0], **a[1])


def validation():
    def f():
        c, n = certificates(), 300 if QUICK else 2000
        cases = [(0.15, 1.5), (0.25, 1.0), (0.25, 2.0)]                 # speed, largest curvature
        t = [(c[k], dict(v=v, kappa_max=km, mode=mode, preview=pv, n_runs=n, seed=s))
             for k in ("rule, constant speed", "rule, |v'/v| <= 0.2") for mode, pv in (("ramp", True), ("jump", True), ("jump", False))
             for v, km in cases for s in range(1 if QUICK else 3)]
        d = pd.DataFrame(pmap(_validate, t))
        return d.groupby(["rate", "mode", "preview", "v", "kappa_max", "w_limit"], as_index=False).agg(
            runs=("runs", "sum"), exits=("exits", "sum"), w_seen_max=("w_seen_max", "max"),
            runs_within_w_limit=("runs_within_w_limit", "sum"), exits_within_w_limit=("exits_within_w_limit", "sum"))
    return get("certificate_validation", f)


# ---- M1, M6, M7, M8: same budget -------------------------------------------------------------------------
SEARCH = {"M1 hill climb": opt.hill_climb, "M1 random search": opt.random_search, "M6 policy search": opt.policy_search,
          "M7 BO": opt.bayes_opt, "M8 safe BO": opt.safe_bo, "M8 without Theta": None}


def _search(a):
    m, s = a
    r = opt.safe_bo(s, use_theta=False) if SEARCH[m] is None else SEARCH[m](s)
    return {"method": m, "seed": s, **r}


def searches():
    n = QUICK_SEEDS if QUICK else SEEDS
    return get("searches", lambda: pmap(_search, [(m, s) for m in SEARCH for s in range(n)] + [("M1 hill climb", None)]))


def _sens(a):
    ls, s = a
    h = pd.DataFrame(opt.safe_bo(s, ls_theta=ls)["history"])
    ok = h[~h.violation]
    return {"ls_theta": ls, "seed": s, "violations": int(h.violation.sum()), "worst_error_cm": h.max_e_cm.max(),
            "best_mean_cost": ok.groupby("v").cost.min().mean()}


def safe_sensitivity():
    """The error guarantee of M8 rests on the kernel length: how much do the violations depend on it?"""
    n = QUICK_SEEDS if QUICK else SEEDS
    return get("safe_sensitivity", lambda: pd.DataFrame(pmap(_sens, [(ls, s) for ls in (0.15, 0.3, 0.6) for s in range(n)])))


def convergence():
    """Best mean cost over the four speeds so far, against the number of evaluations."""
    rows = []
    for r in searches():
        if r["seed"] is None:
            continue
        h = pd.DataFrame(r["history"])
        if r["method"].startswith("M1"):                      # one gain set for all speeds: whole groups of four count
            c = h.cost.to_numpy().reshape(-1, 4).mean(1)
            y = np.repeat(np.minimum.accumulate(c), 4)
            y = np.concatenate([[np.nan] * 3, y])[:len(h)]
        else:
            c = h.cost.where(~h.violation) if r["method"].startswith("M8") else h.cost
            y = np.mean([c.where(h.v == v).cummin().ffill() for v in TUNE_SPEEDS], axis=0)
        y = np.concatenate([y, np.full(opt.BUDGET - len(y), y[-1])])
        rows += [{"method": r["method"], "seed": r["seed"], "n": i + 1, "best": b} for i, b in enumerate(y)]
    return pd.DataFrame(rows)


def search_summary():
    rows = []
    for r in searches():
        h = pd.DataFrame(r["history"])
        rows.append({"method": r["method"] + (" (from current gains)" if r["seed"] is None else ""), "evaluations": len(h),
                     "violations": int(h.violation.sum()), "failures": int(h.failed.sum()), "worst_error_cm": h.max_e_cm.max()})
    d = pd.DataFrame(rows).groupby("method", sort=False)
    return d.agg(evaluations=("evaluations", "median"), violations=("violations", "median"), violations_min=("violations", "min"),
                 violations_max=("violations", "max"), failures=("failures", "median"), worst_error_cm=("worst_error_cm", "max"))


# ---- M9 -------------------------------------------------------------------------------------------------
def _drift(a):
    tk, s = a
    r = opt.drift_run(s, tk)
    h = pd.DataFrame(r["history"])
    end = [eval_chained(*r["policy"][f"{v:g}"], v, delay=12) for v in TUNE_SPEEDS]
    late = h[h.n > opt.BUDGET / 2]
    return {"time_kernel": tk, "seed": s, "final_cost": np.mean([e["cost"] for e in end]), "final_max_e_cm": 100 * max(e["max_e"] for e in end),
            "final_speeds_over_limit": sum(e["max_e"] > E_LIM for e in end), "violations": int(h.violation.sum()),
            "violations_second_half": int(late.violation.sum()), "mean_cost_second_half": late.cost.mean()}


def drift():
    n = QUICK_SEEDS if QUICK else SEEDS
    return get("drift", lambda: pd.DataFrame(pmap(_drift, [(tk, s) for tk in (False, True) for s in range(n)])))


# ---- final comparison ------------------------------------------------------------------------------------
def final():
    def f():
        pid = lambda p: {"kind": "pid", "gains": p}
        specs = [("M0 current gains", 0, pid(fixed_policy(*CURRENT))), ("M3 simple rule", 0, pid(rule_policy()))]
        specs += [(n, 0, pid(p)) for n, p in grid_policies().items()]
        specs += [(r["method"], r["seed"], pid(r["policy"])) for r in searches() if r["seed"] is not None]
        specs += [("M4 " + n.lower(), 0, s) for n, s in M4.items() if n != "Simple rule"]
        return compare(specs, conditions(True, 1 if QUICK else 3))
    return get("final_runs", f)


HELD = ("held-out speeds", "held-out paths", "held-out both")


def final_summary():
    """Median over optimizer seeds of the mean over conditions; spread = 25-75 % range of the held-out cost."""
    d = final()
    d["set"] = np.where(d.group == "tuning", "tuning", np.where(d.group.isin(HELD), "held-out",
                        np.where(d.group == "odometry turn 1.047", "odometry", "delay/noise")))
    a = d.groupby(["method", "run", "set"], sort=False).agg(cost=("cost", "mean"), rmse=("rmse_cm", "mean"), max3=("max_after3s_cm", "max"),
                                                            effort=("effort", "mean"), time=("time_s", "mean"), fail=("failed", "sum")).reset_index()
    med = a.groupby(["method", "set"], sort=False)[["cost", "rmse", "max3", "effort", "time"]].median().unstack("set")
    q = a[a.set == "held-out"].groupby("method", sort=False).cost.quantile([0.25, 0.75]).unstack()
    out = pd.DataFrame({"cost tuning": med["cost"]["tuning"], "cost held-out": med["cost"]["held-out"],
                        "held-out 25-75 %": [f"{x:.2f}-{y:.2f}" if y - x > 1e-9 else "-" for x, y in zip(q[0.25], q[0.75])],
                        "cost delay 8/12, noise": med["cost"]["delay/noise"], "cost odometry x1.047": med["cost"]["odometry"], "RMS held-out [cm]": med["rmse"]["held-out"],
                        "max after 3 s held-out [cm]": med["max3"]["held-out"], "effort held-out": med["effort"]["held-out"],
                        "time per path held-out [s]": med["time"]["held-out"], "failed runs": a.groupby("method", sort=False).fail.sum()})
    s = search_summary()
    out["evaluations"] = [int(s.evaluations[m]) if m in s.index else 0 for m in out.index]
    out["limit violations in tuning (median)"] = [f"{s.violations[m]:g}" if m in s.index else "-" for m in out.index]
    for name, g in (("Grid: best fixed", grid()), ("Grid: best per speed", grid()), ("Grid: best (kp, T)", grid_time())):
        out.loc[name, "evaluations"] = len(g)
        out.loc[name, "limit violations in tuning (median)"] = f"{int((g.max_e > E_LIM).sum())}"
    return out.loc[d.method.unique()]


def theta_check():
    """Where do the violations of the safe methods lie, and does Theta exclude them? Counts over all seeds."""
    rows = []
    for r in searches():
        if r["method"].startswith(("M7", "M8")):
            for h in r["history"]:
                rows.append({"method": r["method"], "violation": h["violation"], "in_theta": stability.in_theta(h["kp"], h["L"], h["v"])})
    return pd.DataFrame(rows).groupby(["method", "violation"]).in_theta.agg(trials="count", inside_Theta="sum")


def group_table(names):
    d = final()
    a = d[d.group.isin(names)].groupby(["method", "run", "group"]).cost.mean().groupby(["method", "group"]).median().unstack()
    return a.loc[d.method.unique(), list(names)]


def scenario_overview():
    """The 20 new paths at speeds the robot can do, without disturbance. Clearance and collisions: the 6 obstacle courses."""
    d = scenarios()
    d = d[(d.condition == "nominal") & (d.v <= scen.V_LIMIT)]
    g, o = d.groupby("controller"), d[d.kind == "obstacles"].groupby("controller")
    top = d[d.v == scen.V_LIMIT].groupby("controller")
    return pd.DataFrame({"RMS [cm]": g.rms_cm.mean(), "RMS at 0.25 m/s [cm]": top.rms_cm.mean(), "worst error [cm]": g.max_cm.max(),
                         "smallest gap to an obstacle [cm]": o.clearance_cm.min(), "collisions": o.collision.sum(), "course runs": o.collision.size(),
                         "time per path at 0.25 m/s [s]": top.time_s.mean(), "lost": g.lost.sum()})


# ---- more paths, obstacle courses, speeds ------------------------------------------------------
def scenarios():
    return get("scenarios", lambda: scen.sweep(QUICK))


BLOCKS = {f.__name__: f for f in (reference, ki_kd, grid, grid_time, m4_table, m4_resolution, certificates, validation, searches, safe_sensitivity, final, drift, scenarios)}


def main():
    global QUICK, RECOMPUTE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--only", choices=list(BLOCKS), nargs="+")
    a = ap.parse_args()
    QUICK, RECOMPUTE = a.quick, a.recompute
    for name in a.only or BLOCKS:
        t = time.time()
        BLOCKS[name]()
        print(f"{name:20s} {time.time() - t:7.1f} s", flush=True)
        if name == "reference" and reference().difference.abs().max() > 0.01:
            sys.exit("The reference table does not reproduce: stop and investigate.\n" + reference().to_string())
    if not a.only:
        from controllers.pid_study import figures
        folder = RESULTS / "quick" if QUICK else RESULTS
        final_summary().round(3).to_csv(folder / "main_table.csv")
        figures.save_all(folder)
        print(final_summary().round(2).to_string())


if __name__ == "__main__":
    # run through the imported module: the figures and the worker processes must see the same QUICK / RECOMPUTE flags
    from controllers.pid_study import run_study
    run_study.main()
