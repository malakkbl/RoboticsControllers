#!/usr/bin/env python3
"""Run the reproductions of the papers (folder papers/) and fill results/paper_*. Simulation only.

    python controllers/pid_study/run_papers.py                          # what is missing in results/
    python controllers/pid_study/run_papers.py --only goose --recompute # one block again (names: see BLOCKS)
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from controllers.pid_study.study_env import *          # noqa: F403  (sets the thread limits before numpy is loaded)
from controllers.pid_study.papers import ai_tuners, landscape, lpv, search

SEEDS = 10


def get(name, fn):
    return cached("paper_" + name, fn)


def _call(a):
    fn, args = a
    return fn(*args)


def _rows(tasks, chunk=1):
    return pd.DataFrame([r for rows in pmap(_call, tasks, chunk) for r in rows])


def trials():
    landscape.table("nominal 0.2")
    return pd.read_csv(RESULTS / "paper_landscape.csv")


# ---- papers that search with trials --------------------------------------------------------------------------------------
def wml():
    return get("wml", lambda: [r for rows in pmap(_call, [(search.wml, (s,)) for s in range(SEEDS)]) for r in rows])


def ai_comparison():
    return get("ai_tuners", lambda: _rows([(ai_tuners.compare, ((s, 1000),)) for s in range(SEEDS)]))


def goose():
    return get("goose", lambda: _rows([(search.adaptive, (s, m)) for m in ("GoOSE", "CBO") for s in range(SEEDS)]))


def cassie():
    return get("cassie", lambda: _rows([(search.cassie, (s,)) for s in range(SEEDS)]))


def contextual():
    m = ("contextual", "restart per context", "one BO, context ignored")
    return get("contextual", lambda: _rows([(search.contextual_bo, (s, k)) for k in m for s in range(SEEDS)]))


EXPLORERS = ("ISE", "expanders", "StageOpt L=0")
STAGEOPT = ("StageOpt L=1", "StageOpt L=5", "StageOpt L=10")


def ise():
    return get("ise", lambda: _rows([(search.ise_robot, (s, v, m)) for m in EXPLORERS for v in TUNE_SPEEDS for s in range(5)]))


def ise_check():
    return get("ise_check", lambda: _rows([(search.ise_gp_samples, (s, m)) for m in EXPLORERS for s in range(20)]))


def ise_fig3():
    """The two comparisons with StageOpt of the paper's Fig. 3."""
    t = [(fn, (s, m)) for fn, n in ((search.ise_fig3a, 12), (search.ise_fig3b, 10)) for m in EXPLORERS + STAGEOPT for s in range(n)]

    def f():
        return pd.DataFrame([dict(figure=fn.__name__[-2:], **r) for (fn, _), rows in zip(t, pmap(_call, t)) for r in rows])
    return get("ise_fig3", f)


def tvsafe():
    return get("tvsafe", lambda: _rows([(search.tvsafeopt, (s, m)) for m in ("SafeOpt", "TVSafeOpt") for s in range(SEEDS)]))


# ---- gains that change with the speed ---------------------------------------------------------------------------------------
def lpv_limits():
    def f():
        t = [("current gains (2.125, 0.15 m)", 2.125, 0.15, d, k) for d in (10, 12) for k in lpv.KINDS]
        return pd.DataFrame(pmap(lpv.limit_task, t))
    return get("lpv_limits", f)


def lpv_tables():
    """The best gains of the grid at every speed: interpolated (Theorem 2) or switched (Theorem 4) between 0.10 and 0.25 m/s."""
    from controllers.pid_study import run_study as rs
    g = rs.grid()
    b = [g[g.v == v].nsmallest(1, "cost").iloc[0] for v in TUNE_SPEEDS]
    kps, Ls = [float(x.kp) for x in b], [float(x.L) for x in b]
    edges = (0.10, 0.125, 0.175, 0.225, 0.25)

    def f():
        return [dict(name=n, delay=d, gains=[list(TUNE_SPEEDS), k, l], **r) for (n, k, l, d), r in
                zip([(n, k, l, d) for n, k, l in tabs for d in (10, 12)], pmap(_lpv_table, [(k, l, d, edges) for n, k, l in tabs for d in (10, 12)]))]
    tabs = [("grid best at every speed", kps, Ls), ("simple rule as a table", [RULE_KP] * 4, [RULE_T * v for v in TUNE_SPEEDS])]
    return get("lpv_tables", f)


def _lpv_table(a):
    kps, Ls, d, e = a
    kpf, Lf = (lambda v: float(np.interp(v, TUNE_SPEEDS, kps))), (lambda v: float(np.interp(v, TUNE_SPEEDS, Ls)))
    return dict(interpolated=bool(lpv.theorem2(kpf, Lf, 0.10, 0.25, d)), switched=lpv.theorem4([(e[i], e[i + 1], kps[i], Ls[i]) for i in range(4)], d))


BLOCKS = {f.__name__: f for f in (trials, wml, ai_comparison, goose, cassie, contextual, ise, ise_check, ise_fig3, tvsafe, lpv_limits, lpv_tables)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recompute", action="store_true"); ap.add_argument("--only", choices=list(BLOCKS), nargs="+")
    a = ap.parse_args()
    for name in a.only or BLOCKS:
        t = time.time()
        if a.recompute:
            for p in RESULTS.glob("paper_*"):                              # only this block's own file; blocks it depends on stay
                if p.stem == "paper_" + FILES[name]:
                    p.unlink()
        BLOCKS[name]()
        print(f"{name:18s} {time.time() - t:7.1f} s", flush=True)


FILES = dict(trials="landscape", wml="wml", ai_comparison="ai_tuners", goose="goose", cassie="cassie", contextual="contextual", ise="ise", ise_check="ise_check", ise_fig3="ise_fig3",
             tvsafe="tvsafe", lpv_limits="lpv_limits", lpv_tables="lpv_tables")

if __name__ == "__main__":
    from controllers.pid_study import run_papers
    run_papers.main()
