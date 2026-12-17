"""Checks for the tuner logic (common/tuning.py) with made-up cost functions. No ROS, no simulator.
Run: python tests/test_tuning.py"""
import math
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml
from common.config import load_config
from common.tuning import GainTuner, config_snippet, get_gains, save_result, trial_cost, trial_metrics, with_gains

CFG = load_config()
TCFG = CFG["tuning"]
START = {"kp": 4.0, "ki": 0.0, "kd": 0.3}


def make(start=START, **kw):
    args = dict(start=start, bounds=TCFG["bounds"], names=["kp", "kd"], step=TCFG["step"], min_step=TCFG["min_step"],
                min_improve=TCFG["min_improve"], max_evals=TCFG["max_evals"])
    args.update(kw)
    return GainTuner(**args)


def drive(tuner, cost_fn):
    n = 0
    while (g := tuner.ask()) is not None:
        tuner.tell(cost_fn(g))
        n += 1
        assert n < 200, "tuner does not stop"
    return n


def bowl(g, kp_opt=1.5, kd_opt=0.05):
    return 5 + 100 * (math.log(g["kp"] / kp_opt) ** 2 + ((g["kd"] - kd_opt) / 0.2) ** 2)


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def main():
    # 1. finds the minimum of a smooth cost, stays in bounds, uses a bounded number of evaluations
    t = make()
    n = drive(t, bowl)
    r = t.result
    assert 1.1 < r["gains"]["kp"] < 2.1 and r["gains"]["kd"] < 0.15, r
    assert r["tuned_cost"] < r["baseline_cost"] and r["complete"], r
    assert n <= TCFG["max_evals"] + 2, n
    for g, _ in t.history:
        for k, (lo, hi) in TCFG["bounds"].items():
            if k in g:                                                 # (only the values this tuner works with)
                assert lo - 1e-9 <= g[k] <= hi + 1e-9, (g, k)
        assert g["ki"] == 0.0                                          # ki was not in the tuned list: never touched
    print(f"  ok  smooth cost: {START['kp']}/{START['kd']} -> {r['gains']['kp']}/{r['gains']['kd']} in {n} evaluations")

    # 2. noisy cost (2 %): still ends up better than the start, judged on the TRUE cost
    rng = np.random.default_rng(1)
    for trial in range(10):
        t = make()
        drive(t, lambda g: bowl(g) * (1 + 0.02 * rng.standard_normal()))
        assert bowl(t.result["gains"]) <= bowl(START) + 1e-9, (trial, t.result)
    print("  ok  noisy cost: never worse than the starting gains (10 random runs)")

    # 3. nothing to improve: the start is returned, quickly
    t = make()
    n = drive(t, lambda g: 10.0)
    assert t.result["gains"] == {k: round(v, 4) for k, v in START.items()} and n < 15, (n, t.result)
    print(f"  ok  flat cost: keeps the starting gains ({n} evaluations)")

    # 4. the best gains are outside the allowed range: stops at the bound
    t = make(start={"kp": 2.5, "ki": 0.0, "kd": 0.15})
    drive(t, lambda g: bowl(g, kp_opt=20.0))
    assert abs(t.result["gains"]["kp"] - 6.0) < 1e-6, t.result
    print("  ok  optimum beyond the bound: kp stops at 6.0")

    # 5. a lucky run must not win: candidates look great the first time they are measured, bad the second time
    seen = {}

    def lucky(g):
        key = tuple(sorted(g.items()))
        seen[key] = seen.get(key, 0) + 1
        if key == tuple(sorted(START.items())):
            return 10.0
        return 5.0 if seen[key] == 1 else 20.0
    t = make()
    drive(t, lucky)
    assert t.result["gains"] == {k: round(v, 4) for k, v in START.items()} and "did not beat" in t.result["reason"], t.result
    print("  ok  confirmation step rejects a lucky measurement")

    # 6. stopping early: only returns changed gains if they beat the start
    t = make()
    t.tell(10.0)                                                       # the start
    assert t.partial_result("test")["gains"] == {k: round(v, 4) for k, v in START.items()}
    assert t.partial_result("test")["baseline_cost"] == 10.0
    g = t.ask()
    t.tell(5.0)                                                        # first candidate is much better and is kept
    pr = t.partial_result("test")
    assert pr["gains"] != {k: round(v, 4) for k, v in START.items()} and not pr["complete"] and pr["gains"] == {k: round(v, 4) for k, v in g.items()}, pr
    print("  ok  early stop returns the best gains so far (or the start if nothing beat it)")

    # 7. cost function
    tt = np.arange(0, 10, 0.1)
    m = trial_metrics(tt, np.full_like(tt, 0.05), np.full_like(tt, 0.3), skip_s=1.0)
    assert abs(m["rmse_m"] - 0.05) < 1e-9 and m["effort"] == 0.0, m
    zig = np.where(np.arange(len(tt)) % 2 == 0, 0.5, -0.5)             # +-0.5 every step: each step changes w by 1.0
    m2 = trial_metrics(tt, np.full_like(tt, 0.05), zig)
    assert abs(m2["effort"] - (len(tt) - 1) * 1.0 / (tt[-1] - tt[0])) < 1e-9, m2
    w = {"cte_cm": 1.0, "effort": 0.5}
    assert abs(trial_cost(m, w) - 5.0) < 1e-9 and trial_cost(m2, w) > trial_cost(m, w)
    spike = np.concatenate([np.full(30, 0.5), np.zeros(70)])           # a big error only in the first 3 s is ignored with skip_s=3
    assert trial_metrics(tt, spike, np.zeros(100), skip_s=3.0)["rmse_m"] < 1e-9
    print("  ok  trial metrics and cost")

    # 8. bad input is refused
    assert raises(lambda: make(names=["kq"]))
    assert raises(lambda: make(start={"kp": 10.0, "ki": 0.0, "kd": 0.1}))
    print("  ok  unknown gain names and out-of-range start are refused")

    # 9. config helpers and the result file
    g0, v0 = get_gains(CFG), CFG["controllers"]["pid"]["v_ref"]
    c2 = with_gains(CFG, {"kp": 9.0, "ki": 0.1, "kd": 0.2}, v_ref=0.08)
    assert get_gains(c2) == {"kp": 9.0, "ki": 0.1, "kd": 0.2} and c2["controllers"]["pid"]["v_ref"] == 0.08
    assert get_gains(CFG) == g0 and CFG["controllers"]["pid"]["v_ref"] == v0              # the original is untouched
    assert config_snippet({"kp": 2.5, "ki": 0.0, "kd": 0.15}) == "heading: {kp: 2.5, ki: 0, kd: 0.15}"
    with tempfile.TemporaryDirectory() as d:
        t = make()
        drive(t, bowl)
        f = save_result(t.result, t.history, pathlib.Path(d) / "sub" / "r.yaml", extra={"note": "x"})
        back = yaml.safe_load(f.read_text())
        assert back["gains"] == t.result["gains"] and back["config_snippet"].startswith("heading:") and back["note"] == "x"
        assert len(back["history"]) == len(t.history)
    print("  ok  config helpers and result file")
    # 10. more than the heading gains: the lookahead and the cross-track gain can be tuned too
    from common.tuning import get_params
    start = {"kp": 2.5, "ki": 0.0, "kd": 0.15, "lookahead": 0.30, "xkp": 0.0}

    def bowl3(g):                                                      # made-up: best at kp 1.0, lookahead 0.18, xkp 1.5
        return 5 + 100 * (math.log(g["kp"] / 1.0) ** 2 + ((g["lookahead"] - 0.18) / 0.2) ** 2 + ((g["xkp"] - 1.5) / 4.0) ** 2)
    t = make(start=start, names=["kp", "lookahead", "xkp"], max_evals=40)
    drive(t, bowl3)
    r = t.result["gains"]
    assert t.result["tuned_cost"] < t.result["baseline_cost"] - 5, t.result
    assert 0.12 < r["lookahead"] < 0.26 and 0.5 < r["kp"] < 1.6 and r["xkp"] > 0.5, r
    for g, _ in t.history:
        assert 0.10 - 1e-9 <= g["lookahead"] <= 0.50 + 1e-9 and 0 <= g["xkp"] <= 6.0 + 1e-9 and g["kd"] == 0.15
    c3 = with_gains(CFG, {"kp": 1.0, "lookahead": 0.22, "xkp": 2.0})
    assert c3["controllers"]["pid"]["lookahead"] == 0.22 and c3["controllers"]["pid"]["cross_track"]["kp"] == 2.0
    assert c3["controllers"]["pid"]["heading"]["kp"] == 1.0 and CFG["controllers"]["pid"]["lookahead"] != 0.22
    assert get_params(CFG, ["lookahead", "xkp"])["lookahead"] == CFG["controllers"]["pid"]["lookahead"]
    assert set(get_params(CFG, ["kp", "kd"])) == {"kp", "ki", "kd"}                       # nothing extra unless asked for
    snip = config_snippet({"kp": 1.0, "ki": 0.0, "kd": 0.04, "lookahead": 0.2, "xkp": 2.0})
    assert "lookahead: 0.2" in snip and "cross_track: {kp: 2" in snip and snip.startswith("heading: {kp: 1,")
    assert raises(lambda: with_gains(CFG, {"speed": 1.0}))
    assert raises(lambda: make(start={"kp": 2.5, "ki": 0.0, "kd": 0.15}, names=["lookahead"]))   # no start value for it
    print(f"  ok  lookahead and cross-track gain: found {r['lookahead']:.2f} m / kp {r['kp']:.2f} / xkp {r['xkp']:.1f} "
          f"(made-up optimum 0.18 / 1.0 / 1.5), bounds kept, config helpers apply them")
    print("all tuner checks passed")


if __name__ == "__main__":
    main()
