"""Online (lap-by-lap) tuning of the heading PID gains.

Nothing here talks to ROS or to the simulator, so the same logic is used by
  * tools/tune_sim.py   (the simulator, to check the tuner),
  * ros/tune_node.py    (the real robot).

How it works
  1. One "evaluation" = drive every shape of `tuning.paths` once with a given set of gains and score it (trial_cost).
  2. GainTuner proposes gains (ask), the caller runs the evaluation and reports the cost (tell).
  3. The search is a simple hill climb: change ONE gain by +-step, keep the change only if the cost drops by
     at least `min_improve` (real measurements are noisy), otherwise undo it. When a full pass over the gains finds
     nothing better the step is halved. It stops when the step is small or `max_evals` is reached.
  4. At the end the starting gains and the best gains are measured once more and the best is only returned if it
     still wins, so one lucky run cannot produce a worse set of gains than the one we started from.
"""
import copy
import time

import numpy as np
import yaml

GAIN_NAMES = ("kp", "ki", "kd")                 # the heading PID gains (controllers.pid.heading)
EXTRA_NAMES = ("lookahead", "xkp")              # also tunable: the lookahead in m, and the cross-track gain (cross_track.kp)
TUNABLE = GAIN_NAMES + EXTRA_NAMES


def get_gains(cfg):
    """The heading gains currently in a config."""
    return {k: float(cfg["controllers"]["pid"]["heading"][k]) for k in GAIN_NAMES}


def get_params(cfg, names=()):
    """The heading gains, plus the extra tunable values listed in `names` ('lookahead', 'xkp'): the START of a tuning."""
    pid = cfg["controllers"]["pid"]
    p = get_gains(cfg)
    if "lookahead" in names:
        p["lookahead"] = float(pid["lookahead"])
    if "xkp" in names:
        p["xkp"] = float(pid["cross_track"]["kp"])
    return p


def with_gains(cfg, gains, v_ref=None):
    """A copy of `cfg` with the given tunable values (heading gains, 'lookahead', 'xkp') and optionally another cruise speed."""
    c = copy.deepcopy(cfg)
    pid = c["controllers"]["pid"]
    for k, v in gains.items():
        if k in GAIN_NAMES:
            pid["heading"][k] = float(v)
        elif k == "lookahead":
            pid["lookahead"] = float(v)
        elif k == "xkp":
            pid["cross_track"]["kp"] = float(v)
        else:
            raise ValueError(f"unknown tunable value {k!r}; choose from {TUNABLE}")
    if v_ref:
        c["controllers"]["pid"]["v_ref"] = float(v_ref)
    return c


def trial_metrics(t, cte, w_cmd, skip_s=0.0):
    """What one shape tells us. All inputs are arrays over time of ONE run.
    rmse_m   : RMS distance to the path, ignoring the first `skip_s` seconds
    max_cte_m: largest distance to the path
    effort   : steering jitter = total variation of the commanded turn rate per second (rad/s^2)"""
    t, cte, w = np.asarray(t, float), np.asarray(cte, float), np.asarray(w_cmd, float)
    keep = t >= t[0] + skip_s
    if keep.sum() < 5:                                    # very short run: use everything
        keep[:] = True
    duration = max(float(t[-1] - t[0]), 1e-6)
    return {"rmse_m": float(np.sqrt(np.mean(cte[keep] ** 2))),
            "max_cte_m": float(cte.max()),
            "effort": float(np.abs(np.diff(w)).sum() / duration)}


def trial_cost(metrics, weights):
    """One number per shape: lower is better. cte_cm * RMS error [cm] + effort * jitter."""
    return float(weights["cte_cm"] * 100.0 * metrics["rmse_m"] + weights["effort"] * metrics["effort"])


class GainTuner:
    """Hill-climbing search over a few gains. Use: while (g := tuner.ask()) is not None: tuner.tell(cost_of(g))."""

    def __init__(self, start, bounds, names=("kp", "kd"), step=0.5, min_step=0.125, min_improve=0.03, max_evals=20):
        self.start = {k: float(v) for k, v in start.items()}
        self.bounds = {k: (float(v[0]), float(v[1])) for k, v in bounds.items()}
        self.names = list(names)
        for n in self.names:
            if n not in TUNABLE:
                raise ValueError(f"cannot tune {n!r}; choose from {TUNABLE}")
            if n not in self.bounds or n not in self.start:
                raise ValueError(f"{n!r} needs both a start value and bounds")
            lo, hi = self.bounds[n]
            if not lo <= self.start[n] <= hi:
                raise ValueError(f"starting {n}={self.start[n]} is outside its bounds [{lo}, {hi}]")
        self.step, self.min_step = float(step), float(min_step)
        self.min_improve, self.max_evals = float(min_improve), int(max_evals)
        self.history = []                      # [(gains, cost), ...] in the order they were evaluated
        self.x, self.best = dict(self.start), None   # the gains being kept so far, and their cost
        self.done, self.result = False, None
        self._gen = self._search()
        self._pending = next(self._gen)        # the first gains to evaluate = the starting gains

    # ---- the API used by the callers ---------------------------------------------------
    def ask(self):
        """Gains to evaluate next, or None when the tuning is finished."""
        return None if self.done else dict(self._pending)

    def tell(self, cost):
        """Report the cost of the gains returned by the last ask()."""
        self.history.append((dict(self._pending), float(cost)))
        try:
            self._pending = self._gen.send(float(cost))
        except StopIteration:
            self.done = True

    def partial_result(self, reason):
        """What to use if the tuning has to stop early: the best gains so far, but only if they actually beat the start."""
        better = self.best is not None and self.x != self.start
        base = self.history[0][1] if self.history else None          # the first evaluation is always the starting gains
        return self._result(self.x if better else self.start, complete=False, reason=reason,
                            baseline_cost=base, best_cost=self.best if better else base)

    # ---- internals ---------------------------------------------------------------------
    def _moved(self, x, name, sign, step):
        lo, hi = self.bounds[name]
        base = max(x[name], 0.1 * (hi - lo))              # so that a gain at 0 can still move
        new = float(np.clip(x[name] + sign * step * base, lo, hi))
        if abs(new - x[name]) < 1e-9:
            return None                                   # already at the bound
        c = dict(x)
        c[name] = new
        return c

    def _search(self):
        x = dict(self.start)
        base_cost = yield dict(x)
        self.best = base_cost
        step, n = self.step, 1
        while step >= self.min_step and n < self.max_evals:
            improved = False
            for name in self.names:
                for sign in (+1, -1):
                    cand = self._moved(x, name, sign, step) if n < self.max_evals else None
                    if cand is None:
                        continue
                    cost = yield dict(cand)
                    n += 1
                    if cost < self.best * (1.0 - self.min_improve):
                        x, self.best, improved = cand, cost, True
                        self.x = dict(x)
                        break                             # keep it and go on with the next gain
            if not improved:
                step /= 2.0
        if x == self.start:
            self.result = self._result(self.start, complete=True, reason="no change improved on the starting gains",
                                       baseline_cost=base_cost, best_cost=base_cost)
            return
        # confirmation: measure both again so a lucky (noisy) run cannot win
        base_again = yield dict(self.start)
        best_again = yield dict(x)
        base_mean, best_mean = (base_cost + base_again) / 2, (self.best + best_again) / 2
        win = best_mean < base_mean
        self.result = self._result(x if win else self.start, complete=True,
                                   reason="confirmed" if win else "the tuned gains did not beat the start when re-measured",
                                   baseline_cost=base_mean, best_cost=best_mean if win else base_mean)

    def _result(self, gains, complete, reason, baseline_cost=None, best_cost=None):
        return {"gains": {k: round(float(v), 4) for k, v in gains.items()},
                "start_gains": {k: round(float(v), 4) for k, v in self.start.items()},
                "complete": complete, "reason": reason,
                "baseline_cost": None if baseline_cost is None else round(float(baseline_cost), 3),
                "tuned_cost": None if best_cost is None else round(float(best_cost), 3),
                "evaluations": len(self.history)}


def config_snippet(gains):
    """What to paste under controllers.pid in config.yaml (one line; extra values after the heading gains)."""
    out = "heading: {kp: %.3g, ki: %.3g, kd: %.3g}" % (gains["kp"], gains["ki"], gains["kd"])
    if "lookahead" in gains:
        out += "   lookahead: %.3g" % gains["lookahead"]
    if "xkp" in gains:
        out += "   cross_track: {kp: %.3g, ki: 0.0, kd: 0.0}" % gains["xkp"]
    return out


def save_result(result, history, file, extra=None):
    """Write the result (and every evaluation) to a yaml file."""
    import pathlib
    out = dict(result)
    out["config_snippet"] = config_snippet(result["gains"])
    out["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out["history"] = [{"gains": {k: round(v, 4) for k, v in g.items()}, "cost": round(c, 3)} for g, c in history]
    if extra:
        out.update(extra)
    file = pathlib.Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(yaml.safe_dump(out, sort_keys=False))
    return file
