"""Compare ALL the tuning methods in one session, used by ros/tune_node.py. No ROS here; numpy and pyyaml only (it runs on the Pi).

For every speed:
  1. check    the current gains of config.yaml are driven once: if they fail, the setup is wrong and the session stops
  2. search   every tuning method gets the same number of trials to find good (kp, lookahead); ki = kd = 0
  3. final    the current gains, the best gains of every method and the ready-made settings of the PID study are driven
              again, several rounds each, in turns. ONLY this part decides the ranking: the best trial of a search was
              partly luck, and random differences between runs must be averaged out.
One trial = every shape of tuning.paths driven once. Its cost is the one of common/tuning.py (lower is better).

The search methods are those of controllers/pid_study/optimizers.py, for one speed at a time and without scipy.

Files, in the folder of the session:
  trials.csv    one line per trial, written as soon as it is finished
  summary.txt   best gains so far and ranking, rewritten after every trial
  plan.yaml     the settings of the session, needed to resume it
  runs/         the recorded motion of every shape (written by ros/tune_node.py)
A session can be resumed: the finished trials are read back from trials.csv and are not driven again.
"""
import csv
import math
import pathlib

import numpy as np
import yaml

from common.tuning import GainTuner, config_snippet
from controllers.pid_study.stability import in_theta

SETTINGS = {"rule": "simple rule", "rule_slow": "simple rule + slowing in turns", "ff_slow": "feedforward + slowing in turns"}
SAFE_LIMIT_CM = 6.0              # safe BO avoids gains that it expects to exceed this error
SAFE_START = (1.2, 0.23)         # kp, lookahead: the calm gains that safe BO starts from
MAX_FAILS = 3                    # failed trials in a row before the current gains are driven as a check
FIELDS = ("n", "speed", "phase", "name", "trial", "kp", "lookahead", "cost", "rms_cm", "max_cm", "effort", "time_s", "failed", "shapes")


# ---- Gaussian process ------------------------------------------------------------------------------
class GP:
    """Squared-exponential kernel, one length per input. Predicts a value and its uncertainty."""

    def __init__(self, ls, sf, sn, mean):
        self.ls, self.sf, self.sn, self.mean = np.asarray(ls, float), float(sf), float(sn), float(mean)

    def k(self, A, B):
        return self.sf ** 2 * np.exp(-0.5 * (((A[:, None, :] - B[None, :, :]) / self.ls) ** 2).sum(-1))

    def fit(self, X, y):
        self.X, self.r = np.asarray(X, float), np.asarray(y, float) - self.mean
        self.C = np.linalg.cholesky(self.k(self.X, self.X) + (self.sn ** 2 + 1e-8) * np.eye(len(self.X)))
        self.a = np.linalg.solve(self.C.T, np.linalg.solve(self.C, self.r))
        return self

    def predict(self, Xs):
        Ks = self.k(np.asarray(Xs, float), self.X)
        half = np.linalg.solve(self.C, Ks.T)
        return self.mean + Ks @ self.a, np.sqrt(np.maximum(self.sf ** 2 - (half ** 2).sum(0), 1e-12))

    def nll(self):
        return 0.5 * self.r @ self.a + np.log(np.diag(self.C)).sum()


def fit_map(X, y, ls0=0.3, sf0=0.7, sn=0.05):
    """Kernel lengths and amplitude: most probable values, with log-normal priors (sd 0.5) around ls0 and sf0.
    Coordinate search with shrinking steps (the study uses scipy's L-BFGS-B for the same function)."""
    p0, mean = np.log([ls0] * X.shape[1] + [sf0]), float(np.mean(y))
    make = lambda p: GP(np.exp(p[:-1]), np.exp(p[-1]), sn, mean).fit(X, y)
    f = lambda p: make(p).nll() + 0.5 * (((p - p0) / 0.5) ** 2).sum()
    p, best, step = p0.copy(), f(p0), 0.5
    while step > 0.02:
        moved = False
        for i in range(len(p)):
            for s in (step, -step):
                q = p.copy()
                q[i] = np.clip(q[i] + s, p0[i] - 2, p0[i] + 2)
                if (c := f(q)) < best - 1e-9:
                    p, best, moved = q, c, True
                    break
        if not moved:
            step /= 2
    return make(p)


# ---- the tuning methods ----------------------------------------------------------------------------
class Space:
    """(kp, lookahead) <-> the unit square; kp on a logarithmic scale. The bounds are tuning.bounds of config.yaml."""

    def __init__(self, bounds):
        self.k = np.log([float(b) for b in bounds["kp"]])
        self.l = np.array([float(b) for b in bounds["lookahead"]])

    def gains(self, u):
        return float(np.exp(self.k[0] + u[0] * (self.k[1] - self.k[0]))), float(self.l[0] + u[1] * (self.l[1] - self.l[0]))

    def unit(self, kp, L):
        return np.array([(np.log(kp) - self.k[0]) / (self.k[1] - self.k[0]), (L - self.l[0]) / (self.l[1] - self.l[0])])


def log_cost(c):
    return math.log(min(c, 20.0))


# Every method is a generator: it yields (kp, lookahead), receives the result of that trial and returns its best gains.
def _best(tried, safe=False):
    ok = [(r["cost"], g) for g, r in tried if not r["failed"] and not (safe and r["max_cm"] > SAFE_LIMIT_CM)]
    return min(ok)[1] if ok else None


def hill_climb(space, start, n, rng, tc, theta):
    """The tuner used until now (common/tuning.py), from the current gains: change one value, keep it only if clearly better."""
    bounds = {"kp": tc["bounds"]["kp"], "lookahead": tc["bounds"]["lookahead"]}
    t = GainTuner(dict(kp=start[0], ki=0.0, kd=0.0, lookahead=start[1]), bounds, ("kp", "lookahead"), tc["step"], tc["min_step"],
                  tc["min_improve"], max(1, n - 2))                    # the last 2 trials confirm the result
    while (g := t.ask()) is not None:
        t.tell((yield g["kp"], g["lookahead"])["cost"])
    return t.result["gains"]["kp"], t.result["gains"]["lookahead"]


def random_search(space, start, n, rng, tc, theta):
    tried = []
    for u in rng.uniform(size=(n, 2)):
        g = space.gains(u)
        tried.append((g, (yield g)))
    return _best(tried)


def policy_search(space, start, n, rng, tc, theta):
    """Draw gains from a Gaussian, move and shrink it towards the good ones, repeat (4 trials, then groups of 3)."""
    m, S, X, J, tried = np.array([0.5, 0.35]), np.diag([0.25, 0.25]) ** 2, [], [], []
    while len(tried) < n:
        for u in np.clip(rng.multivariate_normal(m, S, min(3 if tried else 4, n - len(tried))), 0, 1):
            g = space.gains(u)
            r = yield g
            tried.append((g, r)); X.append(u); J.append(min(r["cost"], 20.0))
        w = np.exp(-5.0 * (np.array(J) - min(J))); w /= w.sum()
        m = w @ np.array(X)
        D = np.array(X) - m
        S = (w[:, None] * D).T @ D + 0.05 ** 2 * np.eye(2)
    return _best(tried)


def bayes_opt(space, start, n, rng, tc, theta):
    """4 random trials, then always the gains with the largest expected improvement. It does not know what is safe."""
    X, y, tried = [], [], []
    for i in range(n):
        if i < 4:
            u = rng.uniform(size=2)
        else:
            C = rng.uniform(size=(2000, 2))
            mu, sd = fit_map(np.array(X), np.array(y)).predict(C)
            z = (min(y) - mu) / sd
            cdf = 0.5 * (1 + np.array([math.erf(a) for a in z / math.sqrt(2)]))
            u = C[np.argmax((min(y) - mu) * cdf + sd * np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi))]
        g = space.gains(u)
        r = yield g
        tried.append((g, r)); X.append(u); y.append(log_cost(r["cost"]))
    return _best(tried)


NG = 41                                                                # safe BO chooses on a grid of NG x NG gains


def unit_grid():
    a, b = np.meshgrid(np.linspace(0, 1, NG), np.linspace(0, 1, NG), indexing="ij")
    return np.column_stack([a.ravel(), b.ravel()])


def stable_set(space, v):
    """Gains of the grid that stay stable with 12 steps of delay, by calculation (controllers/pid_study/stability.py)."""
    return np.array([in_theta(*space.gains(u), v) for u in unit_grid()])


def safe_bo(space, start, n, rng, tc, theta):
    """A second model predicts the largest error. Only gains that are stable by calculation and expected to stay below
    SAFE_LIMIT_CM are tried. This makes unsafe trials rare, not impossible."""
    U, tried = unit_grid(), []
    for i in range(n):
        g = SAFE_START
        if tried:
            X = np.array([space.unit(*q) for q, _ in tried])
            yj = np.array([log_cost(r["cost"]) for _, r in tried])
            yg = np.clip([SAFE_LIMIT_CM - r["max_cm"] for _, r in tried], -6, 6)
            mj, sj = GP([0.3, 0.3], 0.7, 0.05, yj.mean()).fit(X, yj).predict(U)
            mg, sg = GP([0.3, 0.3], 3.0, 0.2, 0.0).fit(X, yg).predict(U)
            safe = theta & (mg - 2 * sg >= 0)
            if safe.any():
                j = rng.permutation(np.flatnonzero(safe))
                best = j[np.argmin(mj[j] - 2 * sj[j])]                 # the most promising safe gains ...
                s, unknown = safe.reshape(NG, NG), np.pad((theta & ~safe).reshape(NG, NG), 1)
                edge = np.flatnonzero((s & (unknown[:-2, 1:-1] | unknown[2:, 1:-1] | unknown[1:-1, :-2] | unknown[1:-1, 2:])).ravel())
                if len(edge):
                    e = edge[np.argmax(sg[edge])]                      # ... or the edge of the safe set, to enlarge it
                    if sg[e] / 3.0 > sj[best] / 0.7:
                        best = e
                g = space.gains(U[best])
        tried.append((g, (yield g)))
    return _best(tried, safe=True)


METHODS = {"hill_climb": hill_climb, "safe_bo": safe_bo, "policy_search": policy_search, "bayes_opt": bayes_opt, "random_search": random_search}


# ---- the session ------------------------------------------------------------------------------------
class Comparison:
    """ask() -> the next trial, or None at the end; tell(result) -> reports it. The next trial is computed inside tell()."""

    def __init__(self, folder, plan, tc):
        """plan: dict with speeds, methods, settings, trials, final_runs, seed, current [kp, lookahead], and anything else that must
        stay the same when the session is resumed. If the folder already holds a session, it is continued."""
        self.folder, self.tc = pathlib.Path(folder), tc
        self.plan = yaml.safe_load(yaml.safe_dump(plan))
        self.space = Space(tc["bounds"])
        self.rows, self.best, self.stop_reason, self.done, self.fails = [], {}, None, False, 0
        if (self.folder / "plan.yaml").exists():
            old = yaml.safe_load((self.folder / "plan.yaml").read_text())
            if old != self.plan:
                diff = [k for k in sorted({*old, *self.plan}) if old.get(k) != self.plan.get(k)]
                raise ValueError(f"cannot resume {self.folder}: different {', '.join(diff)}. Use the settings of its plan.yaml, or start a new session")
        else:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "plan.yaml").write_text(yaml.safe_dump(self.plan, sort_keys=False))
        self.theta = {v: stable_set(self.space, v) for v in plan["speeds"]} if "safe_bo" in plan["methods"] else {}
        self._gen = self._session()
        self._next = next(self._gen, None)
        self.resumed = self._replay()

    @property
    def file(self):
        return self.folder / "trials.csv"

    @staticmethod
    def count(p):
        """Trials per speed (about: hill climb may stop early, equal gains are driven once in the final, failures add checks)."""
        return (1 + len(p["methods"]) * p["trials"] + (1 + len(p["methods"]) + len(p["settings"])) * p["final_runs"])

    def total(self):
        return len(self.plan["speeds"]) * self.count(self.plan)

    def ask(self):
        return None if self.done else dict(self._next)

    def tell(self, result):
        """result: cost, rms_cm, max_cm, effort, time_s, failed, shapes (text)."""
        j = self._next
        row = {"n": len(self.rows) + 1, **{k: j[k] for k in ("speed", "phase", "name", "trial", "kp", "lookahead")}, **result}
        new = not self.file.exists()
        with open(self.file, "a", newline="") as f:                    # saved first: nothing below can lose it
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        self._advance(row)
        self.write_summary()

    def _advance(self, row):
        self.rows.append(row)
        self.fails = self.fails + 1 if row["failed"] else 0
        try:
            self._next = self._gen.send(row)
        except StopIteration:
            self.done = True

    def _replay(self):
        if not self.file.exists():
            return 0
        with open(self.file, newline="") as f:
            old = list(csv.DictReader(f))
        for r in old:
            row = {**r, "n": int(r["n"]), "trial": int(r["trial"]), "failed": r["failed"] == "True"}
            row.update({k: float(r[k]) if r[k] else None for k in ("speed", "kp", "lookahead", "cost", "rms_cm", "max_cm", "effort", "time_s")})
            if row["phase"] == "check" and row["failed"]:
                self.rows.append(row)                                  # the session stopped here: this check is driven again
                continue
            j = self._next
            same = not self.done and all(row[k] == j[k] for k in ("speed", "phase", "name", "trial")) and (
                j["kp"] is None or abs(row["kp"] - j["kp"]) + abs(row["lookahead"] - j["lookahead"]) < 1e-6)
            if not same:
                raise ValueError(f"cannot resume {self.folder}: trial {r['n']} does not fit the plan. Start a new session")
            self._advance(row)
        self.write_summary()
        return len(old)

    # ---- the order of the trials
    def _trial(self, speed, phase, name, trial, kp=None, L=None, setting=None):
        """One trial; before it, a check with the current gains if the last ones all failed."""
        if self.fails >= MAX_FAILS:
            yield from self._check(speed)
        return (yield dict(speed=speed, phase=phase, name=name, trial=trial, kp=kp, lookahead=L, setting=setting))

    def _check(self, speed):
        kp, L = self.plan["current"]
        r = yield dict(speed=speed, phase="check", name="current", trial=1, kp=kp, lookahead=L, setting=None)
        if r["failed"]:
            self.stop_reason = "the current gains failed: check the odometry, the free space, the wheels and the battery, then resume"
            raise _Stop
        self.fails = 0

    def _session(self):
        try:
            for v in self.plan["speeds"]:
                yield from self._speed(v)
        except _Stop:
            pass

    def _speed(self, v):
        p, cur = self.plan, tuple(self.plan["current"])
        yield from self._check(v)
        for name in p["methods"]:
            rng = np.random.default_rng([p["seed"], sorted(METHODS).index(name), round(1000 * v)])
            m, k = METHODS[name](self.space, cur, p["trials"], rng, self.tc, self.theta.get(v)), 0
            try:
                g = next(m)
                while True:
                    k += 1
                    g = m.send((yield from self._trial(v, "search", name, k, float(g[0]), float(g[1]))))
            except StopIteration as end:
                self.best[v, name] = end.value                         # None: no trial of this method succeeded
        entries = {}                                                   # equal gains are driven once, under both names
        for name, g in [("current", cur)] + [(m, self.best[v, m]) for m in p["methods"]]:
            if g is not None:
                entries.setdefault((round(g[0], 4), round(g[1], 4)), []).append(name)
        final = [("=".join(names), g[0], g[1], None) for g, names in entries.items()] + [(s, None, None, s) for s in p["settings"]]
        for k in range(p["final_runs"]):
            for name, kp, L, setting in final[::-1] if k % 2 else final:   # there and back: a sinking battery hurts all alike
                yield from self._trial(v, "final", name, k + 1, kp, L, setting)

    # ---- the summary
    def ranking(self, v):
        """The final runs at speed v, best first: fewest failures, then the lowest mean cost."""
        out = []
        for name in dict.fromkeys(r["name"] for r in self.rows if r["phase"] == "final" and r["speed"] == v):
            q = [r for r in self.rows if r["phase"] == "final" and r["speed"] == v and r["name"] == name]
            ok = [r for r in q if not r["failed"]]
            mean = lambda k: float(np.mean([r[k] for r in ok])) if ok else float("nan")
            out.append(dict(name=name, kp=q[0]["kp"], lookahead=q[0]["lookahead"], runs=len(q), failed=len(q) - len(ok), cost=mean("cost"),
                            low=min((r["cost"] for r in ok), default=float("nan")), high=max((r["cost"] for r in ok), default=float("nan")),
                            rms=mean("rms_cm"), time=mean("time_s"), max=max(r["max_cm"] for r in q)))
        return sorted(out, key=lambda e: (e["failed"] / e["runs"], e["cost"] if e["cost"] == e["cost"] else 1e9))

    def summary(self):
        p = self.plan
        state = "FINISHED" if self.done and not self.stop_reason else f"STOPPED: {self.stop_reason}" if self.stop_reason else "NOT FINISHED YET"
        out = [f"Comparison of the tuning methods: {state}", f"{len(self.rows)} trials driven, about {self.total()} planned",
               "Cost = RMS error in cm + steering jitter; lower is better. The time is NOT in the cost: compare the time column too.",
               "Errors are what the robot believes (corrected odometry).", ""]
        for v in p["speeds"]:
            if not any(r["speed"] == v for r in self.rows):
                continue
            out += [f"===== {v:g} m/s =====", "", "1. Search (the best trial of each method; partly luck, so not the ranking)",
                    f"   {'method':15s} {'trials':>6s} {'failed':>6s} {'over 6 cm':>9s} {'best cost':>9s}   best gains"]
            for m in p["methods"]:
                q = [r for r in self.rows if r["speed"] == v and r["phase"] == "search" and r["name"] == m]
                if not q:
                    continue
                ok, g = [r["cost"] for r in q if not r["failed"]], self.best.get((v, m))
                text = f"kp {g[0]:.3f}, lookahead {g[1]:.3f} m" if g else "none" if (v, m) in self.best else "(still searching)"
                out.append(f"   {m:15s} {len(q):6d} {sum(r['failed'] for r in q):6d} {sum(r['max_cm'] > SAFE_LIMIT_CM for r in q):9d} "
                           + (f"{min(ok):9.2f}" if ok else f"{'-':>9s}") + f"   {text}")
            rank = self.ranking(v)
            if rank:
                complete = all(e["runs"] == p["final_runs"] for e in rank) and len(rank) > 1 and (self.done or v != self._next["speed"])
                out += ["", "2. Final ranking (every candidate driven again)" + ("" if complete else ": NOT COMPLETE YET"),
                        f"   {'':3s} {'candidate':28s} {'runs':>4s} {'failed':>6s} {'mean cost':>9s} {'lowest-highest':>15s} {'rms cm':>6s} {'max cm':>6s} {'time s':>6s}   gains"]
                for i, e in enumerate(rank, 1):
                    text = f"kp {e['kp']:.3f}, lookahead {e['lookahead']:.3f} m" if e["kp"] else SETTINGS[e["name"]]
                    out.append(f"   {i:2d}. {e['name']:28s} {e['runs']:4d} {e['failed']:6d} {e['cost']:9.2f} {e['low']:7.2f}-{e['high']:<7.2f} {e['rms']:6.2f} {e['max']:6.1f} {e['time']:6.0f}   {text}")
                if complete:
                    a, b = rank[:2]
                    out += ["", f"   Best at {v:g} m/s: {a['name']}"]
                    if a["kp"]:
                        out.append(f"   For config.yaml, under controllers.pid:   {config_snippet(dict(kp=a['kp'], ki=0, kd=0, lookahead=a['lookahead']))}")
                    else:
                        out.append(f"   This is a ready-made setting ({SETTINGS[a['name']]}): choose it in the study dashboard, config.yaml has no entry for it.")
                    close = [e["name"] for e in rank[1:] if e["failed"] == a["failed"] and e["low"] <= a["high"]]
                    if close:
                        out.append(f"   NOT A CLEAR WIN: the runs overlap with {', '.join(close)}. More final runs are needed to separate them.")
            out.append("")
        return "\n".join(out)

    def write_summary(self):
        tmp = self.folder / "summary.tmp"
        tmp.write_text(self.summary() + "\n")
        tmp.replace(self.folder / "summary.txt")


class _Stop(Exception):
    pass
