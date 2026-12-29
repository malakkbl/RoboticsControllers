"""Tuning methods that search with simulated trials: M1 (hill climb, random), M6, M7, M8 and M9.

One evaluation = one (kp, L) at one speed on the three tuning shapes (study_env.eval_chained). Every method gets BUDGET
evaluations in total over the four tuning speeds. All settings below were fixed before looking at held-out results.
Every function returns {"policy": {speed: [kp, L]}, "history": [one dict per evaluation]}.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

from common.tuning import GainTuner
from controllers.pid_study import stability
from controllers.pid_study.study_env import (ALL_SPEEDS, CURRENT, DELAY, E_LIM, KP_BOUNDS, L_BOUNDS, TUNE_SPEEDS,
                                             eval_chained, fixed_policy, interp_policy)

BUDGET = 40
SAFE_START = (1.2, 0.23)
LK = np.log(KP_BOUNDS)


def to_unit(kp, L):
    return np.column_stack([(np.log(kp) - LK[0]) / (LK[1] - LK[0]), (np.asarray(L) - L_BOUNDS[0]) / (L_BOUNDS[1] - L_BOUNDS[0])])


def from_unit(U):
    U = np.atleast_2d(U)
    return np.exp(LK[0] + U[:, 0] * (LK[1] - LK[0])), L_BOUNDS[0] + U[:, 1] * (L_BOUNDS[1] - L_BOUNDS[0])


def log_cost(c):
    """The models work on log J: costs span 0.4 to 200 (a failure)."""
    return float(np.log(min(c, 20.0)))


class Recorder:
    """Runs evaluations, keeps the history, counts violations of the 6 cm limit."""

    def __init__(self):
        self.h = []

    def __call__(self, kp, L, v, delay=DELAY):
        r = eval_chained(float(kp), float(L), float(v), delay)
        self.h.append({"n": len(self.h) + 1, "kp": float(kp), "L": float(L), "v": float(v), "delay": int(delay), "cost": r["cost"],
                       "max_e_cm": 100 * r["max_e"], "violation": bool(r["max_e"] > E_LIM), "failed": r["failed"]})
        return r

    def best(self, v, safe=False):
        c = [h for h in self.h if h["v"] == v and not (safe and h["violation"])]
        b = min(c, key=lambda h: h["cost"])
        return [b["kp"], b["L"]]


# ---- M1 -------------------------------------------------------------------------------------------
def hill_climb(seed=None):
    """GainTuner on the mean cost over the four speeds: 10 candidates x 4 speeds = 40 evaluations (8 search + 2 confirm).
    seed=None: from the current gains. Otherwise from a random start inside the bounds."""
    rec = Recorder()
    kp0, L0 = CURRENT
    if seed is not None:
        kp0, L0 = (float(a[0]) for a in from_unit(np.random.default_rng(seed).uniform(size=2)))
    tuner = GainTuner(dict(kp=kp0, ki=0.0, kd=0.0, lookahead=L0), dict(kp=KP_BOUNDS, lookahead=L_BOUNDS), ("kp", "lookahead"),
                      step=0.5, min_step=0.125, min_improve=0.03, max_evals=BUDGET // 4 - 2)
    while (g := tuner.ask()) is not None:
        tuner.tell(np.mean([rec(g["kp"], g["lookahead"], v)["cost"] for v in TUNE_SPEEDS]))
    g = tuner.result["gains"]
    return {"policy": fixed_policy(g["kp"], g["lookahead"]), "history": rec.h}


def random_search(seed):
    """10 random gain sets, each at the four speeds; the lowest mean cost wins. One fixed gain set."""
    rec, best = Recorder(), (np.inf, None)
    for u in np.random.default_rng(seed).uniform(size=(BUDGET // 4, 2)):
        kp, L = (float(a[0]) for a in from_unit(u))
        c = np.mean([rec(kp, L, v)["cost"] for v in TUNE_SPEEDS])
        if c < best[0]:
            best = (c, (kp, L))
    return {"policy": fixed_policy(*best[1]), "history": rec.h}


# ---- M6 -------------------------------------------------------------------------------------------
def policy_search(seed, beta=5.0, batches=(4, 3, 3)):
    """Inspired by weighted maximum likelihood tuning. Per speed: sample theta = (log kp, L) from a Gaussian, weight by
    exp(-beta (J - J_min)), refit mean and covariance on all samples so far, repeat. The best tried gains are returned."""
    rec, rng = Recorder(), np.random.default_rng(seed)
    state = {v: [np.array([0.5, 0.35]), np.diag([0.25, 0.25]) ** 2, [], []] for v in TUNE_SPEEDS}
    for nb in batches:
        for v in TUNE_SPEEDS:
            m, S, X, J = state[v]
            for u in np.clip(rng.multivariate_normal(m, S, nb), 0, 1):
                kp, L = (float(a[0]) for a in from_unit(u))
                X.append(u); J.append(min(rec(kp, L, v)["cost"], 20.0))
            w = np.exp(-beta * (np.array(J) - min(J))); w /= w.sum()
            m = w @ np.array(X)
            D = np.array(X) - m
            state[v][:2] = [m, (w[:, None] * D).T @ D + 0.05 ** 2 * np.eye(2)]      # the floor keeps it exploring
    return {"policy": interp_policy({v: rec.best(v) for v in TUNE_SPEEDS}), "history": rec.h}


# ---- Gaussian process ------------------------------------------------------------------------------
class GP:
    """Zero-mean GP (after subtracting `mean`) with a squared-exponential kernel, one length per input column.
    A product of kernels over parameters, speed and time is the same formula with all the columns side by side."""

    def __init__(self, ls, sf, sn, mean=0.0):
        self.ls, self.sf, self.sn, self.mean = np.asarray(ls, float), float(sf), float(sn), float(mean)

    def k(self, A, B):
        d2 = (((A[:, None, :] - B[None, :, :]) / self.ls) ** 2).sum(-1)
        return self.sf ** 2 * np.exp(-0.5 * d2)

    def fit(self, X, y):
        self.X, self.r = np.asarray(X, float), np.asarray(y, float) - self.mean
        K = self.k(self.X, self.X) + (self.sn ** 2 + 1e-8) * np.eye(len(self.X))
        self.c = cho_factor(K, lower=True)
        self.a = cho_solve(self.c, self.r)
        return self

    def predict(self, Xs):
        Ks = self.k(np.asarray(Xs, float), self.X)
        var = self.sf ** 2 - np.einsum("ij,ji->i", Ks, cho_solve(self.c, Ks.T))
        return self.mean + Ks @ self.a, np.sqrt(np.maximum(var, 1e-12))

    def nll(self):
        return 0.5 * self.r @ self.a + np.log(np.diag(self.c[0])).sum()


def fit_map(X, y, ls0=0.3, sf0=0.7, sn=0.05):
    """Lengths and amplitude by maximum a posteriori with log-normal priors (sd 0.5) around ls0 and sf0."""
    p0, mean = np.log([ls0] * X.shape[1] + [sf0]), float(np.mean(y))

    def f(p):
        return GP(np.exp(p[:-1]), np.exp(p[-1]), sn, mean).fit(X, y).nll() + 0.5 * (((p - p0) / 0.5) ** 2).sum()
    p = minimize(f, p0, method="L-BFGS-B", bounds=[(a - 2, a + 2) for a in p0]).x
    return GP(np.exp(p[:-1]), np.exp(p[-1]), sn, mean).fit(X, y)


# ---- M7 -------------------------------------------------------------------------------------------
def expected_improvement(mu, sd, best):
    z = (best - mu) / sd
    return (best - mu) * norm.cdf(z) + sd * norm.pdf(z)


def bayes_opt(seed, n_init=4):
    """A separate GP on log J and expected improvement for every speed: 4 random points, then 6 chosen ones."""
    rec, rng = Recorder(), np.random.default_rng(seed)
    data = {v: ([], []) for v in TUNE_SPEEDS}
    for i in range(BUDGET // 4):
        for v in TUNE_SPEEDS:
            X, y = data[v]
            if i < n_init:
                u = rng.uniform(size=2)
            else:
                gp, C = fit_map(np.array(X), np.array(y)), rng.uniform(size=(2000, 2))
                u = C[np.argmax(expected_improvement(*gp.predict(C), min(y)))]
            kp, L = (float(a[0]) for a in from_unit(u))
            X.append(u); y.append(log_cost(rec(kp, L, v)["cost"]))
    return {"policy": interp_policy({v: rec.best(v) for v in TUNE_SPEEDS}), "history": rec.h}


# ---- M8 / M9 ---------------------------------------------------------------------------------------
def speed_unit(v):
    return (v - TUNE_SPEEDS[0]) / (TUNE_SPEEDS[-1] - TUNE_SPEEDS[0])


_theta_cache = {}


def theta_mask(U, v):
    """Theta(v) on a grid: stable at 30 Hz with 12 steps of delay (M2). In (kp, T): T is what matters, so test T = L / v."""
    if v not in _theta_cache:
        kps, Ls = from_unit(U)
        _theta_cache[v] = np.array([stability.in_theta(k, l, v) for k, l in zip(kps, Ls)])
    return _theta_cache[v]


def unit_grid(nk=41, nl=41):                       # L in steps of 1 cm: the tracker rounds the lookahead to 1 cm anyway
    a, b = np.meshgrid(np.linspace(0, 1, nk), np.linspace(0, 1, nl), indexing="ij")
    return np.column_stack([a.ravel(), b.ravel()])


BETA = 2.0
LS_THETA, LS_C, SF_J, SF_G, SN_J, SN_G = 0.3, 0.5, 0.7, 3.0, 0.05, 0.2      # g in cm; fixed in advance, never fitted


def safe_models(H, lt=None, ls_theta=LS_THETA):
    """GPs of log J and of g = e_lim - max|e| in cm (prior mean 0: unknown gains are not assumed safe), over
    (log kp, L, speed) and, if lt is given, the evaluation number (M9)."""
    X = np.column_stack([to_unit([h["kp"] for h in H], [h["L"] for h in H]), [speed_unit(h["v"]) for h in H]])
    ls = [ls_theta, ls_theta, LS_C]
    if lt is not None:
        X, ls = np.column_stack([X, [h["n"] for h in H]]), ls + [lt]
    yj = np.array([log_cost(h["cost"]) for h in H])
    yg = np.clip([100 * E_LIM - h["max_e_cm"] for h in H], -6, 6)
    return GP(ls, SF_J, SN_J, yj.mean()).fit(X, yj), GP(ls, SF_G, SN_G, 0.0).fit(X, yg)


def safe_view(H, v, use_theta=True, lt=None, n_now=None, ls_theta=LS_THETA):
    """Predictions and safe set at speed v on the grid."""
    U = unit_grid()
    Xs = np.column_stack([U, np.full(len(U), speed_unit(v))])
    if lt is not None:
        Xs = np.column_stack([Xs, np.full(len(U), n_now)])
    gj, gg = safe_models(H, lt, ls_theta)
    (mj, sj), (mg, sg) = gj.predict(Xs), gg.predict(Xs)
    th = theta_mask(U, v) if use_theta else np.ones(len(U), bool)
    return dict(U=U, mj=mj, sj=sj, mg=mg, sg=sg, theta=th, S=th & (mg - BETA * sg >= 0))


def border(S, theta, nk=41, nl=41):
    """Members of S with a neighbour that is allowed by Theta but not yet known to be safe: they can enlarge S."""
    s, t = S.reshape(nk, nl), theta.reshape(nk, nl)
    unk = np.pad(t & ~s, 1)
    return (s & (unk[:-2, 1:-1] | unk[2:, 1:-1] | unk[1:-1, :-2] | unk[1:-1, 2:])).ravel()


def safe_bo(seed, use_theta=True, lt=None, delay_of=None, ls_theta=LS_THETA, budget=BUDGET,
            model_only=False):
    """Contextual safe BO, inspired by SafeOpt. Speeds are visited in random order, once per round. First round: the safe
    start. Then, inside S(c): the most promising point (lowest mu - beta sigma of log J) or the most uncertain border
    point of S, whichever has the larger relative uncertainty. If S(c) is empty the safe start is repeated."""
    rec, rng = Recorder(), np.random.default_rng(seed)
    while len(rec.h) < budget:
        for v in rng.permutation(TUNE_SPEEDS):
            n = len(rec.h) + 1
            if n > budget:
                break
            delay = DELAY if delay_of is None else delay_of(n)
            kp, L = SAFE_START
            if n > len(TUNE_SPEEDS):
                q = safe_view(rec.h, v, use_theta, lt, n, ls_theta)
                if q["S"].any():
                    idx = np.flatnonzero(q["S"])
                    j = rng.permutation(idx)                       # random tie-breaking
                    i = j[np.argmin(q["mj"][j] - BETA * q["sj"][j])]
                    b = np.flatnonzero(border(q["S"], q["theta"]))
                    if len(b):
                        e = b[np.argmax(q["sg"][b])]
                        if q["sg"][e] / SF_G > q["sj"][i] / SF_J:
                            i = e
                    kp, L = (float(a[0]) for a in from_unit(q["U"][i]))
            rec(kp, L, v, delay)
    return {"policy": safe_policy(rec.h, use_theta, lt, ls_theta, model_only), "history": rec.h}


def safe_policy(H, use_theta=True, lt=None, ls_theta=LS_THETA, model_only=False):
    """Rule fixed in advance. Every speed, tuned or held out: the lowest predicted cost inside S(c). At a tuned speed the
    best gains actually tried within the limit are used instead, unless model_only=True (M9: with drift an old measurement is out of date).
    If S(c) is empty at a held-out speed: the safe start."""
    out = {}
    for v in ALL_SPEEDS:
        if v in TUNE_SPEEDS and not model_only:
            tried = [h for h in H if h["v"] == v and not h["violation"]]
            if tried:
                b = min(tried, key=lambda h: h["cost"])
                out[f"{v:g}"] = [b["kp"], b["L"]]
                continue
        q = safe_view(H, v, use_theta, lt, H[-1]["n"] + 1, ls_theta)
        if q["S"].any():
            kp, L = from_unit(q["U"][np.argmin(np.where(q["S"], q["mj"], np.inf))])
            out[f"{v:g}"] = [float(kp[0]), float(L[0])]
        else:
            out[f"{v:g}"] = list(SAFE_START)
    return out


LT = 15.0                                          # M9: time length in evaluations, fixed in advance


def drift_delay(n, budget=BUDGET):
    """M9: the simulated delay moves from 8 to 12 steps during the experiment."""
    return int(round(8 + 4 * (n - 1) / (budget - 1)))


def drift_run(seed, time_kernel):
    return safe_bo(seed, True, LT if time_kernel else None, drift_delay, model_only=True)
