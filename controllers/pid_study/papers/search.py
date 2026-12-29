"""Reproductions of six papers that tune controllers by trials. Function names follow the paper; the numbers in comments are
the paper's equations and algorithm lines. What was changed to fit this robot is said in every docstring ("Adapted").

A trial is one entry of the table in landscape.py. J = log cost (to minimise), g = 6 cm - largest error (safe when >= 0).
Measurements carry a small noise (3 % on the cost, 0.2 cm on g), so that repeated runs differ, as they would on a robot."""
import numpy as np
from scipy.stats import norm

from controllers.pid_study.optimizers import GP, SF_G, SF_J, expected_improvement, fit_map, speed_unit
from controllers.pid_study.papers.landscape import KP, LL, NK, NL, SAFE_INDEX, U, nearest, table
from controllers.pid_study.study_env import TUNE_SPEEDS

LS, SN_J, SN_G = 0.3, 0.03, 0.2                # kernel length (scaled parameters) and measurement noise, fixed in advance
STEP = np.array([1 / (NK - 1), 1 / (NL - 1)])


def measure(rng, tab, i):
    return tab["J"][i] + rng.normal(0, SN_J), tab["g"][i] + rng.normal(0, SN_G)


def best_safe(tab):
    """True optimum inside the true safe set: only for judging the methods."""
    return float(np.where(tab["g"] >= 0, tab["cost"], np.inf).min())


# ---- 1. Weighted maximum likelihood (Romero et al., ICRA 2023, arXiv 2210.11087) ------------------------------------
def wml_episodes(rng, mu, sd, robot, episodes, N=16, beta=5.0):
    """E step: weights d = exp(beta R) (eq. 8). M step: weighted maximum likelihood of a Gaussian with diagonal covariance (eq. 7)."""
    hist = []
    for _ in range(episodes):
        z = np.clip(rng.normal(mu, sd, (N, len(mu))), 0, 1)
        R, ok = wml_reward(z, robot)
        d = np.exp(beta * (R - R.max()))                             # subtracting the maximum only rescales all the weights
        mu = d @ z / d.sum()
        Z = d.sum() - (d ** 2).sum() / d.sum()                       # unbiased weighted variance
        sd = np.sqrt(d @ (z - mu) ** 2 / max(Z, 1e-3)) if Z > 1e-3 else sd
        hist.append((R.mean(), R.max(), ok.mean()))
    return mu, sd, hist


def wml_reward(z, robot):
    """R = - mean cost over the four speeds; a crash gives a large penalty (cost 20), like the paper's gate crash."""
    c, ok = [], []
    for k, v in enumerate(TUNE_SPEEDS):
        t, i = table(f"{robot} {v:g}"), nearest(z[:, 2 * k:2 * k + 2])
        c.append(np.minimum(t["cost"][i], 20.0)); ok.append(t["g"][i] >= 0)
    return -np.mean(c, axis=0), np.all(ok, axis=0)


def wml(seed, episodes=30):
    """Adapted: the 8 parameters are (kp, L) at four speeds (the paper has gains per race gate: 18 and 30 parameters); simple
    simulator = the robot without delay, detailed simulator = the calibrated robot. As in the paper: 16 samples per episode,
    30 + 30 episodes, the variance is reset at the switch, the final policy is judged on 100 samples."""
    rng = np.random.default_rng(seed)
    mu0, sd0 = rng.uniform(0, 1, 8), np.full(8, 0.3)
    out = {}
    m1, s1, h1 = wml_episodes(rng, mu0, sd0, "ideal", episodes)
    m2, s2, h2 = wml_episodes(rng, m1, sd0, "nominal", episodes)
    m3, s3, h3 = wml_episodes(rng, mu0, sd0, "nominal", episodes)
    X = rng.uniform(0, 1, (16 * episodes, 8))
    Rr, okr = wml_reward(X, "nominal")
    for name, m, s, h in (("WML, two simulators", m2, s2, h1 + h2), ("WML, detailed simulator only", m3, s3, h3),
                          ("WML, simple simulator only", m1, s1, h1)):
        R, ok = wml_reward(np.clip(rng.normal(m, s, (100, 8)), 0, 1), "nominal")
        out[name] = dict(cost=float(-R.mean()), sd=float(R.std()), within_limit=float(ok.mean()), curve=[-a[0] for a in h])
    top = np.argsort(-Rr)[:100]
    out["Random, best 100 samples"] = dict(cost=float(-Rr[top].mean()), sd=float(Rr[top].std()), within_limit=float(okr[top].mean()), curve=[])
    out["Random, best sample"] = dict(cost=float(-Rr[top[0]]), sd=0.0, within_limit=float(okr[top[0]]), curve=[])
    return [{"seed": seed, "method": k, **v} for k, v in out.items()]


# ---- 2. GoOSE for adaptive control (Koenig et al., ICRA 2021, arXiv 2101.07825) -------------------------------------
BETA_GOOSE = 3.0                               # "a constant value of 3 is sufficient to achieve safety"
RHO = np.sqrt(-2 * np.log(0.95))               # Alg. 1 line 2: grid distance at which the kernel has dropped to 0.95 (in kernel lengths)


def _posterior(D, t, ls_t=0.5):
    """Posteriors of cost and constraint at task t on the grid; product kernel over parameters and task."""
    X = np.array([[*U[i], s] for i, s, _, _ in D])
    Xs = np.column_stack([U, np.full(len(U), t)])
    J, g = np.array([d[2] for d in D]), np.array([d[3] for d in D])
    return (*GP([LS, LS, ls_t], SF_J, SN_J, 0.0).fit(X, J).predict(Xs), *GP([LS, LS, ls_t], SF_G, SN_G, 0.0).fit(X, g).predict(Xs))


class GooseSets:
    """Safe set S, its border L and the uncertain border W of Alg. 1 lines 3 to 5, plus the optimistic expansion operator."""

    def __init__(self, D, t, bounds, eps=0.3):
        mj, sj, mg, sg = _posterior(D, t)
        b = bounds.setdefault(t, dict(lf=np.full(len(U), -np.inf), lo=np.full(len(U), -np.inf), hi=np.full(len(U), np.inf)))
        b["lf"] = np.maximum(b["lf"], mj - BETA_GOOSE * sj)          # bounds may only tighten
        b["lo"], b["hi"] = np.maximum(b["lo"], mg - BETA_GOOSE * sg), np.minimum(b["hi"], mg + BETA_GOOSE * sg)
        self.lf, self.lo, self.hi, self.eps = b["lf"], b["lo"], b["hi"], eps
        self.S = self.lo >= 0
        self.S[SAFE_INDEX] = True                                    # the safe seed holds for every task (Section V)
        s = self.S.reshape(NK, NL)
        near, r = np.zeros_like(s), [int(RHO * LS / q) for q in STEP]
        for a in range(-r[0], r[0] + 1):
            for c in range(-r[1], r[1] + 1):
                if np.hypot(a * STEP[0], c * STEP[1]) <= RHO * LS:
                    m = np.zeros_like(s)
                    A, C = slice(max(a, 0), NK + min(a, 0)), slice(max(c, 0), NL + min(c, 0))
                    m[A, C] = ~s[slice(max(-a, 0), NK + min(-a, 0)), slice(max(-c, 0), NL + min(-c, 0))]
                    near |= m
        self.W = np.flatnonzero((s & near).ravel() & (self.hi - self.lo >= eps))
        G = np.gradient(mg.reshape(NK, NL), *STEP)
        self.slope = np.hypot(G[0], G[1]).ravel()                    # mean gradient of the constraint: a local Lipschitz constant

    def expand(self, z):
        """g_eps(x, z) for all x in W: would the most optimistic observation at x prove that z is safe?"""
        d = np.hypot(*(U[self.W] - U[z]).T)
        return self.W[self.hi[self.W] - self.slope[self.W] * d - self.eps >= 0]

    def optimistic(self):
        """For every grid point: in S, or reachable by the operator above."""
        if len(self.W) == 0:
            return self.S.copy()
        d = np.sqrt(((U[self.W][:, None] - U[None]) ** 2).sum(-1))
        return self.S | (self.hi[self.W, None] - self.slope[self.W, None] * d - self.eps >= 0).any(0)


def goose_pso(rng, q, banned, m=30, steps=30):
    """Alg. 2: particle swarm on the lower bound of the cost; a particle only counts inside the optimistic safe set."""
    ok = q.optimistic() & ~banned
    p = U[rng.choice(np.flatnonzero(q.S), m)].copy()
    vel = rng.choice([-1, 1], (m, 2)) * RHO * LS
    z, zi = np.full(m, np.inf), np.full(m, SAFE_INDEX)
    for j in range(steps):
        i = nearest(p)
        better = ok[i] & (q.lf[i] < z)
        z[better], zi[better] = q.lf[i][better], i[better]
        r1, r2 = rng.uniform(0, 2, (2, m, 1))
        vel = (0.9 - 0.6 * j / steps) * vel + r1 * (U[zi] - p) + r2 * (U[zi[z.argmin()]] - p)
        p = np.clip(p + vel, 0, 1)
    return int(zi[z.argmin()]) if np.isfinite(z.min()) else SAFE_INDEX


def adaptive(seed, method, schedule=(0.15, 0.25, 0.15), phase=60, tol=0.03):
    """Adapted: task = the reference speed, known exactly (the paper estimates a load from data), switched every `phase` trials;
    parameters (kp, L); one constraint, the 6 cm limit. Line 7, stopping: no trial is spent when the lower bound of the best
    candidate is within tol of the best cost seen for this task. method: "GoOSE", or "CBO" = expected improvement x probability
    of being safe, which looks for a good point but does not refuse risky trials (the paper's baseline)."""
    rng = np.random.default_rng(seed)
    D = [(SAFE_INDEX, speed_unit(v), *measure(rng, table(f"nominal {v:g}"), SAFE_INDEX)) for v in sorted(set(schedule))]
    rows, bounds, n = [], {}, 0

    def run_trial(i, v, ph, kind):
        J, g = measure(rng, table(f"nominal {v:g}"), i)
        D.append((i, speed_unit(v), J, g))
        T = table(f"nominal {v:g}")
        rows.append(dict(seed=seed, method=method, n=n, phase=ph, v=v, i=int(i), cost=T["cost"][i], g=T["g"][i], kind=kind))
    for ph, v in enumerate(schedule):
        t, end = speed_unit(v), phase * (ph + 1)
        banned = np.zeros(len(U), bool)
        target = None
        while n < end:
            own = [d for d in D if d[1] == t]
            if method == "CBO":
                mj, sj, mg, sg = _posterior(D, t)
                feas = [d[2] for d in own if d[3] >= 0]
                a = expected_improvement(mj, sj, min(feas) if feas else 3.0) * norm.cdf(mg / sg)
                n += 1; run_trial(int(a.argmax()), v, ph, "trial")
                continue
            q = GooseSets(D, t, bounds)
            if target is None:
                target = goose_pso(rng, q, banned)
            best = min(own, key=lambda d: d[2] if d[3] >= 0 else np.inf)
            if best[2] - q.lf[target] <= tol:                        # line 14: keep the best controller, nothing left to learn
                n += 1; run_trial(best[0], v, ph, "keep"); target = None
            elif q.S[target]:                                        # line 8
                n += 1; run_trial(target, v, ph, "trial"); target = None
            else:                                                    # lines 10, 11: test the closest expander
                w = q.expand(target)
                if len(w):
                    n += 1; run_trial(int(w[np.hypot(*(U[w] - U[target]).T).argmin()]), v, ph, "expand")
                else:
                    banned[target] = True; target = None             # cannot be shown safe: ask the swarm again
                    if banned.sum() > 300:
                        n += 1; run_trial(best[0], v, ph, "keep")
    return rows


# ---- 3. Simulation first, then a few trials on the robot (Yang et al., ICRA 2022, "BO meets HZD") -------------------
def _ei_step(rng, X, y, C, mask=None, feas=None):
    gp = fit_map(np.array(X), np.array(y), sn=SN_J)
    a = expected_improvement(*gp.predict(C), min(y))
    if feas is not None:
        a = np.where(feas, a, -np.inf)
    if mask is not None:
        a = np.where(mask, a, -np.inf)
    return None if not np.isfinite(a.max()) else int(a.argmax())


def cassie(seed, i1=100, i2=25, i3=10, tol=0.05, box=0.25):
    """Stage 1: BO in simulation from random gains for the nominal speed 0.15 m/s (I1 = 100 trials). Stage 2: the other speeds, started
    from that result (I2 = 25 each). Stage 3: only CORRECTIONS to these gains are learned on the "real" robot (I3 = 10 per speed),
    inside a safe set found in simulation and with Pr(g >= 0) >= 1 - tol. The gains are scheduled over the speed by a table.
    Adapted: "real" is NOT the robot but a second simulated one, with a delay of 14 steps and pose noise, which is what the recorded
    runs of the real robot suggest. The paper's command offset has no counterpart here. Safe set: the convex hull of the gains
    that stay within 6 cm in simulation (the paper: a polyhedron with vertices picked by hand)."""
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(seed)
    ksim, rows = {}, []
    order = [0.15] + [v for v in TUNE_SPEEDS if v != 0.15]
    for v in order:
        T, X, y, I = table(f"nominal {v:g}"), [], [], []
        start = list(rng.integers(len(U), size=4)) if v == 0.15 else [ksim[0.15]]
        for n in range(i1 if v == 0.15 else i2):
            i = start[n] if n < len(start) else _ei_step(rng, X, y, U)
            X.append(U[i]); y.append(measure(rng, T, i)[0]); I.append(int(i))
        ksim[v] = I[int(np.argmin(y))]
    for v in TUNE_SPEEDS:
        Ts, Tr = table(f"nominal {v:g}"), table(f"slow {v:g}")
        H = ConvexHull(U[Ts["g"] >= 0]).equations                    # eq. 4: inside every face of the polyhedron
        hull = (U @ H[:, :2].T + H[:, 2] <= 1e-9).all(1) & (np.abs(U - U[ksim[v]]) <= box).all(1)
        rows.append(dict(seed=seed, v=v, method="simulation only", trials=0, cost=Tr["cost"][ksim[v]], violations=int(Tr["g"][ksim[v]] < 0)))
        for method in ("simulation, then corrections", "real trials only"):
            I = [ksim[v]] if method.startswith("sim") else list(rng.integers(len(U), size=3))
            y, g = map(list, zip(*[measure(rng, Tr, i) for i in I]))
            while len(I) < i3:
                feas = None
                if method.startswith("sim"):
                    # the simulator's constraint is the prior mean of the constraint model
                    r = GP([LS, LS], SF_G, SN_G).fit(U[I], np.array(g) - Ts["g"][I]).predict(U)
                    feas = hull & (norm.cdf((Ts["g"] + r[0]) / r[1]) >= 1 - tol)
                i = _ei_step(rng, U[I], y, U, feas=feas)
                i = I[int(np.argmin(y))] if i is None else i
                a = measure(rng, Tr, i); I.append(i); y.append(a[0]); g.append(a[1])
            ok = [k for k in range(len(I)) if g[k] >= 0] or list(range(len(I)))
            b = I[min(ok, key=lambda k: y[k])]
            rows.append(dict(seed=seed, v=v, method=method, trials=len(I), cost=Tr["cost"][b], violations=int((Tr["g"][I] < 0).sum())))
    return rows


# ---- 4. Contextual tuning (Froehlich et al., IROS 2022, arXiv 2110.02710) -------------------------------------------
CONTEXTS = [(8, 1.0), (14, 1.0), (8, 0.7), (14, 0.7)]


def infer_context(i, d, gain, rng, sn=0.05):
    """Bayesian linear regression of the prediction error of a nominal model on "Taylor features" (eqs. 7 and 8): the derivatives of the
    model with respect to its uncertain parameters. Nominal model: the robot turns at the rate commanded 10 steps ago. Uncertain:
    its gain (feature w_cmd) and its delay (feature - change of w_cmd per step). The two weights are the context."""
    from controllers.pid_study.papers.landscape import trial
    _, logs = trial(float(KP[i]), float(LL[i]), 0.20, delay=d, gain=gain, keep=True)
    F, e = [], []
    for log in logs:
        c, w = log["w_cmd"] / gain, log["w"] + rng.normal(0, 0.02, len(log["w"]))
        k = np.arange(20, len(c))
        # log row k holds the turn rate after step k, i.e. the command given at row k - delay
        F.append(np.column_stack([c[k - 10], -(c[k - 9] - c[k - 11]) / 2])); e.append(w[k] - c[k - 10])
    F, e = np.vstack(F), np.concatenate(e)
    return np.linalg.solve(F.T @ F / sn ** 2 + np.diag([1.0, 0.05]), F.T @ e / sn ** 2)


def contextual_bo(seed, method, per_context=25, beta=2.0):
    """Alg. 1: the context is inferred from the last telemetry, then the confidence bound (beta = 2, as in the paper) is optimised over the
    gains only. method: "contextual"; "one BO, context ignored"; "restart per context" (the paper's other options).
    Adapted: contexts = delay 8 or 14 steps x turn gain 1.0 or 0.7, at 0.20 m/s; the residual model has two features."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(4)
    X, y, C, rows = [], [], [], []
    ctx = np.zeros(2)
    scale = np.array([0.3, 4.0])                                     # size of the parameter changes: gain 0.3, delay 4 steps
    for ph, c in enumerate(order):
        d, gain = CONTEXTS[c]
        T, best, last = table(f"context d{d} g{gain:g}"), np.inf, 0
        if method == "restart per context":
            X, y, C = [], [], []
        for n in range(per_context):
            if n == 0 and X:                                         # extra lap with the old gains, to recognise the new context
                i = last_i
            elif len(X) < 3:
                i = int(rng.integers(len(U)))                        # space-filling start
            else:
                Xa, Us = np.array(X), U
                ls = [LS, LS]
                if method == "contextual":
                    Xa, Us, ls = np.column_stack([Xa, np.array(C)]), np.column_stack([U, np.tile(ctx / scale, (len(U), 1))]), [LS, LS, 1.0, 1.0]
                Y = np.array(y)
                mu, sd = GP(ls, SF_J, 0.05, Y.mean()).fit(Xa, Y).predict(Us)
                i = int((mu - beta * sd).argmin())
            J = measure(rng, T, i)[0]
            if method == "contextual":
                ctx = infer_context(i, d, gain, rng)
            X.append(U[i]); y.append(J); C.append(ctx / scale); last_i = i
            best = min(best, T["cost"][i])
            rows.append(dict(seed=seed, method=method, phase=ph, n=n + 1, d=d, gain=gain, ratio=T["cost"][i] / T["cost"].min(),
                             best_ratio=best / T["cost"].min(), c1=ctx[0], c2=ctx[1]))
    return rows


# ---- 5. Information-theoretic safe exploration (Bottero et al., NeurIPS 2022, arXiv 2212.04914) ----------------------
C1 = 1 / (np.pi * np.log(2))
C2 = 2 * C1 - 1


def ise_information(mz, sz2, sx2, rho2, sn2):
    """Eqs. 4 and 5: information gained about "is z safe?" by one measurement at x. Rows x, columns z."""
    H = np.log(2) * np.exp(-C1 * mz ** 2 / sz2)
    a, b = sn2 + sx2 * (1 - rho2), sn2 + sx2 * (1 + C2 * rho2)
    return H - np.log(2) * np.sqrt(a / b) * np.exp(-C1 * mz ** 2 / sz2 * (sn2 + sx2) / b)


def explore(seed, X, f, i0, method, steps, ls, sf, sn, beta=2.0, truth=None, near=None):
    """Alg. 1 on a finite set X with constraint values f. method "ISE", or one of the paper's baselines, which all measure the most uncertain
    "expander" in S: "expanders" = the heuristic of Berkenkamp et al. (an optimistic value at x would enlarge S), "StageOpt L=.." = the
    Lipschitz constant L and the kernel metric say that x could prove a new point safe (L = 0: simply the most uncertain x in S).
    near: only look at points this close to the box around the trials so far (saves time when X is much larger than the kernel length)."""
    rng = np.random.default_rng(seed)
    gp = GP(np.broadcast_to(ls, X.shape[1]), sf, sn)
    I, y, rows = [i0], [f[i0] + rng.normal(0, sn)], []
    truth = f >= 0 if truth is None else truth
    Xall, fall, tall = X, f, truth
    for n in range(1, steps + 1):
        if near is not None:                                         # I, i0 stay indices of the full set
            keep = np.flatnonzero(((Xall >= Xall[I].min(0) - near) & (Xall <= Xall[I].max(0) + near)).all(1))
            X, f, truth = Xall[keep], fall[keep], tall[keep]
        A = np.linalg.solve(np.linalg.cholesky(gp.k(Xall[I], Xall[I]) + (sn ** 2 + 1e-8) * np.eye(len(I))), np.column_stack([gp.k(Xall[I], X), y]))
        A, b = A[:, :-1], A[:, -1]
        mu, var = A.T @ b, np.maximum(sf ** 2 - (A ** 2).sum(0), 1e-10)
        S = mu - beta * np.sqrt(var) >= 0
        S[i0 if near is None else np.searchsorted(keep, i0)] = True
        rows.append(dict(seed=seed, method=method, n=n, found=float((S & truth).sum() / tall.sum()), wrong=float((S & (f < 0)).sum() / S.sum())))
        s = np.flatnonzero(S)
        prior = gp.k(X[s], X)
        cov = prior - A[:, s].T @ A
        if method == "ISE":
            rho2 = np.minimum(cov ** 2 / (var[s, None] * var[None]), 1.0)
            i = s[ise_information(mu[None], var[None], var[s, None], rho2, sn ** 2).max(1).argmax()]
        elif method == "expanders":
            out = np.flatnonzero(~S)
            gain = cov[:, out] / (var[s, None] + sn ** 2)
            up = mu[None, out] + gain * (beta * np.sqrt(var[s, None]))
            low = up - beta * np.sqrt(np.maximum(var[None, out] - cov[:, out] * gain, 1e-12))
            e = (low >= 0).any(1) if len(out) else np.zeros(len(s), bool)
            c = s[e] if e.any() else s
            i = c[var[c].argmax()]
        else:
            out = np.flatnonzero(~S)
            d = np.sqrt(np.maximum(2 * sf ** 2 - 2 * prior[:, out], 0))
            e = (mu[s, None] + beta * np.sqrt(var[s, None]) - float(method.split("=")[1]) * d >= 0).any(1) if len(out) else np.zeros(len(s), bool)
            c = s[e] if e.any() else s
            i = c[var[c].argmax()]
        i = int(i if near is None else keep[i])
        I.append(i); y.append(fall[i] + rng.normal(0, sn))
        rows[-1]["violation"] = bool(fall[i] < 0)
    return rows


def ise_robot(seed, v, method, steps=60):
    T = table(f"nominal {v:g}")
    return [dict(v=v, **r) for r in explore(seed, U, T["g"], SAFE_INDEX, method, steps, LS, SF_G, SN_G)]


def ise_gp_samples(seed, method, steps=60, n=36):
    """The paper's own test (Fig. 9: a random function with kernel length 1.6 on [-2.5, 2.5]^2, output scale 150, noise 0.05), fewer points."""
    rng = np.random.default_rng(1000 + seed)
    a = np.linspace(-2.5, 2.5, n)
    X = np.array([(p, q) for p in a for q in a])
    i0 = int(np.hypot(*X.T).argmin())
    L = np.linalg.cholesky(GP([1.6, 1.6], np.sqrt(150), 0).k(X, X) + 1e-6 * np.eye(len(X)))
    while True:
        f = L @ rng.normal(size=len(X))
        if f[i0] > 2:                                                # the start has to be safe
            break
    reach, todo = np.zeros(len(X), bool), [i0]                       # truth: the safe region connected to the start
    while todo:
        i = todo.pop()
        if not reach[i] and f[i] >= 0:
            reach[i] = True
            r, c = divmod(i, n)
            todo += [p * n + q for p, q in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if 0 <= p < n and 0 <= q < n]
    return explore(seed, X, f, i0, method, steps, 1.6, np.sqrt(150), np.sqrt(0.05), truth=reach)


def ise_fig3a(seed, method, steps=60):
    """Fig. 3a with the paper's settings: kernel length 0.1, scale 150, noise variance 0.05, start at the origin. Only the part of the
    domain that 60 trials can reach is computed (+-0.8 in steps of 0.02; the paper: 100 trials, +-2.5 in steps of 0.007). found = share of the full domain."""
    rng = np.random.default_rng(2000 + seed)
    a = np.linspace(-0.8, 0.8, 81)
    X = np.array([(p, q) for p in a for q in a])
    L = np.linalg.cholesky(np.exp(-0.5 * ((a[:, None] - a[None]) / 0.1) ** 2) + 1e-8 * np.eye(81))
    i0 = int(np.hypot(*X.T).argmin())
    f = [0.0]
    while f[i0 if len(f) > 1 else 0] <= 2:
        f = np.sqrt(150) * (L @ rng.normal(size=(81, 81)) @ L.T).ravel()
    return [{**r, "found": r["found"] * float((f >= 0).sum()) * 0.02 ** 2 / 25} for r in explore(seed, X, f, i0, method, steps, 0.1, np.sqrt(150), np.sqrt(0.05), near=0.35)]


def ise_fig3b(seed, method, steps=60):
    """Fig. 3b: f(x) = exp(-x) + 0.05, safe everywhere but ever closer to the limit. The paper does not give the domain; -3 to 7 is my choice."""
    X = np.linspace(-3, 7, 500)[:, None]
    return explore(seed, X, np.exp(-X[:, 0]) + 0.05, int(np.abs(X[:, 0]).argmin()), method, steps, 1.2, 10.0, np.sqrt(0.05))


# ---- 6. TVSafeOpt (Li et al., NeurIPS 2024) --------------------------------------------------------------------------
def drift_truth(steps):
    """J and g at every time step while the delay goes from 8 to 14 steps at 0.20 m/s (linear between whole steps of delay)."""
    T = [table(f"drift {d}") for d in range(8, 15)]
    s = np.linspace(0, 6, steps)
    k = np.minimum(s.astype(int), 5)
    mix = lambda n: np.array([(1 - (a - b)) * T[b][n] + (a - b) * T[b + 1][n] for a, b in zip(s, k)])
    return mix("J"), mix("g")


def tvsafeopt(seed, method, steps=60, beta=2.0, lt=15.0):
    """Alg. 1 with the practical safe set and expanders of Appendix A.1. method "SafeOpt": no time in the kernel, bounds and safe set only grow.
    "TVSafeOpt": time kernel; old bounds are widened by L(t), the largest possible change of the function per step, before they are
    combined with the new ones; the safe set may shrink. L(t) has to be known in advance: here it is read off the true drift."""
    rng = np.random.default_rng(seed)
    J, g = drift_truth(steps)
    tv = method == "TVSafeOpt"
    lip = [np.abs(np.diff(a, axis=0)).max(1) for a in (J, g)]
    lo, hi = [np.full(len(U), -np.inf) for _ in "Jg"], [np.full(len(U), np.inf) for _ in "Jg"]
    start = SAFE_INDEX
    I, ts, yJ, yg = [start], [0], [J[0, start] + rng.normal(0, SN_J)], [g[0, start] + rng.normal(0, SN_G)]
    S_old, rows = np.zeros(len(U), bool), []
    S_old[start] = True
    for t in range(1, steps):
        X = np.column_stack([U[I], ts]) if tv else U[I]
        Xs = np.column_stack([U, np.full(len(U), t)]) if tv else U
        ls = [LS, LS, lt] if tv else [LS, LS]
        gps = GP(ls, SF_J, SN_J).fit(X, np.array(yJ)), GP(ls, SF_G, SN_G).fit(X, np.array(yg))
        for k, gp in enumerate(gps):                                 # eqs. 3 and 4
            m, s = gp.predict(Xs)
            if tv:
                lo[k], hi[k] = lo[k] - lip[k][t - 1], hi[k] + lip[k][t - 1]
            a, b = np.maximum(lo[k], m - beta * s), np.minimum(hi[k], m + beta * s)
            bad = a > b                                              # contradicting bounds: keep the new ones
            lo[k], hi[k] = np.where(bad, m - beta * s, a), np.where(bad, m + beta * s, b)
        S = lo[1] >= 0                                               # eq. 18
        if not tv:
            S |= S_old
        true = g[t] >= 0
        row = dict(seed=seed, method=method, t=t, size=int(S.sum()), unsafe_in_set=float((S & ~true).sum() / max(S.sum(), 1)),
                   coverage=float((S & true).sum() / true.sum()))
        if not S.any():                                              # line 12: the algorithm stops
            rows.append({**row, "stopped": True}); break
        s = np.flatnonzero(S)
        M = s[lo[0][s] <= hi[0][s].min()]                            # possible minimisers, eq. 7 (for a cost instead of a reward)
        ex, out = [], np.flatnonzero(~S)
        gp = gps[1]                                                  # expanders: would the upper bound at x make a new point safe?
        if len(out):
            V = np.linalg.solve(np.tril(gp.c[0]), gp.k(gp.X, Xs))
            c = gp.k(Xs[s], Xs[out]) - V[:, s].T @ V[:, out]
            vs, vo = np.maximum(gp.sf ** 2 - (V[:, s] ** 2).sum(0), 1e-10), np.maximum(gp.sf ** 2 - (V[:, out] ** 2).sum(0), 1e-10)
            mu = V.T @ np.linalg.solve(np.tril(gp.c[0]), gp.r)
            K = c / (vs[:, None] + SN_G ** 2)
            low = mu[None, out] + K * (hi[1][s] - mu[s])[:, None] - beta * np.sqrt(np.maximum(vo[None] - c * K, 1e-12))
            ex = s[(low >= 0).any(1)]
        c = np.union1d(M, ex).astype(int)
        w = np.maximum((hi[0][c] - lo[0][c]) / SF_J, (hi[1][c] - lo[1][c]) / SF_G)      # eq. 10; both widths in units of their prior
        i = int(c[w.argmax()])
        I.append(i); ts.append(t); yJ.append(J[t, i] + rng.normal(0, SN_J)); yg.append(g[t, i] + rng.normal(0, SN_G))
        S_old = S
        rec = int(s[hi[0][s].argmin()])                              # eq. 11: the recommended controller
        best = np.where(true, J[t], np.inf).min()
        rows.append({**row, "stopped": False, "violation": bool(g[t, i] < 0), "regret": float(np.exp(J[t, i]) - np.exp(best)),
                     "rec_cost": float(np.exp(J[t, rec])), "rec_unsafe": bool(g[t, rec] < 0), "best_cost": float(np.exp(best))})
    return rows
