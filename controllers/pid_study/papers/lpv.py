"""Reproduction of the stability theorems collected in "Toward switching/interpolating LPV control: A review" (Atoui et al., Annual Reviews in Control 2022):
Theorem 1 (one constant Lyapunov matrix), Theorem 2 (a matrix P(rho) that depends on the scheduling parameter, whose rate is bounded) and Theorem 4
(switching between controllers with an average dwell time). Scheduling parameter rho = the speed v.
Adapted: discrete time, with the 10 steps of delay in the state. Here the state is the lateral error e itself (in units of 0.15 m) and not e / v: then the
speed enters the matrix linearly, and a changing speed adds no other term. The question for this robot: over which speed range is a gain set, or a table of gains, proved stable while the speed CHANGES?"""
import warnings

import numpy as np

from controllers.pid_study.stability import DT, delayed_matrix, spectral_radius

RATE = 0.2                                                               # |v'/v| <= 0.2 per second, as in the slowing trackers


def A_of(kp, L, v, d):
    """x = [e / 0.15 m, psi, last d commands]: e+ = e + DT v psi, u = -kp (psi + e / L). Same eigenvalues as stability.delayed_matrix."""
    A = delayed_matrix(kp, L / v, d)
    A[0, 1], A[2, 0] = DT * v / 0.15, -kp * 0.15 / L
    return A


def _solve(n, m, conditions, margin=1e-4):
    """Find P_1..P_m with I <= P_i and the given conditions, a list of (A, i, j, c): A' P_j A <= c P_i."""
    import cvxpy as cp
    from scipy.linalg import solve_discrete_lyapunov
    # Coordinates in which the Lyapunov matrix of the middle condition is the identity: the solver then works with numbers of similar size
    Am = conditions[len(conditions) // 2][0]
    rho = np.abs(np.linalg.eigvals(Am)).max()
    S = np.linalg.cholesky(solve_discrete_lyapunov((Am * 0.5 * (1 + 1 / rho)).T, np.eye(n))).T
    Si = np.linalg.inv(S)
    conditions = [(S @ A @ Si, w, c) for A, w, c in conditions]
    P = [cp.Variable((n, n), symmetric=True) for _ in range(m)]
    t = cp.Variable()                                                    # size of the largest P, relative to the smallest eigenvalue 1
    cons = [p >> np.eye(n) for p in P] + [p << t * np.eye(n) for p in P]
    for A, w, c in conditions:
        M = sum(a * P[j] for j, a in w[1])
        N = sum(a * P[j] for j, a in w[0])
        E = A.T @ M @ A - (c - margin) * N                               # a margin, so that the check below passes, also between grid points
        cons.append((E + E.T) / 2 << 0)
    prob = cp.Problem(cp.Minimize(t), cons)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                               # "may be inaccurate": every answer is checked below anyway
            prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        return None
    return None if prob.status not in ("optimal", "optimal_inaccurate") or any(p.value is None for p in P) else [S.T @ (p.value + p.value.T) @ S / 2 for p in P]


def _neg(A, N, M, c=1.0):
    """Checked with numpy, independent of the solver: is A' M A - c N negative definite (relative to N)?"""
    L = np.linalg.cholesky(N)
    X = np.linalg.solve(L, A.T @ M @ A)
    return np.linalg.eigvalsh(np.linalg.solve(L, X.T)).max() < c


def theorem1(kp, L, v0, v1, d=10):
    """One P for all speeds in [v0, v1], however fast the speed changes. The matrix is affine in v: its two ends are enough."""
    As = [A_of(kp, L, v, d) for v in (v0, v1)]
    if max(np.abs(np.linalg.eigvals(A)).max() for A in As) >= 1:
        return False
    P = _solve(d + 2, 1, [(A, ([(0, 1.0)], [(0, 1.0)]), 1.0) for A in As])
    return P is not None and all(_neg(A, P[0], P[0]) for A in As)


def theorem2(kp, L, v0, v1, d=10, n=4):
    """P(v) linear between n grid speeds; the speed moves by at most RATE * v * DT per step. kp and L may be functions of v (interpolated gains).
    Checked afterwards on a grid 20 times finer."""
    kpf, Lf = (f if callable(f) else (lambda v, c=f: c) for f in (kp, L))
    g = np.linspace(v0, v1, n)

    def weights(v):
        i = min(int(np.searchsorted(g, v, side="right")) - 1, n - 2); i = max(i, 0)
        a = float(np.clip((v - g[i]) / (g[i + 1] - g[i]), 0, 1))
        return [(i, 1 - a), (i + 1, a)]

    def cond(v):
        return [(A_of(kpf(v), Lf(v), v, d), (weights(v), weights(np.clip(v * (1 + r * DT), v0, v1)))) for r in (-RATE, 0.0, RATE)]
    if not callable(kp) and not callable(L) and theorem1(kp, L, v0, v1, d):
        return True                                                       # a constant P is a special case of P(v)
    fine = np.linspace(v0, v1, 20 * (n - 1) + 1)
    if max(spectral_radius(kpf(v), Lf(v) / v, d) for v in fine) >= 1:
        return False
    mix = lambda P, w: sum(a * P[j] for j, a in w)
    conds = [(A, w, 1.0) for v in np.linspace(v0, v1, 2 * n - 1) for A, w in cond(v)[::2]]
    for margin in (1e-2, 3e-3, 1e-4):
        P = _solve(d + 2, n, conds, margin)
        if P is not None and all(_neg(A, mix(P, w[0]), mix(P, w[1])) for v in fine for A, w in cond(v)):
            return True
    return False


def theorem4(table, d=10, lam=None):
    """Gains switched at fixed speeds. table: list of (v_low, v_high, kp, L). Every range i gets its own P_i with A' P_i A <= (1 - lam) P_i;
    mu = largest ratio between two neighbouring P. Stable if switches are on average more than ln(mu) / -ln(1 - lam) steps apart."""
    corners = [[A_of(kp, L, v, d) for v in (a, b)] for a, b, kp, L in table]
    slowest = max(np.abs(np.linalg.eigvals(A)).max() for c in corners for A in c)
    if slowest >= 1:
        return None
    best = None
    for frac in (0.2, 0.4, 0.6, 0.8) if lam is None else (lam,):
        c = 1 - frac * (1 - slowest ** 2)
        Ps = []
        for As in corners:
            P = _solve(d + 2, 1, [(A, ([(0, 1.0)], [(0, 1.0)]), c) for A in As])
            if P is None or not all(_neg(A, P[0], P[0], c + 1e-9) for A in As):
                break
            Ps.append(P[0])
        if len(Ps) < len(table):
            continue
        # each P_i may be scaled freely: with two neighbours the ratio is made symmetric
        mu = 1.0
        for P, Q in zip(Ps[:-1], Ps[1:]):
            e = np.linalg.eigvals(np.linalg.solve(P, Q)).real
            mu = max(mu, float(np.sqrt(e.max() / e.min())))
        dwell = np.log(mu ** 2) / -np.log(c) * DT
        if best is None or dwell < best["dwell_s"]:
            best = dict(dwell_s=float(dwell), mu=mu ** 2, decay_per_step=float(c))
    return best


def largest_speed(fn, v0=0.05, hi=0.6, tol=0.004):
    """Bisection: the largest top speed for which fn(v0, v) is proved."""
    lo = v0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fn(v0, mid) else (lo, mid)
    return lo


def lti_limit(kp, L, d):
    v = np.linspace(0.05, 0.6, 1101)
    ok = np.array([spectral_radius(kp, L / x, d) < 1 for x in v])
    return float(v[ok].max()) if ok.all() else float(v[max(int(np.argmin(ok)) - 1, 0)])


def limit_task(a):
    name, kp, L, d, kind = a
    f = {"frozen speed (no proof for changes)": lambda: lti_limit(kp, L, d), "Theorem 1: one P": lambda: largest_speed(lambda x, y: theorem1(kp, L, x, y, d)),
         "Theorem 2: P(v), bounded rate": lambda: largest_speed(lambda x, y: theorem2(kp, L, x, y, d))}[kind]
    return dict(gains=name, delay=d, test=kind, top_speed=f())


KINDS = ("frozen speed (no proof for changes)", "Theorem 1: one P", "Theorem 2: P(v), bounded rate")
GAINS = {"current gains (2.125, 0.15 m)": (2.125, 0.15), "grid best at 0.25 m/s, used at all speeds": None}
