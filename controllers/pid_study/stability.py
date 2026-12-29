"""M2: delay margin and stable set. M5: Lyapunov certificate (LMI), its independent check and its validation."""
import numpy as np

DT = 1 / 30


# ---- M2 -------------------------------------------------------------------------------------------
def delay_margin(kp, L, v):
    """Largest delay in s (continuous model): tau_max = atan(wc L / v) / wc."""
    wc = np.sqrt((kp ** 2 + np.sqrt(kp ** 4 + 4 * kp ** 2 * (v / L) ** 2)) / 2)
    return np.arctan(wc * L / v) / wc


def delayed_matrix(kp, T, d):
    """x = [z, psi, u(k-1) ... u(k-d)], z = e / v, u(k) = -kp (psi + z / T) applied d steps later."""
    A = np.zeros((2 + d, 2 + d))
    A[0, 0], A[0, 1], A[1, 1] = 1, DT, 1
    if d == 0:
        A[1] += DT * np.array([-kp / T, -kp])
        return A
    A[1, 1 + d] = DT
    A[2, 0], A[2, 1] = -kp / T, -kp
    for i in range(3, 2 + d):
        A[i, i - 1] = 1
    return A


def spectral_radius(kp, T, d):
    return float(np.abs(np.linalg.eigvals(delayed_matrix(kp, T, d))).max())


def max_delay_steps(kp, L, v, d_cap=60):
    """Largest number of delay steps for which the 30 Hz loop is stable (-1: unstable even without delay)."""
    for d in range(d_cap + 1):
        if spectral_radius(kp, L / v, d) >= 1 - 1e-9:
            return d - 1
    return d_cap


def in_theta(kp, L, v, need=12):
    """Theta(v): stable at 30 Hz with `need` steps of delay = the calibrated 10 steps + a margin of 2."""
    return all(spectral_radius(kp, L / v, d) < 1 - 1e-9 for d in (10, need))


# ---- M5 -------------------------------------------------------------------------------------------
def vertices(kp, T, delays, rate, psi_max, q):      # q = max |z| / T, rate = bound on |v'/v|
    n, out = 2 + max(delays), []
    for d in delays:
        for s in {-rate, rate}:
            for r1 in (np.sin(psi_max) / psi_max, 1.0):
                for r2 in (np.arctan(q) / q, 1.0):
                    A = np.zeros((n, n))
                    A[0, 0], A[0, 1] = 1 - s * DT, DT * r1
                    A[1, 1], A[1, 1 + d] = 1, DT
                    A[2, 0], A[2, 1] = -kp * r2 / T, -kp
                    for i in range(3, n):
                        A[i, i - 1] = 1
                    out.append(A)
    return out


def certify(kp=1.73, T=1.0, delays=range(8, 13), rate=0.0, psi_max=np.radians(40), q=0.5, u_max=1.0, alpha=0.015):
    """Solve the LMI for Q = P^-1 and check the answer with numpy. The reported w_bar comes from the CHECKED g."""
    import cvxpy as cp
    delays = list(delays)
    V = vertices(kp, T, delays, rate, psi_max, q)
    base = dict(kp=kp, T=T, delays=delays, rate=rate, alpha=alpha, u_max=u_max, n_vertices=len(V))
    rho = max(np.abs(np.linalg.eigvals(A)).max() for A in V)
    if rho >= np.sqrt(1 - alpha):                    # the LMI implies rho(A_i)^2 <= 1 - alpha: no need to call the solver
        why = "a vertex is unstable" if rho >= 1 else "a vertex decays slower than alpha"
        return {**base, "status": f"impossible: {why} (spectral radius {rho:.4f})", "verified": False}
    n = V[0].shape[0]
    B = np.zeros((n, 1)); B[1, 0] = DT
    Q, g = cp.Variable((n, n), symmetric=True), cp.Variable()
    cons = [Q >> 1e-7 * np.eye(n), Q[1, 1] <= psi_max ** 2, Q[0, 0] <= (q * T) ** 2]
    for A in V:
        cons.append(cp.bmat([[(1 - alpha) * Q, np.zeros((n, 1)), Q @ A.T],
                             [np.zeros((1, n)), cp.reshape(g, (1, 1), order="C"), B.T],
                             [A @ Q, B, Q]]) >> 0)
    Ks = []
    for r2 in (np.arctan(q) / q, 1.0):
        K = np.zeros((1, n)); K[0, 0], K[0, 1] = -kp * r2 / T, -kp
        Ks.append(K); cons.append(K @ Q @ K.T <= u_max ** 2)
    prob = cp.Problem(cp.Minimize(g), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError as err:
        return {**base, "status": f"solver error: {err}"[:80], "verified": False}
    if prob.status not in ("optimal", "optimal_inaccurate") or Q.value is None:
        return {**base, "status": prob.status, "verified": False}
    out = check_certificate((Q.value + Q.value.T) / 2, float(g.value), V, B, Ks, alpha, psi_max, q * T, u_max)
    out.update(status=prob.status, solve_time_s=float(prob.solver_stats.solve_time), **base)
    return out


def check_certificate(Q, g, V, B, Ks, alpha, psi_max, z_lim, u_max):
    """Independent of the solver. The decrease condition for every vertex, in the coordinates y = P^(1/2) x:
    lambda_max [[M'M - (1-alpha) I, M'b], [b'M, b'b - g]] <= 0. If the solver's g is a hair too small, the smallest
    g that passes is found by bisection and used instead."""
    # tiny shrink so that the state and input limits hold strictly
    KQK = max((K @ Q @ K.T).item() for K in Ks)
    c = min(1.0, psi_max ** 2 / Q[1, 1], z_lim ** 2 / Q[0, 0], u_max ** 2 / KQK) * (1 - 1e-9)
    Q, g = Q * c, g / c
    lam, U = np.linalg.eigh(Q)
    H, Hi = U @ np.diag(np.sqrt(lam)) @ U.T, U @ np.diag(1 / np.sqrt(lam)) @ U.T
    MB = [(Hi @ A @ H, Hi @ B) for A in V]
    n = Q.shape[0]

    def worst(gam):
        return max(np.linalg.eigvalsh(np.block([[M.T @ M - (1 - alpha) * np.eye(n), M.T @ b],
                                                [b.T @ M, b.T @ b - gam]])).max() for M, b in MB)
    g_solver, w0, ok = g, worst(g), True
    if w0 > -1e-10:
        lo, hi = g, 1.5 * g
        ok = worst(hi) <= -1e-10
        for _ in range(40 if ok else 0):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if worst(mid) <= -1e-10 else (mid, hi)
        g = hi
    return {"verified": bool(ok and lam.min() > 0), "w_bar": float(np.sqrt(alpha / g)), "w_bar_solver": float(np.sqrt(alpha / g_solver)),
            "worst_eig_solver_g": float(w0), "worst_eig": float(worst(g)), "min_eig_Q": float(lam.min()), "cond_Q": float(lam.max() / lam.min()),
            "z_max_s": float(np.sqrt(Q[0, 0])), "psi_max_deg": float(np.degrees(np.sqrt(Q[1, 1]))), "Q": Q.tolist()}


def validate_certificate(cert, v=0.15, kappa_max=1.5, mode="ramp", n_runs=3000, steps=600, seed=0, tau=0.33, substeps=4, preview=True):
    """Random runs of the exact nonlinear path-frame equations, from the edge of the certified region:
         e' = v sin(psi),   s' = v cos(psi) / (1 - kappa e),   psi' = omega_applied - kappa(s) s'
    omega = v kappa(s + v tau) - kp (psi + atan(z / T)), clipped to +-1 rad/s, delay 8..12: constant in half of the
    runs, re-drawn at EVERY step in the other half. preview=False removes the look-ahead of the feedforward.
    mode 'ramp': curvature moves between random levels at a limited slope; 'jump': it steps between the same levels.
    The disturbance of the theorem is w = psi' - omega_feedback; runs where |w| stayed below its bound are counted apart."""
    rng = np.random.default_rng(seed)
    tau = tau if preview else 0.0
    kp, T, delays = cert["kp"], cert["T"], np.array(cert["delays"])
    v0, rate, phase = v, cert["rate"], rng.uniform(0, 2 * np.pi, n_runs)

    def speed(t):                                            # |v'/v| <= rate, reached; constant when rate = 0
        return v0 * np.exp(rate * np.sin(t + phase))
    v = speed(0.0)
    lam = min(1.0, 1.0 - v0 * np.exp(rate) * kappa_max)      # u_max = w_max - v |kappa|_max; the region scales with it
    P = np.linalg.inv(np.array(cert["Q"])) / lam ** 2
    w_lim, D = cert["w_bar"] * lam, int(delays.max())
    n = 2 + D
    # curvature: knots every 0.6 m, joined by ramps 0.3 m long (or by jumps)
    levels = rng.uniform(-kappa_max, kappa_max, (n_runs, 12))
    ramp_len, seg = (0.3 if mode == "ramp" else 1e-9), 0.6

    def kap(s):
        s = np.clip(s, 0, 11 * seg - 1e-6)
        i = (s / seg).astype(int)
        f = np.clip((s - i * seg - (seg - ramp_len)) / ramp_len, 0, 1)
        r = np.arange(n_runs)
        return levels[r, i] * (1 - f) + levels[r, i + 1] * f

    y = rng.normal(size=(n_runs, n))                           # uniform on the sphere in y = P^(1/2) x: the edge x'Px = 1
    y /= np.linalg.norm(y, axis=1)[:, None]
    lamP, U = np.linalg.eigh(P)
    x = y @ (U @ np.diag(1 / np.sqrt(lamP)) @ U.T)
    assert lam > 0, "no turn rate left for feedback"
    e, psi, fb = x[:, 0] * v, x[:, 1].copy(), x[:, 2:].copy()   # fb[:, j] = feedback command u(k-1-j)
    s = rng.uniform(0.05, seg, n_runs)                         # so the first curvature change may come at once, near the edge
    fixed_d = np.where(np.arange(n_runs) % 2 == 0, rng.choice(delays, n_runs), 0)      # half the runs: one constant delay
    ff = np.stack([speed(tau - DT * (j + 1)) * kap(np.maximum(s - v * DT * (j + 1) + v * tau, 0)) for j in range(D)], axis=1)
    exited, w_max_seen, r = np.zeros(n_runs, bool), np.zeros(n_runs), np.arange(n_runs)
    for step in range(steps):
        t = step * DT
        v = speed(t)
        z = e / v
        u = -kp * (psi + np.arctan(z / T))
        u_ff = speed(t + tau) * kap(s + v * tau)
        u = np.clip(u + u_ff, -1, 1) - u_ff                     # clipping acts on the total command
        d = np.where(fixed_d > 0, fixed_d, rng.choice(delays, n_runs))
        ufb, uff = fb[r, d - 1], ff[r, d - 1]
        psi0, h = psi.copy(), DT / substeps
        for j in range(substeps):
            v = speed(t + (j + 0.5) * h)
            k = kap(s)
            sd = v * np.cos(psi) / (1 - k * e)
            pm = psi + h / 2 * (ufb + uff - k * sd)
            em, sm = e + h / 2 * v * np.sin(psi), s + h / 2 * sd
            km = kap(sm); sdm = v * np.cos(pm) / (1 - km * em)
            e, s, psi = e + h * v * np.sin(pm), s + h * sdm, psi + h * (ufb + uff - km * sdm)
        w_max_seen = np.maximum(w_max_seen, np.where(exited, 0, np.abs((psi - psi0) / DT - ufb)))
        fb = np.column_stack([u, fb[:, :-1]]); ff = np.column_stack([u_ff, ff[:, :-1]])
        X = np.column_stack([e / speed(t + DT), psi, fb])
        exited |= np.einsum("ij,jk,ik->i", X, P, X) > 1 + 1e-6
    within = w_max_seen <= w_lim
    return {"mode": mode, "preview": preview, "rate": rate, "v": v0, "kappa_max": kappa_max, "runs": n_runs, "exits": int(exited.sum()), "w_limit": float(w_lim),
            "w_seen_max": float(w_max_seen.max()), "runs_within_w_limit": int(within.sum()), "exits_within_w_limit": int((exited & within).sum())}
