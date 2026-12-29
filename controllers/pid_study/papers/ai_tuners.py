"""Reproduction of the comparison in "AI based learning methods for the automatic tuning of fixed-parameter MIMO PID controllers" (van Niekerk et al.,
Control Engineering Practice 2026): PSO (Alg. 1), PPO-Clip as a contextual bandit (Alg. 2), BO with expected improvement (Algs. 3 and 4), with the
paper's two stages (long pre-tuning on a model, then a short final tuning started from that result) and its budget of 40 trials.

Adapted: parameters (kp, L) of this tracker instead of a 3 x 3 PID controller of an ore mill; objective = the study's cost (error + steering effort, like
the paper's eq. 45). "Model" = the calibrated simulator; "plant" = a second simulator with 14 steps of delay and pose noise. The operating point (setpoint)
is the speed: PSO and BO tune every speed separately, PPO sees the speed as its context. The hyperparameters are those of the paper's Tables 2 to 4."""
import numpy as np

from controllers.pid_study.optimizers import expected_improvement, fit_map
from controllers.pid_study.papers.landscape import U, nearest, table
from controllers.pid_study.papers.nets import MLP
from controllers.pid_study.papers.search import SN_J
from controllers.pid_study.study_env import TUNE_SPEEDS

FINAL = 40                                                                # trials per operating point on the plant


class Plant:
    """One operating point: returns the noisy log cost and remembers every trial."""
    def __init__(self, robot, v, rng):
        self.t, self.rng, self.i, self.y = table(f"{robot} {v:g}"), rng, [], []

    def __call__(self, u):
        i = int(nearest(np.asarray(u)[None])[0])
        y = self.t["J"][i] + self.rng.normal(0, SN_J)
        self.i.append(i); self.y.append(y)
        return y

    def best(self, n=None):
        k = int(np.argmin(self.y[:n]))
        return self.i[k]


def pso(f, rng, budget, start=None, m=20, c1=1.49, c2=1.49, w=(1.1, 0.1), iters=50):
    x = rng.uniform(0, 1, (m, 2))
    if start is not None:
        x[0] = start                                                     # "seeded with the best parameter vector obtained during pre-training"
    vel, y = rng.uniform(-0.2, 0.2, (m, 2)), np.full(m, np.inf)
    p, n = x.copy(), 0
    for k in range(iters):
        for i in range(m):
            if n >= budget:
                return
            if k:
                g = p[y.argmin()]
                vel[i] = (w[0] + (w[1] - w[0]) * k / (iters - 1)) * vel[i] + c1 * rng.uniform(size=2) * (p[i] - x[i]) + c2 * rng.uniform(size=2) * (g - x[i])
                x[i] = np.clip(x[i] + vel[i], 0, 1)
            c = f(x[i]); n += 1
            if c < y[i]:
                y[i], p[i] = c, x[i]


def bo(f, rng, budget, start=None, n0=4, xi=0.05):
    X, y = [], []
    for n in range(budget):
        if n < n0:
            u = start if n == 0 and start is not None else rng.uniform(size=2)
        else:
            u = U[int(expected_improvement(*fit_map(np.array(X), np.array(y), sn=SN_J).predict(U), min(y) - xi).argmax())]
        X.append(u); y.append(f(u))


class PPO:
    """One decision per episode (contextual bandit): context = speed, action = gains, reward = -cost. Actor: mean through tanh, scaled to the
    bounds; standard deviation through softplus, scaled by 0.1. Minibatch of one episode, clip 0.2, entropy weight 0.02."""

    def __init__(self, rng, epochs=10, la=5e-5, lc=5e-4):
        self.actor, self.critic = MLP(rng, (1, 64, 32, 4), out_scale=0.1), MLP(rng, (1, 64, 32, 1))
        self.epochs, self.la, self.lc, self.rng = epochs, la, lc, rng

    def policy(self, s):
        o, c = self.actor.forward(s)
        return np.tanh(o[:, :2]), 0.1 * np.logaddexp(0, o[:, 2:]) + 1e-3, o, c

    def episode(self, f, v, clip=0.2, went=0.02):
        s = np.array([[(v - 0.175) / 0.075]])
        mu, sd, _, _ = self.policy(s)
        a = mu + sd * self.rng.normal(size=(1, 2))
        lp0 = (-0.5 * ((a - mu) / sd) ** 2 - np.log(sd)).sum()
        r = -f(np.clip((a[0] + 1) / 2, 0, 1))
        adv = r - self.critic(s)[0, 0]                                   # discount 0: the advantage is reward - value
        for _ in range(self.epochs):
            mu, sd, o, c = self.policy(s)
            z = (a - mu) / sd
            ratio = np.exp(np.clip((-0.5 * z ** 2 - np.log(sd)).sum() - lp0, -20, 20))
            use = ratio * adv <= np.clip(ratio, 1 - clip, 1 + clip) * adv        # gradient only where the clipped branch is not the smaller one
            k = -ratio * adv if use else 0.0
            gmu, gsd = k * z / sd, k * (z ** 2 - 1) / sd - went / sd
            g = np.column_stack([gmu * (1 - mu ** 2), gsd * 0.1 / (1 + np.exp(-o[:, 2:]))])
            self.actor.adam(self.actor.backward(c, g)[0], self.la)
            q, cc = self.critic.forward(s)
            self.critic.adam(self.critic.backward(cc, q - r)[0], self.lc)

    def deterministic(self, v):
        return (self.policy(np.array([[(v - 0.175) / 0.075]]))[0][0] + 1) / 2


def compare(a):
    seed, pre = a
    rng, rows = np.random.default_rng(seed), []

    def report(method, stage, v, f, chosen=None):
        for n in (10, 20, FINAL):
            i = f.best(n) if chosen is None else int(nearest(chosen[None])[0])
            rows.append(dict(seed=seed, method=method, start=stage, v=v, trials=n, cost=f.t["cost"][i], optimum=f.t["cost"].min(),
                             over_limit=int(sum(f.t["g"][j] < 0 for j in f.i[:n]))))
    for name, algo in (("PSO", pso), ("BO", bo)):
        for v in TUNE_SPEEDS:
            model = Plant("nominal", v, rng)
            algo(model, rng, pre if name == "PSO" else min(pre, 100))       # BO stops learning much earlier; the paper runs 1000 trials
            seedu = U[model.best()]
            for stage, st in (("model first", seedu), ("from scratch", None)):
                f = Plant("slow", v, rng)
                algo(f, rng, FINAL, st)
                report(name, stage, v, f)
    agent = PPO(rng)
    models = {v: Plant("nominal", v, rng) for v in TUNE_SPEEDS}
    for n in range(4 * pre):
        v = TUNE_SPEEDS[rng.integers(4)]
        agent.episode(models[v], v)
    from copy import deepcopy
    for stage, ag in (("model first", deepcopy(agent)), ("from scratch", PPO(rng))):
        plants = {v: Plant("slow", v, rng) for v in TUNE_SPEEDS}
        for n in range(FINAL):
            for v in TUNE_SPEEDS:
                ag.episode(plants[v], v)
        for v in TUNE_SPEEDS:
            report("PPO", stage, v, plants[v])
    return rows
