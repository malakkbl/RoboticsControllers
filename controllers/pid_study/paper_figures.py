"""Figures of paper_reproductions.ipynb. Each function loads its results (run_papers.py) and returns a matplotlib figure."""
import numpy as np
import matplotlib.pyplot as plt

from controllers.pid_study import run_papers as rp
from controllers.pid_study.figures import AQUA, BLUE, GREEN, INK2, ORANGE, VIOLET, styled
from controllers.pid_study.study_env import *          # noqa: F403


def _band(ax, x, t, c, label, ls="-"):
    """Median over the seeds (columns) and the range between the quartiles."""
    q = np.nanpercentile(t, [25, 50, 75], axis=1)
    ax.fill_between(x, q[0], q[2], color=c, alpha=0.15, lw=0)
    ax.plot(x, q[1], ls, color=c, label=label)


@styled
def wml():
    fig, ax = plt.subplots(figsize=(8, 3.3))
    r = rp.wml()
    for name, c in (("WML, two simulators", BLUE), ("WML, detailed simulator only", ORANGE)):
        t = np.array([a["curve"] for a in r if a["method"] == name]).T
        _band(ax, np.arange(1, len(t) + 1), t, c, name)
    b = np.median([a["cost"] for a in r if a["method"] == "Random, best sample"])
    ax.axhline(b, color=INK2, lw=1.2, ls="--", label="best of 480 random draws")
    ax.axvline(30.5, color=INK2, lw=1); ax.text(30.5, 0.87, "simple simulator | detailed simulator", ha="center", va="bottom", color=INK2)
    ax.set(xlabel="episode (16 trials each)", ylabel="mean cost of the episode", yscale="log", yticks=[1, 2, 5, 10], yticklabels=["1", "2", "5", "10"], ylim=(0.82, 10),
           title="Weighted maximum likelihood: start in the simple simulator")
    ax.minorticks_off(); ax.legend(loc="upper right")
    return fig


@styled
def goose():
    d = rp.goose()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.3))
    for m, c in (("GoOSE", BLUE), ("CBO", ORANGE)):
        x = d[d.method == m]
        bad = x.assign(bad=x.g < 0).pivot(index="n", columns="seed", values="bad").cumsum()
        _band(a, bad.index, bad.to_numpy(), c, m + (" (safe)" if m == "GoOSE" else " (baseline)"))
        y = x.assign(c=x.cost.where(x.g >= 0)).pivot(index="n", columns="seed", values="c")
        y = y.groupby((y.index - 1) // 60).cummin().ffill()
        _band(b, y.index, y.to_numpy(), c, m)
    for ax in (a, b):
        for k, s in enumerate(("0.15 m/s", "0.25 m/s", "0.15 m/s")):
            ax.axvline(60 * k + 0.5, color=INK2, lw=0.8); ax.text(60 * k + 3, 0.96, s, transform=ax.get_xaxis_transform(), color=INK2, va="top")
        ax.set_xlabel("trial")
    a.set(ylabel="trials over 6 cm so far", title="Unsafe trials"); b.set(ylabel="best safe cost in this phase", title="What was found")
    a.legend(loc="center left")
    return fig


@styled
def cassie():
    d = rp.cassie()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3), sharey=True)
    for k, (m, c, mk) in enumerate((("simulation only", INK2, "s"), ("simulation, then corrections", BLUE, "o"), ("real trials only", ORANGE, "D"))):
        g = d[d.method == m].groupby("v")
        for ax, col in ((a, "cost"), (b, "violations")):
            q = g[col].quantile([0.25, 0.5, 0.75]).unstack()
            y = np.arange(4) + 0.22 * (k - 1)
            ax.hlines(y, q[0.25], q[0.75], color=c, lw=2, alpha=0.5)
            ax.plot(q[0.5], y, mk, color=c, ms=8, mec="white", label=m, ls="none")
    a.set(yticks=range(4), yticklabels=[f"{v:g} m/s" for v in TUNE_SPEEDS], xlabel="cost on the second simulator", title="Result"); a.invert_yaxis()
    b.set(xlabel="trials over 6 cm (out of 10)", title="Unsafe trials"); a.legend(loc="upper right")
    return fig


@styled
def contextual():
    d = rp.contextual()
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.1), sharey=True)
    for ph, ax in enumerate(axs):
        for m, c in (("contextual", BLUE), ("restart per context", ORANGE), ("one BO, context ignored", AQUA)):
            t = d[(d.method == m) & (d.phase == ph)].pivot(index="n", columns="seed", values="best_ratio")
            _band(ax, np.arange(1, len(t) + 1), 100 * (t.to_numpy() - 1), c, m)
        ax.set(title=f"Context {ph + 1}", xlabel="trial in this context", ylim=(-2, 100))
    axs[0].set_ylabel("best so far above the optimum [%]"); axs[0].legend(loc="upper right")
    return fig


ISE_C = (("ISE", BLUE, "-"), ("expanders", ORANGE, "-"), ("StageOpt L=0", GREEN, "-"), ("StageOpt L=1", AQUA, "--"), ("StageOpt L=10", VIOLET, "-"))


@styled
def ise():
    p, r = rp.ise_fig3(), rp.ise()
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.3))
    sets = [(p[p.figure == "3a"], 100, "Paper's Fig. 3a: random functions", "share of the domain found safe [%]"),
            (p[p.figure == "3b"], 100, "Paper's Fig. 3b: exp(-x) + 0.05", "share of the safe points found [%]"),
            (r[r.v == 0.20], 100, "This robot at 0.20 m/s", "share of the safe gains found [%]")]
    for ax, (d, k, t, yl) in zip(axs, sets):
        for m, c, ls in ISE_C:
            x = d[d.method == m]
            if len(x):
                y = x.groupby("n").found.mean() * k
                ax.plot(y.index, y, ls, color=c, label="heuristic (Berkenkamp)" if m == "expanders" else m)
        ax.set(title=t, xlabel="trial", ylabel=yl, ylim=(0, None))
    axs[1].legend(loc="lower right")
    return fig


@styled
def tvsafe():
    d = rp.tvsafe()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.1))
    for m, c in (("SafeOpt", ORANGE), ("TVSafeOpt", BLUE)):
        x = d[d.method == m]
        t = x.pivot(index="t", columns="seed", values="unsafe_in_set"); _band(a, t.index, 100 * t.to_numpy(), c, m)
        t = x.assign(violation=x.violation.astype(float)).pivot(index="t", columns="seed", values="violation").cumsum(); _band(b, t.index, t.to_numpy(), c, m)
    a.set(xlabel="trial (the delay grows from 8 to 14 steps)", ylabel="unsafe share of the 'safe' set [%]", title="Is the safe set right?")
    b.set(xlabel="trial", ylabel="trials over 6 cm so far", title="Unsafe trials"); a.legend(loc="upper left")
    return fig


@styled
def ai_tuners():
    d = rp.ai_comparison()
    d = d.assign(gap=100 * (d.cost / d.optimum - 1))
    d = d.groupby(["start", "method", "trials", "seed"]).gap.mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.1), sharey=True)
    for ax, s in zip(axs, ("model first", "from scratch")):
        for m, c in (("BO", BLUE), ("PSO", ORANGE), ("PPO", AQUA)):
            t = d[(d.start == s) & (d.method == m)].pivot(index="trials", columns="seed", values="gap")
            _band(ax, t.index, t.to_numpy(), c, m); ax.plot(t.index, t.median(axis=1), "o", color=c, ms=7, mec="white")
        ax.set(title="Pre-tuned on the model" if s == "model first" else "From scratch", xlabel="trials per speed", xticks=[10, 20, 40], yscale="symlog", ylim=(0, 400),
               yticks=[0, 1, 10, 100], yticklabels=["0", "1", "10", "100"])
    axs[0].set_ylabel("cost above the optimum [%]"); axs[0].legend()
    return fig


ALL = (wml, goose, cassie, contextual, ise, tvsafe, ai_tuners)


def save_all():
    for f in ALL:
        g = f(); g.savefig(RESULTS / f"paper_{f.__name__}.png"); plt.close(g)
