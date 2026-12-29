"""All figures of the study. Each function returns a matplotlib figure; the notebook shows them, run_study.py saves them."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from controllers.pid_study import optimizers as opt, run_study as rs, scenarios as scen, stability
from controllers.pid_study.study_env import *          # noqa: F403

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = LinearSegmentedColormap.from_list("blues", ["#e6f1fe", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"])
STYLE = {"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
         "figure.constrained_layout.use": True, "figure.dpi": 100, "savefig.dpi": 130}


def styled(f):
    def g(*a, **k):
        with plt.rc_context(STYLE):
            return f(*a, **k)
    g.__name__ = f.__name__
    return g


def _marks(ax, v, legend=False):
    for (kp, L), m, n in ((CURRENT, "s", "current gains"), ((RULE_KP, RULE_T * v), "o", "simple rule")):
        ax.plot(kp, L, m, ms=9, color=ORANGE if m == "s" else GREEN, mec="white", mew=1.5, label=n, zorder=5, ls="none")
    if legend:
        ax.legend(loc="upper right", facecolor="white", frameon=True, framealpha=0.9, edgecolor="none")


@styled
def m0_error():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    for ax, v in zip(axs, (0.15, 0.25)):
        for n, g, c in (("current gains", fixed_policy(*CURRENT), ORANGE), ("simple rule", rule_policy(), GREEN)):
            _, log, _ = eval_aligned({"kind": "pid", "gains": g}, v, "tuning", "figure8", keep_log=True)
            ax.plot(log["t"], 100 * log["cte"], color=c, label=n)
        ax.set(title=f"Figure-8 (a = 0.5 m) at {v} m/s", xlabel="time [s]")
    axs[0].set_ylabel("distance to the path [cm]"); axs[0].legend()
    return fig


@styled
def m1_grid():
    """Cost of a fixed (kp, L) at every tuning speed."""
    g = rs.grid()
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, v in zip(axs, TUNE_SPEEDS):
        t = g[g.v == v].pivot(index="L", columns="kp", values="cost")
        im = ax.pcolormesh(t.columns, t.index, np.minimum(t, 8), cmap=SEQ, vmin=0, vmax=8, shading="nearest")
        b = g[g.v == v].nsmallest(1, "cost").iloc[0]
        ax.plot(b.kp, b.L, "*", ms=14, color=YELLOW, mec=INK, mew=0.8, ls="none", label="grid best", zorder=6)
        _marks(ax, v, v == 0.10)
        ax.set(title=f"{v} m/s (best {b.cost:.2f})", xlabel="kp [1/s]", xscale="log", xticks=[0.5, 1, 2, 4, 6], xticklabels=["0.5", "1", "2", "4", "6"])
        ax.minorticks_off(); ax.grid(False)
    axs[0].set_ylabel("lookahead L [m]")
    fig.colorbar(im, ax=axs, label="cost (8 = 8 or more)")
    return fig


@styled
def m2_theta():
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    kps, Ls = np.linspace(0.5, 6, 50), np.linspace(0.05, 0.5, 40)
    for ax, v in zip(axs, TUNE_SPEEDS):
        d = np.array([[stability.max_delay_steps(k, L, v, 20) for k in kps] for L in Ls])
        ax.contourf(kps, Ls, d, levels=[-2, 9.5, 11.5, 99], colors=["#f4f4f4", "#b6d5f8", "#519ced"])
        ax.contour(kps, Ls, delay_grid(kps, Ls, v), levels=[DELAY * DT], colors=INK, linewidths=1.2, linestyles="--")
        _marks(ax, v, v == 0.10)
        ax.set(title=f"{v} m/s", xlabel="kp [1/s]"); ax.grid(False)
    axs[0].set_ylabel("lookahead L [m]")
    fig.suptitle("Dark: Theta(v), stable with 12 steps of delay.  Light: stable with 10 or 11 only.  Grey: unstable at the calibrated delay.  "
                 "Dashed: continuous limit at 0.33 s", fontsize=9, color=INK2)
    return fig


def delay_grid(kps, Ls, v):
    K, L = np.meshgrid(kps, Ls)
    return stability.delay_margin(K, L, v)


@styled
def m3_schedule():
    ref, g, gt = rs.reference(), rs.grid(), rs.grid_time()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    ax = axs[0]
    fx = g.groupby(["kp", "L"]).cost.mean().idxmin()
    f = g[(g.kp == fx[0]) & (g.L == fx[1])].sort_values("v")
    ax.plot(TUNE_SPEEDS, ref[ref.gains == "current"].cost, "-s", color=ORANGE, ms=8, label="current gains (fixed)")
    ax.plot(f.v, f.cost, "--", color=YELLOW, label=f"best fixed on the grid (kp {fx[0]:.2f}, L {fx[1]:.2f} m)")
    ax.plot(TUNE_SPEEDS, ref[ref.gains == "simple rule"].cost, "-o", color=GREEN, ms=8, label="simple rule, L = 1 s x v")
    ax.plot(TUNE_SPEEDS, g.groupby("v").cost.min(), ":", color=BLUE, label="best on the grid for each speed")
    ax.set(title="Tuning cost against speed", xlabel="speed v [m/s]", ylabel="cost", ylim=(0, None)); ax.legend()
    ax = axs[1]
    t = gt.groupby(["kp", "T"]).cost.mean().unstack()
    for kp, c in ((1.2, AQUA), (1.73, GREEN), (2.4, VIOLET)):
        ax.plot(t.columns, t.loc[kp], "-o", ms=6, color=c, label=f"kp {kp}")
    ax.set(title="Scheduled gains: mean cost against T = L / v", xlabel="look-ahead time T [s]", ylabel="mean cost, 4 speeds", ylim=(0, 5)); ax.legend()
    return fig


@styled
def m4_tracking():
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for (n, s), c in zip(rs.M4.items(), (GREEN, AQUA, ORANGE, BLUE)):
        _, log, path = eval_aligned(s, 0.25, "tuning", "figure8", keep_log=True)
        ax = axs[0]
        prog = [path.s[i] for i in _progress(log, path)]
        ax.plot(prog, 100 * log["cte"], color=c, label=n)
        axs[1].plot(prog, log["v"], color=c)
        axs[2].plot(prog, log["w"], color=c, lw=1.4)
    axs[0].set(title="Distance to the path", ylabel="[cm]", ylim=(0, 14)); axs[0].legend(ncols=2, loc="upper left")
    axs[1].set(title="Speed", ylabel="v [m/s]", ylim=(0, 0.27))
    axs[2].set(title="Turn rate (limit: 1 rad/s)", ylabel="omega [rad/s]")
    for a in axs:
        a.set_xlabel("position along the figure-8 [m]")
    return fig


def _progress(log, path):
    i, out = 0, []
    for p in zip(log["x"], log["y"]):
        i = path.closest_index(np.array(p), i)
        out.append(i)
    return out


@styled
def m5_region():
    c = rs.certificates()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    a = np.linspace(0, 2 * np.pi, 200)
    for n, col in (("rule, constant speed", BLUE), ("rule, |v'/v| <= 0.2", ORANGE)):
        if not c[n]["verified"]:
            continue
        Q = np.array(c[n]["Q"])[:2, :2]
        X = np.linalg.cholesky(Q) @ np.array([np.cos(a), np.sin(a)])
        axs[0].plot(X[0], np.degrees(X[1]), color=col, label=n)
        axs[0].plot(0.5 * X[0], np.degrees(0.5 * X[1]), color=col, ls="--", lw=1.4)
        v = np.linspace(0.05, 0.25, 50)
        for k, ls in ((0.0, "-"), (2.0, "--")):
            axs[1].plot(v, 100 * v * c[n]["z_max_s"] * (1 - v * k), color=col, ls=ls)
    axs[0].set(title="Certified set (projection)", xlabel="z = e / v [s]", ylabel="heading error psi [deg]", ylim=(-48, 52)); axs[0].legend(loc="upper right", ncols=2)
    axs[0].text(0.02, 0.03, "solid: u_max = 1 rad/s (straight)\ndashed: u_max = 0.5", transform=axs[0].transAxes, color=INK2, fontsize=8)
    axs[1].set(title="Guaranteed largest lateral error", xlabel="speed v [m/s]", ylabel="[cm]", ylim=(0, None))
    axs[1].text(0.02, 0.88, "solid: straight path\ndashed: curvature 2 1/m", transform=axs[1].transAxes, color=INK2, fontsize=8)
    return fig


def _history(method, seed=0):
    return next(pd.DataFrame(r["history"]) for r in rs.searches() if r["method"] == method and r["seed"] == seed)


@styled
def m6_samples(v=0.25):
    h = _history("M6 policy search"); h = h[h.v == v].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for (a, b), c, n in zip(((0, 4), (4, 7), (7, 10)), ("#84b9f3", "#338ced", "#0f4a96"), ("batch 1", "batch 2", "batch 3")):
        ax.scatter(h.kp[a:b], h.L[a:b], s=60, color=c, edgecolor="white", label=n, zorder=3)
    for r in h.itertuples():
        ax.annotate(f"{r.cost:.1f}", (r.kp, r.L), textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK2)
    ax.set(title=f"M6 at {v} m/s, seed 0: samples and their cost", xlabel="kp [1/s]", ylabel="lookahead L [m]", xlim=(0.3, 6.2), ylim=(0.07, 0.53)); ax.legend()
    return fig


def _map(ax, U, z, **k):
    kp, L = opt.from_unit(U)
    n = int(np.sqrt(len(U)))
    ax.grid(False)
    ax.set(xlabel="kp [1/s]", xscale="log", xticks=[0.5, 1, 2, 4, 6], xticklabels=["0.5", "1", "2", "4", "6"]); ax.minorticks_off()
    return ax.contourf(kp.reshape(n, n), L.reshape(n, n), np.asarray(z, float).reshape(n, n), **k)


@styled
def m7_bo(v=0.25):
    h = _history("M7 BO"); h = h[h.v == v]
    U, X, y = opt.unit_grid(), opt.to_unit(h.kp, h.L), np.array([opt.log_cost(c) for c in h.cost])
    gp = opt.fit_map(X, y)
    mu, sd = gp.predict(U)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, z, t in zip(axs, (np.exp(mu), sd, opt.expected_improvement(mu, sd, y.min())),
                        ("Predicted cost", "Uncertainty (std of log cost)", "Expected improvement of a next trial")):
        fig.colorbar(_map(ax, U, z, levels=12, cmap=SEQ), ax=ax)
        ax.plot(h.kp, h.L, "o", color=ORANGE, mec="white", ms=8); ax.set_title(t)
    axs[0].set_ylabel("lookahead L [m]")
    fig.suptitle(f"M7 at {v} m/s, seed 0, after its 10 trials (dots)", fontsize=9, color=INK2)
    return fig


@styled
def m8_safe_set(v=0.25):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.7), sharey=True)
    H = rs.searches()
    H = next(r["history"] for r in H if r["method"] == "M8 safe BO" and r["seed"] == 0)
    g = rs.grid(); g = g[g.v == v]
    for ax, n in zip(axs, (4, 20, 40)):
        q = opt.safe_view(H[:n], v)
        _map(ax, q["U"], np.where(q["S"], 2, np.where(q["theta"], 1, 0)), levels=[-0.5, 0.5, 1.5, 2.5], colors=["#f4f4f4", "#cce3fd", "#519ced"])
        t = g.pivot(index="L", columns="kp", values="max_e")
        ax.contour(t.columns, t.index, t, levels=[E_LIM], colors=INK, linestyles="--", linewidths=1.2)
        for bad, c, m in ((False, GREEN, "o"), (True, RED, "X")):
            p = [h for h in H[:n] if h["v"] == v and h["violation"] == bad]
            ax.plot([h["kp"] for h in p], [h["L"] for h in p], m, color=c, mec="white", ms=9, ls="none", label="over 6 cm" if bad else "within 6 cm")
        ax.set_title(f"after {n} evaluations (all speeds)")
    axs[0].set_ylabel("lookahead L [m]"); axs[2].legend(loc="upper right", facecolor="white", frameon=True, edgecolor="none")
    fig.suptitle(f"M8 at {v} m/s, seed 0.  Dark: safe set S.  Light: rest of Theta.  Dashed: true 6 cm limit (from the grid, unknown to M8)", fontsize=9, color=INK2)
    return fig


COLORS = {"M1 hill climb": BLUE, "M1 random search": ORANGE, "M6 policy search": AQUA, "M7 BO": YELLOW, "M8 safe BO": VIOLET, "M8 without Theta": MAGENTA}


@styled
def learning_curves():
    d = rs.convergence()
    fig, axs = plt.subplots(2, 3, figsize=(12, 5.2), sharex=True, sharey=True)
    ref = rs.reference().groupby("gains").cost.mean()
    for ax, (m, c) in zip(axs.flat, COLORS.items()):
        p = d[d.method == m].pivot(index="n", columns="seed", values="best").dropna()
        q = p.quantile([0.25, 0.5, 0.75], axis=1).T
        ax.fill_between(q.index, q[0.25], q[0.75], color=c, alpha=0.25, lw=0)
        ax.plot(q.index, q[0.5], color=c)
        for val, n in ((ref["current"], "current gains"), (ref["simple rule"], "simple rule")):
            ax.axhline(val, color=INK2, lw=1, ls="--")
            if ax is axs[0, 1]:
                ax.text(0.5, val + 0.05, n, ha="left", fontsize=8, color=INK2)
        ax.set(title=f"{m} (end: {q[0.5].iloc[-1]:.2f})", ylim=(0.5, 5), xlim=(0, 41))
    for ax in axs[:, 0]:
        ax.set_ylabel("best mean cost so far")
    for ax in axs[1]:
        ax.set_xlabel("evaluations")
    fig.suptitle("Tuning cost, 4 speeds. Line: median over the seeds; band: 25-75 %", fontsize=9, color=INK2)
    return fig


@styled
def m9_drift():
    d = rs.drift()
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (k, t) in zip(axs, (("final_cost", "Cost of the final gains, delay 12"), ("violations", "Violations of 6 cm, 40 evaluations"),
                               ("violations_second_half", "Violations, second half"))):
        for i, (tk, c) in enumerate(((False, VIOLET), (True, ORANGE))):
            y = d[d.time_kernel == tk][k].to_numpy()
            ax.plot(i + np.linspace(-0.15, 0.15, len(y)), y, "o", color=c, mec="white", ms=8)
            ax.plot([i - 0.25, i + 0.25], [np.median(y)] * 2, color=INK, lw=2)
        ax.set(title=t, xticks=[0, 1], xticklabels=["M8", "M8 + time kernel"], xlim=(-0.5, 1.5), ylim=(-0.03 * d[k].max(), 1.08 * d[k].max()))
    return fig


@styled
def final_dumbbell():
    s = rs.final_summary().sort_values("cost held-out", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(s))
    for a, b in (("cost tuning", "cost held-out"), ("cost held-out", "cost delay 8/12, noise")):
        ax.hlines(y, s[a], s[b], color="#c9c9c9", lw=2, zorder=1)
    for k, c, m in (("cost tuning", BLUE, "o"), ("cost held-out", ORANGE, "s"), ("cost delay 8/12, noise", AQUA, "D")):
        ax.plot(s[k], y, m, color=c, ms=9, mec="white", label=k.replace("cost ", ""), ls="none")
    ax.set(yticks=y, yticklabels=s.index, xlabel="cost, starting aligned on the path (median over seeds)", xlim=(0, None), title="Tuning, held-out and perturbed conditions")
    ax.legend(loc="upper right")
    return fig


@styled
def final_speed():
    """Held-out paths only: cost against speed, tuned and held-out speeds together."""
    d = rs.final()
    d = d[d.group.isin(("held-out paths", "held-out both"))]
    t = d.groupby(["method", "run", "v"]).cost.mean().groupby(["method", "v"]).median().unstack("v")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for m, c in (("M0 current gains", ORANGE), ("M7 BO", YELLOW), ("M8 safe BO", VIOLET), ("M3 simple rule", GREEN), ("M4 feedforward, slowing", BLUE)):
        ax.plot(t.columns, t.loc[m], "-", color=c, label=m)
        ax.plot(TUNE_SPEEDS, t.loc[m, list(TUNE_SPEEDS)], "o", color=c, ms=7)
        ax.plot(HELD_SPEEDS, t.loc[m, list(HELD_SPEEDS)], "o", mfc="white", mec=c, mew=2, ms=7)
    ax.set(title="Held-out paths: cost against speed (open marks: speeds never tuned on)", xlabel="top speed [m/s]", ylabel="cost", ylim=(0, None))
    ax.legend()
    return fig


@styled
def final_robust():
    names = ["held-out both", "delay 8", "delay 12", "pose noise", "odometry turn 1.047"]
    t = rs.group_table(names)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    top = 5
    im = ax.imshow(np.minimum(t.to_numpy(), top), cmap=SEQ, vmin=0, vmax=top, aspect="auto")
    for i in range(len(t)):
        for j in range(len(names)):
            x = t.iloc[i, j]
            ax.text(j, i, f"{x:.2f}", ha="center", va="center", color="white" if x > 0.5 * top else INK, fontsize=9)
    ax.set(xticks=range(len(names)), xticklabels=["nominal", *names[1:]], yticks=range(len(t)), yticklabels=t.index,
           title="Robustness: mean cost on held-out speeds and paths"); ax.grid(False)
    fig.colorbar(im, label="cost")
    return fig


CC = dict(zip(scen.CONTROLLERS, (ORANGE, GREEN, AQUA, BLUE)))


def _beyond(ax, label=True):
    ax.axvspan(scen.V_LIMIT + 0.012, 0.36, color="#f1f1f1", lw=0, zorder=0)
    if label:
        ax.text(0.357, 0.04, "above the\nrobot's limit", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=8, color=INK2,
                bbox=dict(facecolor="#f1f1f1", edgecolor="none", pad=0.5))


@styled
def courses_map(v=0.25):
    """The trajectories of the first and the last controller through every obstacle course."""
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, name in zip(axs.flat, scen.COURSE_NAMES):
        gaps = []
        for c in ("1. Current gains", "4. Feedforward + slowing"):
            row, log, path, obs = scen.drive(c, name, v)
            ax.plot(log["x"], log["y"], color=CC[c], label=c[3:], zorder=3)
            gaps.append(f"{row['clearance_cm']:.1f}" + (" (HIT)" if row["collision"] else ""))
        ax.plot(*path.xy.T, color=INK, lw=1, ls=":", zorder=4)
        for o in obs:
            k = dict(facecolor="#cfcfcf", edgecolor="#9a9a9a")
            ax.add_patch(plt.Circle(o[1:3], o[3], **k) if o[0] == "disc" else plt.Rectangle(o[1:3], o[3] - o[1], o[4] - o[2], **k))
        ax.add_patch(plt.Circle(path.xy[0], scen.ROBOT_R, fill=False, edgecolor=INK2, lw=1.2))
        ax.set_title(f"{name}\nplanned {100 * scen.clearance(path.xy, obs).min():.1f} | current {gaps[0]} | feedforward {gaps[1]} cm", fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower right", ncols=2)
    fig.supxlabel("x [m]", fontsize=9, color=INK2); fig.supylabel("y [m]", fontsize=9, color=INK2)
    fig.suptitle(f"{v} m/s. Dotted: planned path. Circle: size of the robot. Titles: smallest gap between robot and obstacle", fontsize=9, color=INK2)
    return fig


@styled
def error_vs_speed():
    d = rs.scenarios(); d = d[d.condition == "nominal"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, k, t in ((axs[0], "rms_cm", "RMS error, mean over 20 paths"), (axs[1], "max_cm", "Largest error on any of the 20 paths"),
                     (axs[2], "mean_speed", "Speed really achieved")):
        for c, col in CC.items():
            g = d[d.controller == c].groupby("v")[k]
            ax.plot((y := g.max() if k == "max_cm" else g.mean()).index, y, "-o", ms=5, color=col, label=c[3:])
        _beyond(ax, ax is axs[2])
        ax.set(title=t, xlabel="requested top speed [m/s]", ylabel="[m/s]" if k == "mean_speed" else "[cm]", ylim=(0, None), xlim=(0.04, 0.36))
    axs[2].legend(loc="upper left")
    return fig


@styled
def path_heatmap(v=0.25):
    d = rs.scenarios(); d = d[(d.condition == "nominal") & (d.v == v)]
    t = d.pivot(index="path", columns="controller", values="max_cm")
    need = scen.path_table()["turn_rate_at_0.25"].sort_values()
    t = t.loc[need.index]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(np.minimum(t, 10), cmap=SEQ, vmin=0, vmax=10, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t.iloc[i, j]:.1f}", ha="center", va="center", color="white" if t.iloc[i, j] > 5 else INK)
    ax.set(xticks=range(4), xticklabels=[c[3:].replace(" + ", "\n+ ") for c in t.columns], yticks=range(len(t)), yticklabels=[f"{n}  ({need[n]:.1f} rad/s)" for n in t.index],
           title=f"Largest error [cm] at {v} m/s, easy paths first")
    n_ok = int((need <= 1).sum())
    ax.axhline(n_ok - 0.5, color=RED, lw=1.5)
    ax.set_xlabel("Red line: every path below it needs more than the robot's 1 rad/s at this speed")
    ax.grid(False); fig.colorbar(im, label="[cm] (10 = 10 or more)")
    return fig


@styled
def clearance_vs_speed():
    d = rs.scenarios(); d = d[(d.condition == "nominal") & (d.kind == "obstacles")]
    plan = scen.path_table().planned_clearance_cm
    fig, axs = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for ax, n in zip(axs.flat, scen.COURSE_NAMES):
        for c, col in CC.items():
            g = d[(d.path == n) & (d.controller == c)].sort_values("v")
            ax.plot(g.v, g.clearance_cm, "-o", ms=5, color=col, label=c[3:])
        ax.axhline(plan[n], color=INK2, lw=1, ls="--")
        ax.set(title=n, xlim=(0.04, 0.36)); _beyond(ax, False)
        lo = min(ax.get_ylim()[0], -0.6)
        ax.axhspan(lo, 0, color=RED, alpha=0.12, lw=0); ax.set_ylim(lo, None)
    for ax in axs[:, 0]:
        ax.set_ylabel("smallest gap [cm]")
    for ax in axs[1]:
        ax.set_xlabel("requested top speed [m/s]")
    axs[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Dashed: planned gap. Red zone: collision. Grey: above the robot's speed limit", fontsize=9, color=INK2)
    return fig


@styled
def scenario_conditions():
    d = rs.scenarios(); d = d[d.v.isin((0.10, 0.15, 0.20, 0.25))]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.8))
    for ax, k, sub, t in ((axs[0], "rms_cm", d, "RMS error, 20 paths [cm]"), (axs[1], "collision", d[d.kind == "obstacles"], "Runs with a collision, 6 courses [%]")):
        g = sub.groupby(["condition", "controller"])[k].mean().unstack() * (100 if k == "collision" else 1)
        g = g.loc[list(scen.CONDITIONS)]
        for i, (c, col) in enumerate(CC.items()):
            y = np.arange(len(g)) + (i - 1.5) * 0.2
            ax.barh(y, g[c], height=0.17, color=col, label=c[3:])
            for a, b in zip(y, g[c]):
                ax.text(b, a, f" {b:.1f}" if k == "rms_cm" else f" {b:.0f}", va="center", fontsize=8, color=INK2)
        ax.set(yticks=range(len(g)), yticklabels=g.index, title=t); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    axs[1].set_yticklabels([]); axs[0].legend(loc="upper right", fontsize=8)
    return fig


ALL = (m0_error, m1_grid, m2_theta, m3_schedule, m4_tracking, m5_region, m6_samples, m7_bo, m8_safe_set, learning_curves, m9_drift,
       final_dumbbell, final_speed, final_robust,
       courses_map, error_vs_speed, path_heatmap, clearance_vs_speed, scenario_conditions)


def save_all(folder):
    for f in ALL:
        fig = f()
        fig.savefig(folder / f"{f.__name__}.png")
        plt.close(fig)
