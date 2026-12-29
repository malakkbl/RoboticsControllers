"""Generates pid_methods.ipynb. Run from anywhere, then execute it:
    python controllers/pid_study/build_notebook.py
    python -m nbconvert --to notebook --execute --inplace controllers/pid_study/pid_methods.ipynb
"""
import pathlib

import nbformat as nbf

nb = nbf.v4.new_notebook()
M = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
C = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

M(r"""
# Choosing the gains of the PID path tracker

**Question.** Which method gives gains that still work at speeds and on paths they were not tuned on, and what can be proved about them before driving?

**Answer.** How the gains depend on the speed matters more than how they are searched. A lookahead proportional to the speed ($k_p = 1.73$, $L = 1\,\mathrm{s}\times v$) does as well as the best search method, without any trial. Slowing down in turns and curvature feedforward improve on it further.

**All results are simulated; nothing was measured on the robot.** The simulated robot is the one that `tools/calibrate_sim.py` fitted to a real run. `run_study.py` computes the results and stores them in `results/`; this notebook loads them.
""")
C("""
import sys, pathlib
QUICK = False        # True: few seeds and a coarse grid, stored apart in results/quick/
RECOMPUTE = False    # True: ignore the stored results and compute everything again

root = next(p for p in (pathlib.Path.cwd(), *pathlib.Path.cwd().parents) if (p / 'config.yaml').exists() and (p / 'controllers').is_dir())
sys.path.insert(0, str(root))
from controllers.pid_study import run_study as rs, figures as fig, scenarios as scen, stability, optimizers as opt
from controllers.pid_study.study_env import *
import matplotlib.pyplot as plt
rs.QUICK, rs.RECOMPUTE = QUICK, RECOMPUTE
pd.set_option('display.width', 200, 'display.max_columns', 30, 'display.precision', 3)
""")

M(r"""
## 1. Robot, controller and score

`PIDPathTracker` aims at a point $L$ metres ahead on the path and turns towards it. With $k_i = k_d = 0$, two numbers remain to choose: $k_p$ and $L$. For small errors:

$$\dot e = v\,\psi,\qquad \dot\psi = \omega(t-\tau),\qquad \omega = -k_p\left(\psi + \frac{e}{L}\right)$$

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $e$, $\psi$ | distance to the path (positive on its left), heading error | m, rad |
| $v$, $\omega$ | forward speed, turn rate | m/s, rad/s |
| $L$, $T = L/v$ | lookahead, look-ahead time | m, s |
| $z = e/v$ | lateral error expressed as a time | s |
| $\tau$ | delay between a command and its effect | s |
| $\kappa$ | path curvature | 1/m |

**Simulated robot:** control at 30 Hz, 10 steps of delay (0.33 s), turn rate limited to 1 rad/s, angular acceleration to 6 rad/s².

**Cost:** RMS error in cm + 0.5 x steering effort (variation of the turn-rate command per second). The effort is included because gains that track well but make the robot shake are not usable. The first 3 s do not count. A failed run costs 200.

**Two protocols, never mixed in one table.** *Chained:* each shape starts where the last one ended, as the robot's own tuner does; used for tuning (sections 2, 3, 6, 7). *Aligned:* each run starts on the path; used to compare controllers (sections 4, 8).
""")
C("""
ref = rs.reference()
display(ref.pivot(index='gains', columns='v', values='cost').assign(mean=lambda d: d.mean(axis=1)))
""")

M(r"""
## 2. Current gains and simple search (M0, M1)

**M0, current gains:** $k_p = 2.125$, $L = 0.15$ m at every speed, tuned on the robot at 0.15 m/s.
""")
C("fig.m0_error(); plt.show()")
M(r"""
Good at 0.15 m/s; more than 6 cm of error in the turns at 0.25 m/s.

**Why only $k_p$ and $L$?** Adding $k_i$ or $k_d$ does not lower the mean cost of either gain set. ($k_i$ would help against a constant drift, which this simulated robot does not have.)
""")
C("""
k = rs.ki_kd().pivot_table(index=['gains', 'ki', 'kd'], columns='v', values='cost')
k['mean'] = k.mean(axis=1); display(k)
""")
M(r"""
**M1, simple search:** try gains, keep the best set for all speeds. The hill climb is the robot's own `GainTuner`; random search draws gains at random. The grid below uses far more trials and shows the **best achievable cost**.
""")
C("""
fig.m1_grid(); plt.show()
g = rs.grid(); b = g.groupby(['kp', 'L']).cost.mean()
display(pd.Series({'current gains': ref[ref.gains == 'current'].cost.mean(), 'best single gain set of the grid': b.min(),
                   'best gains for each speed': g.groupby('v').cost.min().mean()}, name='mean cost').to_frame())
""")
M(r"""
**Finding: the limit is the fixed lookahead, not the search.** The best single gain set is no better than the current gains. Choosing gains per speed lowers the cost from 1.53 to 0.92.
""")

M(r"""
## 3. Delay margin and speed scheduling (M2, M3)

**M2, delay margin.** The delay is what makes the loop oscillate, and the linear model gives the largest delay a gain set tolerates, without simulation:

$$\omega_c^2 = \frac{k_p^2 + \sqrt{k_p^4 + 4k_p^2 (v/L)^2}}{2},\qquad \tau_{\max} = \frac{\arctan(\omega_c L/v)}{\omega_c}$$

At 30 Hz the exact limit, in steps, comes from the eigenvalues of the loop with the delayed commands in its state. $\Theta(v)$ is the set of gains that are stable with **12 steps**: the calibrated 10, plus 2 because the calibration is not exact.
""")
C("""
rows = [dict(gains=n, speed=v, limit_s=stability.delay_margin(kp, L, v), limit_steps=stability.max_delay_steps(kp, L, v))
        for n, kp, L, v in (('current', 2.12, .15, .15), ('current', 2.12, .15, .25), ('kp 1.73, L = 1 s x v (any speed)', 1.73, .2, .2))]
display(pd.DataFrame(rows)); fig.m2_theta(); plt.show()
""")
M(r"""
**M3, simple rule.** With $L = T v$ and $z = e/v$, the loop at constant speed becomes

$$\dot z = \psi,\qquad \omega = -k_p\left(\psi + \frac{z}{T}\right)$$

**The speed has disappeared:** one pair $(k_p, T)$ has the same delay margin at every speed. The rule uses $k_p = 1.73$, $T = 1$ s.
""")
C("fig.m3_schedule(); plt.show()")
M(r"""
**Findings**
- At 0.25 m/s the current gains tolerate 11 steps, one more than the calibrated delay. The simple rule tolerates 16 at every speed.
- The rule costs 0.94, against 0.92 for the best gains found separately at each speed.
- The cost still grows with the speed: at 0.25 m/s the tightest turn of the figure-8 needs 2.1 rad/s and the robot has 1. No gains can fix that.
""")

M(r"""
## 4. Feedforward and slowing in turns (M4)

The path is known, so the turn rate it needs can be sent ahead of time, and the speed can drop where the path would need more than the robot has:

$$\omega = v\,\kappa(s + v\tau) - k_p\left(\psi + \arctan\frac{e}{T v}\right),\qquad v \le \frac{0.5}{|\kappa|}$$

The value 0.5 rad/s keeps half of the turn rate for corrections. The speed changes by at most 20 % per second, so that the loop stays close to the constant-speed case. This changes the controller, not only its gains. All runs have a top speed of 0.25 m/s.
""")
C("""
t = rs.m4_table(); t = t[~t.method.str.contains('snapped')]
s = t.groupby(['method', 'path_set'], sort=False).agg(cost=('cost', 'mean'), rms_cm=('rmse_cm', 'mean'), time_s=('time_s', 'mean')).unstack()
s[('max error after 3 s [cm]', '')] = t.groupby('method').max_after3s_cm.max()
display(s.rename(columns={'tuning': 'tuning paths', 'heldout': 'other paths'}).round(2))
fig.m4_tracking(); plt.show()
""")
M(r"""
**Findings**
- **Neither idea is enough alone.** Feedforward without slowing is worse than the simple rule, because it asks for turn rates the robot does not have. With slowing, it removes nearly all the remaining error.
- **The price is time:** 32 s instead of 18 s per tuning path.
- The error is measured to the nearest 1 cm sample of the path, so even perfect tracking scores about 0.3 cm. The simulator has no slip or pose noise: do not expect these values on the floor.
""")

M(r"""
## 5. A certificate for the gains (M5)

A Lyapunov function $V(x) = x^\top P x$ is a kind of energy. If every step shrinks it, a robot that starts inside $V \le 1$ never leaves, which bounds the error. Finding $P$ is a convex problem (a linear matrix inequality). **This certifies gains, it does not tune them.**

- The state contains the last 12 commands, because with a delay they are still acting.
- The condition is imposed for every delay from 8 to 12 steps, for the extremes of the nonlinear terms ($|\psi|\le 40°$, $|z|\le 0.5\,T$) and of the speed changes.
- $\bar w$ is the largest unwanted turn rate (a disturbance) for which the error bound still holds.
- A solver's answer is not a proof, so the condition is checked again with numpy eigenvalues (`verified`).
""")
C("""
c = rs.certificates()
display(pd.DataFrame({n: {k: x.get(k) for k in ('status', 'verified', 'w_bar', 'z_max_s', 'psi_max_deg')} for n, x in c.items()}).T)
z = c['rule, constant speed']['z_max_s']
print('proved error bound on a straight path: ' + ', '.join(f'{100 * z * v:.1f} cm at {v} m/s' for v in TUNE_SPEEDS))
fig.m5_region(); plt.show()
""")
M("**Validation.** The nonlinear equations are simulated from random points on the edge of the region, with constant and with varying delays. An exit means $V > 1$. Curvature either changes over 0.3 m (`ramp`) or at once (`jump`).")
C("display(rs.validation())")
M(r"""
**Findings**
- The simple rule is certified for delays from 8 to 12 steps. The current gains are certified at 0.15 m/s but cannot be at 0.25 m/s: they are unstable with 12 steps.
- No run left the region with gradual curvature. **With curvature that jumps, the proof does not hold**, and the repository's rounded corners are of this kind.
- Not covered: wheel slip, odometry error, pose noise.
""")

M(r"""
## 6. Learning from trials (M6, M7, M8)

**Same budget for all:** 40 trials over the four tuning speeds, 10 seeds. Forty is about what is bearable on the real robot. Between tuned speeds, the gains are interpolated.

- **M6, policy search:** draw gains from a Gaussian, move it towards the good ones, repeat.
- **M7, Bayesian optimization (BO):** a Gaussian process (GP) predicts the cost of untried gains **and** how uncertain that is. The next trial is where the expected improvement is largest.
- **M8, safe BO:** a second GP predicts the largest error. Only gains in $\Theta$ with $\mu_g - 2\sigma_g \ge 0$ are tried, where $g$ = 6 cm minus the largest error. One model covers all speeds, so that a trial at one speed informs the others.
""")
C("fig.m7_bo(); plt.show()")
C("fig.m8_safe_set(); plt.show()")
C("""
fig.learning_curves(); plt.show()
display(rs.search_summary())
print('M8: effect of the kernel length that has to be assumed (0.3 is used)')
display(rs.safe_sensitivity().groupby('ls_theta')[['violations', 'worst_error_cm', 'best_mean_cost']].median())
""")
M(r"""
**Findings**
- BO (1.02) and safe BO (1.06) clearly beat the other searches. **None beats the simple rule at 0.94, which needs no trial.**
- Safe BO exceeds 6 cm in 4.5 trials (median), BO in 18. **Safe BO makes unsafe trials rare, it does not exclude them:** it relies on an assumed kernel, and the last table shows how much depends on that assumption.
""")

M(r"""
## 7. When the delay drifts (M9)

M8 with a kernel in time, so that old trials count less. The delay moves from 8 to 12 steps during the 40 trials.
""")
C("""
display(rs.drift().groupby('time_kernel')[['final_cost', 'final_max_e_cm', 'violations']].median())
fig.m9_drift(); plt.show()
""")
M(r"""
**Finding: a trade-off.** Forgetting cuts the violations from 5 to 1, but the final gains are worse (1.43 against 1.13), because the safe set shrinks and the search stays near recent trials.
""")

M(r"""
## 8. Comparison of all methods

- **Tuning:** 0.10, 0.15, 0.20, 0.25 m/s on the three tuning shapes.
- **Held-out,** never used for tuning: three other speeds on these shapes, and all seven speeds on four other paths.
- **Robustness:** delay of 8 or 12 steps, pose noise, or an odometry that turns 1.047 times too much.

Search methods: median over the seeds.
""")
C("display(rs.final_summary().round(2))")
C("fig.final_speed(); plt.show()")
C("fig.final_robust(); plt.show()")
M(r"""
**Findings**
- The ranking carries over from tuning to held-out conditions. Fixed gains fail at higher speeds. (Held-out costs are lower because those paths are gentler: compare within a column.)
- With 12 steps of delay the current gains go from 0.88 to 1.18, the simple rule from 0.56 to 0.66; the controllers that slow down barely change.
- **An odometry error dominates everything:** cost about 7 for every method, since the controller follows a wrong pose perfectly well. The heading correction in `common/odom_correction.py` is what fixes it.
""")

M(r"""
## 9. More paths, obstacles and speeds

Four controllers, from the current one to the most complete, on 14 paths and 6 obstacle courses that were not used for any choice. Speeds go from 0.05 to 0.35 m/s; the robot's limit is 0.25.

**The controllers do not see obstacles.** They follow a path planned around them. The test is how much of the planned gap is left. The robot is a disc of radius 0.10 m. Errors are measured to the path line and include the start, so they are not comparable with section 8.
""")
C("display(rs.scenario_overview().round(2))")
C("fig.error_vs_speed(); plt.show()")
C("fig.path_heatmap(); plt.show()")
M("""
**Findings**
- The current gains are best near 0.15 m/s, where they were tuned, and get worse both slower and faster. The simple rule halves the error at 0.25 m/s; slowing makes it almost independent of the speed.
- With slowing, the average speed levels off near 0.15 m/s: a higher top speed gains little on paths full of turns.
- On steady circles the simple rule is **worse** than the current gains (radius 0.3 m: 4.2 against 2.1 cm), because a longer lookahead cuts the curve. Feedforward removes this.
""")
C("fig.courses_map(); plt.show()")
C("fig.clearance_vs_speed(); plt.show()")
C("""
d = rs.scenarios(); o = d[(d.kind == 'obstacles') & d.v.isin((0.10, 0.15, 0.20, 0.25))]
print('collisions / runs, 6 courses, 0.10 to 0.25 m/s')
display(o.groupby(['condition', 'controller']).collision.agg(['sum', 'count']).apply(lambda r: f"{r['sum']} / {r['count']}", axis=1).unstack().loc[list(scen.CONDITIONS)])
""")
M("""
**Findings**
- Without disturbance, only the current gains touch an obstacle, once, at 0.25 m/s. Their gap shrinks quickly above 0.20 m/s.
- Noise and a longer delay do not change the order. **An uncorrected odometry error does: half of the runs collide, whatever the controller.** Near obstacles, the pose matters more than the gains.
""")

M(r"""
## 10. Conclusions

**What can be said about the gains before driving**

Some methods only show that the gains worked in the runs that were tried. Others also prove something about runs that were not tried, as long as the robot meets certain conditions.

| Method | What is known about the gains | Holds only if |
| --- | --- | --- |
| M0 current gains, M1 simple search, M6 policy search, M7 BO | They did well in the runs that were tried. Nothing is proved for another speed, path or delay. | - |
| M2 delay margin, M3 simple rule | The robot does not start to swing more and more, up to a computed delay (simple rule: 16 steps). This says nothing about accuracy. | errors are small, speed and delay are constant |
| M5 certificate | The error stays below a computed bound, for example 4.7 cm at 0.15 m/s on a straight path, for any delay from 8 to 12 steps. | the path has no sudden change of curvature, the position is exact, the wheels do not slip |
| M8 safe BO | Each trial made during tuning probably stays under 6 cm. In practice, 2 to 7 of the 40 trials did not. | the GP describes the robot well |

M2 and M5 can check any gains, whichever method found them.

**What to try on the robot, in this order** (`on_robot/ROBOT_TESTS.md`)
1. Keep the heading correction on: without it, the odometry error hides every difference.
2. Simple rule at 0.15 m/s, where little should change, then at 0.20 and 0.25 m/s.
3. Simple rule with slowing.
4. Feedforward with slowing. Never feedforward without slowing.

**Main uncertainty: the delay.** The 10 steps come from tests on the robot at 0.15 m/s. Other recorded runs suggest 13 to 16 steps. The simple rule tolerates that; the current gains at 0.25 m/s (11 steps) do not, and the certificate (12) does not cover it.
""")

M(r"""
## 11. References

The methods above are short versions written for this robot, inspired by these papers. `paper_reproductions.ipynb` implements the papers on PID tuning as published (section in brackets).

| For | Paper |
| --- | --- |
| Model, lookahead | Hung et al., [A review of path following control strategies for autonomous robotic vehicles](https://arxiv.org/abs/2204.07319v1), 2022 |
| M2 | Wang et al., [Addressing Signal Delay in Deep Reinforcement Learning](https://proceedings.iclr.cc/paper_files/paper/2024/file/45cc967d7899616f51993b7b363d35b5-Paper-Conference.pdf), ICLR 2024 |
| M3 | Atoui et al., [Toward switching/interpolating LPV control: A review](https://www.sciencedirect.com/science/article/abs/pii/S1367578822000888), Annual Reviews in Control 2022 [9] |
| M3, M8 | König et al., [Safe and Efficient Model-free Adaptive Control via Bayesian Optimization](https://arxiv.org/abs/2101.07825v1), ICRA 2021 [3] |
| M3, M8 | Yang et al., [Bayesian Optimization Meets Hybrid Zero Dynamics](https://hybrid-robotics.berkeley.edu/publications/ICRA2022_Bayesian-Optimization_Cassie-Walking.pdf), ICRA 2022 [4] |
| M5 | Clark et al., [Provably correct sensor-driven path-following for unicycles using monotonic score functions](https://arxiv.org/pdf/2303.12182), 2023 |
| M5 | Yang et al., [Lyapunov-stable Neural Control for State and Output Feedback](https://proceedings.mlr.press/v235/yang24f.html), ICML 2024 |
| M5 | Dawson et al., [Safe Control With Learned Certificates](https://ieeexplore.ieee.org/abstract/document/10015199), IEEE T-RO 2023 |
| M6 | Romero et al., [Weighted Maximum Likelihood for Controller Tuning](https://arxiv.org/abs/2210.11087), ICRA 2023 [2] |
| M7 | van Niekerk et al., [AI based learning methods for the automatic tuning of fixed-parameter MIMO PID controllers](https://www.sciencedirect.com/science/article/pii/S0967066126000912), Control Engineering Practice 2026 [8] |
| M7, M8 | Stenger et al., [A Decade of Bayesian Optimization for Controller Tuning and Robot Learning](https://arxiv.org/abs/2609.09403), preprint 2026 |
| M8 | Fröhlich et al., [Contextual Tuning of Model Predictive Control for Autonomous Racing](https://arxiv.org/abs/2110.02710v2), IROS 2022 [5] |
| M8 | Bottero et al., [Information-Theoretic Safe Exploration with Gaussian Processes](https://neurips.cc/virtual/2022/poster/53116), NeurIPS 2022 [6] |
| M9 | Li et al., [Safe Time-Varying Optimization based on Gaussian Processes with Spatio-Temporal Kernel](https://proceedings.neurips.cc/paper_files/paper/2024/file/ad30b5f8274286c4ee12de843f03a07f-Paper-Conference.pdf), NeurIPS 2024 [7] |
""")

nbf.write(nb, pathlib.Path(__file__).resolve().parent / "pid_methods.ipynb")
