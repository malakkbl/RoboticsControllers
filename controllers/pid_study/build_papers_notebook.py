"""Generates paper_reproductions.ipynb. Run from anywhere, then execute it:
    python controllers/pid_study/build_papers_notebook.py
    python -m nbconvert --to notebook --execute --inplace controllers/pid_study/paper_reproductions.ipynb
"""
import pathlib

import nbformat as nbf

nb = nbf.v4.new_notebook()
M = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
C = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

M(r"""
# Published PID tuning methods on this robot's problem

Eight papers, one per section: the idea, how it is applied to the path tracker, the result, and its use for this robot. The algorithms follow the papers' equations; the papers' own robots are replaced by ours.

**All results are simulated; nothing was measured on the robot.**

## 1. Common setup

| Symbol | Meaning |
| --- | --- |
| $k_p$, $L$ | the gains to tune: proportional gain [1/s] and lookahead distance [m] |
| $J$ | cost of a trial: RMS error in cm + 0.5 x steering effort. Lower is better |
| $g$ | safety margin: 6 cm minus the largest error. $g \ge 0$ is safe |
| GP | Gaussian process: predicts a value **and** its uncertainty ($\mu$, $\sigma$) |
| BO | Bayesian optimization: choose the next trial with a GP fitted to the trials so far |

**Trials are read from a table** of 27 962 simulated ones (31 values of $k_p$ x 41 of $L$ x 22 versions of the robot), plus a little noise. Every method therefore sees the same robot, and its result can be compared with the true optimum, which it does not know. Results are medians over 10 seeds unless stated otherwise.

**Versions of the robot:** *calibrated* (10 steps of delay, 0.33 s); *without delay*; and a *second simulator* with 14 steps of delay and pose noise. The last one plays the real robot where a paper goes from simulation to reality, because recorded runs suggest a delay of 13 to 16 steps.
""")
C("""
import sys, pathlib
root = next(p for p in (pathlib.Path.cwd(), *pathlib.Path.cwd().parents) if (p / 'config.yaml').exists() and (p / 'controllers').is_dir())
sys.path.insert(0, str(root))
from controllers.pid_study import run_papers as rp, paper_figures as fig
from controllers.pid_study.study_env import *
import matplotlib.pyplot as plt
pd.set_option('display.width', 200, 'display.max_columns', 30, 'display.precision', 3)
""")

M(r"""
## 2. Weighted maximum likelihood (Romero et al., ICRA 2023)

**Idea.** Draw gains from a Gaussian, weight them by $d_i=e^{-\beta J_i}$, fit the Gaussian again, repeat. Learn first in a simple simulator, then in a detailed one:

$$\mu=\frac{\sum_i d_i\theta_i}{\sum_i d_i},\qquad \sigma^2=\frac{\sum_i d_i(\theta_i-\mu)^2}{\sum_i d_i-\sum_i d_i^2/\sum_i d_i}$$

**Here.** $\theta$ = ($k_p$, $L$) at four speeds. Simple simulator: no delay. Detailed: calibrated. 30 episodes of 16 trials in each, as in the paper.
""")
C("""
display(pd.DataFrame(rp.wml()).groupby('method')[['cost', 'within_limit']].median()); fig.wml(); plt.show()
""")
M(r"""
**Result.** Starting in the simple simulator helps, as in the paper: 1.01 against 1.32 with the same number of detailed trials. The jump at episode 31 is the delay appearing.

**For this robot.** 480 detailed trials are only possible in simulation, and the simple rule ($k_p=1.73$, $L=1\,\mathrm{s}\times v$) gets 0.94 on the same table without any.
""")

M(r"""
## 3. GoOSE, safe adaptive tuning (König et al., ICRA 2021)

**Idea.** Retune when the conditions change, without trying dangerous gains. One GP predicts the cost, another the margin $g$. The *safe set* has $\mu_g-3\sigma_g\ge0$. The *optimistic set* contains gains that one good observation could prove safe. The algorithm picks the most promising optimistic gains and, if they are not safe yet, first tests a safe neighbour that could prove them safe.

**Here.** The changing condition is the speed: 0.15, 0.25, then 0.15 m/s again, 60 trials each. Baseline as in the paper: constrained BO (CBO), which avoids risky trials but does not refuse them.
""")
C("""
d = rp.goose(); d['unsafe'] = d.g < 0
print('unsafe trials per phase of 60'); display(d.groupby(['method', 'phase', 'seed']).unsafe.sum().groupby(['method', 'phase']).median().unstack())
print('best safe cost per phase'); display(d[~d.unsafe].groupby(['method', 'phase', 'seed']).cost.min().groupby(['method', 'phase']).median().unstack())
fig.goose(); plt.show()
""")
M(r"""
**Result.** The paper's claim holds: about 2 unsafe trials out of 180, against 30. Back at 0.15 m/s, it remembers and takes no new risk. The price is a slightly worse optimum (0.70 against 0.65), because some good gains are never proved safe.

**For this robot.** The best choice here for repeated tuning on the floor. It makes unsafe trials rare, not impossible: the two that happened were at 0.25 m/s.
""")

M(r"""
## 4. Simulation first, then corrections (Yang et al., ICRA 2022)

**Idea.** Do the long search in simulation. On the robot, learn only small corrections, where the probability of being safe is at least 95 %.

**Here.** 100 simulated trials at 0.15 m/s, 25 at each other speed, then 10 corrections per speed on the second simulator.
""")
C("""
display(rp.cassie().groupby(['method', 'v'])[['cost', 'violations']].median().unstack()); fig.cassie(); plt.show()
""")
M(r"""
**Result.** The corrections lower the cost by 11 to 23 %, with 0 to 1 unsafe trials out of 10. Ten trials without simulation give worse gains and 3 to 8 unsafe trials.

**For this robot.** The procedure to use for tuning on the floor: start from simulated gains, allow small changes only.
""")

M(r"""
## 5. Contextual tuning (Fröhlich et al., IROS 2022)

**Idea.** The best gains depend on conditions that nobody tells the robot, but that leave traces in its logs. A small linear model of the difference between expected and measured motion gives the *context* $c$; one GP over (gains, context) then reuses what was learned in other conditions:

$$\omega_{\text{measured}}-\omega_{\text{expected}}\approx c_1\,\omega_{cmd}+c_2\,\Delta\omega_{cmd}$$

$c_1$ is the turn gain error, $c_2$ the delay error in steps.

**Here.** Four conditions in random order, 25 trials each: delay 8 or 14 steps, turn gain 1.0 or 0.7.
""")
C("""
d = rp.contextual()
print('context from the logs (true c1: 0 or -0.3; true c2: -2 or 4 times the turn gain)'); display(d[d.method == 'contextual'].groupby(['d', 'gain'])[['c1', 'c2']].agg(['mean', 'std']))
n = d.groupby(['method', 'phase', 'seed']).n.min(); hit = d[d.ratio <= 1.10].groupby(['method', 'phase', 'seed']).n.min().reindex(n.index)
print('trials to come within 10 % of the optimum (26: not reached)'); display(hit.fillna(26).groupby(['method', 'phase']).median().unstack())
fig.contextual(); plt.show()
""")
M(r"""
**Result.** Confirmed. The logs give the turn gain almost exactly and the delay to about half a step. The contextual version gets faster with every condition (10.5 to 6.5 trials). Restarting needs about 10 every time; ignoring the context usually fails.

**For this robot.** The useful part is the context: **the delay can be read from a normal run**, which `on_robot/compare_runs.py` does. The tuning itself has no safety limit.
""")

M(r"""
## 6. ISE, information-theoretic safe exploration (Bottero et al., NeurIPS 2022)

**Idea.** To enlarge the known safe set, measure the safe point $x$ that tells the most about whether some other point $z$ is safe. Older methods (StageOpt) need a Lipschitz constant $L$, a bound on how fast the margin can change. ISE does not. With $c_1=1/(\pi\ln2)$, $c_2=2c_1-1$, $\rho$ the correlation of $x$ and $z$, and $\sigma_\nu$ the noise:

$$I(x,z)=\ln 2\left[e^{-c_1\frac{\mu_z^2}{\sigma_z^2}}-\sqrt{\frac{\sigma_\nu^2+\sigma_x^2(1-\rho^2)}{\sigma_\nu^2+\sigma_x^2(1+c_2\rho^2)}}\;e^{-c_1\frac{\mu_z^2}{\sigma_z^2}\frac{\sigma_\nu^2+\sigma_x^2}{\sigma_\nu^2+\sigma_x^2(1+c_2\rho^2)}}\right]$$

**Here.** The paper's two numerical tests (its figures 3a and 3b, with 12 and 10 runs of 60 trials) and this robot. Points are searched on a grid, the paper uses gradients.
""")
C("""
p = rp.ise_fig3(); q = p[p.n.isin([10, 20, 40, 60])].assign(found=100 * p.found)
print('found safe [%], mean over the runs'); display(q.groupby(['figure', 'method', 'n']).found.mean().unstack())
fig.ise(); plt.show()
""")
M(r"""
**Result: mixed.**
- **Fig. 3b agrees with the paper:** ISE is slightly ahead.
- **Fig. 3a does not:** the paper finds ISE at least as good as the others, here it finds a third less. It makes 85 % of its trials right next to an earlier one (heuristic: 62 %), so it sharpens the known border instead of moving outwards. A finer grid does not change this. The paper's gradient search may avoid it; that is not tested.
- **On this robot** the methods are equal, and about one trial in ten is unsafe with each, because the real margin is less smooth than the GP assumes.

**For this robot.** No reason to prefer it.
""")

M(r"""
## 7. TVSafeOpt, for a robot that changes (Li et al., NeurIPS 2024)

**Idea.** SafeOpt keeps every point once proved safe, which becomes wrong if the robot changes. TVSafeOpt adds time to the kernel, $k_x(x,x')\,k_t(t,t')$, and widens old bounds at every step, so its safe set can shrink.

**Here.** The delay grows from 8 to 14 steps during 60 trials at 0.20 m/s. The method must be given the largest change per step; it gets the true one, which is in its favour.
""")
C("""
d = rp.tvsafe()
t = d[d.t.isin([10, 30, 59])].groupby(['method', 't'])[['unsafe_in_set', 'rec_cost', 'best_cost']].median(); t['unsafe trials so far'] = [d[(d.method == m) & (d.t <= k)].groupby('seed').violation.sum().median() for m, k in t.index]
display(t); fig.tvsafe(); plt.show()
""")
M(r"""
**Result: half confirmed.** At the end a third of SafeOpt's "safe" set is unsafe, against 1 % for TVSafeOpt. **But both make 6 unsafe trials out of 59:** TVSafeOpt has to keep exploring at the edge of its set, where small model errors are enough.

**For this robot.** Not worth it: the simple rule stays stable up to 16 steps of delay without retuning.
""")

M(r"""
## 8. PSO, BO and PPO compared (van Niekerk et al., Control Engineering Practice 2026)

**Idea.** Three tuners, each with a long tuning on a model and then 40 trials on the plant: **PSO** (a swarm of gain sets that moves towards the best ones), **BO** with expected improvement, and **PPO** (a small network that maps the operating point to gains).

**Here.** Operating point = speed, model = calibrated simulator, plant = second simulator. Settings from the paper's tables. The right-hand figure skips the model, to show what it brings.
""")
C("""
d = rp.ai_comparison(); d['above_optimum_%'] = 100 * (d.cost / d.optimum - 1)
display(d.groupby(['start', 'method', 'trials', 'seed']).agg({'above_optimum_%': 'mean', 'over_limit': 'sum'}).groupby(['start', 'method', 'trials']).median().unstack()); fig.ai_tuners(); plt.show()
""")
M(r"""
**Result.** BO is best, as in the paper: within 1 % of the optimum after 40 trials, with or without the model. PSO stays 8 % above. PPO depends entirely on the model.

**For this robot.** The paper calls BO safe; here half of its trials exceed 6 cm, because it does not know the limit. Use it in simulation, or with a safety constraint (sections 3 and 4).
""")

M(r"""
## 9. Gains that change with the speed (Atoui et al., Annual Reviews in Control 2022)

**Idea.** Gains that are stable at every fixed speed can be unstable while the speed changes. A Lyapunov function $V=x^\top P x$ that always decreases excludes this:

- **Theorem 1:** one $P$ for all speeds; any speed change is allowed.
- **Theorem 2:** $P(v)$ depends on the speed; needs a bound on its changes (20 % per second, as in the slowing PID versions).
- **Theorem 4:** switching between fixed gain sets is stable if the switches are rare enough (average dwell time).

**Here.** In discrete time, with 10 or 12 steps of delay in the state. A solver finds $P$, numpy checks every condition again.
""")
C("""
display(rp.lpv_limits())
display(pd.DataFrame([dict(table=r['name'], delay=r['delay'], interpolated_proved=r['interpolated'], switching_needs_dwell_s=r['switched'] and r['switched']['dwell_s']) for r in rp.lpv_tables()]))
""")
M(r"""
**Result.**
- **Current gains:** proved up to 0.28 m/s with 10 steps of delay, only 0.22 m/s with 12.
- **Gains per speed, interpolated:** proved from 0.10 to 0.25 m/s with 10 and 12 steps. The same holds for the simple rule.
- **Switching** needs 2 to 9 s between switches.

**For this robot.** Interpolate, never switch. The proofs cover small errors, without the turn-rate limit.
""")

M(r"""
## 10. Conclusions

| To... | Use | Because |
| --- | --- | --- |
| choose gains without trials | the simple rule, $k_p=1.73$, $L=1\,\mathrm{s}\times v$ | within 3 % of the best gains per speed (0.94 against 0.91) |
| improve them on the floor | simulation, then about 10 small corrections per speed (section 4) | 11 to 23 % better, 0 to 1 unsafe trials out of 10 |
| retune often | GoOSE (section 3) | about 2 unsafe trials out of 180, against 30 |
| notice that the robot has changed | the context from the logs (section 5) | gives the delay and the turn gain |
| change gains with the speed | interpolation (section 9) | proved for 10 and 12 steps of delay |

The benefit of the corrections depends on how much the real robot differs from the simulator, first of all in its delay. `on_robot/ROBOT_TESTS.md` explains how to measure it.
""")

nbf.write(nb, pathlib.Path(__file__).resolve().parent / "paper_reproductions.ipynb")
