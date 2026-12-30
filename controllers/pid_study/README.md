# Tuning the PID path tracker

Which gains still work at speeds and on paths they were not tuned on, and what can be proved about them before driving? **All results are simulated**, on the
calibrated robot (10 steps of delay, fitted to real tests); none was measured on the robot.

- `pid_methods.ipynb`: comparison of the tuning methods. Start here.
- `paper_reproductions.ipynb`: eight published PID tuning methods applied to this robot.
- `on_robot/ROBOT_TESTS.md`: testing the PID versions on the real robot with the dashboard.

## Main findings

All PID versions below were tested in simulation on the same combinations of speed and path, none of which the searches used. Cost = RMS error in
cm + 0.5 x steering effort (lower is better).

**Prior work: settings chosen before this study.** No search was run for them here; they were only tested.

| PID version | Where the settings come from | Cost |
| --- | --- | --- |
| Current gains (kp 2.12, L 0.15 m) | tuned on the real robot at 0.15 m/s in 27 trials (`outputs/tuning_20261212_045521.yaml`) | 1.06 |
| **Simple rule** (kp 1.73, L = 1 s x v) | set beforehand, tested in simulation only | 0.65 |
| Simple rule + slowing in turns | same kp and L; limits its turns to 0.5 rad/s, half of what the robot can do | 0.50 |
| **Feedforward + slowing in turns** | same, plus the calibrated delay of 0.33 s | 0.34 |

**Gains searched in this study.** Every method gets 40 trials (median over 10 repeated searches). A trial is one simulated test of a set of gains at
one speed. It is unsafe if the robot strays more than 6 cm from the path at any moment: this is the risk of running the search on a real robot.

| Search method | Cost of the gains found | Unsafe trials, out of 40 |
| --- | --- | --- |
| Hill climb | 1.29 | 20 |
| Random search | 1.36 | 27.5 |
| Policy search | 0.91 | 13 |
| Bayesian optimization | 0.65 | 18 |
| Safe Bayesian optimization | 0.70 | 4.5 |

- **The fixed lookahead is the limit, not the search.** Scaling it with the speed is as good as the best search, without a trial, and
  tolerates the same delay (16 steps) at every speed.
- **Above that, the turn-rate limit is the bottleneck.** Slowing in turns removes it but takes more time. Feedforward only helps with slowing.
- **The error of the simple rule has a proved bound** (4.7 cm at 0.15 m/s on a straight path) for delays from 8 to 12 steps, except on
  paths whose curvature jumps, such as rounded corners. The search methods only show that their gains worked in the runs that were tried.
- **An uncorrected odometry error outweighs any choice of gains:** half of the obstacle runs then collide with every PID version.
- **To tune on the real floor,** start from simulated gains and allow about 10 small corrections per speed.
- **Main uncertainty:** recorded runs suggest a delay of 13 to 16 steps. The current gains tolerate only 11 at 0.25 m/s.

## Run

```
pip install -r requirements.txt -r controllers/pid_study/requirements.txt
python controllers/pid_study/run_study.py              # computes what is missing in results/ (from nothing: about 15 min on 14 cores)
python controllers/pid_study/run_papers.py             # same for the published methods (about 30 min)
python controllers/pid_study/build_notebook.py         # writes the notebooks, without outputs
python controllers/pid_study/build_papers_notebook.py
python -m nbconvert --to notebook --execute --inplace controllers/pid_study/pid_methods.ipynb controllers/pid_study/paper_reproductions.ipynb
```

`--quick` (`run_study.py` only) makes a short run in `results/quick/`. Stored results do not notice code changes: after editing a method, use
`--only <block> --recompute`, also for the blocks that depend on it.

## Files

| File | Content |
| --- | --- |
| `study_env.py` | simulated robot, speeds, paths, evaluation protocols, cache |
| `stability.py` | delay margin, certificate and its checks |
| `trackers.py` | simple rule with slowing, feedforward tracker |
| `optimizers.py` | search methods |
| `scenarios.py` | paths, obstacle courses and disturbances of section 9 |
| `papers/` | the published methods, and `landscape.py`, the table of simulated trials they use |
| `run_study.py`, `figures.py`, `build_notebook.py` | results, figures and text of `pid_methods.ipynb` |
| `run_papers.py`, `paper_figures.py`, `build_papers_notebook.py` | the same for `paper_reproductions.ipynb` |
| `on_robot/` | robot node, dashboard add-on, test paths, comparison of real and simulated runs |
| `docs/` | the papers (copyrighted: do not commit) |
| `results/` | stored results; `main_table.csv` is the full comparison |
