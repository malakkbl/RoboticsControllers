# LiDAR and the PID: what exists, what waits for the robot, what comes next

State on 2026-12, branch `pid-refinement` (not merged into `main`). Tested in simulation and then on the robot (see "Measured on the robot"). The commands to run the LiDAR tools are in `Hardware.md`, section 4.

## Why this exists

- The PID never used the LiDAR. It only uses the wheel-odometry pose (`/odometry/filtered`). `lidar:=false` in `Hardware.md` is only a switch of the robot's LiDAR *driver*.
- The symbolic team measured with the LiDAR (12 Dec, on their floor) that the CC robot **turns about 4.5 % less than its wheels say** (real / odometry = 0.949 to 0.963, every kind of turn, both directions). Straight distances are right.
- Consequence for the PID: a circle of 360 degrees in the odometry is about 344 degrees in reality, so the real path does not close (about 10 to 20 cm short, depending on the circle). The tuning scores also use that odometry.
- So we measure the error on the PID's own motions with the LiDAR, and correct the PID's pose with a factor (`heading_scale`). The LiDAR is not needed while the PID drives.

## 1. Implemented

### 1a. Measuring the odometry with the LiDAR, and the correction

| File | What it does | Origin |
|---|---|---|
| `ros/odom_check.py` | spin test: the robot drives or turns until the odometry says N turns; the LiDAR scans before and after give the real turn; prints `real / odometry` | symbolic team, copied unchanged (LF line endings) |
| `ros/pid_scan_truth.py` | `mode:=start` / `end`: a scan before a PID run and one after; prints the real move (LiDAR), what the PID believed (from the run log) and the raw odometry, the differences, the turn ratio, and a trust check. `mode:=calib`: measures the LiDAR's **mounting angle** from a straight 1 m drive | new |
| `common/scan_compare.py` | the math behind it, without ROS | new |
| `common/scan_icp.py`, `common/scan_rotation.py` | scan matching and the turn between two scans (numpy only, no SLAM, no map) | symbolic team, copied |
| `common/odom_correction.py` | `HeadingCorrection`: every heading change of the odometry is multiplied by `heading_scale`; distances are kept | symbolic team, copied |
| `heading_scale` option in `ros/pid_node.py` and `ros/tune_node.py` | applies the correction to the pose the controller sees; **default 1.0 = off** | new |
| `ros/cc_robot_params.yaml` | LiDAR settings for the tool (`lidar_yaw: 1.1`, measured on 2026-12-16 after remounting; it was -94.9 before) and a comment on where to put `heading_scale` | changed |

### 1b. Prepared for the re-tuning (simulator and tuner)

| File | What it does |
|---|---|
| `common/robot.py`, `common/runner.py` | the simulator can model the robot's flaw: `robot.odo_turn_gain` (default 1.0 = none; 1.047 = the CC robot) makes the measured pose come from an odometry that over-reports turns. `run(..., heading_scale=...)` applies the correction. The log has `cte` (real error) and `cte_belief` (error of the pose the controller saw) |
| `common/tuning.py`, `ros/tune_node.py`, `config.yaml` | the tuner can also tune the **lookahead** and the **cross-track gain** (`tuning.tune: [kp, kd, lookahead]`, bounds in `tuning.bounds`). Default stays `[kp, kd]` |
| `common/sim_eval.py` | "drive the three shapes in the simulator and score them", shared by the tools below; can model a different robot, score the real or the believed error, apply the correction |
| `tools/tune_sim.py` | the tuning in the simulator; new options `--tune`, `--odo-turn-gain`, `--heading-scale`, `--score` |
| `tools/calibrate_sim.py` | replays the gains of a **real** tuning log in the simulator and finds the simulated robot that fits the real numbers best |
| `tools/sim_search.py` | a robust search in the simulator: many candidates, each tried on several variants of the robot |
| `common/fake_world.py`, `ros/fake_robot.py` | a made-up room, LiDAR and truth topic, odometry that over-reports turns: for tests without the robot |

### 1c. Tests

`tests/test_lidar_check.py` (the math and the simulator flaw), `tests/test_tuning.py` (the tuner, now also with the lookahead), `tests/ros_lidar_check.py` (everything together, in Docker, about 3 minutes). In the end-to-end test, with the same flaw as the robot:

| | No correction | `heading_scale 0.955` |
|---|---|---|
| Real robot closes the circle? | no, 22 cm short | yes, 5 cm |
| The tool's real move against the true pose | within 0.1 cm | within 0.1 cm |
| Turn ratio the tool reports | 0.954 | 1.003 |
| PID belief against reality | not checked | 2.5 cm, 1.2 degrees |

`odom_check`, on the exact motion of the tuning circle (0.15 m/s, 0.375 rad/s), measured 0.960 and 0.953 for a simulated 0.955. The mounting-angle calibration measured 30.5 and -94.4 degrees for simulated LiDARs turned by 30 and -94.9 degrees.

## 2. What the simulator already tells us (prepared without the robot)

These are **predictions by a simulator**, not measurements. Run commands (Docker image `pid-ros`, see `Hardware.md`; any Python with numpy and pyyaml works too):

```bash
docker run --rm -v "$PWD":/app pid-ros python3 tools/calibrate_sim.py results/tune_full.log     # about 1 min
docker run --rm -v "$PWD":/app pid-ros python3 tools/sim_search.py                              # about 30 s
```

### 2a. Can the simulator be trusted? (calibration against the real tuning run)

The 22 evaluations of the real tuning run (gains, and the error and steering jitter per shape) were replayed in the simulator, for 180 simulated robots. Scored on the pose the controller saw, as on the robot.

| | Fit error | Median error of the rms distance | Rank agreement (Spearman) |
|---|---|---|---|
| The simulator as assumed in `config.yaml` (noise x1, delay 2 steps) | 1.46 | 10 % | 0.93 |
| **The best simulated robot** (noise 0, delay 10 steps) | **0.07** | **2.5 %** | **0.995** |

So with the right settings the simulator ranks all 22 evaluations like the real robot did, with errors of a few percent. What the fit says about the robot:
- **The pose is practically noise-free** (the filtered odometry), much smoother than the noise assumed in `config.yaml`.
- **The loop behaves like about 10 control steps of delay (0.33 s)**, not the 2 steps (66 ms) assumed. This is an *effective* delay: command path, motor response and the odometry filter together. It explains why a high `kp` did badly.
- The acceleration limit `alpha_max` has no effect on the fit (1.5 to 6 give the same result).

Limits of this trust: the real run only varied `kp` and `kd`, at lookahead 0.30 and speed 0.15. Predictions for other lookaheads or speeds are extrapolations that the robot still has to confirm.

### 2b. What a robust simulator search suggests

Candidates were tried on seven variants of the calibrated robot (more and less delay, a noisier pose, the turn flaw with and without the correction, a higher speed), scored on the **real** pose. Cost: about 2 means about 2 cm of real error plus a little steering jitter.

| Variant | Earlier values (kp 0.938, kd 0.0375, lookahead 0.30) | Best found (kp 1.7, kd 0, lookahead 0.20) |
|---|---|---|
| calibrated robot | 2.36 | **0.90** |
| more delay (+3 steps) | 2.18 | 1.00 |
| less delay (-3 steps) | 2.51 | 1.02 |
| noisier pose | 2.58 | 1.12 |
| turn flaw, **not** corrected | 5.36 | 4.23 |
| turn flaw, corrected (`heading_scale 0.955`) | 2.36 | 0.90 |
| faster (0.20 m/s) | 2.80 | 1.03 |
| **mean / worst** | 2.88 / 5.36 | **1.46** / 4.23 |

What it suggests:
- **The heading correction matters most:** with the flaw and no correction, the real error is about 4 to 5 times larger than with it, and no choice of gains can fix that (4.2 against 0.9). The tuning scores of the robot cannot show this, because they use the believed pose.
- **A shorter lookahead (about 0.20 m) together with a higher `kp` (about 1.7)** does better than the values now in `config.yaml`, and stays good on every variant.
- **The cross-track gain adds almost nothing** (mean 1.46 to 1.43, run with `--tune kp,kd,lookahead,xkp`): leave it off.

## Measured on the robot (2026-12-16)

LiDAR remounted with its arrow forward: mounting angle **+1.1 degrees** (match 1.9 cm).

| Test | real / odometry |
|---|---|
| spin test, counter-clockwise | 0.950 (match 8.8 cm, above the 5 cm limit) |
| spin test, clockwise | 0.961 (match 4.7 cm) |
| PID circle, radius 0.6 m, no correction | 0.940 |
| PID circle with `heading_scale 0.955` (raw odometry against LiDAR) | 0.938 |

PID circle, real end against what the PID believed: **19.6 cm and 21.8 degrees without the correction, 3.6 cm and 5.7 degrees with 0.955.** Value now set in `ros/cc_robot_params.yaml`: `heading_scale: 0.945`.

With `heading_scale 0.945`, one run each:

| Path | PID belief against reality | Raw odometry against reality |
|---|---|---|
| square | **2.0 cm, 4.0 degrees** | 26.2 cm, 19.4 degrees |
| figure-8 | **14.7 cm, 8.7 degrees** | 18.2 cm, 12.2 degrees |

(The "real turn / believed turn" line means nothing for the figure-8, which has no whole turns.) The square is fixed. The figure-8 is only partly improved: it turns both ways, and one factor may not fit both directions (in the spin test clockwise was 0.961, counter-clockwise 0.950). The repeat of the figure-8 gave 17.3 cm and 10.4 degrees, the same direction again: the robot really turns further to the right than the PID believed.

So the correction now has **separate factors**: `heading_scale: 0.937` (left turns) and `heading_scale_right: 0.970` (right turns), set in `ros/cc_robot_params.yaml`. They are estimates from these runs (left from the circles and the square, right from the two figure-8 runs) and still need a figure-8 check on the robot, then the re-tuning.

Figure-8 with 0.937 / 0.970: 10.7 cm and +5.4 degrees. The heading error changed sign (slightly over-corrected), so the factors were set between the two tries: **left 0.940, right 0.961** (these are also the circle's left ratio and the clockwise spin-test ratio).

Figure-8 with 0.940 / 0.961: **11.5 cm and 1.9 degrees** (raw odometry: 17.1 cm, 7.9 degrees). Calibration stops here. Next: the re-tuning on the robot, starting from the simulator candidate (`kp 1.7`, `kd 0`, lookahead 0.20, now in `config.yaml`).

### Re-tuning on the robot (with the correction on)

`tune_node`, 0.15 m/s, tuning `kp`, `kd` and lookahead, started from the simulator's candidate. It finished after its confirmation runs:

| | kp | kd | lookahead | cost |
|---|---|---|---|---|
| start (simulator candidate) | 1.7 | 0 | 0.20 m | 1.07 |
| **best** (now in `config.yaml`) | **2.12** | **0** | **0.15 m** | **0.78** |

Distance to the path with the best values was 0.3 to 0.8 cm RMS. These are distances **as the PID believes them** (corrected odometry), not measured by the LiDAR. LiDAR check with these gains (figure-8, one run): the end position was **1.4 cm** from where the PID believed (raw odometry: 27.1 cm), but the heading was **8.0 degrees** off (raw: 17.0). With the same correction factors an earlier run gave 1.9 degrees, so on the figure-8 the heading is not repeatable to better than roughly 10 degrees. The cause is not known.

## 3. Still open

- The figure-8 heading is only repeatable to about 10 degrees, cause unknown. Repeating each check a few times would show how large the run-to-run spread is.
- The correction factors were measured on one floor, at 0.15 m/s. Re-check them (LiDAR 3 in `Hardware.md`) on another floor or at another speed.
- With the new gains only the figure-8 was checked with the LiDAR, not the circle or the square.
- The simulator's effective delay of about 10 control steps was not measured directly on the robot.

## 4. Possible next steps

- Set `robot.odo_turn_gain` in `config.yaml` to the inverse of the measured ratio, then run `tools/calibrate_sim.py` on the new tuning result and `tools/sim_search.py` again.
- If more accuracy is needed: a LiDAR position fix between shapes (section 5), or scoring the tuning with the LiDAR's real error instead of the odometry's belief.

## 5. Not planned: the PID reading the LiDAR while it drives

Reasons:
- **Motion distorts a scan.** The LiDAR turns at 10 Hz, so one scan takes 0.1 s. At 0.375 rad/s the robot turns about 2 degrees during it (about 7 cm of error at 2 m range). The symbolic team's position fix only works while the robot stands still.
- **Delay in a feedback loop.** The PID runs at 30 Hz. A pose from scan matching arrives late, and a late pose in a feedback loop can make it unstable. The calibration above suggests the loop already has about 0.3 s of effective delay.
- **A wrong match jumps the pose.** Scan matching can slide along walls that look alike (noted in `scan_icp.py`). The symbolic code rejects poor matches and large jumps, which is safe at a standstill but harder to do while moving. A jump makes the robot veer.
- **It needs a static, structured room,** and the robot's own SLAM is not running.
- **The benefit is probably small after the heading fix.** The symbolic team saw about 15 cm of drift over 7.7 m of driving with about 19 rad of turning. Our shapes are about 3 m with about 6 rad, roughly a third of that (a rough scaling), and most of it is the turn factor that `heading_scale` removes. See "Measured on the robot" for what remains.

If it is wanted later:
- **Stop-and-fix between shapes:** re-use the symbolic team's localizer (`common/lidar_localizer.py` on their branch) while the robot stands still between shapes. Low risk.
- **A SLAM-based pose:** the robot's launch can run SLAM (`slam:=true`), and `tf_to_pose` then publishes `/robot_pose` at 10 Hz. Our nodes can read it with `-p pose_topic:=/robot_pose -p pose_type:=PoseStamped`, without code changes. The symbolic team found the LiDAR mounted turned by about -95 degrees while the robot's model file (URDF) says 0, and think that is why SLAM did not correct the turns. This would need the URDF fixed, and the load of SLAM on the Pi and the 10 Hz pose are untested. An experiment, not a plan.
