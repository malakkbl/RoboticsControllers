# Testing the new PID versions on the robot

What to run, in which order, and when to stop. Everything goes through the dashboard, with two extra menus: **PID version** and **speed**.
None of the new PID versions has been driven on the robot yet. The numbers below are predictions of the simulator.

| Name | What it does | Compared with now |
| --- | --- | --- |
| `current` | today's PID: kp 2.12, lookahead 0.15 m | the reference |
| `rule` | kp 1.73, lookahead = 1 s x speed | same path time, less error above 0.15 m/s |
| `rule_slow` | the rule, and it slows down before turns (to about 0.055 m/s in the tightest ones) | less error, more time |
| `ff_slow` | steers from the path's curvature and corrects the rest, also slows down | least error, more time |

## Before the first run

**Try it without the robot (10 minutes, recommended).** A container plays the Raspberry Pi. From the project folder, with Docker running:

```bash
dc() { docker compose -f dashboard/docker-compose.yml -f dashboard/test/docker-compose.test.yml -f controllers/pid_study/on_robot/docker-compose.study.yml "$@"; }
dc up -d --build        # open http://localhost:8080, address: fakepi, user: x, password: fake-pi
dc down -v              # when finished
```

Choose a path, a PID version and a speed, then Preview, Run and STOP. Go on to the robot only if STOP works here.

**On the robot**

1. Battery charged, at least 2 m x 2 m of free floor, nobody walking through it.
2. **One hand on the motor power switch during every run.** STOP goes over the Wi-Fi: without connection it does nothing.
3. Keep the heading correction in `ros/cc_robot_params.yaml` as it is. In the simulator an uncorrected heading hides every difference between PID versions.

## Start

```bash
docker compose -f dashboard/docker-compose.yml -f controllers/pid_study/on_robot/docker-compose.study.yml up -d --build
```

1. Open <http://localhost:8080> and **connect** as usual. This copies the code to the Pi.
2. **PID**, then **Start robot**. Wait for both lights, then switch the motor power on.
3. Choose the PID version and the speed in the new menus, then a path. **Upload** the test paths from `controllers/pid_study/on_robot/paths/`.
4. **Preview**: the simulator drives the chosen PID version at the chosen speed.
5. **Reset odometry**, put the robot on its start mark, then **Run on the robot**.
6. **Results so far** lists the finished runs.

The path starts where the robot stands and goes the way it faces. Up on the screen is ahead. Leave this space free:

| Path | Space needed, from the robot's centre |
| --- | --- |
| `small_square.csv` | 0.8 m ahead, 0.8 m to the left |
| `small_circle.csv` | 0.4 m ahead and behind, 0.8 m to the left |
| `small_figure8.csv` | about 0.5 m ahead and behind, 0.5 m to each side |
| `course_one_box.csv` | 2.8 m ahead, 0.4 m to the left |
| `course_slalom.csv` | 2.9 m ahead, 0.4 m to the right |

Add 0.3 m on every side for the robot itself (radius 0.10 m) and for errors.

## Step 1. Wheels lifted (once)

`rule_slow` and `ff_slow` turn the inner wheel very slowly, down to about 0.01 m/s. Put the robot on a stand and run `small_square` with `ff_slow` at 0.15 m/s.

- **Good:** both wheels keep turning in the corners.
- **Not good:** a wheel stops or jerks. Then test only `current` and `rule` on the floor.

With lifted wheels the robot believes it drives, so the run looks normal on the screen.

## Step 2. The square, at 0.15 m/s, then faster

Run every line **three times** from the same mark, resetting the odometry each time. Go one line down only if the line before was good.

| Order | PID version | Speed | Predicted RMS / largest error | Predicted time | Stop the test if the largest error exceeds |
| --- | --- | --- | --- | --- | --- |
| 1 | `current` | 0.15 | 0.2 / 0.6 cm | 26 s | 5 cm |
| 2 | `rule` | 0.15 | 0.3 / 0.6 cm | 26 s | 5 cm |
| 3 | `rule_slow` | 0.15 | 0.2 / 0.4 cm | 30 s | 5 cm |
| 4 | `ff_slow` | 0.15 | 0.1 / 0.2 cm | 30 s | 5 cm |
| 5 | `rule` | 0.20 | 0.4 / 0.8 cm | 20 s | 5 cm |
| 6 | `current` | 0.20 | 0.8 / 1.9 cm | 20 s | 6 cm |
| 7 | `rule` | 0.25 | 1.0 / 2.4 cm | 16 s | 6 cm |
| 8 | `rule_slow` | 0.25 | 0.2 / 0.4 cm | 27 s | 6 cm |
| 9 | `ff_slow` | 0.25 | 0.1 / 0.2 cm | 27 s | 6 cm |
| 10 | `current` | 0.25 | 3.3 / 6.3 cm | 18 s | 10 cm |

Real errors will be larger than predicted. At 0.15 m/s, differences below about 0.5 cm mean nothing: the first real comparison is lines 5 and 6.
Press STOP whenever the robot swings from side to side with growing swings.

**Line 10 is optional and the riskiest.** The recorded runs of this robot suggest a delay of 13 to 16 control steps (0.43 to 0.53 s), more than the 10 steps
of the simulator. With the current gains at 0.25 m/s, more than 11 steps can make the robot swing. The rule tolerates 16 steps at every speed.

## Step 3. Figure-8 and circle

Same table order, with `small_figure8.csv`, then `small_circle.csv`, at 0.15 and 0.25 m/s. All predictions:

```bash
python controllers/pid_study/on_robot/compare_runs.py --predict
```

On the circle, expect `rule` to be slightly **worse** than `current` at 0.20 m/s and above: a longer lookahead cuts the curve.

## Step 4. Obstacles, last

The robot does **not** see obstacles. It follows a path planned around them, so they must stand exactly where the path expects them. Use empty cardboard boxes.
Positions are in metres from the robot's centre at the start, x ahead and y to the left.

- `course_one_box.csv`: one box covering x = 1.15 to 1.65 and y = -0.20 to 0.24.
- `course_slalom.csv`: four objects at most 10 cm wide, at x = 0.70, 1.30, 1.90 and 2.50, all at y = -0.20.

Drive each course once without the objects, look at the largest error, and place them only if it is below 5 cm.

## Step 5. Compare

The runs are on the Pi in `~/malak_pid/outputs/`. Copy the folder to this computer (with your user and address), then compare:

```bash
scp -r <user>@<address>:malak_pid/outputs outputs/from_robot
python controllers/pid_study/on_robot/compare_runs.py outputs/from_robot
```

You get a table and a figure with, for each run, the error, the simulator's prediction for the same run, and the **measured delay**. The delay is the most useful number:
if it stays near 14 at every speed, the simulator should be recalibrated before trusting its predictions at 0.25 m/s.

**These errors are what the robot believes**, from its corrected wheel odometry. To measure the real error of one run, use the LiDAR check of `Hardware.md`, section 4
("LiDAR 3"), and replace its middle command by the one below.

## Without the dashboard

In a terminal on the Pi, with the robot's software running as in `Hardware.md`, section 2:

```bash
cd ~/malak_pid
python3 controllers/pid_study/on_robot/study_pid_node.py --ros-args --params-file ros/cc_robot_params.yaml \
    -p path_file:=controllers/pid_study/on_robot/paths/small_square.csv -p path_frame:=robot_start \
    -p variant:=rule -p v_ref:=0.15 -p log_file:=outputs/dash_square_rule.csv
```

`Ctrl+C` stops it. Add `-p dry_run:=true` to compute everything without moving.

## If something goes wrong

| Symptom | What to do |
| --- | --- |
| No PID version menu on the page | the normal dashboard is running: `docker compose -f dashboard/docker-compose.yml down`, then the start command above |
| "The study add-on no longer fits dashboard/server.py" | the dashboard's code has changed; the run is refused on purpose. `NODE` in `study_dashboard.py` must match its start command |
| The robot stops in a corner with a slowing PID version | the wheels do not turn that slowly: use `rule` |
| The robot stops before the end | the pose was lost, or the time limit was reached (1.6 x the planned time + 20 s): read the log on the page |
| Every PID version misses the start mark at the end by the same amount | an odometry problem, not a gain problem: `Hardware.md`, section 4 |
| Connecting takes very long | the **normal** dashboard copies all of `controllers/`, including the 60 MB of papers in `pid_study/docs/`. Move that folder out of `controllers/`, or use the start command above, which skips it |

## What has been checked, and what has not

`python controllers/pid_study/on_robot/test_on_robot_files.py` runs the node and the dashboard add-on against stand-ins for ROS and for the Pi. **Not checked:** the real robot,
a real ROS installation, the Docker containers and the page in a browser. That is what the first section is for.
