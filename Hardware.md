# Running the PID on the real robot

Status: the code is ready and tested in Docker against a fake robot (see the end of this file). It has **not** been run on a real robot yet.

Two ways, pick the first one that works:

1. **Part 1: SSH** into a robot (ours or the professor's) and run from your laptop.
2. **Part 2: no SSH**: our own Raspberry Pi 4 with a screen and keyboard, run from the Pi itself.

---

## Part 1: SSH (ours or the professor's robot)

The steps are the same for both. If it is the professor's robot: keep our files in our own folder, do not edit his workspace, and do not commit the SSH details to the repo.

### 1. Make sure you are connected
```bash
ssh <user>@<address>
whoami && hostname              # shows who and where you are: you are on the robot
```
Cannot connect? Check, in this order: same network as the robot, correct address (`ping <address>`), correct user and password. If it still fails, go to Part 2.

### 2. Look around (read-only, changes nothing)
```bash
echo $ROS_DISTRO                 # empty? run: source /opt/ros/*/setup.bash
ros2 node list                   # empty = the robot software is not running: ask how to launch it
ros2 topic list
ros2 topic info /robot_pose -v   # message type of the pose, and who publishes it
ros2 topic info /cmd_vel -v      # message type of the speed command, and who listens
ros2 topic hz /robot_pose        # pose rate (Ctrl+C to stop)
python3 -c "import numpy, yaml; print('ok')"
```
Write the answers in the "Results" block at the bottom. If a topic name or message type differs from the defaults (`/robot_pose` as `PoseStamped`, `/cmd_vel` as `Twist`), you only pass parameters in step 4, no code changes.

If it is the professor's robot, also ask him: how to stop the robot in an emergency, and whether the joystick override is active.

### 3. Copy our code to the robot
From the laptop, in the folder that contains the project:
```bash
rsync -av --exclude '.git' --exclude 'notebooks' --exclude '__pycache__' \
  Github/ <user>@<address>:~/malak_pid/
```
Re-run the same command after every change. If `numpy` or `pyyaml` are missing on the robot: `pip install --user numpy pyyaml` (anything that needs `sudo`: ask first).

Your own path file goes in the `paths/` folder, as CSV (`x,y` per line, in metres, in the same frame as the pose). Example: `paths/line_1m.csv`.

### 4. Run
```bash
ssh <user>@<address>
cd ~/malak_pid
source /opt/ros/<distro>/setup.bash

# a) dry run: computes everything and logs it, but publishes ZERO speed
python3 ros/pid_node.py --ros-args -p path_file:=paths/line_1m.csv -p v_ref:=0.08 -p dry_run:=true

# b) the real run (same command without dry_run)
python3 ros/pid_node.py --ros-args -p path_file:=paths/line_1m.csv -p v_ref:=0.08
```
If the real names or types differ, add for example:
`-p pose_topic:=/the_real_topic -p pose_type:=Odometry -p cmd_topic:=/the_real_cmd_topic -p cmd_stamped:=true`
(`pose_type` can be `PoseStamped`, `Pose`, `PoseWithCovarianceStamped`, `Odometry` or `Pose2D`; all parameters are listed at the top of `ros/pid_node.py`.)

If the log warns that the robot is far from the path start, the path and the pose are in different frames. Either fix the path file, or add `-p path_frame:=robot_start` to start the path where the robot is (translation only, no rotation).

### 5. First tests on the floor (in this order)
1. **Wheels lifted.** Run the dry run, then the real run, and check the wheel directions: a positive turn must make the right wheel faster than the left.
2. Someone ready with the joystick or the robot's stop method. A manual stop, in a second terminal:
   ```bash
   ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}"
   ```
3. Short straight line (about 1 m) in a clear space at `v_ref:=0.08`.
4. Then the real path, then raise the speed (the default is 0.18).

The node already stops the robot (zero speed) if the pose is older than 0.3 s, when the goal is reached, and on Ctrl+C. If someone else is also publishing speed commands to the same topic, the commands will conflict.

---

## Part 2: if SSH does not work (our own Raspberry Pi 4 with a screen)

Everything is done on the Pi itself, with its screen and keyboard. No SSH.

### Things to confirm first
- [ ] The missing cable / connection between the Pi and the robot's motors, and how the Pi talks to them.
- [ ] ROS 2 is installed on the Pi, and the robot's driver (`diff_drive_controller`, from the advisor's workspace) is set up. If not, that comes first.
- [ ] Where `/robot_pose` comes from (camera, mocap, localisation, odometry). Without a pose source the controller cannot run.

### 1. Get the code onto the Pi (pick one)
- **USB stick:** copy the project folder (without `.git` and `notebooks/`) to the stick, plug it into the Pi, copy it to `~/malak_pid/`.
- **GitHub:** push the repo from the laptop, then on the Pi: `git clone <repo-url> ~/malak_pid` (needs internet on the Pi). Later changes: `git pull`.

### 2. Set up and check, in a terminal on the Pi
```bash
cd ~/malak_pid
pip install numpy pyyaml          # or: sudo apt install python3-numpy python3-yaml
source /opt/ros/<distro>/setup.bash
```
Then run the checks from Part 1, step 2 (topics, message types, pose rate) and fill in the "Results" block.

### 3. Run and test
Same as Part 1, steps 4 and 5: dry run first, then wheels lifted, then a short line, then the real path. Keep a way to cut the power or stop the motors within reach.

Small changes (for example gains in `config.yaml`) can be made directly on the Pi with `nano`. If you also edit on the laptop, pick one place as the source of truth, or you will overwrite changes.

---

## After the first drive works: path smoothing and gain tuning (both parts)

### Path smoothing (already on)
Sharp corners are replaced by circular arcs before the controller sees the path (`smoothing.corner_radius` in `config.yaml`, 0.2 m; 0 turns it off). Start and end points never move, and smooth curves (circle, figure-8) are left alone. Why 0.2 m: at cruise speed the robot's tightest turn is about `v_ref / w_max` = 0.18 m.
- Applied automatically to path files and presets by `ros/pid_node.py`; override with `-p corner_radius:=0.1` (or `0` to follow the corners as given).
- Effect in the simulator (square, robot starting on the path): time with the steering at its limit drops from 1.4 s to 0.2 s and the run ends about 1 s sooner, but the robot now strays about 3 cm further from the path you asked for (7 cm without smoothing, because the lookahead already cuts corners; 11 cm with it). A bigger radius means a smoother drive and a bigger deviation.

### Tuning the gains (online, lap by lap)
The robot drives the shapes in `tuning.paths` (circle, square, figure-8; edit them to fit your space) again and again with different `kp` / `kd` (`ki` can be added in `tuning.tune`). After each round it is scored on tracking error and steering jitter, and the next gains are chosen by a simple hill climb (change one gain, keep it only if it is clearly better, otherwise undo it). At the end the start gains and the best gains are measured once more, and the best are only reported if they still win.

```bash
cd ~/malak_pid && source /opt/ros/<distro>/setup.bash
# 1. the plan: shapes, gains, bounds, time needed. The robot does NOT move.
python3 ros/tune_node.py --ros-args -p plan_only:=true
# 2. short first try at low speed (watch it, be ready to stop it)
python3 ros/tune_node.py --ros-args -p v_ref:=0.08 -p max_evals:=4
# 3. the real tuning (about 25 minutes at the default speed, often fewer)
python3 ros/tune_node.py
```
Add `-p pose_topic:=... -p pose_type:=... -p cmd_topic:=...` if the names differ (same parameters as `pid_node.py`).

At the end it prints, and saves under `outputs/tuning_<date>_<time>.yaml`, the line to paste under `controllers.pid` in `config.yaml`, for example `heading: {kp: 1.25, ki: 0, kd: 0}`.

- **Space:** keep about 1.5 m x 1.5 m free. Each shape starts where the robot is (shifted there, not rotated), so you never have to reposition it; all three shapes are closed loops, so it ends close to where it started.
- **Safety:** the gains never leave `tuning.bounds`. A shape is stopped at once if the robot is more than `tuning.abort_cte` (40 cm) from the path, takes too long, or loses the pose. If the starting gains fail on the very first evaluation, it stops immediately (that means the frame, the space or the speed is wrong, not the gains). It also stops after 3 failed evaluations in a row, if the pose is lost for 2 s, or on Ctrl+C, and then saves the best gains found so far (or the starting gains if nothing beat them).
- **What "better" means** is set by `tuning.weights`: cost = `cte_cm` x (RMS distance to the path in cm) + `effort` x (steering jitter). A bigger `effort` prefers calm steering over tight tracking. This is a judgement call, so check the result by watching the robot, not only the number.
- **In the simulator** (same procedure, no robot): `python3 tools/tune_sim.py`, optionally with a harder simulated robot, `--delay-steps 6 --noise-scale 3 --w-bias 0.05`. With the assumed robot it moves from `kp 2.5, kd 0.15` to about `kp 1.25, kd 0`, and it reaches about the same gains from a poor start (`--start kp=5.5,ki=0,kd=0.45`) and on the harder robot. That matches the notebook (a small `kd` does not help with a noisy heading). These numbers come from the simulator: the real robot may give different ones, which is the point of tuning on it.

---

## What the code does and what is still open

Done and tested in Docker (not on a real robot):
- `ros/pid_node.py`: the ROS 2 node (pose in, speed command out, 30 Hz), with the stop behaviour described above and a `dry_run` mode.
- `common/pose_utils.py`: converts the pose message to `[x, y, theta]`.
- `common/paths.py`: loads a path from a CSV or YAML file, and rounds sharp corners (`round_corners`).
- `ros/tune_node.py` and `common/tuning.py`: the online gain tuning; `tools/tune_sim.py`: the same in the simulator.
- `controllers/pid.py` was not changed.

Still open, needs the robot:
- The real topic names and message types, and the frame the pose uses.
- Our real path file.
- Replacing the "(assumed)" values in `config.yaml` (delay, accelerations, noise) with measurements. They only affect the simulator, not the real run.
- Optional: the controller uses a fixed time step; a real elapsed time would be a small improvement if the Pi's timing jitters.

Only these config values matter on the real robot: `controllers.pid.*`, `robot.v_max`, `robot.w_max`, `sim.goal_tolerance`.

### Test without hardware (Docker)
Nothing is installed on the laptop; a ROS 2 Humble image runs the node against a fake robot (`ros/fake_robot.py`). Docker Desktop must be running.
```bash
docker build -f docker/Dockerfile -t pid-ros .      # once

# path files, corner rounding, pose conversion, the tuner logic, and the simulator regression on all preset paths
docker run --rm -v "$PWD":/app pid-ros bash -c "python3 tests/test_helpers.py && python3 tests/test_tuning.py && python3 tests/run_all.py"

# the real nodes against the fake robot (about 80 s): goal reached, speed limits, stale-pose stop, dry run,
# and the tuning node: finishes and saves a result, stops if the first evaluation fails, plan_only, pose lost
docker run --rm -v "$PWD":/app pid-ros python3 tests/ros_integration.py

# the tuning in the simulator, a few seconds
docker run --rm -v "$PWD":/app pid-ros python3 tools/tune_sim.py
```
This proves the node's logic works with a real ROS 2 install. It says nothing about the real robot's message types, frame, latency or wheels. If the robot runs another ROS 2 version, build with `--build-arg ROS_DISTRO=<that version>`.

---

## Results (fill in once connected)

```
ROS_DISTRO:
/robot_pose message type:
/robot_pose rate (Hz):
/robot_pose frame / origin:
/cmd_vel message type:
Who else publishes to /cmd_vel:
Python version:
numpy / pyyaml installed?:
How the robot software is launched:
Emergency stop method:
```
