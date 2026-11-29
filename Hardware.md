# Running the PID on the real robot (the CC robot)

Status (2026-11-29):
- Controller, ROS nodes and tuning: work in simulation and in Docker against a fake robot.
- **Robot side: verified.** Both halves of the robot software start on the Pi, the Arduino and the wheel controllers activate, `/odometry/filtered` arrives at 30 Hz, and `twist_mux` listens on `/cmd_vel` (section "Session log" at the end).
- **Not done yet:** our nodes have not been run on the robot. Next: the wheels-lifted tests (Part 1, section 3), then the floor.

Two parts, pick the first one that works:

1. **Part 1: SSH** into the robot's Pi and run from your laptop.
2. **Part 2: no SSH**: use the Pi directly with a screen and keyboard.

---

## How the robot is organised (read this first)

From the README and the files in `robot_lab_ws/src/CC_ros2_ws.zip` on the Pi:

- The robot's software comes in **two halves**, and both are needed:
  - **Pi half** (`articubot_one hardware.launch.py`, in `~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws`): the Arduino motor driver, the wheel controller and wheel odometry (`/diff_cont/odom`). It waits until the other half publishes `/robot_description`.
  - **Desktop half** (`desktop.launch.py`, from `CC_ros2_ws.zip`): the robot description, the EKF (`/odometry/filtered`), the command mux, the joystick, and optionally SLAM and RViz. The README says "on the laptop" and means a Linux machine with ROS 2 Humble. A MacBook cannot run it, so we run it **on the Pi itself, without SLAM and RViz**.
- **Our node publishes to `/cmd_vel`.** `twist_mux` forwards it to `/diff_cont/cmd_vel_unstamped` (priority 50). The joystick (`/cmd_vel_joy`, priority 100) overrides us, **if a joystick is connected and the desktop half is started with `joy:=true`**.
- **Our node reads the pose from `/odometry/filtered`** (`Odometry`, 30 Hz, frame `odom`, wheel-only EKF). Its origin (0, 0, yaw 0) is where the robot stood when the desktop half was started. It is **not** `/robot_pose`: that one comes from the TF `map -> base_link`, which only exists when SLAM runs, and SLAM needs the LiDAR, which is not connected.
- Everything uses **CycloneDDS** and the same `ROS_DOMAIN_ID` (0). `source ros/env.sh` sets this up.
- The **two halves contain a package with the same name** (`articubot_one`). Never source both workspaces in one terminal: each half gets its own terminal.
- The pose is wheel odometry: the robot's own belief, which drifts and depends on the wheel dimensions. Good for comparing gains, but absolute centimetre numbers are not floor truth.

---

## Part 1: SSH into the robot's Pi

It may be someone else's robot: look first, keep our files in our own folders, ask before system changes. **Do not write the SSH address, user or password into the repo or this file.**

### 1. First-time setup (done once; completed on 2026-11-29)

**1.1 Connect**
```bash
ssh <user>@<address>
whoami && hostname          # you are on the robot (hostname seen: x-desktop)
```
Cannot connect? Same network as the robot? `ping <address>`? Right user and password? If it still fails, go to Part 2.

**1.2 Serial port permission** (the Arduino is on `/dev/ttyACM0`, group `dialout`). A system change: ask first.
```bash
groups                                    # 'dialout' missing? then:
sudo usermod -aG dialout $USER
exit                                      # log out, SSH in again, then check:
test -r /dev/ttyACM0 -a -w /dev/ttyACM0 && echo "serial ok" || echo "NO access to the serial port"
```

**1.3 Packages for the desktop half** (`sudo`, a system change: ask first). Minimal set, without SLAM and RViz. The desktop half built and started on the Pi after this step; if a build or launch ever names a missing package, install that one. The professor's full `install_dependencies.sh` also works but adds SLAM and RViz.
```bash
sudo apt update
sudo apt install ros-humble-rmw-cyclonedds-cpp ros-humble-robot-localization ros-humble-twist-mux \
                 ros-humble-xacro ros-humble-diagnostic-updater python3-colcon-common-extensions
# only if a joystick is connected:
sudo apt install ros-humble-joy ros-humble-teleop-twist-joy
```

**1.4 Unpack and build the desktop half** in a new empty folder (never directly in the Pi's workspace):
```bash
mkdir ~/cc_desktop && cd ~/cc_desktop
python3 -m zipfile -e ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws/src/CC_ros2_ws.zip .
cd CC_ros2_ws
cat build.sh                          # it is a plain: colcon build --symlink-install ... (release, no tests)
bash build.sh                         # `bash`: unpacking with Python does not keep the executable bit
chmod +x src/*/scripts/*.py           # same reason; without it the launch fails: "executable 'tf_to_pose.py' not found"
```
The build is a symlink install: do not move or delete `~/cc_desktop`. Run it in a terminal where the Pi's own workspace is not sourced.

**1.5 Check the Pi half's build is current** (should print `same`):
```bash
cd ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws
diff src/articubot_one/launch/hardware.launch.py install/articubot_one/share/articubot_one/launch/hardware.launch.py && echo same
```

**1.6 Python packages for our code** (not yet checked on the Pi):
```bash
python3 -c "import numpy, yaml; print('ok')" || sudo apt install python3-numpy python3-yaml
```

**1.7 Copy our code to the Pi.** On the Mac, **inside the project folder** (the one with `config.yaml`); re-run after every change:
```bash
rsync -av --exclude '.git' --exclude 'notebooks' --exclude '__pycache__' --exclude 'outputs' --exclude '.DS_Store' \
  ./ <user>@<address>:~/malak_pid/
```
Your own path file goes in `paths/` (CSV, `x,y` per line, in metres, in the `odom` frame). Example: `paths/line_1m.csv`.

### 2. Quick start: every time you want to run the robot

Open three SSH sessions (or use `tmux`, installed on the Pi). Start the robot's two halves in either order.

**Terminal 1: desktop half**
```bash
source ~/malak_pid/ros/env.sh
cd ~/cc_desktop/CC_ros2_ws && source install/local_setup.bash
ros2 launch articubot_one desktop.launch.py slam:=false rviz:=false joy:=false     # joy:=true if a joystick is connected
```
Expected: `robot_state_publisher`, `ekf_node`, `twist_mux` and `tf_to_pose.py` start; `twist_mux` reports `/cmd_vel_joy` (100), `/cmd_vel` (50), `/cmd_vel_tracker` (10); no `[ERROR]`. Then it stays quiet. (`tf_to_pose` publishes nothing without SLAM: expected.)

**Terminal 2: Pi half**
```bash
source ~/malak_pid/ros/env.sh
source ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws/install/setup.bash
ros2 launch articubot_one hardware.launch.py lidar:=false
```
`lidar:=false` is required: without a LiDAR on `/dev/ttyUSB0` the launch would shut itself down. Expected: "Waiting for the laptop robot_description" until terminal 1 is up, then `Successfully configured! / activated!` for `RealRobot`, then `Configured and activated joint_broad` and `diff_cont`. The warning "Could not enable FIFO RT scheduling" is harmless.

**Terminal 3: ours (checks and our nodes)**
```bash
source ~/malak_pid/ros/env.sh
cd ~/malak_pid
```

**Check that it works (terminal 3)**
```bash
ros2 node list                                  # /controller_manager /diff_cont /ekf_filter_node /joint_broad /robot_state_publisher /tf_to_pose /twist_mux
timeout 6 ros2 topic hz /odometry/filtered      # about 30 Hz
ros2 topic echo /odometry/filtered --once | head -20    # frame_id: odom, child_frame_id: base_link, a pose
ros2 topic info /cmd_vel -v                     # Subscription count 1 (twist_mux), Publisher count 0 until we publish
```

**Stopping everything:** Ctrl+C in terminal 3 (our node publishes zero speed on exit), then terminals 1 and 2. Then make sure nothing is left over (a launch that crashed can leave nodes behind, and two EKFs or muxes would fight each other):
```bash
pgrep -af "ekf_node|twist_mux|robot_state_publisher|ros2_control_node"      # should print nothing
# anything listed (they are your own leftovers): kill <pid> <pid>
ros2 daemon stop; ros2 daemon start                                          # clears ROS's cache of dead nodes
```

### 3. Wheels lifted (NOT DONE YET)

Lift the robot so the wheels spin freely and cannot reach the floor. With the wheels in the air the encoders still count, so the odometry still moves: this tests the whole chain safely.

**3.1 Manual commands** (terminal 3). `timeout 2` stops each command by itself; the mux and the motor driver also time out after 0.5 s.
```bash
timeout 2 ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.05}}"     # both wheels forward
ros2 topic echo /odometry/filtered --once | head -20      # x should be about +0.1 m (a bit less), yaw about 0
timeout 2 ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{angular: {z: 0.3}}"    # turn LEFT: right wheel faster than left
ros2 topic echo /odometry/filtered --once | head -20      # orientation z about +0.29, w about 0.96 (yaw about +0.6 rad)
```
Stop and look into it if the wheel directions are wrong, or the odometry moves the wrong way (backwards, or yaw the wrong sign): the controller relies on these conventions.

**3.2 Our controller, dry run** (publishes ZERO speed, only logs what it would do):
```bash
python3 ros/pid_node.py --ros-args --params-file ros/cc_robot_params.yaml \
  -p path_file:=paths/line_1m.csv -p v_ref:=0.08 -p dry_run:=true
```
`ros/cc_robot_params.yaml` sets the pose topic (`/odometry/filtered`, `Odometry`) and the command topic (`/cmd_vel`). Put `-p` options after `--params-file`. Expected log: `pid node ready: pose=/odometry/filtered (Odometry) ... DRY RUN`, `run started: pose=(...)`, then once a second `heading_err=... cmd v=... w=...`. Ctrl+C after a few seconds. If it warns the robot is far from the path start, the path and the pose use different frames (see section 4).

**3.3 Our controller, real run, still lifted** (the same command without `dry_run`). The wheels spin, the odometry advances, and it should finish with `goal reached` after the 1 m line.

### 4. On the floor (NOT DONE YET)

1. Clear space of about 2 m. Someone ready to stop it (see "Stopping the robot" below).
2. **Put the robot where the line should start, facing the way it should go, then restart terminal 1** (Ctrl+C, check `pgrep`, launch again). The EKF origin is then exactly there: odometry (0, 0, yaw 0), and `paths/line_1m.csv` goes 1 m straight ahead. (Without the restart, the wheels-lifted tests have moved the odometry origin and the robot would first turn towards the line. Alternative: add `-p path_frame:=robot_start`, which starts the path at the robot's position but does not rotate it.)
3. Check the starting pose in terminal 3: `ros2 topic echo /odometry/filtered --once | head -20` shows about (0, 0), yaw about 0.
4. Run the 1 m line at low speed:
   ```bash
   python3 ros/pid_node.py --ros-args --params-file ros/cc_robot_params.yaml -p path_file:=paths/line_1m.csv -p v_ref:=0.08
   ```
5. **Measure with a tape** how far the robot really went and compare with the logged `goal reached ... pose=(...)`. This checks the wheel odometry that everything else relies on.
6. Then the real path, then raise the speed (the default `v_ref` is 0.18).

**Stopping the robot:** Ctrl+C in our node (zero speed on exit); the joystick overrides us if the desktop half runs with `joy:=true` and a joystick is connected (**TO CONFIRM** how it must be held, see `joy.yaml` in the desktop package); Ctrl+C in terminal 2 shuts the motor driver down; the power switch is the last resort. With `joy:=false` there is no override: keep a hand on the power switch.

The node also stops the robot by itself (zero speed) if the pose is older than 0.3 s, when the goal is reached, and after `max_time`. The mux and the motor driver time out after 0.5 s without commands.

`/odometry/filtered` arrives at 30 Hz, matching our 30 Hz control loop. `/robot_pose` would only come at 10 Hz and repeat each pose three times, which distorts the derivative term, so prefer `/odometry/filtered`.

### Troubleshooting (what went wrong during the first setup)

| Symptom | Cause | Fix |
|---|---|---|
| `rsync ... Github/: No such file or directory` | the command was run from inside the project folder | use `./` as the source, as in 1.7 |
| `source /opt/ros/<distro>/setup.bash`: "No such file" | `<distro>` is a placeholder | the real name is `humble` (or just `source ros/env.sh`) |
| `ros2 node list` empty, only `/parameter_events` and `/rosout` in the topic list | nothing was running | start the two halves (section 2) |
| Hardware launch finds no `/dev/ttyUSB0` and shuts down | the LiDAR is not connected | `lidar:=false` |
| Serial port: permission denied | user not in `dialout` | step 1.2 |
| `executable 'tf_to_pose.py' not found on the libexec directory` | the executable bit is lost when unpacking the zip, and the build is a symlink install | `chmod +x src/*/scripts/*.py` (step 1.4), no rebuild |
| After a crashed launch, `pgrep` shows `ekf_node` / `twist_mux` | the launch crashed after starting them | `kill <pid>`, then relaunch; also `ros2 daemon stop; ros2 daemon start` |
| Topics listed but no messages, or a topic list that does not match `node list` | stale cache from dead nodes, or a different RMW | `ros2 daemon stop; ros2 daemon start`, and `source ros/env.sh` in every terminal |
| Pi half waits forever: "Waiting for the laptop robot_description" | the desktop half is not running | start terminal 1 |
| A launch says "already running" | a lock file from a running instance (`/tmp/cc_*.lock`) | stop the other instance first |

---

## Part 2: if SSH does not work (use the Pi directly)

Everything is done in a terminal on the Pi, with its own screen and keyboard.

### Things to confirm first
- [ ] The missing cable or connection between the Pi and the motor board (the Pi half expects an Arduino on `/dev/ttyACM0`).
- [ ] ROS 2 Humble is installed and the Pi half is built.
- [ ] A screen and keyboard for the Pi.

### Steps
1. **Get the code onto the Pi:** by USB stick (copy the project folder without `.git` and `notebooks/` to `~/malak_pid/`), or `git clone <repo-url> ~/malak_pid` if the Pi has internet.
2. **Follow Part 1, steps 1.2 to 1.6 and sections 2 to 4**, in terminals on the Pi. The two halves, the terminals and the commands are the same.
3. Small changes (for example gains in `config.yaml`) can be made directly on the Pi with `nano`. If you also edit on the laptop, pick one place as the source of truth, or you will overwrite changes.

---

## After the first drive works: path smoothing and gain tuning

### Path smoothing (already on)
Sharp corners are replaced by circular arcs before the controller sees the path (`smoothing.corner_radius` in `config.yaml`, 0.2 m; 0 turns it off). Start and end points never move, and smooth curves (circle, figure-8) are left alone. Why 0.2 m: at cruise speed the robot's tightest turn is about `v_ref / w_max` = 0.18 m.
- Applied automatically to path files and presets by `ros/pid_node.py`; override with `-p corner_radius:=0.1` (or `0` to follow the corners as given).
- Effect in the simulator (square, robot starting on the path): time with the steering at its limit drops from 1.4 s to 0.2 s and the run ends about 1 s sooner, but the robot strays about 3 cm further from the path you asked for (7 cm without smoothing, because the lookahead already cuts corners; 11 cm with it). A bigger radius means a smoother drive and a bigger deviation.

### Tuning the gains (online, lap by lap)
The robot drives the shapes in `tuning.paths` (circle, square, figure-8; edit them to fit your space) again and again with different `kp` / `kd` (`ki` can be added in `tuning.tune`). After each round it is scored on tracking error and steering jitter, and the next gains are chosen by a simple hill climb (change one gain, keep it only if it is clearly better, otherwise undo it). At the end the start gains and the best gains are measured once more, and the best are only reported if they still win.

Run it in terminal 3 of Part 1 (robot started, wheels on the floor, 1.5 m x 1.5 m free, the floor tests of section 4 passed):
```bash
# 1. the plan: shapes, gains, bounds, time needed. The robot does NOT move.
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p plan_only:=true
# 2. short first try at low speed (watch it, be ready to stop it)
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p v_ref:=0.08 -p max_evals:=4
# 3. the real tuning (about 25 minutes at the default speed, often fewer)
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml
```
At the end it prints, and saves under `outputs/tuning_<date>_<time>.yaml` (on the Pi, in `~/malak_pid/outputs/`), the line to paste under `controllers.pid` in `config.yaml`, for example `heading: {kp: 1.25, ki: 0, kd: 0}`.

- **Space:** each shape starts where the robot is (shifted there, not rotated), so you never reposition it; all three shapes are closed loops, so it ends close to where it started.
- **Safety:** the gains never leave `tuning.bounds`. A shape is stopped at once if the robot is more than `tuning.abort_cte` (40 cm) from the path, takes too long, or loses the pose. If the starting gains fail on the very first evaluation, it stops immediately (the frame, the space or the speed is wrong, not the gains). It also stops after 3 failed evaluations in a row, if the pose is lost for 2 s, or on Ctrl+C, and then saves the best gains found so far (or the starting gains if nothing beat them).
- **What "better" means** is set by `tuning.weights`: cost = `cte_cm` x (RMS distance to the path in cm) + `effort` x (steering jitter). A bigger `effort` prefers calm steering over tight tracking. This is a judgement call, so check the result by watching the robot, not only the number.
- **Odometry caveat:** the tuning scores the robot against its own wheel odometry. Wheel slip or a wrong wheel size makes that differ from the floor, so the absolute numbers are not floor truth.
- **In the simulator** (same procedure, no robot): `python3 tools/tune_sim.py`, optionally with a harder simulated robot, `--delay-steps 6 --noise-scale 3 --w-bias 0.05`. With the assumed robot it moves from `kp 2.5, kd 0.15` to about `kp 1.25, kd 0`, and it reaches about the same gains from a poor start (`--start kp=5.5,ki=0,kd=0.45`) and on the harder robot. That matches the notebook (a small `kd` does not help with a noisy heading). These numbers come from the simulator: the real robot may give different ones, which is the point of tuning on it.

---

## What the code does and what is still open

Done and tested in Docker (not yet run on the real robot):
- `ros/pid_node.py`: the ROS 2 node (pose in, speed command out, 30 Hz), with the stop behaviour above and a `dry_run` mode.
- `ros/cc_robot_params.yaml` and `ros/env.sh`: the settings for this robot (tested with an `Odometry` message on `/odometry/filtered`), and the environment for every terminal (`env.sh` is used on the robot and works).
- `common/pose_utils.py`: converts the pose message to `[x, y, theta]`.
- `common/paths.py`: loads a path from a CSV or YAML file, and rounds sharp corners (`round_corners`).
- `ros/tune_node.py` and `common/tuning.py`: the online gain tuning; `tools/tune_sim.py`: the same in the simulator.
- `controllers/pid.py` was not changed.

Still open, needs the robot:
- Our nodes on the robot: sections 3 and 4 above.
- Python, numpy and pyyaml on the Pi (step 1.6).
- Whether a joystick is available as an override.
- Our real path file, in the `odom` frame.
- Replacing the "(assumed)" values in `config.yaml` (delay, accelerations, noise) with measurements. They only affect the simulator, not the real run.
- Optional: the controller uses a fixed time step; a real elapsed time would be a small improvement if the Pi's timing jitters.

Only these config values matter on the real robot: `controllers.pid.*`, `robot.v_max`, `robot.w_max`, `sim.goal_tolerance`, `smoothing.*` and `tuning.*`.

### Test without hardware (Docker, on the laptop)
Nothing is installed on the laptop; a ROS 2 Humble image runs the nodes against a fake robot (`ros/fake_robot.py`). Docker Desktop must be running.
```bash
docker build -f docker/Dockerfile -t pid-ros .      # once

# path files, corner rounding, pose conversion, the tuner logic, and the simulator regression on all preset paths
docker run --rm -v "$PWD":/app pid-ros bash -c "python3 tests/test_helpers.py && python3 tests/test_tuning.py && python3 tests/run_all.py"

# the real nodes against the fake robot (about 90 s): goal reached, speed limits, stale-pose stop, dry run,
# the tuning node (finishes and saves a result, stops if the first evaluation fails, plan_only, pose lost),
# and this robot's settings (Odometry on /odometry/filtered)
docker run --rm -v "$PWD":/app pid-ros python3 tests/ros_integration.py

# the tuning in the simulator, a few seconds
docker run --rm -v "$PWD":/app pid-ros python3 tools/tune_sim.py
```
This proves the nodes' logic works with a real ROS 2 install. It says nothing about the real robot's wheels, latency or message contents.

---

## Session log and results

**2026-11-29, first bring-up (SSH, from the Mac). What was seen:**
```
Machine:                         Ubuntu 22.04.5, kernel 5.15.0-1061-raspi, aarch64, hostname x-desktop, user x
ROS_DISTRO:                      humble; ROS_DOMAIN_ID not set (= 0); CycloneDDS (set by ros/env.sh)
Robot software:                  Pi half in ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws
                                 desktop half unpacked and built in ~/cc_desktop/CC_ros2_ws (symlink install)
Serial port:                     /dev/ttyACM0; after adding the user to 'dialout' the Arduino configured and activated
LiDAR:                           not connected (/dev/ttyUSB0 missing) -> lidar:=false, no SLAM, no /robot_pose
Desktop half (terminal 1):       started with slam:=false rviz:=false joy:=false; no errors
                                 twist_mux: /cmd_vel_joy priority 100, /cmd_vel priority 50, /cmd_vel_tracker priority 10, timeout 0.5 s
Pi half (terminal 2):            controller_manager received the robot description, hardware 'RealRobot' configured and activated,
                                 joint_broad and diff_cont activated. Warning (harmless): could not enable FIFO RT scheduling
Nodes seen:                      /controller_manager /diff_cont /ekf_filter_node /joint_broad /robot_state_publisher /tf_to_pose /twist_mux
Pose for our node:               /odometry/filtered, nav_msgs/Odometry, 30.002 Hz (jitter about 0.1 ms), frame odom,
                                 child base_link, first message (0, 0, 0) with orientation w = 1
Pose covariances:                large (the EKF fuses only wheel velocities); our code uses only the pose values
Command topic for our node:      /cmd_vel, geometry_msgs/Twist, twist_mux is the only subscriber (RELIABLE, depth 1),
                                 output remapped to /diff_cont/cmd_vel_unstamped
Command timeout:                 0.5 s (mux and motor driver)
Joystick:                        not used (joy:=false): no override through the mux
```

**Still to fill in:**
```
Python / numpy / pyyaml on the Pi:        ?
Joystick available? how held?:            ?
Wheels-lifted manual test (3.1):          directions ?   odometry sign ?
Dry run (3.2) and lifted real run (3.3):  ?
Floor test, 1 m line: logged distance ?   measured with a tape ?
Emergency stop method used:               ?
```
