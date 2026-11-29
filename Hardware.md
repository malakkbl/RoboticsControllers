# Running the PID on the real robot (the CC robot)

**Status (2026-11-29):**
- Robot bring-up: **done and working** (both halves of the robot software, the Arduino, the wheel controllers, `/odometry/filtered` at 30 Hz, the command mux).
- Our controller on the robot: **done and working.** Wheels-lifted checks and floor runs of the line, square, circle, waypoint path and figure-8 at `v_ref` 0.15 were completed successfully (reported by the user; no distances or error numbers were recorded).
- **Next:** the online gain tuning (see "Path smoothing and gain tuning").

Everything is done over SSH from your laptop, into the robot's Pi.

---

## How the robot is organised (read this once)

From the README and the files in `robot_lab_ws/src/CC_ros2_ws.zip` on the Pi:

- The robot's software comes in **two halves**, and both are needed:
  - **Pi half** (`articubot_one hardware.launch.py`, in `~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws`): the Arduino motor driver, the wheel controller and wheel odometry (`/diff_cont/odom`). It waits until the other half publishes `/robot_description`.
  - **Desktop half** (`desktop.launch.py`, from `CC_ros2_ws.zip`, built in `~/cc_desktop/CC_ros2_ws`): the robot description, the EKF (`/odometry/filtered`), the command mux, the joystick, and optionally SLAM and RViz. The README says "on the laptop" and means a Linux machine with ROS 2 Humble. A MacBook cannot run it, so we run it **on the Pi itself, without SLAM and RViz**.
- **Our node publishes to `/cmd_vel`.** `twist_mux` forwards it to `/diff_cont/cmd_vel_unstamped` (priority 50). The joystick (`/cmd_vel_joy`, priority 100) overrides us, **if a joystick is connected and the desktop half is started with `joy:=true`**.
- **Our node reads the pose from `/odometry/filtered`** (`Odometry`, 30 Hz, frame `odom`, wheel-only EKF). Its origin (0, 0, yaw 0) is where the robot stood when the EKF started. It is **not** `/robot_pose`: that one comes from the TF `map -> base_link`, which only exists when SLAM runs, and SLAM needs the LiDAR, which is not connected. `/robot_pose` would also only come at 10 Hz, which distorts the derivative term of the controller.
- Everything uses **CycloneDDS** and the same `ROS_DOMAIN_ID` (0). `source ros/env.sh` sets this up in every terminal.
- The **two halves contain a package with the same name** (`articubot_one`). Never source both workspaces in one terminal: each half gets its own terminal.
- The pose is wheel odometry: the robot's own belief, which drifts and depends on the wheel dimensions. Good for comparing gains, but absolute centimetre numbers are not floor truth.

---

## Running the robot over SSH

It may be someone else's robot: look first, keep our files in our own folders, ask before system changes. **Do not write the SSH address, user or password into the repo or this file.** In the commands, `<user>` and `<address>` are yours.

### A. Run the robot, step by step (every time)

**Step 1. Copy the code to the Pi** (only if you changed something). On the Mac, **inside the project folder** (the one with `config.yaml`):
```bash
rsync -av --exclude '.git' --exclude 'notebooks' --exclude '__pycache__' --exclude 'outputs' --exclude '.DS_Store' \
  ./ <user>@<address>:~/malak_pid/
```
Your own path file goes in `paths/` (CSV, `x,y` per line, in metres, in the `odom` frame). Example: `paths/line_1m.csv`.

**Step 2. Open three SSH sessions** (three terminal windows, `ssh <user>@<address>` in each; `tmux` is installed on the Pi if you prefer).

**Step 3. Terminal 1: the desktop half**
```bash
source ~/malak_pid/ros/env.sh
cd ~/cc_desktop/CC_ros2_ws && source install/local_setup.bash
ros2 launch articubot_one desktop.launch.py slam:=false rviz:=false joy:=false     # joy:=true if a joystick is connected
```
Expected: `robot_state_publisher`, `ekf_node`, `twist_mux` and `tf_to_pose.py` start; `twist_mux` reports `/cmd_vel_joy` (100), `/cmd_vel` (50), `/cmd_vel_tracker` (10); no `[ERROR]`. Then it stays quiet. (`tf_to_pose` publishes nothing without SLAM: expected.)

**Step 4. Terminal 2: the Pi half**
```bash
source ~/malak_pid/ros/env.sh
source ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws/install/setup.bash
ros2 launch articubot_one hardware.launch.py lidar:=false
```
`lidar:=false` is required: without a LiDAR on `/dev/ttyUSB0` the launch would shut itself down. Expected: "Waiting for the laptop robot_description" until terminal 1 is up, then `Successfully configured! / activated!` for `RealRobot`, then `Configured and activated joint_broad` and `diff_cont`. The warning "Could not enable FIFO RT scheduling" is harmless. **Check that the robot's motor power is switched on:** the Arduino is powered over USB, so the software reports "activated" even when the motors have no power.

**Step 5. Terminal 3: yours. Set it up and check that everything works**
```bash
source ~/malak_pid/ros/env.sh
cd ~/malak_pid
mkdir -p outputs

ros2 node list                                  # /controller_manager /diff_cont /ekf_filter_node /joint_broad /robot_state_publisher /tf_to_pose /twist_mux
timeout 6 ros2 topic hz /odometry/filtered      # about 30 Hz
ros2 topic echo /odometry/filtered --once | head -20    # frame_id: odom, child_frame_id: base_link, a pose
ros2 topic info /cmd_vel -v                     # Subscription count 1 (twist_mux), Publisher count 0 until we publish
```
Stop here and look at "Troubleshooting" if something is missing.

**Step 6. Wheels lifted: check the chain** (do this the first time, and after any change to the robot or the code). Lift the robot so the wheels spin freely. With the wheels in the air the encoders still count, so the odometry still moves.

*6a. Manual commands.* `-t 30` sends 30 messages at 10 Hz (about 3 s) and the command ends by itself; the mux and the motor driver also time out after 0.5 s. Do **not** use `timeout N` for this: `ros2` takes a second or two to start on the Pi, so `timeout 2` killed the command before it sent anything. You should see `publisher: beginning loop` and `publishing #1: ...`.
```bash
ros2 topic pub -r 10 -t 30 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.15}}"     # both wheels forward
ros2 topic echo /odometry/filtered --once | head -20      # position x should now be positive (0.15 m/s for about 3 s is at most 0.45 m), yaw about 0
ros2 topic pub -r 10 -t 30 /cmd_vel geometry_msgs/msg/Twist "{angular: {z: 0.8}}"    # turn LEFT: right wheel forward, left wheel backward
ros2 topic echo /odometry/filtered --once | head -20      # orientation z positive (a left turn), w below 1
```
Stop and look into it if a wheel direction is wrong, or the odometry moves the wrong way (backwards, or the yaw with the wrong sign): the controller relies on these conventions.
*Seen on 2026-11-29:* the first manual test with 0.05 m/s (published correctly) did not turn the wheels, and 0.15 m/s did, so the motors may need a minimum speed somewhere between 0.05 and 0.15 m/s; this was not measured and a motor-power cause was not excluded. The controller slows down towards the end of a path (to 20 % of `v_ref`): if the robot ever stops short of the goal, this is the first suspect.

*6b. Our controller, dry run* (publishes ZERO speed, only logs what it would do):
```bash
python3 ros/pid_node.py --ros-args --params-file ros/cc_robot_params.yaml \
  -p path_file:=paths/line_1m.csv -p v_ref:=0.08 -p dry_run:=true 2>&1 | tee outputs/dry_run.log
```
`ros/cc_robot_params.yaml` sets the pose topic (`/odometry/filtered`, `Odometry`) and the command topic (`/cmd_vel`). Put `-p` options after `--params-file`. Expected log: `pid node ready: pose=/odometry/filtered (Odometry) ... DRY RUN`, `run started: pose=(...)`, then once a second `heading_err=... cmd v=... w=...`. Ctrl+C after a few seconds; the wheels must not move.

*6c. Real run, still lifted.* The same command with `-p v_ref:=0.15` and without `dry_run`. The wheels spin, the odometry advances, and it should finish with `goal reached`.

**Step 7. Put the robot on the floor and reset the pose origin.** Clear the space (see the table in step 8). Place the robot where the path should start, **facing the way it should go** (the paths run along the robot's starting direction). Then reset the odometry so that its origin is exactly there. Either:
- **Restart terminal 1** (Ctrl+C, `pgrep -af "ekf_node|twist_mux|robot_state_publisher"` must print nothing, then Step 3 again). Reliable.
- **Or reset it from terminal 3** (convenient; not confirmed on this robot, so verify with the echo; if it shows anything else than 0, restart terminal 1 instead):
  ```bash
  ros2 topic pub -r 5 -t 5 /set_pose geometry_msgs/msg/PoseWithCovarianceStamped \
    "{header: {frame_id: odom}, pose: {pose: {orientation: {w: 1.0}}}}" > /dev/null
  ros2 topic echo /odometry/filtered --once | head -20      # position x: 0.0, y: 0.0, orientation w: 1.0
  ```

Without a reset, the wheels-lifted tests have moved the odometry origin and the robot would first turn towards the path. (Alternative that needs no reset: add `-p path_frame:=robot_start`, which starts the path at the robot's position but does not rotate it.)

**Step 8. Run a path** (terminal 3). Someone ready to stop it, a hand near the power switch if there is no joystick. The first time, use `paths/line_1m.csv` and **measure with a tape** how far the robot really went, and compare it with the logged `goal reached ... pose=(...)`: this checks the wheel odometry that everything else relies on.
```bash
python3 ros/pid_node.py --ros-args --params-file ros/cc_robot_params.yaml \
  -p path_file:=paths/line_1m.csv -p v_ref:=0.15 2>&1 | tee outputs/floor_line.log
```
The preset shapes use the same command with `-p path_name:=<name>` instead of `path_file`. Space needed, relative to the start, with the robot facing +x:

| `path_name` | Shape | Space needed |
|---|---|---|
| `line` | 2 m line | 2.0 m ahead |
| `square` | square, side 1.2 m, corners rounded | 1.2 m ahead, 1.2 m to the left |
| `circle` | circle, radius 0.6 m | 0.6 m to each side, 1.2 m to the left |
| `waypoints` | 5-point path | about 1.5 m ahead, 1.2 m to the left |
| `figure8` | figure-8, a = 0.8 m | 0.8 m to each side, 0.4 m up and down |

```bash
python3 ros/pid_node.py --ros-args --params-file ros/cc_robot_params.yaml \
  -p path_name:=square -p v_ref:=0.15 2>&1 | tee outputs/floor_square.log
```
Order used on 2026-11-29: line, square, circle, waypoints, figure-8. The closed shapes end near where they started, so they can be repeated without repositioning; after the line and the waypoint path, reposition and repeat step 7. Useful options: `-p v_ref:=<m/s>` (default 0.18), `-p corner_radius:=0` (follow sharp corners instead of rounding them), `-p path_frame:=robot_start`. Ctrl+C stops it (zero speed). The node also stops by itself if the pose is older than 0.3 s, when the goal is reached, and after 120 s.

**Step 9. Look at what the robot did**
- *After the run (works now).* Every run saves its trajectory on the Pi: `~/malak_pid/outputs/run_<date>_<time>.csv`, with the reference path next to it as `run_..._path.csv`. Copy them to the Mac and plot them. On the Mac, inside the project folder:
  ```bash
  rsync -av <user>@<address>:~/malak_pid/outputs/ outputs/
  python3 tools/plot_run.py              # the newest run; or: python3 tools/plot_run.py outputs/run_XXX.csv --show
  ```
  It saves a `.png` next to the csv: the robot's path against the reference path, and the distance to the path, `v` and `w` over time. Needs `numpy` and `matplotlib` on the Mac (`pip install numpy matplotlib`). `-p log_file:=off` turns the saving off; `-p log_file:=/some/name.csv` chooses the name.
- *While it runs (optional, not tried on the robot).* The node publishes the path it follows on `/pid/path` (`nav_msgs/Path`, latched) and the point it aims at on `/pid/target`, next to `/odometry/filtered` and the TF `odom -> base_link`. A viewer on the Mac can draw them live. The simplest one on a Mac is Foxglove: on the Pi `sudo apt install ros-humble-foxglove-bridge` (a system change: ask first), then in a fourth terminal `source ~/malak_pid/ros/env.sh; ros2 launch foxglove_bridge foxglove_bridge_launch.xml`; on the Mac install the Foxglove app, open a connection of type "Foxglove WebSocket" to `ws://<address>:8765`, add a 3D panel with the frame `odom`, and show `/pid/path`, `/pid/target` and the TF. RViz would need a Linux machine.

**Step 10. Stop everything.** Ctrl+C in terminal 3 (the node publishes zero speed on exit), then terminals 1 and 2. Then make sure nothing is left over (a launch that crashed can leave nodes behind, and two EKFs or muxes would fight each other):
```bash
pgrep -af "ekf_node|twist_mux|robot_state_publisher|ros2_control_node"      # should print nothing
# anything listed (they are your own leftovers): kill <pid> <pid>
ros2 daemon stop; ros2 daemon start                                          # clears ROS's cache of dead nodes
```
**Emergency stop:** Ctrl+C in our node (zero speed on exit); the joystick overrides us if the desktop half runs with `joy:=true` and a joystick is connected (**TO CONFIRM** how it must be held, see `joy.yaml` in the desktop package); Ctrl+C in terminal 2 shuts the motor driver down; the power switch is the last resort. With `joy:=false` there is no override: keep a hand on the power switch.

---

### B. First-time setup (once per Pi; completed on 2026-11-29)

**B1. Connect**
```bash
ssh <user>@<address>
whoami && hostname          # you are on the robot (hostname seen: x-desktop)
```
Cannot connect? Is the robot powered and on the same network as your laptop? Does `ping <address>` answer? Right user and password?

**B2. Serial port permission** (the Arduino is on `/dev/ttyACM0`, group `dialout`). A system change: ask first.
```bash
groups                                    # 'dialout' missing? then:
sudo usermod -aG dialout $USER
exit                                      # log out, SSH in again, then check:
test -r /dev/ttyACM0 -a -w /dev/ttyACM0 && echo "serial ok" || echo "NO access to the serial port"
```

**B3. Packages for the desktop half** (`sudo`, a system change: ask first). Minimal set, without SLAM and RViz. The desktop half built and started on the Pi after this step; if a build or launch ever names a missing package, install that one. The professor's full `install_dependencies.sh` also works but adds SLAM and RViz.
```bash
sudo apt update
sudo apt install ros-humble-rmw-cyclonedds-cpp ros-humble-robot-localization ros-humble-twist-mux \
                 ros-humble-xacro ros-humble-diagnostic-updater python3-colcon-common-extensions
# only if a joystick is connected:
sudo apt install ros-humble-joy ros-humble-teleop-twist-joy
```

**B4. Unpack and build the desktop half** in a new empty folder (never directly in the Pi's workspace):
```bash
mkdir ~/cc_desktop && cd ~/cc_desktop
python3 -m zipfile -e ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws/src/CC_ros2_ws.zip .
cd CC_ros2_ws
cat build.sh                          # it is a plain: colcon build --symlink-install ... (release, no tests)
bash build.sh                         # `bash`: unpacking with Python does not keep the executable bit
chmod +x src/*/scripts/*.py           # same reason; without it the launch fails: "executable 'tf_to_pose.py' not found"
```
The build is a symlink install: do not move or delete `~/cc_desktop`. Run it in a terminal where the Pi's own workspace is not sourced.

**B5. Check the Pi half's build is current** (should print `same`):
```bash
cd ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws
diff src/articubot_one/launch/hardware.launch.py install/articubot_one/share/articubot_one/launch/hardware.launch.py && echo same
```

**B6. Python packages for our code** (they were present or installed when our nodes ran on 2026-11-29; the exact state was not recorded):
```bash
python3 -c "import numpy, yaml; print('ok')" || sudo apt install python3-numpy python3-yaml
```

**B7. Copy our code to the Pi:** Step 1 above.

---

### C. Troubleshooting (what went wrong during the first setup)

| Symptom | Cause | Fix |
|---|---|---|
| `rsync ... Github/: No such file or directory` | the command was run from inside the project folder | use `./` as the source, as in Step 1 |
| `source /opt/ros/<distro>/setup.bash`: "No such file" | `<distro>` is a placeholder | the real name is `humble` (or just `source ros/env.sh`) |
| `ros2 node list` empty, only `/parameter_events` and `/rosout` in the topic list | nothing was running | start the two halves (Steps 3 and 4) |
| Hardware launch finds no `/dev/ttyUSB0` and shuts down | the LiDAR is not connected | `lidar:=false` |
| Serial port: permission denied | user not in `dialout` | B2 |
| `executable 'tf_to_pose.py' not found on the libexec directory` | the executable bit is lost when unpacking the zip, and the build is a symlink install | `chmod +x src/*/scripts/*.py` (B4), no rebuild |
| After a crashed launch, `pgrep` shows `ekf_node` / `twist_mux` | the launch crashed after starting them | `kill <pid>`, then relaunch; also `ros2 daemon stop; ros2 daemon start` |
| Topics listed but no messages, or a topic list that does not match `node list` | stale cache from dead nodes, or a different RMW | `ros2 daemon stop; ros2 daemon start`, and `source ros/env.sh` in every terminal |
| Pi half waits forever: "Waiting for the laptop robot_description" | the desktop half is not running | start terminal 1 |
| A launch says "already running" | a lock file from a running instance (`/tmp/cc_*.lock`) | stop the other instance first |
| `ros2 topic pub` prints nothing and nothing moves | `timeout 2 ros2 topic pub ...` killed it before it sent anything (ROS starts slowly on the Pi) | use `-t 30` instead of `timeout` (Step 6a) |
| `ros2 topic pub` prints the messages but the wheels do not move | motor power off, or a speed below the motors' minimum | check the motor power; try 0.15 m/s; the chain down to `/diff_cont/cmd_vel_unstamped` was verified with `ros2 topic echo /diff_cont/cmd_vel_unstamped` |
| `InvalidParameterTypeException ... 'False' of type 'BOOL'` for a `-p` option | ROS reads `off`, `on`, `yes`, `no` as booleans | already handled for `log_file`; for other text options avoid those words |

---

## Path smoothing and gain tuning

### Path smoothing (already on)
Sharp corners are replaced by circular arcs before the controller sees the path (`smoothing.corner_radius` in `config.yaml`, 0.2 m; 0 turns it off). Start and end points never move, and smooth curves (circle, figure-8) are left alone. Why 0.2 m: at cruise speed the robot's tightest turn is about `v_ref / w_max` = 0.18 m.
- Applied automatically to path files and presets by `ros/pid_node.py`; override with `-p corner_radius:=0.1` (or `0` to follow the corners as given).
- Effect in the simulator (square, robot starting on the path): time with the steering at its limit drops from 1.4 s to 0.2 s and the run ends about 1 s sooner, but the robot strays about 3 cm further from the path you asked for (7 cm without smoothing, because the lookahead already cuts corners; 11 cm with it). A bigger radius means a smoother drive and a bigger deviation.

### Tuning the gains (online, lap by lap): not yet run on the robot
The robot drives the shapes in `tuning.paths` (circle, square, figure-8; edit them to fit your space) again and again with different `kp` / `kd` (`ki` can be added in `tuning.tune`). After each round it is scored on tracking error and steering jitter, and the next gains are chosen by a simple hill climb (change one gain, keep it only if it is clearly better, otherwise undo it). At the end the start gains and the best gains are measured once more, and the best are only reported if they still win.

Run it in terminal 3 (Steps 1 to 5 done, robot on the floor with 1.5 m x 1.5 m free, floor runs of Step 8 successful):
```bash
# 1. the plan: shapes, gains, bounds, time needed. The robot does NOT move.
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p plan_only:=true
# 2. short first try at low speed (watch it, be ready to stop it)
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p v_ref:=0.15 -p max_evals:=4
# 3. the real tuning (about 25 minutes at the default speed, often fewer)
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p v_ref:=0.15
```
(`v_ref` 0.15 is the speed used for the floor runs; the lower speeds of the simulator tests may be below the motors' minimum.) At the end it prints, and saves under `outputs/tuning_<date>_<time>.yaml` (on the Pi, in `~/malak_pid/outputs/`), the line to paste under `controllers.pid` in `config.yaml`, for example `heading: {kp: 1.25, ki: 0, kd: 0}`. Copy the file to the Mac as in Step 9.

- **Space:** each shape starts where the robot is (shifted there, not rotated), so you never reposition it; all three shapes are closed loops, so it ends close to where it started.
- **Safety:** the gains never leave `tuning.bounds`. A shape is stopped at once if the robot is more than `tuning.abort_cte` (40 cm) from the path, takes too long, or loses the pose. If the starting gains fail on the very first evaluation, it stops immediately (the frame, the space or the speed is wrong, not the gains). It also stops after 3 failed evaluations in a row, if the pose is lost for 2 s, or on Ctrl+C, and then saves the best gains found so far (or the starting gains if nothing beat them).
- **What "better" means** is set by `tuning.weights`: cost = `cte_cm` x (RMS distance to the path in cm) + `effort` x (steering jitter). A bigger `effort` prefers calm steering over tight tracking. This is a judgement call, so check the result by watching the robot, not only the number.
- **Odometry caveat:** the tuning scores the robot against its own wheel odometry. Wheel slip or a wrong wheel size makes that differ from the floor, so the absolute numbers are not floor truth.
- **In the simulator** (same procedure, no robot): `python3 tools/tune_sim.py`, optionally with a harder simulated robot, `--delay-steps 6 --noise-scale 3 --w-bias 0.05`. With the assumed robot it moves from `kp 2.5, kd 0.15` to about `kp 1.25, kd 0`, and it reaches about the same gains from a poor start (`--start kp=5.5,ki=0,kd=0.45`) and on the harder robot. That matches the notebook (a small `kd` does not help with a noisy heading). These numbers come from the simulator: the real robot may give different ones, which is the point of tuning on it.

---

## What the code does and what is still open

- `ros/pid_node.py`: the ROS 2 node (pose in, speed command out, 30 Hz), with the stop behaviour above, a `dry_run` mode, the run log (`outputs/run_*.csv`) and the live topics `/pid/path` and `/pid/target`. **Run on the robot.**
- `ros/cc_robot_params.yaml` and `ros/env.sh`: the settings for this robot, and the environment for every terminal. **Used on the robot.**
- `tools/plot_run.py`: plots a saved run on the Mac. Tested in a throwaway container against a simulated run; not yet used on a real run.
- `common/pose_utils.py`, `common/paths.py` (path files, `round_corners`): used on the robot.
- `ros/tune_node.py`, `common/tuning.py`, `tools/tune_sim.py`: the online gain tuning. Tested in Docker and in the simulator; **not yet run on the robot.**
- `controllers/pid.py` was not changed.

Still open:
- Run the tuning on the robot and put the resulting gains in `config.yaml`.
- Find out what the motors' minimum speed really is (the first manual test at 0.05 m/s did not turn the wheels; 0.15 m/s did).
- Whether a joystick is available as an override, and how it must be held.
- Record the tape-measured distance of the 1 m line against the logged one.
- Our real path file, in the `odom` frame.
- Replace the "(assumed)" values in `config.yaml` (delay, accelerations, noise) with measurements. They only affect the simulator, not the real run.
- Optional: the controller uses a fixed time step; a real elapsed time would be a small improvement if the Pi's timing jitters.

Only these config values matter on the real robot: `controllers.pid.*`, `robot.v_max`, `robot.w_max`, `sim.goal_tolerance`, `smoothing.*` and `tuning.*`.

---

## Session log and results

**2026-11-29, first bring-up and first runs (SSH, from the Mac). What was seen:**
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
                                 output remapped to /diff_cont/cmd_vel_unstamped (verified: our 0.05 m/s command arrived there)
Command timeout:                 0.5 s (mux and motor driver)
Joystick:                        not used (joy:=false): no override through the mux
Manual commands:                 0.05 m/s published correctly, wheels did not turn; 0.15 m/s turned the wheels forward
                                 (motor power / minimum speed: cause not separated)
Our controller (user report):    dry run, lifted run and floor runs of line, square, circle, waypoints, figure-8 at v_ref 0.15: all successful
```

**Not recorded yet (fill in next time):**
```
Python / numpy / pyyaml state on the Pi:   ?
Joystick available? how held?:             ?
Lowest speed that turns the wheels:        ?   (sweep: 0.04 0.06 0.08 0.10 0.12 m/s)
1 m line: logged distance ?   tape-measured ?
Odometry reset method used (Step 7):       restart of terminal 1 / /set_pose ?
Per-shape results (plot_run.py numbers):   ?
```
