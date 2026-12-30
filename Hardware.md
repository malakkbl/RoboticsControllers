# Running the PID controller on the CC robot (over SSH)

How to run `controllers/pid.py` on the real robot from a Mac, over SSH: set it up once, start the robot, drive paths, watch the robot live, plot the result, tune the gains.

`<user>` and `<address>` are the SSH user and the Pi's address. Do not write them, or the password, into the repo or into this file. It may be someone else's robot: keep our files in our own folders and ask before system changes (`sudo`).

---

## 0. How the robot is organised (read this once)

- The robot's software comes in **two halves**, and both must run:
  - **Pi half** (`articubot_one hardware.launch.py`, in `~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws`): the Arduino motor driver, the wheel controller and wheel odometry (`/diff_cont/odom`). It waits until the other half publishes `/robot_description`.
  - **Desktop half** (`desktop.launch.py`, from `CC_ros2_ws.zip`, built in `~/cc_desktop/CC_ros2_ws`): the robot description, the EKF (`/odometry/filtered`), the command mux, the joystick, and optionally SLAM and RViz. The professor's README says "on the laptop" and means a Linux machine with ROS 2 Humble. A MacBook cannot run it, so it runs **on the Pi itself, without SLAM and RViz**.
- **Our node publishes to `/cmd_vel`.** `twist_mux` forwards it to `/diff_cont/cmd_vel_unstamped` (priority 50). The joystick (`/cmd_vel_joy`, priority 100) overrides it, **if a joystick is connected and the desktop half is started with `joy:=true`**.
- **Our node reads the pose from `/odometry/filtered`** (`Odometry`, 30 Hz, frame `odom`, wheel-only EKF). Its origin (0, 0, yaw 0) is where the robot stood when the EKF started. It is **not** `/robot_pose`: that comes from the TF `map -> base_link`, which only exists when SLAM runs, and SLAM needs the LiDAR, which is not connected. `/robot_pose` would also arrive at only 10 Hz, which distorts the derivative term of the controller.
- **The PID does not use the LiDAR:** it only uses the wheel-odometry pose. The LiDAR is only used by the tools of section 4, to measure how wrong that odometry is.
- Everything uses **CycloneDDS** and the same `ROS_DOMAIN_ID` (0). `source ros/env.sh` sets this up in every terminal.
- The **two halves contain a package with the same name** (`articubot_one`). Never source both workspaces in one terminal: each half gets its own terminal.
- The pose is wheel odometry: the robot's own belief, which drifts and depends on the wheel dimensions. Good for comparing gains; absolute centimetre numbers are not floor truth.

---

## 1. One-time setup

### On the Pi

**Setup 1. Connect**
```bash
ssh <user>@<address>
whoami && hostname          # you are on the robot (hostname: x-desktop)
```
Cannot connect? Is the robot powered and on the same network as your laptop? Does `ping <address>` answer? Right user and password?

**Setup 2. Serial port permission** (the Arduino is on `/dev/ttyACM0`, group `dialout`; `sudo`)
```bash
groups                                    # 'dialout' missing? then:
sudo usermod -aG dialout $USER
exit                                      # log out, SSH in again, then check:
test -r /dev/ttyACM0 -a -w /dev/ttyACM0 && echo "serial ok" || echo "NO access to the serial port"
```

**Setup 3. Packages for the desktop half** (`sudo`). Minimal set, without SLAM and RViz. If a build or launch names a missing package, install that one. The professor's full `install_dependencies.sh` also works but adds SLAM and RViz.
```bash
sudo apt update
sudo apt install ros-humble-rmw-cyclonedds-cpp ros-humble-robot-localization ros-humble-twist-mux \
                 ros-humble-xacro ros-humble-diagnostic-updater python3-colcon-common-extensions
# only if a joystick is connected:
sudo apt install ros-humble-joy ros-humble-teleop-twist-joy
```

**Setup 4. Unpack and build the desktop half** in a new empty folder (never directly in the Pi's workspace):
```bash
mkdir ~/cc_desktop && cd ~/cc_desktop
python3 -m zipfile -e ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws/src/CC_ros2_ws.zip .
cd CC_ros2_ws
cat build.sh                          # a plain: colcon build --symlink-install ... (release, no tests)
bash build.sh                         # `bash`: unpacking with Python does not keep the executable bit
chmod +x src/*/scripts/*.py           # same reason; without it the launch fails: "executable 'tf_to_pose.py' not found"
```
The build is a symlink install: do not move or delete `~/cc_desktop`. Run it in a terminal where the Pi's own workspace is not sourced.

**Setup 5. Check the Pi half's build is current** (should print `same`):
```bash
cd ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws
diff src/articubot_one/launch/hardware.launch.py install/articubot_one/share/articubot_one/launch/hardware.launch.py && echo same
```

**Setup 6. Python packages for our code**
```bash
python3 -c "import numpy, yaml; print('ok')" || sudo apt install python3-numpy python3-yaml
```

### On the Mac

**Setup 7. A Python with numpy and matplotlib, for the two plot scripts** (`tools/live_plot.py`, `tools/plot_run.py`). The Mac's plain `python3` may have neither (`ModuleNotFoundError: No module named 'numpy'`), so make a small separate environment, which touches nothing else. Any Python that already has both works as well; the commands below use this one.
```bash
python3 -m venv ~/pid_plot_env
~/pid_plot_env/bin/pip install numpy matplotlib
```

---

## 2. Run the robot (every time)

**Run 1. Copy the code to the Pi** (whenever you changed something). On the Mac, **inside the project folder** (the one with `config.yaml`):
```bash
rsync -av --exclude '.git' --exclude 'notebooks' --exclude '__pycache__' --exclude 'outputs' --exclude '.DS_Store' \
  ./ <user>@<address>:~/malak_pid/
```
Your own path file goes in `paths/` (CSV, `x,y` per line, in metres, in the `odom` frame). Example: `paths/line_1m.csv`.

**Run 2. Open three SSH sessions** (three terminal windows, `ssh <user>@<address>` in each; `tmux` is installed on the Pi if you prefer).

**Run 3. Terminal 1: the desktop half**
```bash
source ~/malak_pid/ros/env.sh
cd ~/cc_desktop/CC_ros2_ws && source install/local_setup.bash
ros2 launch articubot_one desktop.launch.py slam:=false rviz:=false joy:=false     # joy:=true if a joystick is connected
```
Expected: `robot_state_publisher`, `ekf_node`, `twist_mux` and `tf_to_pose.py` start; `twist_mux` reports `/cmd_vel_joy` (100), `/cmd_vel` (50), `/cmd_vel_tracker` (10); no `[ERROR]`. Then it stays quiet. (`tf_to_pose` publishes nothing without SLAM.)

**Run 4. Terminal 2: the Pi half**
```bash
source ~/malak_pid/ros/env.sh
source ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws/install/setup.bash
ros2 launch articubot_one hardware.launch.py lidar:=false
```
`lidar:=false` is needed **only when no LiDAR is connected**: without a LiDAR on `/dev/ttyUSB0` the launch shuts itself down. With the LiDAR connected, launch without the flag: the PID ignores the LiDAR either way, and the LiDAR check of section 4 needs it on. Expected: "Waiting for the laptop robot_description" until terminal 1 is up, then `Successfully configured! / activated!` for `RealRobot`, then `Configured and activated joint_broad` and `diff_cont`. The warning "Could not enable FIFO RT scheduling" is harmless. **Check that the robot's motor power is switched on:** the Arduino is powered over USB, so the software reports "activated" even when the motors have no power.

**Run 5. Terminal 3: yours. Set it up and check that everything works**
```bash
source ~/malak_pid/ros/env.sh
cd ~/malak_pid
mkdir -p outputs

ros2 node list                                  # /controller_manager /diff_cont /ekf_filter_node /joint_broad /robot_state_publisher /tf_to_pose /twist_mux
timeout 6 ros2 topic hz /odometry/filtered      # about 30 Hz
ros2 topic echo /odometry/filtered --once | head -20    # frame_id: odom, child_frame_id: base_link, a pose
ros2 topic info /cmd_vel -v                     # Subscription count 1 (twist_mux), Publisher count 0 until we publish
```
Something missing? See "Troubleshooting".

**Run 5b. Which way is the front?** (needed before mounting the LiDAR, or whenever in doubt). On the floor, with about 0.6 m free all around. Watch the robot: **the side that leads is the front.** It drives at most about 45 cm and stops by itself:
```bash
ros2 topic pub -r 10 -t 30 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.15}}"
```
Put a piece of tape on the front so you do not have to check again.

**Run 6. Wheels lifted: check the chain** (the first time, and after any change to the robot or the code). Lift the robot so the wheels spin freely. In the air the encoders still count, so the odometry still moves.

*6a. Manual commands.* `-t 30` sends 30 messages at 10 Hz (about 3 s) and the command ends by itself; the mux and the motor driver also time out after 0.5 s. Do **not** use `timeout N` instead: `ros2` takes a second or two to start on the Pi, so `timeout 2` kills the command before it sends anything. You should see `publisher: beginning loop` and `publishing #1: ...`.
```bash
ros2 topic pub -r 10 -t 30 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.15}}"     # both wheels forward
ros2 topic echo /odometry/filtered --once | head -20      # position x positive (0.15 m/s for about 3 s is at most 0.45 m), yaw about 0
ros2 topic pub -r 10 -t 30 /cmd_vel geometry_msgs/msg/Twist "{angular: {z: 0.8}}"    # turn LEFT: right wheel forward, left wheel backward
ros2 topic echo /odometry/filtered --once | head -20      # orientation z positive (a left turn), w below 1
```
Stop if a wheel direction is wrong, or the odometry moves the wrong way (backwards, or the yaw with the wrong sign): the controller relies on these conventions. The motors need a minimum speed: 0.05 m/s did not turn the wheels, 0.15 m/s did. The controller slows down towards the end of a path (to 20 % of `v_ref`), so if the robot ever stops short of the goal, raise `v_ref`.

*6b. Our controller, dry run* (publishes ZERO speed, only logs what it would do):
```bash
python3 ros/pid_node.py --ros-args --params-file ros/cc_robot_params.yaml \
  -p path_file:=paths/line_1m.csv -p v_ref:=0.08 -p dry_run:=true 2>&1 | tee outputs/dry_run.log
```
`ros/cc_robot_params.yaml` sets the pose topic (`/odometry/filtered`, `Odometry`) and the command topic (`/cmd_vel`). Put `-p` options after `--params-file`. Expected log: `pid node ready: pose=/odometry/filtered (Odometry) ... DRY RUN`, `run started: pose=(...)`, then once a second `heading_err=... cmd v=... w=...`. Ctrl+C after a few seconds; the wheels must not move.

*6c. Real run, still lifted.* The same command with `-p v_ref:=0.15` and without `dry_run`. The wheels spin, the odometry advances, and it finishes with `goal reached`.

**Run 7. Put the robot on the floor and reset the pose origin.** Clear the space (table in Run 9). Place the robot where the path should start, **facing the way it should go** (paths run along the robot's starting direction). Then restart terminal 1, so that the odometry origin is exactly there: Ctrl+C in terminal 1, check that nothing is left over (`pgrep -af "ekf_node|twist_mux|robot_state_publisher"` prints nothing), then Run 3 again, and check in terminal 3 that `ros2 topic echo /odometry/filtered --once | head -20` shows position about (0, 0) and `w` about 1. Without this, the wheels-lifted tests have moved the origin and the robot first turns towards the path. (An alternative that needs no restart: `-p path_frame:=robot_start` in Run 9, which starts the path at the robot's position but does not rotate it.)

**Run 8. Open the live picture on the Mac.** In a terminal **on the Mac** (not an SSH session), inside the project folder:
```bash
~/pid_plot_env/bin/python tools/live_plot.py <user>@<address>
```
Type the SSH password in that terminal. A window opens and **stays empty until a run starts on the Pi**: the node writes `outputs/live.csv` only when a run begins. Then, as the robot drives (Run 9), the window shows:
- the dashed reference path (green dot = start, red star = end)
- the robot's trace
- an arrow for the robot, pointing the way it faces
- an orange dot for the point it is aiming at
- in the title: the time, the distance to the path, `v` and `w`

A new run clears the picture. Close the window (or Ctrl+C) to stop it. To test the live picture without moving the robot, add `-p dry_run:=true` to the run command in Run 9. It needs the code from Run 1 on the Pi, and `-p live_file:=off` turns the stream off. The window can be opened before or after the run starts: between runs it shows the previous run.

**Run 9. Run a path** (terminal 3). Someone ready to stop it; a hand near the power switch if there is no joystick. The first time, use `paths/line_1m.csv` and **measure with a tape** how far the robot really went, and compare it with the logged `goal reached ... pose=(...)`: this checks the wheel odometry that everything else relies on.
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
Suggested order: line, square, circle, waypoints, figure-8. The closed shapes end near where they started, so they can be repeated without repositioning; after the line and the waypoint path, reposition the robot and repeat Run 7. Useful options: `-p v_ref:=<m/s>` (default 0.18), `-p corner_radius:=0` (follow sharp corners instead of rounding them), `-p path_frame:=robot_start`. Ctrl+C stops it (zero speed). The node also stops by itself if the pose is older than 0.3 s, when the goal is reached, and after 120 s.

**Run 10. Plot a finished run** (on the Mac). Every run is saved on the Pi as `~/malak_pid/outputs/run_<date>_<time>.csv`, with its reference path next to it (`run_..._path.csv`). On the Mac, inside the project folder:
```bash
rsync -av <user>@<address>:~/malak_pid/outputs/ outputs/
~/pid_plot_env/bin/python tools/plot_run.py          # the newest run; give a file name for another one, add --show to open a window
```
It saves a `.png` next to the csv: the robot's path against the reference path, and the distance to the path, `v` and `w` over time. `-p log_file:=off` turns the saving off; `-p log_file:=/some/name.csv` chooses the name.

**Run 11. Stop everything.** Ctrl+C in terminal 3 (the node publishes zero speed on exit), then terminals 1 and 2. Then make sure nothing is left over (a launch that crashed can leave nodes behind, and two EKFs or muxes would fight each other):
```bash
pgrep -af "ekf_node|twist_mux|robot_state_publisher|ros2_control_node"      # should print nothing
# anything listed (your own leftovers): kill <pid> <pid>
ros2 daemon stop; ros2 daemon start                                          # clears ROS's cache of dead nodes
```
**Emergency stop:** Ctrl+C in our node (zero speed on exit); the joystick overrides it if the desktop half runs with `joy:=true` and a joystick is connected; Ctrl+C in terminal 2 shuts the motor driver down; the power switch is the last resort. With `joy:=false` there is no override: keep a hand on the power switch.

---

## 3. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `rsync ... Github/: No such file or directory` | the command was run from inside the project folder | use `./` as the source, as in Run 1 |
| `source /opt/ros/<distro>/setup.bash`: "No such file" | `<distro>` is a placeholder | the real name is `humble` (or just `source ros/env.sh`) |
| `ros2 node list` empty, only `/parameter_events` and `/rosout` in the topic list | nothing is running | start the two halves (Run 3 and 4) |
| Hardware launch finds no `/dev/ttyUSB0` and shuts down | the LiDAR is not connected | `lidar:=false` |
| `odom_check.py` / `pid_scan_truth.py`: "only N LiDAR points", or "waiting: ... scans 0/10" | the LiDAR driver is not running, or `/scan` is silent | launch the Pi half **without** `lidar:=false`; check `ls /dev/ttyUSB0` and `timeout 6 ros2 topic hz /scan` (about 10 Hz) |
| `pid_scan_truth.py`: "the robot is still moving: waiting" for ever | the odometry jitters more than `still_tol` (5 mm) while the robot stands still | wait a moment; or `-p still_tol:=0.02` |
| `pid_scan_truth.py`: "NOT TRUSTWORTHY" | the scans match badly: someone moved in the room, or the robot was moved by hand between the scans | repeat both scans with the room empty and the robot untouched |
| Serial port: permission denied | user not in `dialout` | Setup 2 |
| `executable 'tf_to_pose.py' not found on the libexec directory` | the executable bit is lost when unpacking the zip, and the build is a symlink install | `chmod +x src/*/scripts/*.py` (Setup 4), no rebuild |
| After a crashed launch, `pgrep` shows `ekf_node` / `twist_mux` | the launch crashed after starting them | `kill <pid>`, then relaunch; also `ros2 daemon stop; ros2 daemon start` |
| Topics listed but no messages, or a topic list that does not match `node list` | stale cache from dead nodes, or a different RMW | `ros2 daemon stop; ros2 daemon start`, and `source ros/env.sh` in every terminal |
| Pi half waits forever: "Waiting for the laptop robot_description" | the desktop half is not running | start terminal 1 |
| A launch says "already running" | a lock file from a running instance (`/tmp/cc_*.lock`) | stop the other instance first |
| `ros2 topic pub` prints nothing and nothing moves | `timeout 2 ros2 topic pub ...` killed it before it sent anything (ROS starts slowly on the Pi) | use `-t 30` instead of `timeout` (Run 6a) |
| `ros2 topic pub` prints the messages but the wheels do not move | motor power off, or a speed below the motors' minimum | check the motor power; try 0.15 m/s; to see whether the command reaches the motor topic: `ros2 topic echo /diff_cont/cmd_vel_unstamped` while publishing |
| `tools/live_plot.py`: password typed, then an empty window | normal until a run starts: the node writes `outputs/live.csv` only when a run begins | start a run on the Pi (`-p dry_run:=true` is enough to test); if still empty: `ssh <user>@<address> 'tail -n 3 ~/malak_pid/outputs/live.csv'`, and repeat Run 1 if the file is missing |
| `ModuleNotFoundError: No module named 'numpy'` when running `tools/live_plot.py` or `tools/plot_run.py` on the Mac | that Python has no numpy or matplotlib | Setup 7, then run the scripts with `~/pid_plot_env/bin/python` |
| `InvalidParameterTypeException ... 'False' of type 'BOOL'` for a `-p` option | ROS reads `off`, `on`, `yes`, `no` as booleans | already handled for `log_file` and `live_file`; for other text options avoid those words |

---

## 4. Checking the odometry against the LiDAR (optional)

The PID only knows the pose from the wheel odometry. The symbolic team measured with the LiDAR (12 Dec, on their floor) that the CC robot **turns about 4.5 % less than its wheels say** (real / odometry = 0.949 to 0.963 for every kind of turn, both directions); straight distances are right. A circle that is 360 degrees in the odometry is then about 344 degrees in reality, so the real path does not close (the real robot ends about 10 to 20 cm short of its start, depending on the circle). The PID does not use the LiDAR while it drives: the LiDAR is only used here, to measure the error. `heading_scale` then corrects the PID's pose without it (`common/odom_correction.py`: every heading change of the odometry is multiplied by the factor, the distances are kept).

**Needs:** the LiDAR connected, the Pi half launched **without** `lidar:=false` (Run 4), the robot with at least 1.5 m free around it, nobody walking in the room during a scan, and the robot standing still for each scan. The measured factor belongs to this robot and this floor: measure again if either changes.

**Mounting the LiDAR** (only if it is not on the robot). Find the front first (Run 5b). Stop terminal 2 (Ctrl+C), mount the LiDAR above the middle of the robot with its arrow towards the front, plug it in, and start terminal 2 again without `lidar:=false`. Then do LiDAR 1, **then LiDAR 5**, then LiDAR 2 to 4: the angle in the settings (`lidar_yaw`) was measured for one mounting, so it is wrong for a new one. The arrow is only a guide; LiDAR 5 measures the real angle. The symbolic controller's settings use the same angle, so tell that team if you move the LiDAR.

**LiDAR 1. Check that the LiDAR works** (terminal 3):
```bash
ls /dev/ttyUSB0                         # the LiDAR's serial port exists
timeout 6 ros2 topic hz /scan           # about 10 Hz
```

**LiDAR 2. The turn ratio on the PID's own circle motion.** The robot drives one circle of 0.8 m diameter (0.15 m/s, 0.375 rad/s, the motion of the tuning circle) and stops when the odometry says one full turn. It commands the robot itself (no PID); Ctrl+C stops it. Both directions; floats are required (`1.0`, not `1`):
```bash
python3 ros/odom_check.py --ros-args -p mode:=spin -p turns:=1.0 -p w:=0.375 -p v_spin:=0.15     # counter-clockwise
python3 ros/odom_check.py --ros-args -p mode:=spin -p turns:=1.0 -p w:=-0.375 -p v_spin:=0.15    # clockwise
```
Look for the line `real / odometry = 0.9xx` (the match quality should be below 5 cm). A value around 0.95 to 0.96 confirms the factor.

**LiDAR 3. Real against believed, on a whole PID shape.** A scan before the run, the PID run with a run log, a scan after. The end step takes up to about 30 s on the Pi.
```bash
python3 ros/pid_scan_truth.py --ros-args --params-file ros/cc_robot_params.yaml -p mode:=start
python3 ros/pid_node.py --ros-args --params-file ros/cc_robot_params.yaml -p path_name:=circle -p v_ref:=0.15 -p log_file:=outputs/truth_circle.csv
python3 ros/pid_scan_truth.py --ros-args --params-file ros/cc_robot_params.yaml -p mode:=end -p run_log:=outputs/truth_circle.csv -p turns:=1.0
```
`turns` is the number of whole counter-clockwise turns the shape makes: 1.0 for the circle and the square, 0.0 for the figure-8, -1.0 for a clockwise circle. The report shows the real move (LiDAR), what the PID believed (from the run log) and the raw odometry, measured from the start pose: ahead, to the left, and turned. `REAL - PID belief` is the error of what the PID believed. For a circle, `real turn / believed turn` is the same ratio as in LiDAR 2. The tool says `NOT TRUSTWORTHY` if the two scans match badly; `outputs/pid_scan_start.npz` holds the start scan.

**LiDAR 4. Apply the correction and check it.** Put `heading_scale: 0.955` (the measured ratio) under `pid_path_tracker` and `pid_tuner` in `ros/cc_robot_params.yaml`, or give `-p heading_scale:=0.955` on the command line. The start-up line of the node then ends with `heading correction x0.955`, and the plan of `ros/tune_node.py` says so too. Repeat LiDAR 3 with another log name (for example `outputs/truth_circle_fixed.csv`): `REAL - PID belief` should now be small and the ratio close to 1.0. From then on the run log, the live picture and the tuning scores use the corrected pose, so gains tuned before the correction should be tuned again (section 5). If paths that turn only one way are fine but the figure-8 (which turns both ways) still ends off, left and right turns need their own factor: `heading_scale` for left turns and `heading_scale_right` for right turns.

**LiDAR 5. The mounting angle (required after mounting or moving the LiDAR, before LiDAR 3; otherwise only if the position numbers of LiDAR 3 look wrong).** `lidar_yaw` in `ros/cc_robot_params.yaml` says how the LiDAR is turned on the robot (1.1 degrees, measured with the arrow mounted forward). To measure it: a scan, a straight drive of 1 m (the distance is reliable), a scan:
```bash
python3 ros/pid_scan_truth.py --ros-args --params-file ros/cc_robot_params.yaml -p mode:=start
python3 ros/odom_check.py --ros-args -p mode:=line -p distance:=1.0
python3 ros/pid_scan_truth.py --ros-args --params-file ros/cc_robot_params.yaml -p mode:=calib
```
It prints `LIDAR MOUNT ANGLE: ... deg`: put that number in `lidar_yaw` (the `pid_scan_truth` block). The turn ratio of LiDAR 2 does not depend on this angle.

---

## 5. Path smoothing and gain tuning

### Path smoothing
Sharp corners are replaced by circular arcs before the controller sees the path (`smoothing.corner_radius` in `config.yaml`, 0.2 m; 0 turns it off). Start and end points never move, and smooth curves (circle, figure-8) are left alone. Why 0.2 m: at cruise speed the robot's tightest turn is about `v_ref / w_max` = 0.18 m.
- It is applied automatically to path files and presets by `ros/pid_node.py`; override with `-p corner_radius:=0.1` (or `0` to follow the corners as given).
- In the simulator (square, robot starting on the path) it cuts the time with the steering at its limit from 1.4 s to 0.2 s and the run ends about 1 s sooner, but the robot strays about 3 cm further from the path you asked for. A bigger radius means a smoother drive and a bigger deviation.

### Testing all the tuning methods (default)
`ros/tune_node.py` tests all the tuning methods in one session, at 0.15 m/s and then at 0.20 m/s. The robot drives the shapes in `tuning.paths` (circle, square, figure-8) again and again; one trial = all the shapes once. For each speed:
1. **Search:** hill climb, safe BO, policy search, BO and random search get 10 trials each to find good `kp` and lookahead (`ki` = `kd` = 0).
2. **Final:** the current gains, the best gains of each method and the 3 ready-made settings of the PID study (`rule`, `rule_slow`, `ff_slow`) are each driven 3 more times. Only these runs decide the ranking.

Prepare the robot as for the single tuning below (terminal 3, clear area of 2 m x 2 m, odometry reset), with a hand on the power switch: random search and BO try bad gains on purpose.
```bash
# 1. the plan. The robot does NOT move.
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p plan_only:=true
# 2. a short first try (about 10 minutes)
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p v_ref:=0.15 -p max_evals:=3 -p final_runs:=1 -p shapes:=circle
# 3. everything (almost 4 hours in the simulator)
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml
# after a stop (empty battery, Ctrl+C): the same command plus resume. Finished trials are not driven again.
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p resume:=last
```
`resume:=last` takes the newest session: after step 2, step 3 starts a new one. Results are saved after every trial in `~/malak_pid/outputs/compare_<date>_<time>/`: read `summary.txt` (ranking and best gains per speed); `trials.csv` holds every trial and `runs/` the recorded motion. Copy the folder to the Mac as in Run 10.

- A trial is stopped and counts as failed at 10 cm from the path (`abort_cm`). After 3 failures in a row the current gains are driven as a check; if they fail too, the session stops.
- The time is not in the cost, and the settings that slow down in turns take longer: compare the time column too.
- "NOT A CLEAR WIN" in the summary means that the final runs of the first candidates overlap. One session finds the best **gains** for this robot; it does not prove which **method** is best in general, because each search is run once.
- Gains found at 0.20 m/s are for 0.20 m/s. The dashboard drives at 0.15 m/s.

### Tuning with the hill climb alone (online, lap by lap)
With `-p compare:=false`, the robot drives the shapes in `tuning.paths` (circle, square, figure-8; edit them in `config.yaml` to fit your space) again and again with different `kp` / `kd` (`ki` can be added in `tuning.tune`). After each round it is scored on tracking error and steering jitter, and the next gains are chosen by a simple hill climb (change one gain, keep it only if it is clearly better, otherwise undo it). At the end the start gains and the best gains are measured once more, and the best are only reported if they still win.

Run it in terminal 3 (Run 1 to 5 done, the robot on the floor at the centre of a clear area of about 2 m x 2 m, facing the way the shapes should go, odometry reset as in Run 7). Open the live picture (Run 8) to watch it: it shows every shape as it is driven, titled with the evaluation number and the gains being tried, and the short trips back to the start.
```bash
# 1. the plan: shapes, gains, bounds, time needed. The robot does NOT move.
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p compare:=false -p plan_only:=true
# 2. a short first try (watch it, be ready to stop it)
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p compare:=false -p v_ref:=0.15 -p max_evals:=4
# 3. the real tuning (up to about 30 minutes at v_ref 0.15, often fewer; the plan of step 1 prints the estimate)
python3 ros/tune_node.py --ros-args --params-file ros/cc_robot_params.yaml -p compare:=false -p v_ref:=0.15
```
At the end it prints, and saves under `outputs/tuning_<date>_<time>.yaml` (on the Pi, in `~/malak_pid/outputs/`), the line to paste under `controllers.pid` in `config.yaml`, for example the first real tuning (circle, square and figure-8 at `v_ref` 0.15) gave `heading: {kp: 0.938, ki: 0, kd: 0.0375}`, which lowered the cost from 4.9 to 2.2. Copy the file to the Mac as in Run 10, and update `config.yaml` there (then Run 1 again).

- **Space and the trips back to the start:** each shape starts where the robot is (shifted there, not rotated). The robot always stops a few cm short of the end of a path, in the same direction every time, so left alone it creeps away (about 9 cm per evaluation in the simulator: 2 m over a full tuning). The node therefore remembers the position where the tuning started and, whenever the robot is more than `tuning.home_tolerance` (10 cm) away from it, drives it back in a straight line before the next shape (starting gains, not scored). Relative to the start, with the robot facing +x, the three shapes cover about 0.5 m behind to 0.8 m ahead and 0.25 m to the right to 0.8 m to the left; a clear 2 m x 2 m area around the start leaves a margin. If it cannot get back, the tuning stops.
- **Safety:** the gains never leave `tuning.bounds`. A shape is stopped at once if the robot is more than `tuning.abort_cte` (40 cm) from the path, takes too long, or loses the pose. If the starting gains fail on the very first evaluation it stops immediately (the frame, the space or the speed is wrong, not the gains). It also stops after 3 failed evaluations in a row, if the pose is lost for 2 s, or on Ctrl+C, and then saves the best gains found so far (or the starting gains if nothing beat them).
- **What "better" means** is set by `tuning.weights`: cost = `cte_cm` x (RMS distance to the path in cm) + `effort` x (steering jitter). A bigger `effort` prefers calm steering over tight tracking. This is a judgement call, so check the result by watching the robot, not only the number.
- **Odometry caveat:** the tuning scores the robot against its own wheel odometry. Wheel slip or a wrong wheel size makes that differ from the floor, so the absolute numbers are not floor truth.
- **The same procedure in the simulator** (no robot): `python3 tools/tune_sim.py`, optionally with a harder simulated robot, `--delay-steps 6 --noise-scale 3 --w-bias 0.05`. With the assumed robot it moves from `kp 2.5, kd 0.15` to about `kp 1.25, kd 0`, which matches the notebook (a small `kd` does not help with a noisy heading). The real robot may give different values.

- **More than `kp` and `kd`:** the tuner can also tune the lookahead (and the cross-track gain). In `config.yaml` set `tuning.tune: [kp, kd, lookahead]` (bounds in `tuning.bounds`) and give `-p max_evals:=40`: a pass over three values costs more evaluations. The simulator suggests that a shorter lookahead (about 0.20 m) with a higher `kp` does better than the present values (`lidar.md`, section 2). Tune again after switching `heading_scale` on (section 4).
- **Simulator tools:** `tools/tune_sim.py --tune kp,kd,lookahead --odo-turn-gain 1.047 --heading-scale 0.955 --score true` runs the tuning for a robot with the turn flaw, with the correction, scored on the real pose. `tools/calibrate_sim.py results/tune_full.log` fits the simulated robot to a real tuning run (it found noise 0 and about 10 steps of delay), and `tools/sim_search.py` searches values on several variants of that robot. Their results and limits are in `lidar.md`, section 2.

---

## 6. Files used

| File | What it is |
|---|---|
| `ros/pid_node.py` | the ROS 2 node: pose in, speed command out, 30 Hz; `dry_run`, run log (`outputs/run_*.csv`), live stream (`outputs/live.csv`), topics `/pid/path` and `/pid/target`. All its `-p` options are listed in its header. |
| `ros/cc_robot_params.yaml` | the settings for this robot: pose from `/odometry/filtered` (`Odometry`), commands to `/cmd_vel`. Use with `--params-file`. |
| `ros/env.sh` | the environment for every terminal (Humble, CycloneDDS, domain 0): `source ros/env.sh` |
| `common/method_comparison.py`, `tests/test_method_comparison.py` | the comparison of all the tuning methods that `ros/tune_node.py` runs by default, and its checks in the simulator |
| `ros/tune_node.py`, `common/tuning.py`, `tools/tune_sim.py` | the online gain tuning (with trips back to the start, and a live stream for `tools/live_plot.py`), the search and scoring it uses, and the same procedure in the simulator |
| `ros/odom_check.py` | the spin and line test of the odometry against the LiDAR (section 4, LiDAR 2); written by the symbolic team |
| `ros/pid_scan_truth.py`, `common/scan_compare.py` | scan before and after a PID run: real move against what the PID believed (section 4, LiDAR 3); `mode:=calib` measures the LiDAR's mounting angle (LiDAR 5) |
| `common/scan_icp.py`, `common/scan_rotation.py` | the scan matching and the turn between two scans (from the symbolic team); no SLAM, numpy only |
| `common/odom_correction.py` | `heading_scale`: the correction of the odometry's turns (from the symbolic team), used by `pid_node.py` and `tune_node.py` |
| `common/sim_eval.py`, `tools/calibrate_sim.py`, `tools/sim_search.py` | the simulated evaluation, the fit of the simulated robot to a real tuning run, and the robust search in the simulator (section 5, `lidar.md`) |
| `tools/live_plot.py` | the live picture on the Mac (Run 8) |
| `tools/plot_run.py` | plots a saved run on the Mac (Run 10) |
| `common/paths.py` | paths from presets or files (CSV or YAML), corner rounding |
| `common/pose_utils.py` | turns a ROS pose message into `[x, y, theta]` |
| `paths/line_1m.csv` | an example path file: a 1 m line |
| `controllers/pid.py` | the controller itself |

Only these `config.yaml` values matter on the real robot: `controllers.pid.*`, `robot.v_max`, `robot.w_max`, `sim.goal_tolerance`, `smoothing.*` and `tuning.*`. The delay, acceleration and noise values only configure the simulator.
