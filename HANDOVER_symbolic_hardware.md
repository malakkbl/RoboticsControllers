# Symbolic controller on the real robot: handover (night of 11–12 Dec 2026)

> **Newer work (25-26 Dec):** the robot can now start anywhere and drive smoothly, see [HANDOVER_smooth_driving.md](HANDOVER_smooth_driving.md). The LiDAR was re-stuck since then: its angle is now **0.5 deg, not -94.9**.

Branch: `symbolic-hardware-lidar` on GitHub. All commands below run in `~/symbolic_windows` on the Pi unless the step says "laptop".

---

## 1. The problem we started from

On the taped grid (8 × 6 cells of 30 cm, task **B → A → target**, avoid C), every run printed `TASK DONE`. But **sometimes, right next to the target, the robot drifted and physically left the grid.**

**What the logs showed** (`outputs/symbolic_B_A_*.log/.csv`, `symbolic_floor_*.log`): in its own belief, the robot never left the grid (max x 2.19 m, max y 1.57 m) and always reached the target. So the controller did its job **on the position it was given**. The position itself was wrong. That position came only from the **wheel encoders** (`/odometry/filtered`, an EKF that uses wheel odometry only). The LiDAR was **not used** at all in those runs.

Why the error shows up at the end: a run is about 7.7 m of driving and about 19 rad (3 full turns) of turning. A small error in every turn adds up, and the target is the farthest corner.

## 2. Our colleague's test plan (RT1–RT16, real-time motor control)

The plan looks at the robot from the motor-control side: timing, latency, jitter, and smoothness. That's a valuable angle, and we checked its main points along the way:
- **Timing and latency (RT1–RT5, RT12–RT14):** `/odometry/filtered` runs at a steady 30.000 Hz, and the moves arrive and run as commanded.
- **Step-like motion (RT6–RT11):** the symbolic controller drives one move (about 1.5 s), stops, measures, then decides the next move. So stop-and-go motion is expected here, and isn't a sign of lag.
- **Command response (RT4, RT16):** the move check (section 3, step C) measures what each command really does on the floor, and the calibration corrects it.

For the drift near the target, we looked at it from the measurement side: where the robot believes it is versus where it really is. That's what the steps below did. The plan stays useful for the next steps (section 9), for example if the group wants smoother continuous motion.

## 3. What we ran, in order, and what each run told us

| Step | What and why | Command (window 3) | Result | What it means |
|---|---|---|---|---|
| A | **Spin test**: does the odometry count turns right? | `python3 ros/odom_check.py --ros-args --params-file ros/cc_symbolic_params.yaml -p mode:=spin -p turns:=1.0 -p w:=0.4` (also `w:=-0.4`, `±0.8`, and circles with `-p v_spin:=0.1` / `0.2`) | The LiDAR check says real turn ÷ odometry turn = **0.949–0.963** for every kind of turn, both directions | The robot **really turns about 4.5% less** than the wheels report. Judging the end heading by eye ("exactly 90°") was wrong; the LiDAR settled it. |
| A2 | **Line test** | `... -p mode:=line -p distance:=2.0` | About 2 m, straight | Distances are fine. Only turns are off. |
| B | **Fix 1: heading_scale 0.955.** Every heading change from the odometry is multiplied by 0.955 (`common/odom_correction.py`) | (parameter in `ros/cc_symbolic_params.yaml`) | Sim: without the fix, the robot really ends outside the target; with it, inside | |
| C | **Move check** (the 14 moves the controller uses, with true headings now) | `python3 ros/symbolic_move_check.py --ros-args --params-file ros/cc_symbolic_params.yaml` | First 6/14 outside the ±0.04 rad margin, then recalibrated → **0/14 outside** (worst 0.036 rad, 0.4 cm) | New command gains in `controllers/symbolic/calibration.yaml` (e.g. a slow turn on the spot is sent ×1.40) |
| D | **Grid run + LiDAR end check** (grid no longer taped) | `scan_truth.py -p mode:=start` → `symbolic_node.py` → `scan_truth.py -p mode:=end` | The first answers were nonsense (jumped 3 m) | Led to step E |
| E | **LiDAR mount angle** (1 m straight drive) | `scan_truth.py -p mode:=start`, `odom_check.py -p mode:=line -p distance:=1.0`, `scan_truth.py -p mode:=calib` | **−94.9°** (clean match, 1.6 cm) | The LiDAR is mounted turned about 95°, but the robot's model file (URDF `base_laser_joint`) says 0°. Worth reporting. |
| F | Run D re-checked with the right angle | (done offline) | Believed (2.13, 1.56); **really (2.18, 1.42)**: inside the grid, 8 cm below the target | Fix 1 stopped it leaving the grid, but about 15 cm of drift remains over 7.7 m |
| G | **Fix 2: LiDAR position fix** in our node (`common/lidar_localizer.py`) | `symbolic_node.py` with `lidar_localize: true` | 62/62 corrections accepted, each < 2.5 cm. Believed (2.19, 1.60); **LiDAR end check (2.18, 1.62) = target cell [7, 5]** | Belief and reality now agree within about 2 cm, inside the target |

## 4. How the LiDAR parts work (no SLAM, no map file)

- **LiDAR turn check** (`common/scan_rotation.py`, used by `odom_check.py`): the robot stands still for a scan before and after a spin. Seen from the robot, the room is the same, only rotated. The rotation that lines the two scans up is the **real** turn.
- **Scan truth** (`common/scan_icp.py`, `ros/scan_truth.py`): one scan on the start spot, one at the end. ICP slides and turns the end scan until the walls line up with the start scan. That move is the robot's **real** displacement from its start.
- **Position fix during the run** (`common/lidar_localizer.py`): the start scan becomes the "map". At every stop between moves, the current scan is matched against the map, starting from the odometry's guess, and the position is corrected. A new scan is added to the map every 0.8 m, so the far end has its own walls to match. A fix is **rejected** (the odometry is kept) if the match is poor (> 4 cm, < 35% of points agree) or the jump is too big (> 25 cm / 0.2 rad).

**Why the grid didn't need to be taped:** the controller's grid is defined **relative to the start pose**. The robot centre is at (0.16, 0.16) m in the grid, with heading 0.1 rad. Everything is measured from where the robot started. Tape only matters for a human watching, or for a competition judge.

**Limit:** the end check uses the same LiDAR as the position fix, so it isn't fully independent. It does compare only the start and end scans, so it would catch a bad chain of corrections. For proof by eye, mark the start spot. The robot centre should end about **2.16 m straight ahead** of where its nose pointed at the start, and **1.25 m to the left**.

## 5. How to run it now (taped grid or not)

1. Place the robot: centre at (16, 16) cm from the grid corner, nose along the bottom edge, turned slightly inwards (10 cm left for every 1 m ahead). Without a grid, you need 2.3 m clear ahead and 1.7 m clear to the left.
2. **Window 1** (Pi). If you just copied files from Windows, start with the `find ... sed` line:
```
find ~/symbolic_windows -type f \( -name '*.sh' -o -name '*.py' -o -name '*.yaml' \) -exec sed -i 's/\r$//' {} +
unset ROS_DOMAIN_ID RMW_IMPLEMENTATION
source ~/symbolic_windows/ros/env.sh
cd ~/cc_desktop/CC_ros2_ws && source install/local_setup.bash
ros2 launch articubot_one desktop.launch.py slam:=false rviz:=false joy:=false
```
3. **Window 2** (Pi), **LiDAR on** (do not add `lidar:=false`):
```
unset ROS_DOMAIN_ID RMW_IMPLEMENTATION
source ~/symbolic_windows/ros/env.sh
source ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws/install/setup.bash
ros2 launch articubot_one hardware.launch.py
```
4. **Window 3** (Pi):
```
cd ~/symbolic_windows
pgrep -af "ekf_node|tf_to_pose|twist_mux"
python3 ros/scan_truth.py --ros-args --params-file ros/cc_symbolic_params.yaml -p mode:=start
python3 ros/symbolic_node.py --ros-args --params-file ros/cc_symbolic_params.yaml 2>&1 | tee outputs/run_NAME.log
python3 ros/scan_truth.py --ros-args --params-file ros/cc_symbolic_params.yaml -p mode:=end
```
**Expect:** "lidar: map started", then a "lidar: fix ..." line after most moves, then `TASK DONE`, then "N fixes used, 0 rejected". The end check should name cell [7, 5] = target.

`pgrep` should list exactly **one** each of ekf_node, twist_mux and tf_to_pose. If you see duplicates, someone's old launch is still running: kill them, **children included**.

## 6. If the situation changes: what to re-run

| Change | Re-run / change | Why |
|---|---|---|
| Different room | Nothing | The map is scanned fresh at each start. Just don't move furniture **during** a run. |
| Different floor (carpet, rough tiles) | Move check (step C). If any move is outside, recalibrate the gains (`tools/calibrate_moves.py` on the new CSV), then move check again | Grip changes how far commands really turn the robot |
| Different robot, wheels, or caster | Spin tests (A) → new `heading_scale`; move check (C); LiDAR angle (E) | All of these are properties of the robot |
| LiDAR remounted or rotated | `scan_truth.py` calib (step E) → put the new angle in `lidar_yaw` (2 places in `ros/cc_symbolic_params.yaml`) | A wrong angle makes every LiDAR fix wrong |
| New grid, task, or obstacle (`problem.yaml`) | Nothing on the hardware side. The node rebuilds the signs (about 40 s, cached in `outputs/symbolic_cache`) | Hardware numbers don't depend on the task |
| Margin `disturbance` changed in `config_symbolic.yaml` | New signs are computed automatically. Check the start isn't "lost" | Larger margins can make the task unsolvable (0.06 rad was) |
| Lots of "fix rejected" lines | Check the LiDAR is on and nothing is blocking it. The run still continues on odometry | Poor matches are refused on purpose |
| No LiDAR available | Set `lidar_localize: false`. Expect about 15 cm of drift at the end | Fix 1 + calibration only |

## 7. Known gotchas

- Copying from Windows brings back CRLF line endings, which break `env.sh` (garbled "librmw_cy" error). Run the `find ... sed` line **before** sourcing.
- ROS parameters need floats: `turns:=1.0`, not `1`.
- Restart windows 1 and 2 with the robot **on the start spot** (the odometry origin is wherever the EKF starts).
- slam_toolbox is installed but not used: as configured, it only followed the wheels.

## 8. Logs

The laptop's `outputs/` is in the branch. **Tonight's logs are on the Pi** (`~/symbolic_windows/outputs/`: move checks, `step5_hfix_run1.log`, `step5_lidar_run1.log`, `scan_truth_*.npz`, `symbolic_2026121*.csv`). They are not on the laptop yet, because copies only ever went laptop → Pi. To add them (laptop, WSL):
```
cd /mnt/c/Users/HP/Desktop/robotics/repo/RoboticsControllers
rsync -av x@192.168.0.108:~/symbolic_windows/outputs/ ./outputs/
git add outputs
git commit -m "Add Pi logs from the 11-12 Dec hardware runs"
git push
```

## 9. Next steps for whoever picks this up

1. **Run on the taped grid** (section 5), 3 times, and note where the robot really stops each time. Expected: inside the target cell, with a "lidar: fix" line after almost every move (62 for 63 moves tonight) and 0 rejected.
2. **Check by eye or tape measure**: compare the robot's real end position on the tape with the `TASK DONE` grid pose and the scan-truth RESULT. They should agree within about 5 cm.
3. **Try the other order** (`visit_in_order: [A, B, target]` in `problem.yaml`) to show it isn't tied to one route.
4. **Tell the TA or the robot's owner** that the LiDAR is mounted at about −95°, not the 0° in the URDF. That would also explain why SLAM didn't correct the turns.
5. **Optional, from the RT plan:** for smoother motion than stop-and-go, RT6/RT7 (constant velocity and ramps) and RT13/RT16 (the motor speed loop) are the right tests. That would be a controller change (driving continuously between decisions), not a fix for the position drift.
