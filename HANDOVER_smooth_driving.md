# Start anywhere, drive smoothly: handover (25-26 Dec 2026)

Follows [HANDOVER_symbolic_hardware.md](HANDOVER_symbolic_hardware.md). Task: B -> A -> target, always avoid C and the obstacle.
All commands run on the Pi, in the folder that holds this repo (written `~/symbolic_windows` here).

## 1. What is new

- **Start anywhere.** Put the robot down anywhere in the grid, facing any way. It compares what the LiDAR sees with a map of the
  room, finds its cell and heading, then follows the signs. If it isn't sure where it is, it says why and doesn't move.
- **Drives smoothly.** 20 to 25 stops instead of about 60, for a LiDAR fix about every 4 moves.
- **Stops well inside T.** Once in T it goes closer to the middle. In our 4 runs it stopped, by its own LiDAR position, 1 to 5 cm
  from the middle (before, it stopped near a corner of T).

The model, the moves and the signs (the synthesis) did not change.

## 2. Three versions, same grid file, same room map

| Version | Run | Tested on the robot |
|---|---|---|
| Stop-and-go | `ros/symbolic_anywhere.py` | 2 runs, both ended in T: 112 s (62 moves), 108 s (60 moves) |
| Smooth 1 | `ros/symbolic_smooth1.py` | 1 run, ended in T: 82 s, 20 stops. It ran under the name `symbolic_smooth.py`; the renamed file has the same driving code but has only run in simulation |
| Smooth 2 | `ros/symbolic_smooth.py` | 1 run, ended in T: 85 s, 25 stops |

Smooth 2 has shorter stops, a stricter safety check for turns on the spot, and stops once it is within 7 cm of the middle of T.
Small wheel slips were seen in its run, and smooth 1 looked a bit better. The two runs did not start facing the same way, so
this is **not a fair comparison yet**. No LiDAR fix was rejected in any of these 4 runs.

## 3. How to run

**Window 1** (position):
```
unset ROS_DOMAIN_ID RMW_IMPLEMENTATION
source ~/symbolic_windows/ros/env.sh
cd ~/cc_desktop/CC_ros2_ws && source install/local_setup.bash
ros2 launch articubot_one desktop.launch.py slam:=false rviz:=false joy:=false
```
**Window 2** (motors and LiDAR):
```
unset ROS_DOMAIN_ID RMW_IMPLEMENTATION
source ~/symbolic_windows/ros/env.sh
source ~/Desktop/Robotics/robot_lab_ws_wheel_odometry_only/robot_lab_ws/install/setup.bash
ros2 launch articubot_one hardware.launch.py
```
**Window 3**: choose one of the three `python3` lines. Wait for READY, put the robot down, press Enter, step back.
```
unset ROS_DOMAIN_ID RMW_IMPLEMENTATION
source ~/symbolic_windows/ros/env.sh
cd ~/symbolic_windows
python3 ros/symbolic_anywhere.py --ros-args --params-file ros/cc_symbolic_params.yaml 2>&1 | tee outputs/run_stopgo.log
python3 ros/symbolic_smooth1.py --ros-args --params-file ros/cc_symbolic_params.yaml 2>&1 | tee outputs/run_smooth1.log
python3 ros/symbolic_smooth.py --ros-args --params-file ros/cc_symbolic_params.yaml 2>&1 | tee outputs/run_smooth2.log
```
Ctrl+C stops the robot. Use new log names if you want to keep the old logs.

## 4. Demo day, new room, new grid, or the LiDAR moved

Do only what applies, in this order, with windows 1 and 2 running. In a new room, that is all of it.

**a. New grid or task.** Edit `controllers/symbolic/problem.yaml`. The next start computes new signs (a few minutes on the Pi), so
start it once before your turn.

**b. The LiDAR was taken off or turned: arrow, then angle.**
1. Stick it back with the **arrow on top pointing forward**, towards the small red wheel (the front of the robot).
2. By hand it is never exactly straight, and 1 or 2 degrees already shift the position. So let the robot measure the angle. It
   needs 1.5 m free ahead, any floor. It drives 1 m and saves the angle by itself in `ros/cc_symbolic_params.yaml`, or says NOT SAVED and why.
   ```
   python3 ros/lidar_mount.py --ros-args --params-file ros/cc_symbolic_params.yaml
   ```
   **Not yet tried on the real robot, only in simulation.** The 3-step method that did work on it (it gave 0.5 deg) is step E of
   section 3 in the first handover; there you write the angle in the 2 `lidar_yaw` lines yourself.

**c. New room, the grid or big furniture moved, or b was done: the 4-corner setup.** This is how the robot learns the room, and
where the grid lies in it.
```
python3 ros/room_setup.py
```
It asks for 4 corner cells, one after the other. Each time: put the round plate in the middle of the cell, press Enter, step back.

| | Cell (col, row) | Nose |
|---|---|---|
| 1 | S, (0, 0) | along the bottom edge, away from S |
| 2 | other end of the bottom edge, (7, 0) | same as 1, just carry it over |
| 3 | the corner above it, (7, 5) = T | back along the top edge, towards the S side |
| 4 | last corner, above S, (0, 5). This is **not** B | same as 3, just carry it over |

The nose can be 20 deg off, but the middle should be good to 1 cm. After corner 4 it makes 3 quarter turns by itself. It ends with
SAVED, or NOT SAVED and what looks wrong.

**d. Check it** in 2 or 3 cells. The robot doesn't move, it only says where it thinks it is:
```
python3 ros/room_setup.py --ros-args -p mode:=where
```

`outputs/room_map.npz` in this repo is only valid for our lab, with the grid where it was on 26 Dec.

## 5. What to tell the professor about the guarantee

- **Stop-and-go:** each move is chosen from a position measured standing still. The guarantee holds as long as each move ends
  within the assumed disturbance (1 cm, 0.04 rad).
- **Smooth:** the next sign is read about 8 cm before the end of a move. The robot knows its position less well then, so the
  same safety check is done for every cell where it could be. If the next move is safe from all of them, it continues, else it
  stops. This needs one more assumption: the position error while driving stays within 2 to 3 cm (up to 4.5 cm after turns on
  the spot, in smooth 2). That comes from the logs of 3 runs. **It is measured, not proven.**
- **No guarantee, only a model check:** the few extra moves before the first sign, and those inside T to get nearer the middle.

## 6. What's left

1. **Compare smooth 1 and smooth 2 fairly:** same start, same direction, 2 or 3 runs each.
2. **Try another grid,** for example with the other order (`visit_in_order: [A, B, target]`).
3. **Test the quick LiDAR angle command** (section 4b) on the real robot, because it is needed on demo day.
4. **Ask the professor** whether we can place the robot in the 4 corners before our turn.

Two numbers to keep in mind: the config uses a robot radius of 10 cm, but on photos the round plate looks closer to 12.5 cm (to
measure). And the command gains (`controllers/symbolic/calibration.yaml`) were measured on moves that start and stop, not on
smooth driving.

## 7. Files

- `controllers/symbolic/anywhere.py`, `smooth1.py`, `smooth.py`: the three drivers, no ROS inside
- `common/room_map.py`, `ros/room_setup.py`: the room map and finding the robot in it
- `common/lidar_mount.py`, `ros/lidar_mount.py`: the LiDAR angle
- `tests/check_symbolic_anywhere.py`, `tests/check_symbolic_smooth.py`: simulation, no robot needed (`python tests/check_symbolic_smooth.py`)
- `outputs/run_*.log`, `outputs/symbolic_202612*.csv`: logs of the real runs
