#!/usr/bin/env python3
"""The symbolic controller, started from ANY place of the grid, facing any way.

    python3 ros/symbolic_anywhere.py --ros-args --params-file ros/cc_symbolic_params.yaml

Same node as ros/symbolic_node.py (same signs, same driver, same parameters, same safety stops). Three differences:
  1. It is not told where it starts. It loads the signs, then waits: put the robot down, press Enter, step back. It
     compares what the LiDAR sees with outputs/room_map.npz (made once by ros/room_setup.py) and finds its cell and heading.
     If it is not sure, or there is no sign there, it says why, DOES NOT MOVE, and waits for the next Enter.
  2. During the run, the position fixes are made against that same room map.
     Where there is no sign (nose to the wall, close to an edge) it first turns or drives a little to reach one.
  3. In the target it makes a few more moves of the same menu to get closer to the middle.
Windows 1 and 2 do NOT have to be restarted when the robot was carried to another place.

Extra parameters: map_file "" = outputs/room_map.npz, wait_enter true (false = start at once, stop if not sure),
to_middle true (false = stop as soon as the robot is inside the target, as before).
"""
import pathlib
import select
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ros"))

import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions

import symbolic_node as base
from common.room_map import RoomLocalizer, RoomMap
from common.scan_icp import grid_to_points, rotate_points
from common.scan_rotation import average_grids, scan_to_grid
from controllers.symbolic.anywhere import AnywhereDriver, check_start, describe
from controllers.symbolic.controller import task_path

warnings.filterwarnings("ignore", "All-NaN slice")
N_SCANS = 10            # 1 s of LiDAR, averaged
STEP_BACK_S = 3.0       # after Enter, time to move away
MAX_WAIT_S = 15.0       # give up if no still picture of the room comes


class AnywhereNode(base.SymbolicNode):
    def __init__(self):
        base.SymbolicDriver = AnywhereDriver              # the parent builds its driver with this name
        self.room = None
        super().__init__()
        p = lambda name, default: self.declare_parameter(name, default).value
        map_file = pathlib.Path(str(p("map_file", "")) or ROOT / "outputs" / "room_map.npz")
        self.wait_enter = bool(p("wait_enter", True))
        self.driver.ctrl.runner.to_middle = bool(p("to_middle", True))
        if not map_file.exists():
            raise FileNotFoundError(f"no {map_file.name}: run  python3 ros/room_setup.py  first (once per room)")
        self.room = RoomMap.load(map_file)
        self.loc = RoomLocalizer(float(self.get_parameter("lidar_yaw").value), self.room,
                                 threaded=bool(self.get_parameter("lidar_threaded").value)) \
            if self.loc is not None else None
        if self.loc is None:
            raise ValueError("lidar_localize must be true: without the LiDAR it cannot know where it is")
        self.phase, self.phase_t, self.first = "ask", 0.0, []

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pose(self, msg):
        super()._on_pose(msg)
        if self.pose is not None and self.room is not None:
            self.pose = np.array(self.room.to_grid(self.pose))      # metres of the room -> cells of the grid

    def _on_scan(self, msg):
        if self.room is None:
            return
        if self.phase == "look":
            t = self._now()
            if t - self.phase_t > (STEP_BACK_S if self.wait_enter else 0.5) and self.loc.still_since is not None \
                    and t - self.loc.still_since > 0.5:
                self.first.append(scan_to_grid(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max))
            else:
                self.first = []
        elif self.phase == "run":
            super()._on_scan(msg)

    def _tick(self):
        if self.finished or self.room is None:
            return
        if self.phase == "run":
            if self.driver.t0 is None and self.last_pose_time.nanoseconds * 1e-9 < self.phase_t:
                return                                    # wait for a position newer than the search
            super()._tick()
            return
        self._publish(0.0, 0.0)
        log = self.get_logger()
        if self.phase == "ask":
            if self.wait_enter:
                forget_old_keys()
                log.info("READY. Put the robot down anywhere in the grid, press Enter, step back.")
                self.phase = "enter"
            else:
                self._look()
        elif self.phase == "enter":
            if select.select([sys.stdin], [], [], 0)[0]:
                if not sys.stdin.readline():
                    log.error("no keyboard here: use -p wait_enter:=false")
                    self.finished = True
                    return
                log.info(f"looking around in {STEP_BACK_S:.0f} s...")
                self._look()
        elif self.phase == "look":
            if len(self.first) >= N_SCANS:
                self._locate()
            elif self._now() - self.phase_t > MAX_WAIT_S:
                missing = "position (window 1)" if self.pose is None else "still picture from the LiDAR (window 2)"
                self._refuse(f"no {missing}")

    def _look(self):
        self.phase, self.phase_t, self.first = "look", self._now(), []

    def _refuse(self, why):
        self.get_logger().warn(f"NOT STARTING: {why}.")
        self.phase = "ask"
        if not self.wait_enter:
            self.finished = True

    def _locate(self):
        grids, self.first = self.first[-N_SCANS:], []
        with np.errstate(all="ignore"):
            moved = float(np.nanmedian(np.abs(average_grids(grids[:4]) - average_grids(grids[-4:]))))
        if not moved < 0.02:                              # still in someone's hands, or the LiDAR sees nothing
            self._refuse("the robot is being moved, or the LiDAR sees nothing")
            return
        pts = rotate_points(grid_to_points(average_grids(grids)), self.loc.yaw) + self.room.lever
        pose, info, problem = self.room.locate(pts)
        if problem:
            self._refuse(f"I am not sure where I am: {problem}. Try another spot or heading, or do the room setup again")
            return
        grid = np.array(self.room.to_grid(pose))
        self.get_logger().info(f"I AM IN {describe(self.driver.world, grid)} (match {100 * info['match']:.1f} cm, "
                               f"{100 * info['agree']:.0f} % agree, next best place {100 * info['second']:.0f} %)")
        problem = check_start(self.driver.ctrl, grid)
        if problem:
            self._refuse(problem)
            return
        self.loc.set_start(pose, self.loc.last_odom)
        self.pose = grid
        self.driver.world.start_pose = [float(c) for c in grid]     # only for the reference line of the live plot
        self.driver.path = task_path(self.driver.world)
        self.phase, self.phase_t = "run", self._now()


def forget_old_keys():
    """An Enter pressed too early (while the signs were loading) must not start the robot."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:                                     # not a terminal (tests)
        pass


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # so Ctrl+C can still send zero speed
    node = None
    try:
        node = AnywhereNode()
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, ValueError) as e:
        print(f"STOPPED: {e}")
    finally:
        if node is not None:
            node.stop()
            node.save_log()
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
