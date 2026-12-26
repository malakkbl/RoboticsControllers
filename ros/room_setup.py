#!/usr/bin/env python3
"""Tie the walls of the room to the grid on the floor (once per room), or ask the robot where it is.

Once, with the grid laid out in the demo room (windows 1 and 2 running, LiDAR on):
    python3 ros/room_setup.py
  You put the robot in the 4 corner cells, one after the other, and press Enter each time. At the 4th one it turns once
  around itself. Result: outputs/room_map.npz. Do it again if the grid, big furniture or the LiDAR was moved.
Any time after that (the robot does not move):
    python3 ros/room_setup.py --ros-args -p mode:=where
  Prints the cell and the direction of the nose. Good check: put it in A by hand and see if it says A.
Setup ended NOT SAVED, but the robot was well placed? Compute it again from the 4 scans already taken (robot not needed):
    python3 ros/room_setup.py --ros-args -p mode:=redo
Then, with the robot anywhere in the grid (it turns once around itself, to see where the LiDAR sits on it):
    python3 ros/room_setup.py --ros-args -p mode:=turn

How it works: common/room_map.py. The angle of the LiDAR (lidar_yaw) is read from ros/cc_symbolic_params.yaml.
Parameters: mode setup | where | redo | turn, spin true (false = do not turn at the 4th corner), map_file "" = outputs/room_map.npz.
"""
import collections
import importlib
import math
import pathlib
import sys
import time
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan

from common.pose_utils import POSE_MSG_TYPES, extract_pose
from common.room_map import RoomMap, build_room, elsewhere, fit_lever, odd_corner, robust_icp
from common.scan_icp import grid_to_points, rotate_points
from common.scan_rotation import average_grids, scan_to_grid
from controllers.symbolic.anywhere import describe
from controllers.symbolic.world import GridWorld

warnings.filterwarnings("ignore", "All-NaN slice")
MAP_FILE = ROOT / "outputs" / "room_map.npz"
SCANS_FILE = ROOT / "outputs" / "room_setup_scans.npz"      # kept to look at a failed setup
PARAMS = ROOT / "ros" / "cc_symbolic_params.yaml"
N_SCANS = 10
STEP_BACK_S = 4.0       # time to move away from the robot after Enter
SPIN_W = 0.5            # rad/s


def forget_old_keys():
    """An Enter pressed twice must not skip a corner."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass


class NoData(Exception):
    pass


def lidar_yaw_from_params():
    return float(yaml.safe_load(PARAMS.read_text())["symbolic_controller"]["ros__parameters"].get("lidar_yaw", 0.0))


class RoomSetup(Node):
    def __init__(self):
        super().__init__("room_setup")
        p = lambda name, default: self.declare_parameter(name, default).value
        self.mode = str(p("mode", "setup"))
        if self.mode not in ("setup", "where", "redo", "turn"):
            raise ValueError("mode must be setup, where, redo or turn")
        self.spin_wanted = bool(p("spin", True))
        self.map_file = pathlib.Path(str(p("map_file", "")) or MAP_FILE)
        self.yaw = float(p("lidar_yaw", lidar_yaw_from_params()))
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        kind = str(p("pose_type", "Odometry"))
        module, cls = POSE_MSG_TYPES[kind]
        self.create_subscription(getattr(importlib.import_module(module), cls), str(p("pose_topic", "/odometry/filtered")),
                                 lambda m: self._on_pose(extract_pose(m, kind)), qos)
        self.create_subscription(LaserScan, str(p("scan_topic", "/scan")), self._on_scan, qos)
        self.pub = self.create_publisher(Twist, str(p("cmd_topic", "/cmd_vel")), 10)
        self.world = GridWorld.from_yaml()
        self.pose, self.pose_t = None, 0.0
        self.scans = collections.deque(maxlen=N_SCANS)

    def _on_pose(self, pose):
        self.pose, self.pose_t = pose, time.monotonic()

    def _on_scan(self, m):
        self.scans.append(scan_to_grid(m.ranges, m.angle_min, m.angle_increment, m.range_min, m.range_max))

    # ---- small steps ----------------------------------------------------------------
    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def standing_points(self):
        """1 s of LiDAR, averaged -> points in the robot frame (centred on the LiDAR). Again if the view moves."""
        for _ in range(4):
            self.scans.clear()
            end = time.monotonic() + 6.0
            while len(self.scans) < N_SCANS:
                rclpy.spin_once(self, timeout_sec=0.05)
                if time.monotonic() > end:
                    raise NoData("no LiDAR data: is window 2 running, with the LiDAR on?")
            g = list(self.scans)
            with np.errstate(all="ignore"):
                moved = np.nanmedian(np.abs(average_grids(g[:4]) - average_grids(g[-4:])))
            if moved < 0.02:
                return rotate_points(grid_to_points(average_grids(g)), self.yaw)
            print("   the robot is still moving, I look again...")
        raise NoData("the robot never stood still")

    def send(self, w):
        m = Twist()
        m.angular.z = float(w)
        self.pub.publish(m)

    def stop(self):
        for _ in range(3):
            self.send(0.0)

    def quarter_turn(self):
        """About 90 deg to the left on the spot, measured by the wheels."""
        self.wait(0.3)                                    # fresh position: the matching before this took a while
        if self.pose is None or time.monotonic() - self.pose_t > 0.5:
            raise NoData("no position from the wheels: is window 1 running?")
        last, turned, t0 = self.pose[2], 0.0, time.monotonic()
        try:
            while turned < math.pi / 2 - 0.1:
                self.send(SPIN_W)
                self.wait(1 / 30)
                turned += math.remainder(self.pose[2] - last, 2 * math.pi)
                last = self.pose[2]
                t = time.monotonic() - t0
                if time.monotonic() - self.pose_t > 0.5 or t > 10 or (t > 2.5 and turned < 0.1):
                    raise NoData("the robot is not turning (motor power on?)")
        finally:
            self.stop()
        self.wait(1.0)

    # ---- the two modes --------------------------------------------------------------
    def setup(self):
        W = self.world
        c, r = W.cols - 1, W.rows - 1
        named = lambda cell: next((n for n, cells in W.region_cells.items() if tuple(cell) in cells), None)
        tag = lambda cell, text: f"{text}" + (f" (= {named(cell)})" if named(cell) else "")
        spots = [((0, 0), "the S corner cell", "along the bottom edge, away from S", 0.0),
                 ((c, 0), tag((c, 0), "the other end of the bottom edge"), "the same way as at corner 1 (do not turn the robot, only carry it over)", 0.0),
                 ((c, r), tag((c, r), "the corner cell above that one"), "back along the top edge, towards the S side", math.pi),
                 ((0, r), tag((0, r), "the last corner cell, above S"), "the same way as at corner 3 (do not turn the robot, only carry it over)", math.pi)]
        print("\nROOM SETUP: 4 corner cells. Each time: put the round plate in the MIDDLE of the cell (same gap to its 4 "
              "marks),\nturn the nose (small red wheel) as I say, press Enter, step back. The nose can be 20 deg off, the "
              "middle must be good to 1 cm.\n")
        scans, centres, guesses = [], [], []
        for k, (cell, text, nose, th) in enumerate(spots, 1):
            forget_old_keys()
            input(f"{k}/4  cell [{cell[0]}, {cell[1]}]: {text}. Nose {nose}.\n     Ready? Press Enter and step back... ")
            self.wait(STEP_BACK_S)
            scans.append(self.standing_points())
            x0, y0, x1, y1 = W.cell_rect(cell)
            centres.append(((x0 + x1) / 2 - W.x0, (y0 + y1) / 2 - W.y0))
            guesses.append((*centres[-1], th))
            print(f"     scanned: {len(scans[-1])} points")
            if len(scans[-1]) < 100:
                raise NoData("the LiDAR sees too few walls here")
        SCANS_FILE.parent.mkdir(exist_ok=True)
        np.savez(SCANS_FILE, guesses=np.array(guesses), centres=np.array(centres), **{f"scan{k}": s for k, s in enumerate(scans)})
        room, fit = self.build(scans, guesses, centres)
        if room is None:
            return False
        if self.spin_wanted:
            self.measure_lever(room, fit["poses"][-1])
        return self.save(room)

    def redo(self):
        if not SCANS_FILE.exists():
            print("no saved scans: run python3 ros/room_setup.py first")
            return False
        with np.load(SCANS_FILE) as d:
            scans = [d[f"scan{k}"] for k in range(4)]
            guesses, centres = [tuple(g) for g in d["guesses"]], [tuple(c) for c in d["centres"]]
        room, _ = self.build(scans, guesses, centres)
        return room is not None and self.save(room)

    def turn(self):
        if not self.map_file.exists():
            print("no room map yet: run python3 ros/room_setup.py first")
            return False
        room = RoomMap.load(self.map_file)
        print("It will turn once around itself. Step back...")
        self.wait(STEP_BACK_S)
        pose, _, problem = room.locate(self.standing_points() + room.lever)
        if problem:
            print(f"I DON'T KNOW where I am: {problem}. Nothing changed.")
            return False
        c, s = math.cos(pose[2]), math.sin(pose[2])        # back to the pose of the LiDAR itself
        lx, ly = room.lever
        return self.measure_lever(room, (pose[0] + c * lx - s * ly, pose[1] + s * lx + c * ly, pose[2])) and self.save(room)

    def save(self, room):
        room.save(self.map_file)
        print(f"\nSAVED: {self.map_file.name}. Check it: put the robot in a cell you choose and run\n"
              "  python3 ros/room_setup.py --ros-args -p mode:=where")
        return True

    def build(self, scans, guesses, centres):
        """-> (RoomMap, fit), or (None, fit) when the result is doubtful (it says why)."""
        W = self.world
        print("Putting the 4 scans together (up to a minute)...")
        room, fit, quality = build_room(scans, guesses, centres, (W.width, W.height))

        problems = []
        for k, ((match, agree, _), err, pose, (_, _, th)) in enumerate(zip(quality, fit["errors"], fit["poses"], guesses), 1):
            off = math.degrees(math.remainder(pose[2] - th, 2 * math.pi))
            print(f"  corner {k}: walls match {100 * match:.1f} cm, {100 * agree:.0f} % agree; robot {100 * err:.1f} cm from "
                  f"where the grid says; nose {off:+.0f} deg from what I asked")
            if match > 0.04 or agree < 0.45:
                problems.append(f"the scan of corner {k} does not fit the others (people walking around? furniture moved?)")
            if abs(off) > 50:
                problems.append(f"at corner {k} the nose points the wrong way")
        for k, _ in elsewhere(scans, fit["poses"], quality, fit["scale"], room.size):
            problems.append(f"scan {k + 1} fits better somewhere else in the grid than in the cell I asked for: were two "
                            "corners swapped, or was the robot in another cell?")
        cell_cm = 100 * W.cs / fit["scale"]
        print(f"  your cells measure {cell_cm:.1f} cm on average (problem.yaml says {100 * W.cs:.1f})")
        if fit["errors"].max() > 0.02:
            problems.append(f"the 4 corners do not form the grid of problem.yaml ({100 * fit['errors'].max():.0f} cm off): a "
                            "corner mark is misplaced, or the robot was not in the middle of a cell")
            odd = odd_corner(fit["poses"], centres)
            if odd and not problems[:-1]:
                k, dx, dy = odd
                problems.append(f"the odd one is corner {k + 1}: seen from the 3 others, the robot stood about "
                                f"{100 * abs(dx):.0f} cm too far {'right' if dx > 0 else 'left'} and {100 * abs(dy):.0f} cm too "
                                f"far {'up' if dy > 0 else 'down'} on the plan (S = bottom left), give or take 5 cm")
        if abs(fit["scale"] - 1) > 0.04:
            problems.append("the cells are more than 4 % bigger or smaller than cell_size in problem.yaml")
        if problems:
            print("\nNOT SAVED: " + ";\n           ".join(problems) + f"\nThe scans are in {SCANS_FILE.relative_to(ROOT)}.")
            return None, fit
        return room, fit

    def measure_lever(self, room, here):
        """One turn on the spot, a scan at every quarter -> where the LiDAR sits, seen from the point it turns around."""
        print("Now it turns once around itself, to see where the LiDAR sits compared with the wheels. Keep away...")
        poses = []
        try:
            for k in range(4):
                if k:
                    self.quarter_turn()
                pts = self.standing_points()
                if k:                                      # heading guess: previous one + a quarter turn
                    here = room.locate_near(pts, (here[0], here[1], here[2] + math.pi / 2), reach=0.16, turn=0.5)[1]
                else:
                    here = robust_icp(room.pts, pts, here, gate=0.2)
                poses.append(here)
            lever, left = fit_lever(poses)
            if left > 0.02 or np.hypot(*lever) > 0.10:
                raise NoData(f"unclear result ({100 * np.hypot(*lever):.0f} cm, leftover {100 * left:.1f} cm)")
        except NoData as e:
            print(f"  skipped: {e}. The map works without it: positions can be 1 to 2 cm less exact.")
            return False
        room.lever = lever
        print(f"  the LiDAR sits {100 * lever[0]:+.1f} cm ahead and {100 * lever[1]:+.1f} cm left of the point it turns "
              f"around (leftover {100 * left:.1f} cm)")
        return True

    def where(self):
        if not self.map_file.exists():
            print("no room map yet: run python3 ros/room_setup.py first")
            return False
        room = RoomMap.load(self.map_file)
        print("Looking around, step back...")
        self.wait(2.0)
        pose, info, problem = room.locate(self.standing_points() + room.lever)
        if problem:
            print(f"I DON'T KNOW: {problem}.")
            return False
        print(f"I AM IN {describe(self.world, room.to_grid(pose))}\n  (match {100 * info['match']:.1f} cm, "
              f"{100 * info['agree']:.0f} % agree, next best place {100 * info['second']:.0f} %)")
        return True


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # so Ctrl+C can still send zero speed
    node, ok = RoomSetup(), False
    try:
        ok = getattr(node, node.mode)()
    except NoData as e:
        print(f"\nSTOPPED, nothing saved: {e}")
    except (KeyboardInterrupt, EOFError):
        print("\nstopped, nothing saved")
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
