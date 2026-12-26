"""How is the LiDAR turned on the robot? (used by ros/lidar_mount.py, no ROS in here)

The robot drives straight ahead between two scans taken at standstill. The LiDAR does not know where the robot's
nose is: it only sees in which direction, seen from its own zero mark, the room moved. The wheels know the robot
went straight ahead. The difference between the two directions is the mounting angle (lidar_yaw).
The matching itself (ICP) is common/scan_icp.py. What is added here: checks that refuse a doubtful answer.
"""
import math
import os
import pathlib
import re

import numpy as np
import yaml

from common.scan_icp import icp, score

MAX_MATCH = 0.03        # m, the two scans must lie on each other this well (12 and 25 Dec: 1.6 and 1.8 cm)
MIN_AGREE = 0.45        # share of points that agree (25 Dec: 66 %)
MAX_DIST_ERR = 0.05     # m, LiDAR and wheels must agree on the distance driven
MAX_TURN = 0.15         # rad, more than this was not a straight drive
MIN_DRIVE = 0.5         # m, a shorter drive gives a poor direction


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def measure(start_pts, end_pts, move):
    """start_pts, end_pts: LiDAR points in the LiDAR's own frame. move = (ahead, left, turn) from the wheels.
    Returns (yaw_deg or None, info dict, list of problems). Save the angle only if the list is empty."""
    ahead, left, turn = move
    d = math.hypot(ahead, left)
    if d < MIN_DRIVE:
        return None, {}, [f"the robot only moved {100 * d:.0f} cm"]
    # Try every direction the drive could have in the LiDAR's eyes: best start of each 15 deg slice, then refine the
    # 10 most promising slices with ICP
    starts, found = [], []
    for sector in range(0, 360, 15):
        tries = [(d * math.cos(b), d * math.sin(b), turn + dth)
                 for b in np.radians([sector, sector + 5, sector + 10]) for dth in (-0.05, 0.05)]
        starts.append(min((score(start_pts, end_pts, p)[0], p) for p in tries))
    for _, guess in sorted(starts)[:10]:
        pose = icp(start_pts, end_pts, guess)
        match, agree = score(start_pts, end_pts, pose)
        dist = math.hypot(pose[0], pose[1])
        if abs(dist - d) < 3 * MAX_DIST_ERR:
            yaw = math.degrees(_wrap(math.atan2(left, ahead) - math.atan2(pose[1], pose[0])))
            found.append(dict(yaw=yaw, match=match, agree=agree, dist=dist, turn=float(pose[2])))
    if not found:
        return None, {}, ["the two scans do not fit together at all"]
    best = min(found, key=lambda f: f["match"])
    problems = []
    if best["match"] > MAX_MATCH:
        problems.append(f"poor match: {100 * best['match']:.1f} cm (must be under {100 * MAX_MATCH:.0f})")
    if best["agree"] < MIN_AGREE:
        problems.append(f"only {100 * best['agree']:.0f} % of the points agree (must be over {100 * MIN_AGREE:.0f} %)")
    if abs(best["dist"] - d) > MAX_DIST_ERR:
        problems.append(f"the LiDAR saw {100 * best['dist']:.0f} cm but the wheels counted {100 * d:.0f} cm")
    if abs(turn) > MAX_TURN or abs(_wrap(best["turn"] - turn)) > MAX_TURN:
        problems.append(f"the drive was not straight (wheels {math.degrees(turn):+.0f} deg, "
                        f"LiDAR {math.degrees(best['turn']):+.0f} deg)")
    # A long empty corridor looks the same driving forwards or backwards: two angles fit, so neither can be trusted
    for f in found:
        if abs((f["yaw"] - best["yaw"] + 180) % 360 - 180) > 10 and f["match"] < best["match"] + 0.01 \
                and f["agree"] > best["agree"] - 0.15:
            problems.append(f"two angles fit equally well ({best['yaw']:+.0f} and {f['yaw']:+.0f} deg): "
                            "the room looks too symmetric from here")
            break
    return best["yaw"], best, problems


_LINE = re.compile(r"^(\s+lidar_yaw:[ \t]*)([^\s#]+)", re.M)


def save_yaw(path, yaw_deg):
    """Write the angle in EVERY lidar_yaw line of the params file; the rest of the file (comments too) is untouched.
    Returns the old values. Raises, leaving the file as it was, if anything looks wrong."""
    path = pathlib.Path(path)
    with open(path, encoding="utf-8", newline="") as f:       # newline="": keep the line endings as they are
        text = f.read()
    value = f"{yaw_deg + 0.0:.1f}"                            # always with a decimal point: ROS needs a float
    value = "0.0" if value == "-0.0" else value
    old = [m.group(2) for m in _LINE.finditer(text)]
    new = _LINE.sub(lambda m: m.group(1) + value, text)
    params = {name: node["ros__parameters"] for name, node in yaml.safe_load(new).items()}
    for name in ("symbolic_controller", "scan_truth"):        # the two programs that use the angle
        if params.get(name, {}).get("lidar_yaw") != float(value):
            raise ValueError(f"no lidar_yaw line for {name} in {path.name}")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(new)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, path.stat().st_mode)
    os.replace(tmp, path)
    return old
