"""Checks for the LiDAR odometry check: the heading correction and the scan comparison. No ROS, no robot.
Run: python tests/test_lidar_check.py

The scans are made up: a room with walls and two boxes, "seen" from two robot poses by casting rays."""
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from common.odom_correction import HeadingCorrection
from common.scan_compare import difference, move_in_start_frame, real_move, turn_ratio, wrap
from common.fake_world import lidar_points


def check_heading_correction():
    k_true = 0.955                                   # the robot really turns this much of what the wheels report

    def odometry_circle(radius, laps, n=2000):
        """(true poses, odometry poses) of a counter-clockwise circle that the CONTROLLER drives until the odometry says
        `laps` laps (radius = the circle in the odometry). The real robot turns only k_true of what the wheels report."""
        true, odo = [(0.0, 0.0, 0.0)], [(0.0, 0.0, 0.0)]
        d_odo = 2 * math.pi * laps / n               # heading change per step, as the odometry counts it
        d_true = k_true * d_odo                      # what the robot really turned
        ds = radius * d_odo                          # distance per step (the distance is reliable)
        for _ in range(n):
            x, y, th = true[-1]
            true.append((x + ds * math.cos(th + d_true / 2), y + ds * math.sin(th + d_true / 2), th + d_true))
            x, y, th = odo[-1]
            odo.append((x + ds * math.cos(th + d_odo / 2), y + ds * math.sin(th + d_odo / 2), th + d_odo))
        return true, odo

    true, odo = odometry_circle(0.4, 1.0)
    # without the correction: after "one lap" in the odometry the real robot has not closed the circle
    gap = math.hypot(*np.subtract(true[-1][:2], true[0][:2]))
    assert gap > 0.10, gap                            # about 2 * 0.42 * sin(8 deg) = 0.12 m
    # with it, the corrected poses are the true ones (the correction is the exact inverse of the over-reporting)
    corr = HeadingCorrection(k_true)
    out = [corr.update(p) for p in odo]
    err = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(out, true))
    herr = max(abs(wrap(a[2] - b[2])) for a, b in zip(out, true))
    assert err < 1e-6 and herr < 1e-6, (err, herr)
    # scale 1.0 changes nothing; straight driving is unchanged by any scale; the first pose passes through
    c1 = HeadingCorrection(1.0)
    assert all(c1.update(p) == tuple(p) for p in odo[:50])
    c2 = HeadingCorrection(0.955)
    line = [c2.update((0.01 * i, 0.0, 0.0)) for i in range(100)]
    assert abs(line[-1][0] - 0.99) < 1e-9 and abs(line[-1][1]) < 1e-12 and line[-1][2] == 0.0
    c3 = HeadingCorrection(0.955)
    assert c3.update((2.0, -1.0, 0.7)) == (2.0, -1.0, 0.7)
    # separate factors: the first is used for left turns only, the second for right turns; straight steps keep both
    both = HeadingCorrection(0.9, 0.8)
    both.update((0.0, 0.0, 0.0))
    assert abs(both.update((0.0, 0.0, 0.1))[2] - 0.09) < 1e-12                      # +0.1 rad left
    assert abs(both.update((0.0, 0.0, 0.0))[2] - (0.09 - 0.08)) < 1e-12             # -0.1 rad right
    print(f"  ok  heading correction: the uncorrected circle misses closing by {100 * gap:.0f} cm; corrected = true to 1e-6")


def check_scan_comparison():
    rng = np.random.default_rng(3)
    start, real_end = (0.0, 0.0, 0.0), (0.30, -0.12, -0.28)        # where the robot really ended (start = origin of the room)
    s, e = lidar_points(start, rng), lidar_points(real_end, rng)
    believed = (0.34, -0.08, 0.0)                                   # the odometry says: a bit different, and no turn
    move, match, inl = real_move(s, e, believed)
    dpos, dth = difference(move, real_end)
    assert dpos < 0.02 and abs(dth) < math.radians(0.7), (move, dpos, math.degrees(dth))
    assert match < 0.05 and inl > 0.3, (match, inl)
    # the same with a LiDAR that is mounted turned by -94.9 degrees on the robot (the scans are made that way)
    yaw = -94.9
    s2, e2 = lidar_points(start, rng, yaw_deg=yaw), lidar_points(real_end, rng, yaw_deg=yaw)
    move2, _, _ = real_move(s2, e2, believed, lidar_yaw_deg=yaw)
    dpos2, dth2 = difference(move2, real_end)
    assert dpos2 < 0.02 and abs(dth2) < math.radians(0.7), (move2, dpos2)
    print(f"  ok  scan comparison: real move found within {100 * dpos:.1f} cm / {math.degrees(abs(dth)):.2f} deg "
          f"(also with a LiDAR mounted turned by {yaw} deg)")


def check_move_helpers():
    # poses seen from a turned start pose
    p0, p1 = (1.0, 2.0, math.pi / 2), (1.0, 3.0, math.pi / 2 + 0.3)     # 1 m along the start heading (north), turned 0.3
    ahead, left, turn = move_in_start_frame(p0, p1)
    assert abs(ahead - 1.0) < 1e-12 and abs(left) < 1e-12 and abs(turn - 0.3) < 1e-12
    assert abs(wrap(3 * math.pi) - math.pi) < 1e-9 or abs(wrap(3 * math.pi) + math.pi) < 1e-9
    # turn ratio: one counter-clockwise circle that really turned 4.5 % less
    believed, real = (0.0, 0.0, 0.0), (0.0, 0.0, wrap(2 * math.pi * 0.955 - 2 * math.pi))
    assert abs(turn_ratio(real, believed, turns=1.0) - 0.955) < 1e-9
    assert turn_ratio(real, believed, turns=0.0) is None                # no whole turns, tiny turn: no ratio
    assert abs(turn_ratio((0, 0, -0.2), (0, 0, 0.0), turns=-1.0) - (2 * math.pi + 0.2) / (2 * math.pi)) < 1e-9   # clockwise
    print("  ok  move and turn-ratio helpers")


def check_simulator_flaw():
    """The simulator can model the real robot's flaw (robot.odo_turn_gain) and the correction (run(..., heading_scale))."""
    import copy
    from common.config import load_config
    from common.paths import make_path
    from common.runner import run
    from controllers.pid import PIDPathTracker

    cfg = load_config()
    cfg["noise"]["pos_std"] = cfg["noise"]["yaw_std"] = 0.0           # no noise: only the flaw matters
    cfg["controllers"]["pid"]["v_ref"] = 0.15
    path = make_path(cfg["paths"]["circle"])                             # radius 0.6 m, starts at the origin

    def closure(gain, scale):
        c = copy.deepcopy(cfg)
        c["robot"]["odo_turn_gain"] = gain
        log = run(PIDPathTracker(c), path, c, start_pose=[0.0, 0.0, 0.0], heading_scale=scale)
        gap = math.hypot(log["x"][-1], log["y"][-1])                  # how far the REAL robot ends from the start
        return gap, log

    gap0, log0 = closure(1.0, 1.0)
    gap1, log1 = closure(1 / 0.955, 1.0)
    gap2, log2 = closure(1 / 0.955, 0.955)
    assert gap0 < 0.08, gap0                                           # no flaw: it closes
    assert gap1 > 0.12, gap1                                           # flaw, no correction: it does not
    assert gap2 < 0.08, gap2                                           # flaw, corrected: it closes again
    # what the controller believes is fine in all three cases (that is why the flaw is invisible to the tuning)
    for log in (log0, log1, log2):
        assert np.sqrt(np.mean(log["cte_belief"] ** 2)) < 0.08
    assert np.sqrt(np.mean(log1["cte"] ** 2)) > np.sqrt(np.mean(log1["cte_belief"] ** 2))   # the true error is bigger
    print(f"  ok  simulator flaw: the real robot ends {100 * gap0:.0f} cm (no flaw), {100 * gap1:.0f} cm (flaw), "
          f"{100 * gap2:.0f} cm (flaw + heading_scale 0.955) from the start of a circle")


if __name__ == "__main__":
    check_move_helpers()
    check_heading_correction()
    check_scan_comparison()
    check_simulator_flaw()
    print("all LiDAR-check tests passed")
