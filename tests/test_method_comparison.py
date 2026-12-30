#!/usr/bin/env python3
"""Checks of the comparison of all the tuning methods (ros/tune_node.py) WITHOUT ROS or a robot:   python tests/test_method_comparison.py

The real node runs with a stand-in for ROS (the one of controllers/pid_study/on_robot/test_on_robot_files.py), connected to the
simulator of common/robot.py. What this cannot show: real ROS timing, the network, the motors."""
import csv
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ros"), str(ROOT / "controllers" / "pid_study" / "on_robot")]

import numpy as np
import test_on_robot_files as fake
fake.fake_ros()
import tune_node
from common.config import load_config
from common.method_comparison import METHODS, SAFE_LIMIT_CM, Comparison
from common.robot import DiffDriveSim


def drive(params, delay=10, stop_after=None, drop_after=None, max_h=6.0):
    """Run the node until it ends. stop_after: Ctrl+C after that many trials. drop_after: no pose from that second on."""
    fake.PARAMS.clear(); fake.SENT.clear(); fake.LOGS.clear(); fake.Clock.ns = 10 ** 9
    fake.PARAMS.update(pose_topic="/odometry/filtered", pose_type="Odometry", heading_scale=0.955, live_file="off", **params)
    cfg = load_config()
    cfg["robot"].update(cmd_delay_steps=delay, alpha_max=6.0, odo_turn_gain=1.047)
    cfg["noise"].update(pos_std=0.0005, yaw_std=0.001)
    sim, node, dt, k, furthest, v_c, w_c = DiffDriveSim(cfg, [0, 0, 0]), tune_node.TuneNode(), 1 / 30, 0, 0.0, 0.0, 0.0
    while not node.finished and k * dt < 3600 * max_h:
        if drop_after is None or k * dt < drop_after:
            x, y, th = sim.measure()
            m = fake.Msg(); o = m.pose.pose
            o.position.x, o.position.y, o.position.z = float(x), float(y), 0.0
            o.orientation.x = o.orientation.y = 0.0
            o.orientation.z, o.orientation.w = float(np.sin(th / 2)), float(np.cos(th / 2))
            node._on_pose(m)
        node._tick()
        if fake.SENT:
            v_c, w_c = fake.SENT[-1][1].linear.x, fake.SENT[-1][1].angular.z
            fake.SENT.clear()
        assert abs(v_c) <= max(node.v_ref, 0.2) + 1e-9 and abs(w_c) <= 1 + 1e-9, "a command above the limits"
        sim.step(v_c, w_c)
        furthest = max(furthest, float(np.hypot(sim.x, sim.y)))
        fake.Clock.ns += int(1e9 * dt); k += 1
        if stop_after and node.comparison and len(node.comparison.rows) >= stop_after:
            node._finish("interrupted (Ctrl+C)")
    assert node.finished, "the node did not end"
    assert node.plan_only or (v_c, w_c) == (0.0, 0.0) or fake.SENT[-1][1].linear.x == 0.0, "the robot was not stopped"
    return node, k * dt / 60, furthest


def rows(folder):
    with open(folder / "trials.csv", newline="") as f:
        return list(csv.DictReader(f))


def refused(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def test_session(tmp):
    short = dict(v_ref=0.2, max_evals=3, final_runs=1, shapes="circle")
    whole, _, far = drive({**short, "result_file": str(tmp / "whole")})
    a = rows(tmp / "whole")
    assert whole.comparison.done and whole.comparison.stop_reason is None and far < 1.6
    assert {r["name"] for r in a if r["phase"] == "search"} == set(METHODS)
    assert {"rule", "rule_slow", "ff_slow"} <= {r["name"] for r in a if r["phase"] == "final"}
    text = (tmp / "whole" / "summary.txt").read_text()
    assert "FINISHED" in text and "Best at 0.2 m/s" in text and len(list((tmp / "whole" / "runs").glob("*.csv"))) == len(a)
    b = whole.tc["bounds"]
    assert all(b["kp"][0] <= float(r["kp"]) <= b["kp"][1] and b["lookahead"][0] <= float(r["lookahead"]) <= b["lookahead"][1] for r in a if r["kp"])
    print(f"  ok  a short session: {len(a)} trials, all methods and settings, ranking written, never more than {far:.1f} m from the start")

    drive({**short, "result_file": str(tmp / "parts")}, stop_after=7)
    assert len(rows(tmp / "parts")) == 7 and "NOT FINISHED" in (tmp / "parts" / "summary.txt").read_text()
    node, *_ = drive({**short, "resume": str(tmp / "parts")})
    c = rows(tmp / "parts")
    assert node.comparison.resumed == 7 and node.comparison.done and [r["name"] for r in c][:12] == [r["name"] for r in a][:12]
    assert [int(r["n"]) for r in c] == list(range(1, len(c) + 1))
    print("  ok  stopped after 7 trials and resumed: nothing driven twice, nothing lost")
    assert refused(lambda: drive({**short, "seed": 5, "resume": str(tmp / "parts")})), "resuming with other options must be refused"
    assert refused(lambda: drive({**short, "result_file": str(tmp / "parts")})), "a finished session must not be overwritten"
    assert refused(lambda: drive({**short, "methods": "magic"}))
    print("  ok  resuming with other options, overwriting a session and unknown methods are refused")

    node, *_ = drive({**short, "result_file": str(tmp / "drop")}, drop_after=60)
    assert "pose lost" in fake.LOGS[-1] and not node.comparison.done and len(rows(tmp / "drop")) >= 1
    print("  ok  pose lost for 2 s: the robot stops, the finished trials are kept")
    node, *_ = drive({**short, "plan_only": True, "result_file": str(tmp / "plan")})
    assert not (tmp / "plan").exists() and any("PLAN" in t for t in fake.LOGS)
    node, *_ = drive({"compare": False, "v_ref": 0.15, "max_evals": 2, "shapes": "circle", "result_file": str(tmp / "old.yaml")})
    assert (tmp / "old.yaml").exists() and node.comparison is None
    print("  ok  plan_only moves and writes nothing; compare:=false is still the hill climb alone")


def test_failures(tmp):
    """Made-up results: what happens when the robot fails again and again."""
    tc = load_config()["tuning"]
    plan = dict(speeds=[0.2], methods=["random_search"], settings=["rule"], trials=5, final_runs=2, seed=0, current=[2.12, 0.15])
    good, bad = dict(cost=1.0, rms_cm=0.8, max_cm=2.0, effort=0.4, time_s=50.0, failed=False, shapes=""), dict(cost=200.0, rms_cm=None, max_cm=11.0, effort=None, time_s=None, failed=True, shapes="")
    c = Comparison(tmp / "f1", plan, tc)
    while (j := c.ask()) is not None:
        c.tell(bad if j["phase"] == "search" else good)
    assert [r["phase"] for r in c.rows] == ["check"] + ["search"] * 3 + ["check"] + ["search"] * 2 + ["final"] * 4 and c.stop_reason is None
    assert c.best[0.2, "random_search"] is None and {r["name"] for r in c.rows if r["phase"] == "final"} == {"current", "rule"}
    c = Comparison(tmp / "f2", plan, tc)
    while (j := c.ask()) is not None:
        c.tell(bad if len(c.rows) >= 1 else good)
    assert c.stop_reason and len(c.rows) == 5 and "STOPPED" in c.summary()
    c = Comparison(tmp / "f2", plan, tc)                               # after repairing the robot
    assert c.ask()["phase"] == "check" and c.stop_reason is None
    while (j := c.ask()) is not None:
        c.tell(good)
    assert c.done and c.stop_reason is None and Comparison(tmp / "f2", plan, tc).done
    print("  ok  3 failures in a row: the current gains are checked; if they fail too the session stops, and can be resumed")


def main():
    with tempfile.TemporaryDirectory() as d:
        test_failures(pathlib.Path(d))
        test_session(pathlib.Path(d))
    print("all comparison checks passed")


if __name__ == "__main__":
    main()
