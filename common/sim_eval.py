"""Drive the tuning shapes in the SIMULATOR and score them, like one evaluation of ros/tune_node.py does on the robot.
Used by tools/tune_sim.py, tools/calibrate_sim.py and tools/sim_search.py. No ROS."""
import copy

import numpy as np

from common.paths import make_path, translate_path
from common.runner import run
from common.tuning import trial_cost, trial_metrics, with_gains
from controllers.pid import PIDPathTracker


def with_plant(cfg, noise_scale=None, cmd_delay_steps=None, alpha_max=None, a_max=None, odo_turn_gain=None, w_bias=None):
    """A copy of `cfg` with a different simulated robot (only the given values change). noise_scale multiplies the pose noise."""
    c = copy.deepcopy(cfg)
    if noise_scale is not None:
        c["noise"]["pos_std"] *= noise_scale
        c["noise"]["yaw_std"] *= noise_scale
    for key, val in (("cmd_delay_steps", cmd_delay_steps), ("alpha_max", alpha_max), ("a_max", a_max),
                     ("odo_turn_gain", odo_turn_gain), ("w_bias", w_bias)):
        if val is not None:
            c["robot"][key] = val
    return c


def tuning_shapes(cfg):
    """The shapes of `tuning.paths`, with the corner rounding of the config."""
    radius = cfg["smoothing"]["corner_radius"]
    return {n: make_path(spec, corner_radius=radius) for n, spec in cfg["tuning"]["paths"].items()}


def evaluate(cfg, gains, shapes, state, v_ref=None, heading_scale=1.0, score="true"):
    """Drive every shape once with `gains` (a dict of tunable values), each shape starting where the previous one ended.
    score = "true": the error of the REAL pose (what a LiDAR would show); "belief": of the pose the controller was given
    (what ros/tune_node.py can measure on the robot). state = {"pose": [x, y, th], "seed": n}, updated in place.
    Returns (cost, details); details = one dict per shape: name, rmse_m, max_cte_m, effort, cost, failed."""
    t = cfg["tuning"]
    key = "cte" if score == "true" else "cte_belief"
    details, costs = [], []
    for name, base in shapes.items():
        path = translate_path(base, state["pose"][:2])
        c = with_gains(cfg, gains, v_ref)
        c["noise"]["seed"] = state["seed"]                           # new noise every run, like a real sensor
        state["seed"] += 1
        c["sim"]["max_time"] = 3.0 * path.length / c["controllers"]["pid"]["v_ref"] + 10.0
        log = run(PIDPathTracker(c), path, c, start_pose=list(state["pose"]), heading_scale=heading_scale)
        state["pose"] = [log["x"][-1], log["y"][-1], log["th"][-1]]
        m = trial_metrics(log["t"], log[key], log["w_cmd"], t["skip_s"])
        if not log["reached"] or m["max_cte_m"] > t["abort_cte"]:
            details.append({"name": name, "failed": True})
            return float(t["fail_cost"]), details
        m.update(name=name, failed=False, cost=trial_cost(m, t["weights"]))
        details.append(m)
        costs.append(m["cost"])
    return float(np.mean(costs)), details
