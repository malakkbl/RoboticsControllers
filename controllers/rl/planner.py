"""Baseline for comparison: shortest route around the static boxes, followed by the PID.
It cheats (it knows the whole map) and ignores the moving discs."""
import copy
from common.paths import Path
from controllers.pid import PIDPathTracker
from .observation import unscale_action


class PlannerPID:
    def __init__(self, env):
        cfg = copy.deepcopy(env.cfg)
        cfg["controllers"]["pid"]["lookahead"] = 0.15         # the default 0.30 cuts corners too much between boxes
        cfg["controllers"]["pid"]["heading"] = {"kp": 2.0, "ki": 0.0, "kd": 0.0}
        self.env, self.pid, self.map, self.k = env, PIDPathTracker(cfg), None, None

    def __call__(self, obs):
        e = self.env
        if self.map is not e.map or self.k != e.k:            # new episode or next target: plan again
            self.map, self.k = e.map, e.k
            self.pid.reset(Path(e.router.route(e.fields[e.k], e.pose[:2])), e.sim.dt * e.rl["decision_every"])
        return unscale_action(*self.pid.step(e.pose, e.t), e.rl, e.w_max)
