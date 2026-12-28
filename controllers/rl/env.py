"""Gymnasium environment: visit random checkpoints, then a goal, among random static and moving obstacles.

    env = NavEnv(level=2)
    obs, info = env.reset(seed=0)                      # a new random map every episode
    obs, info = env.reset(options={"test_map": 12})    # fixed map number 12, never drawn in training
Map numbers 0-999 are the TEST set (final results only); tools/train_rl.py validates on 1000 and above.

The robot is the shared simulator (common/robot.py). The policy gets MEASURED values only (see observation.py);
collisions are checked on the TRUE position.
"""
import copy
from pathlib import Path
import gymnasium as gym
import numpy as np
import yaml

from common.config import load_config
from common.robot import DiffDriveSim, wrap
from .maps import random_map
from .observation import ObservationBuilder, scale_action

TEST_STREAM = 20261206      # test maps use their own random stream


def load_rl_config(path=None):
    with open(path or Path(__file__).with_name("config_rl.yaml")) as f:
        return yaml.safe_load(f)


class NavEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, level=0, cfg=None, rl=None):
        self.cfg, self.rl = cfg or load_config(), rl or load_rl_config()
        self.set_level(level)
        self.builder = ObservationBuilder(self.rl)
        self.w_max = self.cfg["robot"]["w_max"]
        n = self.rl["scan"]["n_rays"]
        self.angles = np.arange(n) * 2 * np.pi / n
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (self.builder.size,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def set_level(self, level, review=0.0):
        """Curriculum level, used from the next reset on. With `review` > 0, that fraction of the training maps
        comes from an easier level, so the policy does not forget it. Test maps always use `level`."""
        assert 0 <= level < len(self.rl["levels"]), f"no level {level}"
        self.level, self.review = level, review

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "test_map" in options:
            self.rng = np.random.default_rng([TEST_STREAM, self.level, int(options["test_map"])])
        else:
            self.rng = self.np_random
        self.map_level = self.level
        if "test_map" not in options and self.level > 0 and self.rng.random() < self.review:
            self.map_level = int(self.rng.integers(self.level))
        if "map" in options:                                  # a given (map, router, fields), e.g. from map_from_grid
            self.map, self.router, self.fields = copy.deepcopy(options["map"])
        else:
            self.map, self.router, self.fields = random_map(self.rng, self.rl, self.map_level)

        # this episode's robot
        cfg, self.odom_scale, self.odom_yaw = copy.deepcopy(self.cfg), 0.0, 0.0
        if self.rl["levels"][self.map_level]["randomize"]:
            z = self.rl["randomization"]
            for key in ("a_max", "alpha_max", "w_bias"):
                cfg["robot"][key] = float(self.rng.uniform(*z[key]))
            lo, hi = z["cmd_delay_steps"]
            cfg["robot"]["cmd_delay_steps"] = int(self.rng.integers(lo, hi + 1))
            self.odom_scale, self.odom_yaw = self.rng.uniform(*z["odom_scale"]), self.rng.uniform(*z["odom_yaw"])
        cfg["noise"]["seed"] = int(self.rng.integers(2 ** 31))    # otherwise every episode has the same noise
        self.sim = DiffDriveSim(cfg, self.map.start_pose)
        self.odom = self.sim.true_pose                        # what the wheels believe: starts exact, then drifts

        self.k, self.t = 0, 0.0
        self.last_action = None
        starts = [self.map.start_pose[:2], *self.map.targets[:-1]]
        self.route_length = sum(self.router.distance(f, p) for f, p in zip(self.fields, starts))
        self.time_limit = self.rl["time_limit"]["base"] + self.route_length / self.rl["time_limit"]["slow_speed"]
        self.to_go = self.router.distance(self.fields[0], self.map.start_pose[:2])
        self.min_clearance = self.clearance()
        self.builder.reset()
        self.pose = self._measure()
        return self._observe(), self._info()

    def clearance(self):
        """Free space between the robot's edge and the nearest obstacle (true position)."""
        return self.map.distance(self.sim.true_pose[:2]) - self.rl["robot_radius"]

    def _measure(self):
        n = self.cfg["noise"]
        x, y, th = self.odom + self.rng.normal(0, [n["pos_std"], n["pos_std"], n["yaw_std"]])
        return np.array([x, y, wrap(th)])

    def _observe(self):
        s = self.rl["scan"]
        origin = self.sim.true_pose if s["source"] == "sensor" else self.pose
        ranges = self.map.cast(origin, self.angles, s["max_range"])
        seen = ranges < s["max_range"]
        noisy = np.maximum(ranges + self.rng.normal(0, s["noise_std"], len(ranges)), 1e-3)
        return self.builder.build(self.pose, self.map.targets, self.k, self.angles, np.where(seen, noisy, s["max_range"]))

    def _advance(self, v, w):
        """One control step of the robot, its odometry and the moving obstacles."""
        before = self.sim.true_pose
        self.sim.step(v, w)
        dx, dy, dth = self.sim.true_pose - before
        dth = wrap(dth)
        mid, omid = before[2] + dth / 2, self.odom[2] + dth * (1 + self.odom_yaw) / 2
        ds = (dx * np.cos(mid) + dy * np.sin(mid)) * (1 + self.odom_scale)
        self.odom = self.odom + [ds * np.cos(omid), ds * np.sin(omid), dth * (1 + self.odom_yaw)]
        self.map.move(self.sim.dt)
        self.t += self.sim.dt

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1.0, 1.0)
        v, w = scale_action(action, self.rl, self.w_max)
        clearance = np.inf
        for _ in range(self.rl["decision_every"]):
            self._advance(v, w)
            clearance = min(clearance, self.clearance())
            if clearance <= 0:
                break
        self.min_clearance = min(self.min_clearance, clearance)
        self.pose = self._measure()
        self.builder.add_action(action)

        R, pos = self.rl["reward"], self.pose[:2]
        to_go = self.router.distance(self.fields[self.k], pos)
        parts = {"progress": R["progress"] * (self.to_go - to_go), "time": R["time"]}
        self.to_go = to_go
        if self.last_action is not None:
            parts["smoothness"] = R["smoothness"] * float(((action - self.last_action) ** 2).sum())
        self.last_action = action
        if clearance < R["safe_distance"]:
            parts["proximity"] = R["proximity"] * (1 - max(clearance, 0.0) / R["safe_distance"])

        collision, success = clearance <= 0, False
        if collision:
            parts["collision"] = R["collision"]
        else:
            last = self.k == len(self.map.targets) - 1
            tol = self.cfg["sim"]["goal_tolerance"] if last else self.rl["targets"]["checkpoint_tolerance"]
            if np.hypot(*(self.map.targets[self.k] - pos)) < tol:
                parts["goal" if last else "checkpoint"] = R["goal" if last else "checkpoint"]
                if last:
                    success = True
                else:
                    self.k += 1
                    self.to_go = self.router.distance(self.fields[self.k], pos)
        terminated = bool(collision or success)
        truncated = bool(not terminated and self.t >= self.time_limit)
        info = self._info()
        info.update(is_success=success, collision=bool(collision), reward_parts=parts)
        reward = float(sum(parts.values()))
        if not np.isfinite(reward):                           # stop at the cause, not hours later inside the network
            raise FloatingPointError(f"invalid reward {parts} at {self.sim.true_pose}")
        return self._observe(), reward, terminated, truncated, info

    def _info(self):
        return {"t": self.t, "target": self.k, "n_targets": len(self.map.targets), "min_clearance": self.min_clearance,
                "true_pose": self.sim.true_pose, "route_length": self.route_length}
