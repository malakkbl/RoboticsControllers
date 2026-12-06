"""What the policy sees and how its output becomes a command. Used in training AND on the robot, so both always match.
Only numpy, and only things the robot can measure: its pose, a scan, the targets it was given and its own past actions.
"""
import numpy as np


def scale_action(action, rl, w_max):
    """[-1, 1]^2 -> (v, w)."""
    a = np.clip(action, -1.0, 1.0)
    lo, hi = rl["action"]["v_min"], rl["action"]["v_max"]
    return float(lo + (a[0] + 1) / 2 * (hi - lo)), float(a[1] * w_max)


def unscale_action(v, w, rl, w_max):
    """(v, w) -> [-1, 1]^2, the inverse of scale_action."""
    lo, hi = rl["action"]["v_min"], rl["action"]["v_max"]
    return np.clip([2 * (v - lo) / (hi - lo) - 1, w / w_max], -1.0, 1.0)


def pool_scan(angles, ranges, n_sectors, max_range):
    """Closest hit per sector, for a scan with any number of rays. Sector 0 is centred straight ahead, then
    counter-clockwise. Missing readings (nan, inf, 0) count as 'nothing seen'."""
    r = np.asarray(ranges, float)
    r = np.where(np.isfinite(r) & (r > 0), np.minimum(r, max_range), max_range)
    sector = np.round(np.asarray(angles) / (2 * np.pi / n_sectors)).astype(int) % n_sectors
    out = np.full(n_sectors, float(max_range))
    np.minimum.at(out, sector, r)
    return out


class ObservationBuilder:
    """All values are within [-1, 1]:
      current target   distance, cos, sin of its direction           3
      next target      same (zeros when the current one is the goal) 3
      is the goal      1 when the current target is the goal         1
      scan now         1 = touching, 0 = nothing within max_range    n_sectors
      old scan         the scan `history` decisions ago              n_sectors
      motion since     how the robot moved since the old scan        4
      past actions     most recent first                             2 x n_past_actions
    """

    def __init__(self, rl):
        self.rl = rl
        self.n_sectors, self.max_range = rl["scan"]["n_sectors"], rl["scan"]["max_range"]
        self.size = 7 + 2 * self.n_sectors + 4 + 2 * rl["n_past_actions"]
        self.reset()

    def reset(self):
        self.past = [np.zeros(2)] * self.rl["n_past_actions"]
        self.memory = []                                      # (pose, scan) of the last decisions, oldest first

    def add_action(self, action):
        self.past = [np.clip(action, -1.0, 1.0), *self.past][:self.rl["n_past_actions"]]

    @staticmethod
    def _polar(pose, point):
        dx, dy = point[0] - pose[0], point[1] - pose[1]
        d, a = np.hypot(dx, dy), np.arctan2(dy, dx) - pose[2]
        return [d / (d + 1.0), np.cos(a), np.sin(a)]          # d/(d+1): stays below 1 whatever the arena size

    def build(self, pose, targets, k, angles, ranges):
        """pose = measured [x, y, theta]; k = index of the current target; (angles, ranges) = raw scan."""
        pose = np.asarray(pose, float)
        scan = 1.0 - pool_scan(angles, ranges, self.n_sectors, self.max_range) / self.max_range
        self.memory = [*self.memory, (pose, scan)][-(self.rl["scan"]["history"] + 1):]
        old_pose, old_scan = self.memory[0]
        dx, dy, dth = pose - old_pose
        c, s = np.cos(pose[2]), np.sin(pose[2])
        motion = [c * dx + s * dy, -s * dx + c * dy, np.sin(dth), np.cos(dth)]
        last = k == len(targets) - 1
        nxt = [0.0, 0.0, 0.0] if last else self._polar(pose, targets[k + 1])
        obs = np.concatenate([self._polar(pose, targets[k]), nxt, [float(last)], scan, old_scan, motion, *self.past])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)
