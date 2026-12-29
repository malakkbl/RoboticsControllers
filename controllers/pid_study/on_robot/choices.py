"""The controllers and speeds that can be tried on the robot. Shared by the node, the dashboard add-on and compare_runs.py.
Needs numpy and pyyaml only (it runs on the Pi)."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controllers.pid import PIDPathTracker
from controllers.pid_study.trackers import KP, T_LOOK, TAU, FeedforwardTracker, ScheduledCarrotTracker

# In the order in which to try them. Feedforward WITHOUT slowing is left out on purpose: it was worse in simulation.
CONTROLLERS = {"current": "Current gains (config.yaml)", "rule": "Simple rule", "rule_slow": "Simple rule + slowing in turns",
               "ff_slow": "Feedforward + slowing in turns"}
SPEEDS = (0.10, 0.15, 0.20, 0.25)


class _Nothing:
    def reset(self):
        pass


def make_tracker(cfg, name, tau=TAU):
    """cfg: a loaded config whose controllers.pid.v_ref is the top speed."""
    if name == "current":
        return PIDPathTracker(cfg)
    if name in ("rule", "rule_slow"):
        return ScheduledCarrotTracker(cfg, tau=tau, slowing=name == "rule_slow")
    if name == "ff_slow":
        tracker = FeedforwardTracker(cfg, tau=tau)
        tracker.pid_h = tracker.pid_x = _Nothing()      # ros/pid_node.py resets these two after a pose dropout
        return tracker
    raise ValueError(f"unknown controller {name!r}; choose from {', '.join(CONTROLLERS)}")


def describe(cfg, name):
    c, v = cfg["controllers"]["pid"], cfg["controllers"]["pid"]["v_ref"]
    if name == "current":
        return f"kp {c['heading']['kp']:g}, lookahead {c['lookahead']:g} m"
    if name == "ff_slow":
        return f"kp {KP:g}, look-ahead time {T_LOOK:g} s, curvature feedforward, slower in turns"
    return f"kp {KP:g}, lookahead {T_LOOK * v:.2f} m" + (" at full speed, slower in turns" if name == "rule_slow" else "")


def planned_time(tracker, path, v):
    """Seconds the path should take: from the speed profile if the controller has one."""
    prof = getattr(tracker, "prof", None)
    if prof is None:
        return path.length / v
    return float(sum((b - a) / max(u, 0.01) for a, b, u in zip(prof.s[:-1], prof.s[1:], prof.v)))
