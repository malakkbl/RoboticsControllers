"""Trackers for M4. Both use the common Controller interface, so common.runner.run drives them like PIDPathTracker."""
import numpy as np
from common.controller_base import Controller
from common.robot import wrap
from controllers.pid import PIDPathTracker

KP, T_LOOK, TAU = 1.73, 1.0, 0.33
W_TURN, RATE = 0.5, 0.2                    # rad/s used for turning at most, and the bound on |v'/v| in 1/s


class PathProfile:
    """Smoothed heading, curvature and speed profile of a common.paths.Path as functions of the arc length s."""

    def __init__(self, path, v_ref, slowing, smooth_m=0.1):
        self.s = path.s
        d = np.diff(path.xy, axis=0)
        mid = (path.s[1:] + path.s[:-1]) / 2
        raw = np.interp(path.s, mid, np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
        n = max(1, int(round(smooth_m / path.ds)) // 2)
        # extend with constant heading rate zero at both ends, then a moving average over smooth_m
        pad = np.concatenate([np.full(n, raw[0]), raw, np.full(n, raw[-1])])
        self.heading = np.convolve(pad, np.ones(2 * n + 1) / (2 * n + 1), mode="valid")
        m = len(path.s) - (path.s[-1] - path.s[-2] < 1e-6)  # Path can end with two (almost) equal samples: do not divide by that
        k = np.gradient(self.heading[:m], path.s[:m])       # the curvature of the smoothed heading: the two are consistent
        self.kappa = np.append(k, k[-1:]) if m < len(path.s) else k
        v = np.full(len(path.s), float(v_ref))
        if slowing:
            v = np.minimum(v, W_TURN / np.maximum(np.abs(self.kappa), 1e-6))
            for i in range(1, len(v)):                      # v(s) = min over s' of v_cap(s') + RATE |s - s'|, two passes
                v[i] = min(v[i], v[i - 1] + RATE * (self.s[i] - self.s[i - 1]))
            for i in range(len(v) - 2, -1, -1):
                v[i] = min(v[i], v[i + 1] + RATE * (self.s[i + 1] - self.s[i]))
        self.v = v

    def at(self, name, s):
        return float(np.interp(s, self.s, getattr(self, name)))


class ScheduledCarrotTracker(PIDPathTracker):
    """The simple rule: the steering of PIDPathTracker (kp 1.73) with lookahead = T * planned speed.
    slowing=False is exactly PIDPathTracker with lookahead = T * v_ref."""

    def __init__(self, cfg, kp=KP, T=T_LOOK, tau=TAU, slowing=True):
        super().__init__(cfg)
        self.pid_h.kp, self.pid_h.ki, self.pid_h.kd = kp, 0.0, 0.0
        self.c = dict(self.c)                               # own copy: lookahead and v_ref change along the path
        self.T, self.tau, self.slowing = T, tau, slowing
        self.v_top = min(self.c["v_ref"], self.v_max)

    def reset(self, path, dt):
        super().reset(path, dt)
        self.prof = PathProfile(path, self.v_top, self.slowing)

    def step(self, pose, t):
        i = self.path.closest_index(np.asarray(pose[:2]), self.idx)
        v_now = self.prof.v[i]
        self.c["lookahead"] = self.T * v_now
        self.c["v_ref"] = self.prof.at("v", self.path.s[i] + v_now * self.tau)      # the command acts tau seconds later
        return super().step(pose, t)


class FeedforwardTracker(Controller):
    """omega = v kappa(s + v tau) - kp (psi + atan(e / (T v))): curvature feedforward read ahead by the delay,
    plus feedback on the heading error to the path tangent and on the signed lateral error e (> 0: left of the path).
    Two implementation details, for the ablation only: snap=True reads the path at its nearest 1 cm sample instead of
    interpolating (more jitter); align=False drops the slow-down that PIDPathTracker applies when badly aligned."""

    def __init__(self, cfg, kp=KP, T=T_LOOK, tau=TAU, slowing=True, snap=False, align=True):
        self.snap, self.align = snap, align
        c = cfg["controllers"]["pid"]
        self.kp, self.T, self.tau, self.slowing = kp, T, tau, slowing
        self.v_top, self.w_max = min(c["v_ref"], cfg["robot"]["v_max"]), cfg["robot"]["w_max"]
        self.tol, self.slow_d, self.min_factor = cfg["sim"]["goal_tolerance"], c["slowdown_dist"], c["min_speed_factor"]
        self._done = False

    def reset(self, path, dt):
        self.path, self.idx, self._done, self.debug = path, 0, False, {}
        self.prof = PathProfile(path, self.v_top, self.slowing)
        if self.snap:
            self.prof.at = lambda name, s: float(getattr(self.prof, name)[min(len(path) - 1, int(round(s / path.ds)))])

    @property
    def done(self):
        return self._done

    def step(self, pose, t):
        pos, th, path = np.asarray(pose[:2]), pose[2], self.path
        self.idx = path.closest_index(pos, self.idx)
        dist_end = float(np.hypot(*(path.end - pos)))
        if dist_end < self.tol and self.idx >= len(path) - 1 - int(0.3 / path.ds):
            self._done = True
            return 0.0, 0.0
        a, b = max(self.idx - 1, 0), min(self.idx + 1, len(path) - 1)
        tan = path.xy[b] - path.xy[a]
        tan = tan / np.hypot(*tan)
        r = pos - path.xy[self.idx]
        s = float(np.clip(path.s[self.idx] + r @ tan, 0.0, path.length))
        e = float(tan[0] * r[1] - tan[1] * r[0])
        psi = float(wrap(th - self.prof.at("heading", s)))
        v_now = self.prof.at("v", s)
        fb = psi + np.arctan(e / (self.T * v_now))
        s_ahead = s + v_now * self.tau
        near = max(min(1.0, dist_end / self.slow_d), 0.2)               # the existing slow-down near the end
        align = max(self.min_factor, np.cos(fb)) if abs(fb) < np.pi / 2 else self.min_factor
        v = self.prof.at("v", s_ahead) * near * (align if self.align else 1.0)
        kappa = self.prof.at("kappa", s_ahead) if s_ahead < path.length else 0.0
        self.debug = {"target": path.xy[self.idx], "heading_err": -fb}
        return v, float(np.clip(v * kappa - self.kp * fb, -self.w_max, self.w_max))
