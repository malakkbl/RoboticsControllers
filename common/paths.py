"""Paths: any list of (x, y) waypoints -> a dense, arc-length parameterised Path."""
import pathlib
import numpy as np


def round_corners(waypoints, radius, min_turn_deg=3.0, arc_step_deg=3.0):
    """Replace every sharp corner of a polyline by a circular arc tangent to both segments.

    radius       : wanted arc radius in metres. The arc is made smaller where a segment is too short
                   (each arc may use at most half of each neighbouring segment, so arcs never overlap).
    min_turn_deg : corners that turn less than this are left alone (so already-smooth, densely sampled
                   curves such as the circle or the figure-8 are not touched).
    The first and the last point never move, so the path still starts and ends where it was asked to.
    A corner needs d = radius * tan(turn / 2) of straight line before and after it; the arc centre sits on
    the bisector of the corner, radius / cos(turn / 2) away from the corner point."""
    wp = np.asarray(waypoints, dtype=float)
    if radius <= 0 or len(wp) < 3:
        return wp
    out = [wp[0]]
    for i in range(1, len(wp) - 1):
        a, v, b = wp[i - 1], wp[i], wp[i + 1]
        l_in, l_out = float(np.hypot(*(v - a))), float(np.hypot(*(b - v)))
        if l_in < 1e-9 or l_out < 1e-9:
            out.append(v)
            continue
        u_in, u_out = (v - a) / l_in, (b - v) / l_out
        cross = u_in[0] * u_out[1] - u_in[1] * u_out[0]              # > 0: left turn, < 0: right turn
        turn = float(np.arctan2(abs(cross), u_in @ u_out))           # how much the direction changes, 0..pi
        if turn < np.radians(min_turn_deg) or turn > np.pi - 1e-3:   # (a full U-turn cannot be rounded)
            out.append(v)
            continue
        d = min(radius * np.tan(turn / 2), 0.5 * l_in, 0.5 * l_out)  # straight part used up by the arc
        r = d / np.tan(turn / 2)                                     # radius actually used
        bis = u_out - u_in
        centre = v + bis / np.hypot(*bis) * (r / np.cos(turn / 2))
        start = v - u_in * d                                         # where the arc leaves the first segment
        a0 = np.arctan2(start[1] - centre[1], start[0] - centre[0])
        n = max(2, int(np.ceil(turn / np.radians(arc_step_deg))) + 1)
        ang = a0 + np.sign(cross) * np.linspace(0.0, turn, n)
        out.extend(centre + r * np.column_stack([np.cos(ang), np.sin(ang)]))
    out.append(wp[-1])
    return np.asarray(out)


class Path:
    """Dense polyline with cumulative arc length. Works for ANY waypoint list.
    corner_radius > 0 rounds the sharp corners first (see round_corners); `self.waypoints` keeps what was asked for."""

    def __init__(self, waypoints, ds=0.01, corner_radius=0.0):
        wp = np.asarray(waypoints, dtype=float)
        assert wp.ndim == 2 and wp.shape[1] == 2 and len(wp) >= 2, "need >=2 (x,y) waypoints"
        self.waypoints = wp.copy()
        if corner_radius > 0:
            wp = round_corners(wp, corner_radius)
        seg = np.hypot(*np.diff(wp, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        keep = np.concatenate([[True], seg > 1e-9])           # drop duplicate points
        wp, s = wp[keep], s[keep]
        self.length = float(s[-1])
        grid = np.arange(0.0, self.length, ds)
        grid = np.append(grid, self.length)
        self.s = grid
        self.xy = np.column_stack([np.interp(grid, s, wp[:, 0]), np.interp(grid, s, wp[:, 1])])
        self.ds = ds

    def __len__(self):
        return len(self.s)

    @property
    def end(self):
        return self.xy[-1]

    def closest_index(self, pos, hint=0, window_m=0.8):
        """Closest path point, searched only in a window AHEAD of `hint`.
        The window stops the robot from jumping to another branch of a self-crossing path (figure-8)."""
        hi = min(len(self) - 1, hint + int(window_m / self.ds))
        d = np.hypot(*(self.xy[hint:hi + 1] - pos).T)
        return hint + int(np.argmin(d))

    def point_at(self, idx, lookahead):
        """Point `lookahead` metres further along the path than index idx (clamped to the end)."""
        j = min(len(self) - 1, idx + int(round(lookahead / self.ds)))
        return self.xy[j], j

    def cross_track(self, pos):
        """Unsigned distance from pos to the whole path (for metrics)."""
        return float(np.min(np.hypot(*(self.xy - pos).T)))


def make_path(spec, origin=(0.0, 0.0), corner_radius=0.0):
    """Build a Path from a config entry like {type: circle, radius: 0.6}.
    corner_radius: round sharp corners with arcs of this radius (m). A `corner_radius` key inside `spec` wins."""
    t = spec["type"]
    if t == "line":
        pts = [[0, 0], [spec["length"], 0]]
    elif t == "circle":                     # starts at (0,0), centre at (0, r), counter-clockwise, 1 lap
        r = spec["radius"]
        a = np.linspace(-np.pi / 2, 3 * np.pi / 2, 400)
        pts = np.column_stack([r * np.cos(a), r + r * np.sin(a)])
    elif t == "square":
        s = spec["side"]
        pts = [[0, 0], [s, 0], [s, s], [0, s], [0, 0]]
    elif t == "figure8":                    # Gerono lemniscate, starts at (0,0)
        a = spec["a"]
        u = np.linspace(0, 2 * np.pi, 600)
        pts = np.column_stack([a * np.sin(u), a * np.sin(u) * np.cos(u)])
    elif t == "waypoints":
        pts = spec["points"]
    else:
        raise ValueError(f"unknown path type {t}")
    pts = np.asarray(pts, dtype=float) + np.asarray(origin)
    return Path(pts, corner_radius=spec.get("corner_radius", corner_radius))


def load_waypoints(file):
    """Read waypoints from a file -> (N, 2) array.
    .csv / .txt : one 'x,y' per line (comma, semicolon or space separated). '#' starts a comment.
                  A non-numeric header line BEFORE the first point is skipped.
    .yaml / .yml: a list of [x, y], or a mapping with a `points:` list."""
    file = pathlib.Path(file)
    if file.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(file.read_text())
        pts = data["points"] if isinstance(data, dict) else data
    else:
        pts = []
        for line in file.read_text().splitlines():
            parts = line.split("#")[0].replace(";", " ").replace(",", " ").split()
            if not parts:
                continue
            try:
                pts.append([float(parts[0]), float(parts[1])])
            except (ValueError, IndexError):
                if pts:                                   # only a header may be non-numeric
                    raise ValueError(f"{file}: cannot read line {line!r} (expected 'x,y')")
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or not np.isfinite(pts).all():
        raise ValueError(f"{file}: need at least 2 finite (x, y) waypoints")
    return pts


def path_from_file(file, origin=(0.0, 0.0), corner_radius=0.0):
    """Build a Path from a waypoint file. `origin` shifts every point (same meaning as in make_path)."""
    return Path(load_waypoints(file) + np.asarray(origin, dtype=float), corner_radius=corner_radius)


def translate_path(path, new_start):
    """The same path, shifted so that it starts at `new_start` (translation only, no rotation)."""
    return Path(path.xy + (np.asarray(new_start, dtype=float) - path.xy[0]), ds=path.ds)


def goal_path(start_xy, goal_xy):
    """'Go to goal' objective = a straight path from where you are to the goal."""
    return Path([start_xy, goal_xy])
