"""Many paths, obstacle courses and speeds, for the four controllers.

The trackers do not sense obstacles. An obstacle course is a path planned AROUND obstacles; what is tested is how much of the
planned clearance survives the tracking error. The robot is a disc of radius ROBOT_R, the
real robot's radius. Nothing here was used to choose any gain."""
import numpy as np

from controllers.pid_study.study_env import *          # noqa: F403
from controllers.symbolic.world import GridWorld

ROBOT_R = 0.10
SPEEDS = (0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.30, 0.35)       # above 0.25: beyond the robot's limit
V_LIMIT = 0.25
CONTROLLERS = {"1. Current gains": None, "2. Simple rule": {"kind": "carrot", "slowing": False},
               "3. Rule + slowing": {"kind": "carrot", "slowing": True}, "4. Feedforward + slowing": {"kind": "ff", "slowing": True}}
CONDITIONS = {"nominal": ({}, 1.0), "noise, delay 12": (dict(noise_scale=1.0, cmd_delay_steps=12), 1.0),
              "noise, odometry x1.047 corrected": (dict(noise_scale=1.0, odo_turn_gain=1.047), 0.955),
              "noise, odometry x1.047 uncorrected": (dict(noise_scale=1.0, odo_turn_gain=1.047), 1.0)}


def _wp(points, radius=0.2):
    return Path(points, corner_radius=radius)


def _spline(seed, n=7):
    """A smooth random path: a heading that wanders, curvature at most about 3 1/m."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 4, 401)
    k = np.interp(s, np.linspace(0, 4, n), rng.uniform(-3, 3, n))
    th = np.concatenate([[0], np.cumsum((k[1:] + k[:-1]) / 2 * np.diff(s))])
    return Path(np.column_stack([np.cumsum(np.cos(th)), np.cumsum(np.sin(th))]) * 0.01)


def free_paths():
    a = np.linspace(0, 2 * np.pi, 400)
    x = np.linspace(0, 3, 400)
    u = np.linspace(0, 4 * np.pi, 800)
    r = 0.25 + 0.6 * u / u[-1]
    zig = [[0, 0], [0.8, 0], [0.4, 0.7], [1.2, 0.7], [0.8, 1.4], [1.6, 1.4]]
    return {"line 3 m": _wp([[0, 0], [3, 0]]), "circle r 1.0": make_path({"type": "circle", "radius": 1.0}),
            "circle r 0.6": make_path({"type": "circle", "radius": 0.6}), "circle r 0.3": make_path({"type": "circle", "radius": 0.3}),
            "ellipse 1.6 x 0.8": Path(np.column_stack([0.8 * np.sin(a), 0.4 - 0.4 * np.cos(a)])),
            "sine, gentle": Path(np.column_stack([x, 0.15 * np.sin(2 * np.pi * x / 1.5)])),
            "sine, tight": Path(np.column_stack([x, 0.15 * np.sin(2 * np.pi * x / 0.9)])),
            "spiral": Path(np.column_stack([r * np.cos(u), r * np.sin(u)])),
            "random curves A": _spline(1), "random curves B": _spline(2),
            "right-angle corner": _wp([[0, 0], [1.2, 0], [1.2, 1.2]]), "U-turn": _wp([[0, 0], [1.2, 0], [1.2, 0.4], [0, 0.4]]),
            "zigzag, 120 deg turns": _wp(zig), "square, corners r 0.1": _wp([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], 0.1)}


def courses():
    """name -> (path, obstacles). An obstacle is ("box", xmin, ymin, xmax, ymax) or ("disc", x, y, radius)."""
    g = GridWorld.from_yaml()
    grid_obs = [("box", *r) for r in g.rects("obstacle") + g.rects("C")]
    return {
        "one box": (_wp([[0, 0], [0.7, 0], [1.1, 0.4], [1.7, 0.4], [2.1, 0], [2.8, 0]]), [("box", 1.15, -0.2, 1.65, 0.24)]),
        "slalom, 4 cones": (_wp([[0, 0], [0.3, 0.2], [0.8, 0.2], [1.2, -0.2], [1.4, -0.2], [1.8, 0.2], [2.0, 0.2], [2.4, -0.2], [2.9, -0.2]]),
                            [("disc", x, 0, 0.05) for x in (0.7, 1.3, 1.9, 2.5)]),
        "doorway, 34 cm": (_wp([[0, 0], [0.6, 0], [1.0, 0.6], [1.0, 1.6], [1.6, 1.9]]),
                           [("box", 0.2, 0.95, 0.83, 1.10), ("box", 1.17, 0.95, 1.8, 1.10)]),
        "chicane": (_wp([[0, 0], [0.8, 0], [0.8, 0.6], [1.6, 0.6], [1.6, 0], [2.4, 0]]),
                    [("box", 0.0, 0.16, 0.64, 0.8), ("box", 0.96, -0.3, 1.44, 0.44), ("box", 1.76, 0.16, 2.4, 0.8)]),
        "clutter": (_wp([[0, 0], [0.5, 0.3], [0.9, 0.9], [1.5, 0.9], [1.8, 0.4], [2.4, 0.3], [2.6, 0.9], [2.4, 1.4]]),
                    [("disc", 0.95, 0.45, 0.15), ("disc", 0.45, 0.75, 0.15), ("disc", 1.45, 0.5, 0.12), ("box", 1.85, 0.62, 2.3, 1.0), ("disc", 2.2, 0.02, 0.12)]),
        "professor's grid": (_wp([[0.15, 0.15], [0.15, 1.35], [0.45, 1.35], [0.65, 0.95], [0.65, 0.35], [1.95, 0.35], [1.95, 0.45], [1.65, 0.70],
                                  [1.65, 1.38], [2.25, 1.65]]), grid_obs)}


def clearance(xy, obstacles):
    """Smallest distance between the robot's body and the obstacles, for every position; negative = overlap."""
    xy, best = np.atleast_2d(xy), np.inf
    for o in obstacles:
        if o[0] == "disc":
            d = np.hypot(xy[:, 0] - o[1], xy[:, 1] - o[2]) - o[3]
        else:
            dx, dy = np.maximum(o[1] - xy[:, 0], xy[:, 0] - o[3]), np.maximum(o[2] - xy[:, 1], xy[:, 1] - o[4])
            d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)
        best = np.minimum(best, d)
    return best - ROBOT_R


def distance_to_line(xy, path):
    """To the path line, not to its 1 cm samples (common.paths.Path.cross_track has a floor of about 0.3 cm RMS)."""
    a, d = path.xy[:-1], np.diff(path.xy, axis=0)
    out = []
    for p in np.array_split(xy, max(1, len(xy) // 500)):
        u = np.clip(((p[:, None] - a) * d).sum(-1) / (d ** 2).sum(-1), 0, 1)
        out.append(np.sqrt((((p[:, None] - a) - u[..., None] * d) ** 2).sum(-1)).min(1))
    return np.concatenate(out)


def drive(controller, name, v, condition="nominal", seed=0):
    """One run from the start of the path, aligned with it. Returns (row, log, path, obstacles)."""
    path, obs = courses()[name] if name in COURSE_NAMES else (free_paths()[name], [])
    plant, scale = CONDITIONS[condition]
    cfg = plant_cfg(**plant)
    cfg["robot"]["v_max"] = max(cfg["robot"]["v_max"], v)          # only matters for the what-if speeds above 0.25 m/s
    cfg["noise"]["seed"] = 5000 + seed
    cfg["sim"]["max_time"] = 8.0 * path.length / v + 30.0
    spec = CONTROLLERS[controller] or {"kind": "pid", "gains": {f"{v:g}": list(CURRENT)}}
    d = path.xy[1] - path.xy[0]
    log = run(make_controller(cfg, spec, v), path, cfg, start_pose=[*path.xy[0], float(np.arctan2(d[1], d[0]))], heading_scale=scale)
    xy = np.column_stack([log["x"], log["y"]])
    e = 100 * distance_to_line(xy, path)
    clear = 100 * float(clearance(xy, obs).min()) if obs else np.nan
    row = {"controller": controller, "path": name, "kind": "obstacles" if obs else "free", "v": v, "condition": condition, "seed": seed,
           "lost": bool(not log["reached"] or e.max() > 40), "rms_cm": float(np.sqrt(np.mean(e ** 2))), "max_cm": float(e.max()),
           "clearance_cm": clear, "collision": bool(obs and clear < 0), "time_s": float(log["t"][-1]), "mean_speed": path.length / float(log["t"][-1]),
           "at_limit_%": 100 * float(np.mean(np.abs(log["w_cmd"]) > 0.999)), "effort": float(np.abs(np.diff(log["w_cmd"])).sum() / log["t"][-1])}
    return row, log, path, obs


COURSE_NAMES = ("one box", "slalom, 4 cones", "doorway, 34 cm", "chicane", "clutter", "professor's grid")


def _task(a):
    return drive(*a)[0]


def path_table():
    """What each path asks for: length, tightest curve, turn rate needed at 0.25 m/s, planned clearance."""
    from controllers.pid_study.trackers import PathProfile
    rows = []
    for n, (p, o) in {**{n: (p, []) for n, p in free_paths().items()}, **courses()}.items():
        k = float(np.abs(PathProfile(p, 0.25, False).kappa).max())
        rows.append({"path": n, "kind": "obstacles" if o else "free", "length_m": p.length, "max_curvature": k, "turn_rate_at_0.25": 0.25 * k,
                     "planned_clearance_cm": 100 * float(clearance(p.xy, o).min()) if o else np.nan})
    return pd.DataFrame(rows).set_index("path")


def sweep(quick=False):
    speeds = (0.10, 0.175, 0.25) if quick else SPEEDS
    names = [*free_paths(), *COURSE_NAMES]
    tasks = [(c, n, v, "nominal", 0) for c in CONTROLLERS for n in names for v in speeds]
    for cond in CONDITIONS:
        if cond != "nominal":
            tasks += [(c, n, v, cond, s) for c in CONTROLLERS for n in names for v in ((0.25,) if quick else (0.10, 0.15, 0.20, 0.25))
                      for s in range(1 if quick else 3)]
    return pd.DataFrame(pmap(_task, tasks, 6))
