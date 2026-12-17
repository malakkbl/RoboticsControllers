"""The paths the dashboard offers, and the simulator preview. A path is always given in the ROBOT's frame:
it starts at the robot, x = ahead, y = to the left, in metres."""
import math
import pathlib
import re
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.config import load_config
from common.paths import Path, load_waypoints, make_path
from common.runner import run
from common.sim_eval import with_plant
from controllers.pid import PIDPathTracker

V_REF = 0.15                      # m/s: the speed the gains were tuned and checked at
MAX_LENGTH, MAX_REACH = 15.0, 5.0  # m; 15 m at 0.15 m/s stays inside the node's 120 s limit
NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")


def listing():
    cfg = load_config()
    pid = cfg["controllers"]["pid"]
    return {"presets": list(cfg["paths"]), "files": sorted(p.stem for p in (ROOT / "paths").glob("*.csv")),
            "settings": {"speed": V_REF, "lookahead": pid["lookahead"], **pid["heading"]}}


def resolve(spec):
    """{'type': 'preset'|'file', 'name': ...} or {'type': 'points', 'points': [[x, y], ...]} -> Path in the robot frame."""
    cfg = load_config()
    radius = cfg["smoothing"]["corner_radius"]
    kind, name = spec.get("type"), str(spec.get("name", ""))
    if kind == "preset":
        if name not in cfg["paths"]:
            raise ValueError("unknown preset")
        base = make_path(cfg["paths"][name], corner_radius=radius)
    else:
        if kind == "file":
            if not NAME.fullmatch(name):
                raise ValueError("unknown path file")
            pts = load_waypoints(ROOT / "paths" / f"{name}.csv")
        else:
            pts = np.asarray(spec.get("points"), dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or len(pts) > 5000 or not np.isfinite(pts).all():
            raise ValueError("a path needs at least 2 points (x, y)")
        base = Path(pts - pts[0], corner_radius=radius)
    if not 0.1 <= base.length <= MAX_LENGTH:
        raise ValueError(f"the path is {base.length:.1f} m long; allowed: 0.1 to {MAX_LENGTH:.0f} m")
    if np.abs(base.xy).max() > MAX_REACH:
        raise ValueError(f"the path goes more than {MAX_REACH:.0f} m from the robot")
    return base


def describe(path):
    lo, hi = path.xy.min(axis=0), path.xy.max(axis=0)
    return {"points": thin(path.xy), "length": round(path.length, 2),
            "room": {"ahead": round(float(hi[0]), 2), "behind": round(float(-lo[0]), 2),
                     "left": round(float(hi[1]), 2), "right": round(float(-lo[1]), 2)}}


def thin(xy, n=500):
    step = max(1, len(xy) // n)
    pts = list(xy[::step]) + [xy[-1]]
    return [[round(float(x), 3), round(float(y), 3)] for x, y in pts]


def simulate(path):
    """Drive the path in the simulator (the robot as calibrated from the real tuning run: no noise, ~0.33 s delay)."""
    cfg = with_plant(load_config(), noise_scale=0, cmd_delay_steps=10)
    cfg["controllers"]["pid"]["v_ref"] = V_REF
    cfg["sim"]["max_time"] = 3.0 * path.length / V_REF + 10.0
    log = run(PIDPathTracker(cfg), path, cfg, start_pose=[0.0, 0.0, 0.0])
    step = 3                                                             # 10 samples per simulated second
    rows = [[round(float(log[k][i]), 3) for k in ("t", "x", "y", "th", "v", "w", "tx", "ty", "cte")]
            for i in range(0, len(log["t"]), step)]
    return {"rows": rows, "reached": bool(log["reached"]), "rmse_cm": round(float(100 * np.sqrt(np.mean(log["cte"] ** 2))), 1),
            "duration": round(float(log["t"][-1]), 1)}


def to_world(xy, pose):
    x0, y0, th = pose
    c, s = math.cos(th), math.sin(th)
    return np.column_stack([x0 + c * xy[:, 0] - s * xy[:, 1], y0 + s * xy[:, 0] + c * xy[:, 1]])


def to_robot(x, y, pose):
    x0, y0, th = pose
    c, s = math.cos(th), math.sin(th)
    return c * (x - x0) + s * (y - y0), -s * (x - x0) + c * (y - y0)


def save(name, points=None, text=None):
    """Save a new path into paths/<name>.csv (an existing file is never overwritten)."""
    if not NAME.fullmatch(name or ""):
        raise ValueError("name: letters, digits, - and _ only (at most 40)")
    target = ROOT / "paths" / f"{name}.csv"
    if target.exists():
        raise ValueError(f"'{name}' already exists: choose another name")
    if text is None:
        pts = np.asarray(points, dtype=float)
    else:
        if len(text) > 200_000:
            raise ValueError("file too large")
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "upload.csv"
            f.write_text(text)
            pts = load_waypoints(f)
    resolve({"type": "points", "points": pts})
    target.write_text("# x,y in metres (x = ahead, y = left)\n" + "".join(f"{x:.3f},{y:.3f}\n" for x, y in pts))
