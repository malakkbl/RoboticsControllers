"""Run any Controller on any Path in the simulator and log everything."""
import numpy as np
from .odom_correction import HeadingCorrection
from .robot import DiffDriveSim


def run(controller, path, cfg, start_pose=None, sim=None, heading_scale=1.0):
    """heading_scale != 1: the pose given to the controller goes through common/odom_correction.HeadingCorrection first.
    The log has `cte` (distance to the path of the TRUE pose) and `cte_belief` (of the pose the controller was given)."""
    start_pose = cfg["start_pose"] if start_pose is None else start_pose
    sim = sim or DiffDriveSim(cfg, start_pose)
    dt = sim.dt
    controller.reset(path, dt)
    keys = ["t", "x", "y", "th", "v", "w", "v_cmd", "w_cmd", "cte", "wl", "wr", "tx", "ty", "cte_belief"]
    corr = HeadingCorrection(heading_scale) if heading_scale != 1.0 else None
    log = {k: [] for k in keys}
    n_max = int(cfg["sim"]["max_time"] / dt)
    reached = False
    for k in range(n_max):
        t = k * dt
        pose = sim.measure()
        if corr is not None:
            pose = np.array(corr.update(pose))
        v_cmd, w_cmd = controller.step(pose, t)
        sim.step(v_cmd, w_cmd)
        wl, wr = sim.wheel_speeds()
        tgt = (controller.debug or {}).get("target", (np.nan, np.nan))
        for key, val in zip(keys, [t, sim.x, sim.y, sim.th, sim.v, sim.w, v_cmd, w_cmd,
                                   path.cross_track(sim.true_pose[:2]), wl, wr, tgt[0], tgt[1], path.cross_track(pose[:2])]):
            log[key].append(val)
        if controller.done:
            reached = True
            break
    out = {k: np.asarray(v) for k, v in log.items()}
    out["reached"] = reached
    return out
