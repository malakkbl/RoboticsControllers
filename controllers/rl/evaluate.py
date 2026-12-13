"""Run a policy on fixed maps and count successes. Shared by tools/train_rl.py and tools/eval_rl.py."""
import numpy as np


def run_episode(env, policy, **reset):
    """policy(obs) -> action. Returns the last info, the total reward and the true path."""
    obs, info = env.reset(**reset)
    total, trace, end = 0.0, [info["true_pose"]], False
    while not end:
        obs, r, term, trunc, info = env.step(policy(obs))
        total, end = total + r, term or trunc
        trace.append(info["true_pose"])
    return info, total, np.array(trace)


def evaluate(env, policy, maps):
    """Success / collision / timeout rates and averages over the given map numbers (deterministic)."""
    runs = [run_episode(env, policy, options={"test_map": int(i)}) for i in maps]
    ok = np.array([r[0]["is_success"] for r in runs])
    hit = np.array([r[0]["collision"] for r in runs])
    return {"success": ok.mean(), "collision": hit.mean(), "timeout": 1 - ok.mean() - hit.mean(),
            "return": np.mean([r[1] for r in runs]),
            "time_s": float(np.mean([r[0]["t"] for r, s in zip(runs, ok) if s])) if ok.any() else float("nan"),
            "min_clearance_m": float(np.median([r[0]["min_clearance"] for r in runs])), "runs": runs}
