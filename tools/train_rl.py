#!/usr/bin/env python3
"""Train the RL controller (SAC) in the simulator, level by level (curriculum, see controllers/rl/config_rl.yaml).

    python tools/train_rl.py                          # full training: about 1-3 h, results in outputs/rl/<date_time>/
    python tools/train_rl.py --quick                  # 10-minute try: levels 0-1 only
    python tools/train_rl.py --resume outputs/rl/X    # continue a stopped training (Ctrl+C saves first)

Every `--eval-every` steps the policy drives 50 validation maps of its level (deterministic, no exploration).
It moves to the next level when it succeeds on at least `--promote` of them, or after `--level-steps` steps.
Saved in the run folder: model.zip (the policy), replay_buffer.pkl (needed to continue or fine-tune),
best_level<N>.zip (best validation score at each level), progress.csv, and copies of both config files.
Test maps (0-999) are never used here: score the result with tools/eval_rl.py.
"""
import argparse, csv, pathlib, shutil, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import yaml
from stable_baselines3 import SAC

from controllers.rl.env import NavEnv
from controllers.rl.evaluate import evaluate

VALIDATION = range(1000, 1050)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--quick", action="store_true", help="short try: levels 0-1, 60k steps")
p.add_argument("--resume", type=pathlib.Path, help="run folder to continue")
p.add_argument("--total-steps", type=int, default=1_500_000)
p.add_argument("--level-steps", type=int, default=400_000, help="max steps at one level before moving on anyway")
p.add_argument("--eval-every", type=int, default=20_000)
p.add_argument("--promote", type=float, default=0.85, help="validation success needed to move to the next level")
p.add_argument("--review", type=float, default=0.2, help="fraction of training maps taken from easier levels")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cpu", help="cpu is faster than mps (Apple GPU) for these small networks")
p.add_argument("--threads", type=int, default=4)
a = p.parse_args()
if a.quick:
    a.total_steps, a.eval_every, a.level_steps = 60_000, 10_000, 30_000
torch.set_num_threads(a.threads)

if a.resume:
    run = a.resume
    state = yaml.safe_load((run / "state.yaml").read_text())
    env = NavEnv(level=state["level"], rl=yaml.safe_load((run / "config_rl.yaml").read_text()))
    env.set_level(state["level"], review=a.review)
    model = SAC.load(run / "model.zip", env=env, device=a.device)
    if not all(torch.isfinite(x).all() for x in model.policy.state_dict().values()):
        sys.exit(f"{run / 'model.zip'} contains nan: it cannot be continued, use one of the best_level*.zip files")
    model.load_replay_buffer(run / "replay_buffer.pkl")
    bad = ~np.isfinite(model.replay_buffer.rewards)           # runs made before the route-distance fix can hold some
    model.replay_buffer.rewards[bad] = 0.0
    if bad.any():
        print(f"repaired {bad.sum()} invalid rewards in the replay buffer")
    print(f"continuing {run} at level {state['level']}, step {model.num_timesteps}")
else:
    run = ROOT / "outputs" / "rl" / time.strftime("%Y%m%d_%H%M%S")
    run.mkdir(parents=True)
    shutil.copy(ROOT / "controllers" / "rl" / "config_rl.yaml", run)
    shutil.copy(ROOT / "config.yaml", run)
    state = {"level": 0, "level_start": 0, "best": {}, "seed": a.seed}
    env = NavEnv(level=0)
    model = SAC("MlpPolicy", env, seed=a.seed, learning_starts=1000, device=a.device)
    print(f"new training in {run}")

max_level = 1 if a.quick else len(env.rl["levels"]) - 1
val_env = NavEnv(level=state["level"], rl=env.rl)
policy = lambda obs: model.predict(obs, deterministic=True)[0]
log_file = run / "progress.csv"
new_log = not log_file.exists()
log = csv.writer(open(log_file, "a", newline=""))
if new_log:
    log.writerow(["step", "level", "success", "collision", "timeout", "return", "minutes"])


def save():
    model.save(run / "model.zip")
    model.save_replay_buffer(run / "replay_buffer.pkl")
    (run / "state.yaml").write_text(yaml.safe_dump(state))


print(f"{'step':>9s} {'level':>5s} {'success':>8s} {'collision':>9s} {'timeout':>8s} {'return':>7s} {'min':>5s}")
t0 = time.time()
try:
    while model.num_timesteps < a.total_steps:
        model.learn(a.eval_every, reset_num_timesteps=False)
        level = state["level"]
        val_env.set_level(level)
        r = evaluate(val_env, policy, VALIDATION)
        minutes = (time.time() - t0) / 60
        log.writerow([model.num_timesteps, level] + [round(r[k], 3) for k in ("success", "collision", "timeout", "return")]
                     + [round(minutes, 1)])
        print(f"{model.num_timesteps:9d} {level:5d} {100 * r['success']:7.0f}% {100 * r['collision']:8.0f}% "
              f"{100 * r['timeout']:7.0f}% {r['return']:7.1f} {minutes:5.0f}", flush=True)
        if r["success"] >= state["best"].get(level, -1):
            state["best"][level] = float(r["success"])
            model.save(run / f"best_level{level}.zip")
        ready = r["success"] >= a.promote or model.num_timesteps - state["level_start"] >= a.level_steps
        if ready and level < max_level:
            reason = "passed" if r["success"] >= a.promote else "step limit reached"
            state["level"], state["level_start"] = level + 1, model.num_timesteps
            env.set_level(level + 1, review=a.review)
            print(f"--- level {level} {reason}, now level {level + 1}")
        save()
except KeyboardInterrupt:
    print("\nstopped by Ctrl+C")
save()
print(f"saved in {run}\nscore it on the test maps:  python tools/eval_rl.py {run / 'model.zip'}")
