"""HARDWARE STEP 4b: command calibration of the real robot.

What we measured on the floor (step 4, ros/symbolic_move_check.py): the real robot does LESS than each move asks.
Turning on the spot at 0.4 rad/s, it turns 0.25 rad instead of 0.39 (floor friction), and it moves about 6 % less
far. It also keeps turning a little (up to 0.024 rad) after the command has stopped.

Two fixes, both only in what is SENT to the motors. The model (dynamics.py) and the signs do not change:
  1. gain_v, gain_w per move: the move's speed profile is multiplied by these numbers, so the robot really does
     the move the model expects. Example: gain_w 1.55 for "turn on the spot at 0.4" sends 0.62 rad/s.
  2. extra_settle_s: the robot stands still this much longer at the end of every move, BEFORE it is measured.

The numbers live in controllers/symbolic/calibration.yaml and are computed by tools/calibrate_moves.py from the
results of the move check. They are measured, so they belong to ONE robot on ONE kind of floor.
"""
import pathlib

import numpy as np
import yaml

DEFAULT_FILE = pathlib.Path(__file__).with_name("calibration.yaml")


class Calibration:
    def __init__(self, inputs, gain_v=None, gain_w=None, extra_settle_s=0.0, source="none"):
        P = len(inputs)
        self.inputs = list(inputs)
        self.gain_v = np.ones(P) if gain_v is None else np.asarray(gain_v, float)
        self.gain_w = np.ones(P) if gain_w is None else np.asarray(gain_w, float)
        self.extra_settle_s = float(extra_settle_s)
        self.source = source

    @classmethod
    def none(cls, inputs):
        """No calibration: everything sent as the model says (the simulator)."""
        return cls(inputs)

    @classmethod
    def load(cls, inputs, path=None):
        path = pathlib.Path(path) if path else DEFAULT_FILE
        data = yaml.safe_load(path.read_text()) or {}
        gv, gw = np.ones(len(inputs)), np.ones(len(inputs))
        for m in data.get("moves", []):
            key = (float(m["v"]), float(m["w"]))
            if key not in inputs:
                raise ValueError(f"{path.name}: move v={key[0]} w={key[1]} is not in the menu of config_symbolic.yaml")
            p = inputs.index(key)
            gv[p], gw[p] = float(m.get("gain_v", 1.0)), float(m.get("gain_w", 1.0))
        return cls(inputs, gv, gw, data.get("extra_settle_s", 0.0), source=str(path))

    def settle_steps(self, dt):
        return int(round(self.extra_settle_s / dt))

    def command(self, p, v, w):
        """What to send for move p when the model's profile says (v, w)."""
        return float(v) * self.gain_v[p], float(w) * self.gain_w[p]

    def save(self, path, header=""):
        lines = [f"# {l}" if l else "#" for l in header.splitlines()]
        lines += [f"extra_settle_s: {self.extra_settle_s:.2f}   # s of extra standstill before each measurement",
                  "moves:   # gain = what is sent / what the model says (1.0 = unchanged)"]
        for (v, w), gv, gw in zip(self.inputs, self.gain_v, self.gain_w):
            lines.append(f"  - {{v: {v:.1f}, w: {w:+.1f}, gain_v: {gv:.3f}, gain_w: {gw:.3f}}}")
        pathlib.Path(path).write_text("\n".join(lines) + "\n")
