#!/usr/bin/env python3
"""The symbolic controller, from ANY place of the grid, WITHOUT stopping after every move.

    python3 ros/symbolic_smooth.py --ros-args --params-file ros/cc_symbolic_params.yaml

Same node as ros/symbolic_anywhere.py: same room map, same signs, same parameters, same safety stops, same questions at the
start. Only the driver changes (controllers/symbolic/smooth.py): it reads the next sign while driving, and skips the stop when
the next move is safe from every cell where the robot could be. It still stops every 4 moves at most, to look with the LiDAR.
The stop-and-go version (ros/symbolic_anywhere.py) is still there and does not change.

Extra parameter: max_chain 4 = moves without a stop, at most (1 = stop after every move).
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ros"))

import symbolic_anywhere as anywhere
from common import lidar_localizer
from controllers.symbolic.smooth import MAX_CHAIN, SmoothDriver

# shorter stops: the robot is known to stand still here (see _on_scan), so 2 scans after 0.12 s are enough (before: 3 after 0.15 s)
STILL_S, N_SCANS = 0.12, 2


class SmoothNode(anywhere.AnywhereNode):
    def __init__(self):
        anywhere.AnywhereDriver = SmoothDriver            # the parent builds its driver with this name
        super().__init__()
        lidar_localizer.STILL_S, lidar_localizer.N_SCANS = STILL_S, N_SCANS
        ctrl = self.driver.ctrl
        ctrl.max_chain = min(max(int(self.declare_parameter("max_chain", MAX_CHAIN).value), 1), MAX_CHAIN)
        ctrl.fix_ready = lambda: self.loc.done_this_stop and not self.loc.busy
        self.get_logger().info(f"SMOOTH 2 driving: at most {ctrl.max_chain} moves without a stop")

    def _on_scan(self, msg):
        if self.phase == "run" and self.driver.t0 is not None and self.driver.ctrl.phase != "still":
            self.loc.still_since, self.loc.buf, self.loc.done_this_stop = None, [], False       # driving, even if slowly
            return
        super()._on_scan(msg)


if __name__ == "__main__":
    anywhere.AnywhereNode = SmoothNode                    # same main() as stop-and-go, with this node
    anywhere.main()
