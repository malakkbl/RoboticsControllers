# Robot dashboard (PID)

A web page to drive the CC robot with the PID controller: connect to the Raspberry Pi, start the robot, pick, upload or draw a path, preview it in the simulator, run it and watch it live. Symbolic and RL are not available yet.

## Start

From the project folder, with Docker running:

```bash
docker compose -f dashboard/docker-compose.yml up -d --build
```

Open <http://localhost:8080>. Stop it with `docker compose -f dashboard/docker-compose.yml down`.

The Pi must already be set up as in `Hardware.md`, section 1, and be on the same network as this computer.

## Use

1. **Connect:** the Pi's address, user and password. This copies `common/`, `controllers/`, `ros/`, `paths/` and `config.yaml` to `~/malak_pid` on the Pi.
2. **PID** → **Start robot** (about half a minute). Both lights turn green. Switch the motor power on: the software cannot detect it.
3. Choose a path: a preset, a file from `paths/`, an upload, or **Draw a path**.
4. **Preview** shows it in the simulator. The robot does not move.
5. **Run on the robot.** **STOP**, `Esc` or `Space` stops it.
6. **Reset odometry** restarts the EKF. Use it when the position has drifted.

## What to know

- **Keep a hand on the power switch.** STOP goes over the Wi-Fi: if the connection drops, the dashboard cannot stop the robot.
- Closing the page stops the run after about 5 seconds.
- Paths are relative to the robot: they start where it is and go the way it faces. Up on the screen is ahead at the start of the run.
- The screen shows what the robot **believes** (wheel odometry with the heading correction), not a measured position.
- Speed is fixed at 0.15 m/s, the speed the gains were tuned at. Gains come from `config.yaml`, corrections from `ros/cc_robot_params.yaml`. After changing them, disconnect and connect again.
- **Stop robot software** also stops halves you started by hand in a terminal.
- Each run is saved on the Pi in `~/malak_pid/outputs/dash_<date>.csv`.

## Test without the robot

A second container plays the Pi:

```bash
dc() { docker compose -f dashboard/docker-compose.yml -f dashboard/test/docker-compose.test.yml "$@"; }
dc up -d --build          # in the page: address fakepi, user x, password fake-pi
dc exec dashboard python /project/dashboard/test/end_to_end.py
dc down -v
```
