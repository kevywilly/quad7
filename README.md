# quad7

A 12-servo quadruped on Feetech STS serial bus servos: a local dashboard to calibrate, pose and drive it, a MuJoCo model and trot sim, and PPO training for walking policies.

Everything is in [`servo-dashboard/`](servo-dashboard/README.md); start with its README.

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # sim and training
cd servo-dashboard && npm install && npm start                       # dashboard, http://127.0.0.1:8080
```

Two trained policies are included: `sim/runs/stand-12c` (learned from scratch) and `sim/runs/trot-3` (corrections on the dashboard trot). Watch one with `../.venv/bin/mjpython sim/play.py stand-12c` from `servo-dashboard/`.
