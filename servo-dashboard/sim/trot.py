"""Run the dashboard's trot in MuJoCo.

    mjpython sim/trot.py                 # viewer (macOS needs mjpython; elsewhere python works)
    python sim/trot.py --headless        # no window: prints a report and exits
    python sim/trot.py --gait my.json    # other settings than data/gait.json

The model is robot/robot.xml (written by the dashboard from robot.json) and the trot is the
dashboard's own gait code, exported by sim/trot_table.mjs with your last Gait settings
(data/gait.json). Like the dashboard, it starts in the start pose, eases in over one cycle,
trots, then eases out. Servo targets change no faster than servoSpec.velocityRadS, the way the
real servos can't move faster than that.
"""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONTROL_HZ = 50      # same as the dashboard's gait loop
SETTLE_S = 1.0       # stand still before starting


def load_trot(gait_file):
    cmd = ["node", str(ROOT / "sim" / "trot_table.mjs")] + ([str(gait_file)] if gait_file else [])
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    t = json.loads(out)
    t["tables"] = np.array(t["tables"])          # (amps, N, 12)
    return t


def trot_targets(trot, phase, amp):
    """Joint targets at gait phase (0..1) with the step scaled by amp (0..1)."""
    tables, amps = trot["tables"], trot["amps"]
    n = tables.shape[1]
    i = phase * n
    i0, f = int(i) % n, i - int(i)
    a = amp * (len(amps) - 1)
    a0 = min(int(a), len(amps) - 2)
    g = a - a0
    row = lambda k: tables[k, i0] * (1 - f) + tables[k, (i0 + 1) % n] * f
    return row(a0) * (1 - g) + row(a0 + 1) * g


class Report:
    """Per-cycle numbers: distance, roll/pitch, and how high each foot gets off the floor."""

    def __init__(self, model, foot_r):
        self.model, self.foot_r = model, foot_r
        self.sites = [model.site(f"{p}_foot").id for p in ("fl", "fr", "rl", "rr")]
        self.reset_cycle(None)

    def reset_cycle(self, data):
        self.lift = [0.0] * 4
        self.roll = self.pitch = 0.0
        self.x0 = data.qpos[0] if data is not None else 0.0

    def sample(self, data):
        for k, s in enumerate(self.sites):
            self.lift[k] = max(self.lift[k], data.site_xpos[s][2] - self.foot_r)
        w, x, y, z = data.qpos[3:7]
        roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1, min(1, 2 * (w * y - z * x)))))
        self.roll, self.pitch = max(self.roll, abs(roll)), max(self.pitch, abs(pitch))

    def line(self, data, period):
        dx = (data.qpos[0] - self.x0) * 1000
        lifts = " ".join(f"{n} {l * 1000:4.0f}" for n, l in zip(("FL", "FR", "RL", "RR"), self.lift))
        return (f"moved {dx:6.1f} mm ({dx / period:5.1f} mm/s) · roll {self.roll:4.1f}° pitch {self.pitch:4.1f}° · "
                f"foot lift mm: {lifts} · height {data.qpos[2] * 1000:5.1f} mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no viewer; print a report")
    ap.add_argument("--seconds", type=float, default=12, help="headless run length (default 12)")
    ap.add_argument("--gait", type=Path, help="gait settings file (default data/gait.json)")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(ROOT / "robot" / "robot.xml"))
    data = mujoco.MjData(model)
    trot = load_trot(args.gait)
    if trot["joints"] != [model.joint(model.actuator_trnid[i, 0]).name for i in range(model.nu)]:
        raise SystemExit("robot.xml and robot.json disagree on joints: save in the dashboard to regenerate robot.xml")
    try:
        key = model.key(trot["pose"]).id
    except KeyError:
        raise SystemExit(f'Pose "{trot["pose"]}" has no keyframe in robot.xml: save in the dashboard to regenerate it')
    mujoco.mj_resetDataKeyframe(model, data, key)

    period = trot["period"]
    stand = data.ctrl.copy()
    vmax = trot["velocityRadS"]
    dt_ctrl = 1 / CONTROL_HZ
    steps_per_ctrl = max(1, round(dt_ctrl / model.opt.timestep))
    foot_r = model.geom("fl_foot").size[0]
    report = Report(model, foot_r)
    p = trot["params"]
    print(f'Trot from "{trot["pose"]}": step {p["stepLength"]} mm, height {p["stepHeight"]} mm, '
          f'{period} s cycle, ground time {p["duty"]}, press {p["press"]} mm, snap {p["snap"]}, '
          f'body shift {p["bodyShift"]} mm · total mass {model.body_subtreemass[1]:.3f} kg')

    state = {"t": 0.0, "phase": 0.0, "amp": 0.0, "stopping": False, "target": stand.copy()}
    stop_at = args.seconds - period - 0.5 if args.headless else math.inf

    def control():
        t = state["t"]
        if t >= SETTLE_S:
            if t >= stop_at:
                state["stopping"] = True
            wrapped = state["phase"] + dt_ctrl / period >= 1
            state["phase"] = (state["phase"] + dt_ctrl / period) % 1
            step = dt_ctrl / period
            state["amp"] = max(0.0, state["amp"] - step) if state["stopping"] else min(1.0, state["amp"] + step)
            want = trot_targets(trot, state["phase"], state["amp"]) if state["amp"] > 0 or not state["stopping"] else stand
            if wrapped:
                if state["amp"] >= 1:
                    print(report.line(data, period))
                report.reset_cycle(data)
        else:
            want = stand
        # servo speed limit
        state["target"] += np.clip(want - state["target"], -vmax * dt_ctrl, vmax * dt_ctrl)
        data.ctrl[:] = state["target"]

    def advance():
        control()
        for _ in range(steps_per_ctrl):
            mujoco.mj_step(model, data)
            report.sample(data)
        state["t"] += dt_ctrl

    x_start = data.qpos[0]
    if args.headless:
        while state["t"] < args.seconds:
            advance()
            if data.qpos[2] < foot_r * 2:
                print("Fell over.")
                break
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 0.9, -20, 135
            while viewer.is_running():
                start = time.time()
                advance()
                viewer.cam.lookat[:] = data.qpos[:3]
                viewer.sync()
                time.sleep(max(0, dt_ctrl - (time.time() - start)))
    print(f"Total: {(data.qpos[0] - x_start) * 1000:.0f} mm forward, {data.qpos[1] * 1000:.0f} mm sideways "
          f"in {state['t']:.1f} s")


if __name__ == "__main__":
    main()
