"""Watch or score a trained policy.

    mjpython sim/play.py                 # latest run, in the viewer
    mjpython sim/play.py trot-1223-0300  # a named run
    mjpython sim/play.py --follow        # while training: switches to each new checkpoint as it's saved
    python sim/play.py --headless        # 3 scored episodes, plus the plain base motion for comparison
"""

import argparse
import pickle
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from env import CONTROL_HZ, QuadEnv
from train import sym_weight
import mirror  # noqa: F401  (PPO.load needs MirrorPolicy importable for mirrored runs)

RUNS = Path(__file__).resolve().parent / "runs"


def run_dir(run):
    if run:
        return RUNS / run
    return max((p for p in RUNS.iterdir() if (p / "settings.txt").exists()), key=lambda p: p.stat().st_mtime)


def newest(d, follow):
    """(model, normalize) files: the finished model, or the newest checkpoint while training."""
    if (d / "model.zip").exists() and not follow:
        return d / "model.zip", d / "normalize.pkl"
    norm = lambda p: d / "checkpoints" / f"rl_model_vecnormalize_{p.stem.split('_')[2]}_steps.pkl"
    # the normalize file is written after the model: skip a checkpoint that's still being saved
    ck = sorted((p for p in (d / "checkpoints").glob("rl_model_*_steps.zip") if norm(p).exists()),
                key=lambda p: int(p.stem.split("_")[2]))
    return (ck[-1], norm(ck[-1])) if ck else None


def load(d, files):
    s = dict(l.split("=") for l in (d / "settings.txt").read_text().split())
    return (PPO.load(files[0], device="cpu"), pickle.load(open(files[1], "rb")), s["base"], float(s["speed"]),
            s.get("gait", "free"), sym_weight(s.get("symmetry")))


def beat(d):
    return float(dict(l.split("=") for l in (d / "settings.txt").read_text().split()).get("beat", 0))


def tough(d):
    return "tough=True" in (d / "settings.txt").read_text().split()


def label(files):
    """'1.40M steps' for a checkpoint, 'finished' for the saved model."""
    if files[0].name == "model.zip":
        return "finished"
    return f"{int(files[0].stem.split('_')[2]) / 1e6:.2f}M steps"


def act(model, norm, obs):
    if not norm.norm_obs:                       # mirrored runs use the env's fixed input scaling
        return model.predict(obs, deterministic=True)[0]
    o = np.clip((obs - norm.obs_rms.mean) / np.sqrt(norm.obs_rms.var + norm.epsilon), -norm.clip_obs, norm.clip_obs)
    return model.predict(o, deterministic=True)[0]


def score(env, policy, episodes=3):
    rows = []
    for k in range(episodes):
        obs, _ = env.reset(seed=100 + k)
        x0, tilt, n, done = env.data.qpos[0], 0.0, 0, False
        while not done:
            obs, _, term, trunc, info = env.step(policy(obs))
            tilt, n, done = max(tilt, info["tilt"]), n + 1, term or trunc
        rows.append(((env.data.qpos[0] - x0) / (n / CONTROL_HZ), np.degrees(tilt), term))
    v, t, f = zip(*rows)
    return f"{np.mean(v) * 1000:5.1f} mm/s · max tilt {np.mean(t):4.1f}° · fell {sum(f)}/{len(f)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--follow", action="store_true", help="keep switching to the newest checkpoint")
    args = ap.parse_args()
    d = run_dir(args.run)
    while not (files := newest(d, args.follow)):
        print(f"{d.name}: waiting for the first checkpoint...", flush=True)
        time.sleep(10)
    model, norm, base, speed, gait, sym = load(d, files)
    print(f"{d.name}: base {base}, gait {gait}, target {speed * 1000:.0f} mm/s · {files[0].name}", flush=True)

    if args.headless:
        env = QuadEnv(base=base, target_speed=speed, gait=gait, symmetry=sym, randomize=True, beat=beat(d), tough=tough(d))
        print("policy:     ", score(env, lambda o: act(model, norm, o)))
        print(f"plain {base}:", score(env, lambda o: np.zeros(12)))
        return

    env = QuadEnv(base=base, target_speed=speed, gait=gait, symmetry=sym, randomize=False, beat=beat(d), episode_s=1e9)
    # the body box is only a stand-in for an open frame, and the legs pass through it: draw it see-through
    box = env.model.geom("body").id
    env.model.geom_matid[box], env.model.geom_rgba[box] = -1, (0.6, 0.65, 0.7, 0.25)
    obs, _ = env.reset(seed=0)
    checked, shown, falls = time.time(), 0.0, 0
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 0.9, -20, 135
        while viewer.is_running():
            start = time.time()
            if args.follow and start - checked > 5:
                checked = start
                new = newest(d, True)
                if new and new != files:
                    files = new
                    model, norm, *_ = load(d, files)
                    print(f"now showing {files[0].name}", flush=True)
                    obs, _ = env.reset()
                    falls = 0
            obs, _, term, _, info = env.step(act(model, norm, obs))
            if term:
                falls += 1
                obs, _ = env.reset()
            if start - shown > 0.5:
                shown = start
                viewer.set_texts((mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  "Run\nBase / gait\nCheckpoint\nSpeed\nTilt / pitch\nFalls\nStep lift FL FR RL RR",
                                  f"{d.name}{'  (following)' if args.follow else ''}\n{base} / {gait}{f' + symmetry {sym:g}' if sym else ''}\n{label(files)}\n"
                                  f"{info['vx'] * 1000:.0f} mm/s (target {speed * 1000:.0f})\n"
                                  f"{np.degrees(info['tilt']):.1f} deg / "
                                  f"{abs(np.degrees(info['pitch'])):.1f} deg nose {'down' if info['pitch'] < 0 else 'up'}\n{falls}\n"
                                  + " ".join(f"{h * 1000:.0f}" for h in info["lift"]) + " mm"))
            viewer.cam.lookat[:] = env.data.qpos[:3]
            viewer.sync()
            time.sleep(max(0, 1 / CONTROL_HZ - (time.time() - start)))


if __name__ == "__main__":
    main()
