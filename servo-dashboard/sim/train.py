"""Train a walking policy with PPO in MuJoCo.

    python sim/train.py                        # on top of the trot, 3M steps
    python sim/train.py --base stand --steps 10e6   # from scratch around the stand pose
    python sim/train.py --speed 0.12           # target walking speed, m/s
    python sim/train.py --gait walk            # reward a 4-beat walk instead of a trot (or free: no pattern)
    python sim/train.py --resume trot-2 --steps 2e6   # carry on a stopped run for 2M more steps
    python sim/train.py --from stand-12 --name stand-12b --steps 2e6   # fine-tune a copy under the current reward

Runs are saved in sim/runs/<name>/ (model.zip, normalize.pkl, checkpoints, train.log). Follow the
log with: tail -f sim/runs/<name>/train.log. Watch one with sim/play.py, and training curves with:
tensorboard --logdir sim/runs
"""

import argparse
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from env import QuadEnv
from mirror import MirrorPolicy

RUNS = Path(__file__).resolve().parent / "runs"
# starting exploration noise: the stand base's corrections are bigger (env.SCALE), so it starts quieter,
# else early on every tick costs more than falling over does
LOG_STD = {"trot": -1.6, "stand": -2.2}


class Log:
    """Prints and appends to the run's train.log, so a run in the background can be followed."""

    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


class Progress(BaseCallback):
    """One line every ~20 s: steps, episode return and length."""

    def __init__(self, log):
        super().__init__()
        self.t, self.log = time.time(), log

    def _on_step(self):
        if time.time() - self.t > 20:
            self.t = time.time()
            ep = self.model.ep_info_buffer
            if ep:
                r = sum(e["r"] for e in ep) / len(ep)
                n = sum(e["l"] for e in ep) / len(ep)
                self.log(f"{self.num_timesteps / 1e6:6.2f}M steps · return {r:7.1f} · episode {n / 50:4.1f} s")
        return True


def sym_weight(v):
    """settings.txt value: a weight, or True/False from runs saved before it was one."""
    if v in (None, "False"):
        return 0.0
    return 2.0 if v == "True" else float(v)


def latest(out):
    """The saved model, or the newest checkpoint if it is newer (a run that was killed, not stopped)."""
    found = [(out / "model.zip", out / "normalize.pkl")] if (out / "model.zip").exists() else []
    for p in (out / "checkpoints").glob("rl_model_*_steps.zip"):
        n = out / "checkpoints" / f"rl_model_vecnormalize_{p.stem.split('_')[2]}_steps.pkl"
        if n.exists():
            found.append((p, n))
    if not found:
        raise SystemExit(f"Nothing saved in {out} to resume from")
    return max(found, key=lambda f: f[0].stat().st_mtime)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", choices=["trot", "stand"], default="trot")
    ap.add_argument("--steps", type=float, default=3e6)
    ap.add_argument("--gait", choices=["trot", "walk", "free"], default="trot",
                    help="foot pattern to reward: trot (diagonal pairs, default), walk (one foot at a time), free (none)")
    ap.add_argument("--symmetry", type=float, nargs="?", const=2.0, default=0.0, metavar="WEIGHT",
                    help="reward left and right legs for doing the same, half a cycle apart (weight, 2 if not given)")
    ap.add_argument("--mirror", action="store_true", help="left/right symmetric network (see mirror.py): can't learn a limp")
    ap.add_argument("--speed", type=float, default=0.05, help="target forward speed, m/s (default 0.05)")
    ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--name", help="run name (default <base>-<time>)")
    ap.add_argument("--resume", metavar="RUN", help="continue a saved run (its base and speed are kept)")
    ap.add_argument("--from", dest="source", metavar="RUN",
                    help="fine-tune a copy of a finished run in a new folder (its settings are kept; the original isn't touched)")
    ap.add_argument("--lr", type=float, help="learning rate (default 3e-4, or 1e-4 with --from, so it adjusts rather than relearns)")
    args = ap.parse_args()

    if args.resume and args.source:
        raise SystemExit("--resume or --from, not both")
    if args.resume or args.source:
        s = dict(l.split("=") for l in (RUNS / (args.resume or args.source) / "settings.txt").read_text().split())
        args.base, args.speed, args.gait = s["base"], float(s["speed"]), s.get("gait", "free")
        args.symmetry = sym_weight(s.get("symmetry"))
        args.mirror = s.get("mirror") == "True"
    if args.resume:
        name = args.resume
        out = RUNS / name
    else:
        name = args.name or f"{args.base}-{time.strftime('%m%d-%H%M')}"
        out = RUNS / name
        if args.source and out.exists():
            raise SystemExit(f"{out} already exists: pick another --name")
        out.mkdir(parents=True, exist_ok=True)
        extra = f"from={args.source}\n" if args.source else ""
        (out / "settings.txt").write_text(f"base={args.base}\nspeed={args.speed}\ngait={args.gait}\nsymmetry={args.symmetry}\nmirror={args.mirror}\n{extra}")
    log = Log(out / "train.log")
    kw = dict(base=args.base, target_speed=args.speed, gait=args.gait, symmetry=args.symmetry)
    venv = VecMonitor(SubprocVecEnv([lambda: QuadEnv(**kw) for _ in range(args.envs)]))
    if args.resume or args.source:
        model_file, norm_file = latest(RUNS / (args.resume or args.source))
        env = VecNormalize.load(str(norm_file), venv)
        lr = args.lr or (1e-4 if args.source else None)
        model = PPO.load(model_file, env=env, tensorboard_log=str(out),
                         custom_objects={"learning_rate": lr} if lr else None)
        if args.resume:
            log(f"Resuming {name} from {model_file.name} ({model.num_timesteps / 1e6:.2f}M steps done)")
        else:
            log(f"Fine-tuning a copy of {args.source} ({model_file.name}, {model.num_timesteps / 1e6:.2f}M steps) at learning rate {lr:g}")
    else:
        # a mirrored network needs inputs whose scaling is the same on both sides, so it uses env.py's
        # fixed scaling rather than learned per-input statistics
        env = VecNormalize(venv, norm_obs=not args.mirror, norm_reward=True, clip_obs=10)
        model = PPO(MirrorPolicy if args.mirror else "MlpPolicy", env, n_steps=1024, batch_size=5120, n_epochs=5, learning_rate=args.lr or 3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=1.0,
                    policy_kwargs=dict(net_arch=[128, 128], log_std_init=LOG_STD[args.base]),
                    tensorboard_log=str(out), verbose=0)
    log(f"Training {name}: base {args.base}, gait {args.gait}{f' + symmetry {args.symmetry:g}' if args.symmetry else ''}{' + mirror' if args.mirror else ''}, {args.steps / 1e6:.1f}M steps, target {args.speed * 1000:.0f} mm/s, {args.envs} envs")
    ckpt = CheckpointCallback(save_freq=max(1, 200_000 // args.envs), save_path=str(out / "checkpoints"),
                              save_vecnormalize=True)
    try:
        model.learn(int(args.steps), callback=[Progress(log), ckpt], tb_log_name="curves",
                    reset_num_timesteps=not (args.resume or args.source))
    except KeyboardInterrupt:
        log("Stopped early; saving.")
    model.save(out / "model.zip")
    env.save(str(out / "normalize.pkl"))
    log(f"Saved at {model.num_timesteps / 1e6:.2f}M steps. Watch it: mjpython sim/play.py {name}")


if __name__ == "__main__":
    main()
