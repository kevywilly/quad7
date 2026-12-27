# Servo Bench

A local dashboard for a Feetech STS / SMS servo quadruped. You can use it to monitor and move servos, set IDs, calibrate to a jig, and describe the robot's geometry, servo mapping and poses in one config file, which it also exports as a URDF.

## Run

Requires Node.js 18 or newer.

```
npm install      # first time only
npm start
```

On macOS this opens the dashboard at http://127.0.0.1:8080. On other systems, open that address yourself.

`"httpHost": "::"` in `config.json` opens the dashboard to your network, so another computer can use it at e.g. http://orin1.local:8080. There is no password: anyone on the network can move the robot. Set it to `"127.0.0.1"` to allow only the machine it runs on.

Only one program can use the serial port at a time. Stop the dashboard (Ctrl+C) before you run the Python scripts, and close the Python scripts before you start the dashboard.

## Files your robot software uses

| File | What it is |
|---|---|
| `robot/robot.json` | **The robot description:** geometry, servo IDs, directions, ratios, joint limits, calibration records and poses. Edit it in the Robot tab, or by hand while the dashboard is stopped. |
| `robot/robot.urdf` | Generated from robot.json every time you save. Load it in PyBullet, Gazebo, Isaac or RViz. Don't edit it; your changes would be overwritten. |
| `robot/robot.xml` | MuJoCo model, generated the same way: free-floating base, floor, a position servo per joint, payloads, and a keyframe per pose. See **MuJoCo** below. |
| `data/gait.json` | The last Gait settings and start pose. The sim uses them. |
| `public/kinematics.js` | The reference implementation of the conventions below: forward kinematics and joint ↔ servo conversion. |

### Conventions in robot.json

- **Units:** millimetres, degrees and kilograms. The URDF uses metres and radians.
- **Body frame:** x forward, y left, z up, with the origin at the body center.
- **0 on every joint is the calibration pose:** coxa level, femur horizontal, tibia at 90° to the femur. Every servo reads 2048 there.
- **Directions,** the same on every leg:
  - coxa + = foot moves outward
  - femur + = knee rises
  - tibia + = knee opens
- **Servo mapping:** `servoDeg = dir × ratio × (q + (drive == "linkage" ? q_femur : 0))` and `servoPos = 2048 + servoDeg × 4096 / 360`.
- **URDF joints** (`fl_coxa_joint`, `fl_femur_joint`, `fl_tibia_joint`, …) use the same angles as robot.json. Only the units change, from degrees to radians.

## Bench tab

- **Joints:** each tile shows the angle from 2048, the state (holding, relaxed, moving, fault), temperature, voltage and load. Select a tile to control that servo.
- **Servo:** click the dial, drag the slider, type an angle, or use the ±1/10/45 buttons to move the servo. It also has a torque toggle, live readings, and stored settings.
- **Setup:**
  1. **New servo:** connect only one servo. It gets the ID you choose, switches to position mode and moves to 2048.
  2. **Jig calibration:** each servo's current position becomes 2048. This is stored in the servo and recorded in robot.json.
  3. **History:** undo any calibration.
- **Poses:** sends the robot to a saved pose.
- **Gait:** a trot (diagonal legs step together). **Start** moves to the chosen start pose (`stand` by default), then eases into the trot over one cycle; **Stop** eases out and settles back in that pose. Settings can be changed while it runs:
  - step length (negative walks backward), step height, cycle time
  - ground time: share of the cycle each foot is down; above 0.5 all four feet are down for part of each step, which stops the side-to-side roll
  - press: how far the foot pushes down just before lifting, while all four feet are down, to tip weight onto the other pair
  - snap: 0 lifts in an even arch, 1 lifts fast and lands gently
  - reach: 0 lifts the foot first and then swings it forward, 1 swings it forward from the moment it lifts
  - turn: steers by making one side's steps longer than the other's; + turns left. Use it to cancel a drift
  - body shift: moves the body forward (+) or back (−) over the feet, to center the weight. It eases in and out with the steps, so the trot still starts and ends in the start pose.

  The panel shows the joint speed the settings need next to what the servos can do (`servoSpec` in robot.json). If it's red the feet won't reach full height: lengthen the cycle, lower the ground time or lower the snap. While trotting, the log reports commanded vs measured foot lift every few seconds. The foot path and leg IK are in `public/kinematics.js`.
- **Hold all** (or **Esc**): every powered servo stops where it is. **Relax all** turns torque off on every servo.

## Robot tab

The left side has a rotatable 3D sketch and a side view of one leg, drawn from the same math as the URDF. You can show either the pose you're editing or the live servo positions.

- **Calibrate:** the calibration pose and the setup steps, plus each joint's calibration status.
- **Geometry:** body size, coxa (hip) axis position, the femur axis offset from the coxa axis, link lengths, femur direction, and masses.
- **Joints:** joint limits, and the servo ID, direction (with a **Test** button), ratio and drive type for each joint.
- **Geometry › Payloads:** extra masses fixed to the body (computer, battery, sensors) with their position. Untick one to leave it out. They go into the center of gravity, the URDF and the MuJoCo model. The 3D view shows the center of gravity as a green dot with its shadow on the ground; the side-view readout gives it relative to the middle of the feet, and the Gait tab gives the body shift that centers it.
- **Poses:** define poses as joint angles. It has **Foot under hip**, **Capture from robot**, **Move to this pose**, and a live mode that moves the robot as you edit.

Nothing is written until you click **Save**, which writes robot.json and robot.urdf together.

## MuJoCo

```
pip install mujoco numpy                 # once; the project .venv already has them
mjpython sim/trot.py                     # viewer (macOS needs mjpython)
python sim/trot.py --headless            # no window: prints a report per cycle
```

`sim/trot.py` loads `robot/robot.xml` and runs the dashboard's own trot with your last Gait settings (`data/gait.json`, exported by `sim/trot_table.mjs`, so it needs Node too). It starts in the start pose, eases in, and reports per cycle: distance walked, roll and pitch, how high each foot gets, and body height. Servo targets are rate-limited to `servoSpec.velocityRadS`, like the real servos. `--gait file.json` tries other settings without touching the dashboard's.

The sim is only as good as the masses: measure the body, the leg parts and the payloads and put them in Robot › Geometry.

### Training a walking policy

Run these from `servo-dashboard/`. With the project `.venv` that's `../.venv/bin/python` and `../.venv/bin/mjpython` (it already has torch, stable-baselines3, gymnasium and tensorboard; elsewhere `pip install` them). Every run has a name and its own folder, `sim/runs/<name>/`.

**Start a run on top of the trot.** The network learns corrections to the dashboard trot (your current Gait settings), so it walks from the first minute and gets better. Fastest way to a good gait; about an hour for 3M steps.

```
python sim/train.py --base trot --name trot-a
```

**Start a clean run, from scratch.** No trot underneath: the robot holds the start pose and the network invents the whole gait. Takes far longer (10M steps or more, several hours) and may find an odd gait, but owes nothing to the trot.

```
python sim/train.py --base stand --name clean-a --steps 10e6
```

On its own a from-scratch run tends to find a lazy answer: standing still, or shuffling with the feet on the floor. `--gait` rewards a foot pattern on the gait clock, so it has to step, but works out the leg motions itself:

- `--gait trot` (default): diagonal pairs, with the dashboard trot's cycle time and ground time.
- `--gait walk`: one foot at a time (rear left, front left, rear right, front right), each down 75% of the cycle.
- `--gait free`: no pattern, but it is still rewarded for lifting its feet, long steps, tucked hips and a level body.
- `--gait clean`: says what the walk must be like, not how to do it: forward, straight, level, no sliding feet, no jitter, no hopping, low power, and every foot clearing 20 mm and landing softly, feet staying under the body on average, no faster than asked (faults are not charged directly, since that teaches it to freeze; they reduce what forward speed pays). Random movement starts large, so it falls a lot early on, and fades out over the first 8M steps (`--from` starts smaller and fades over 4M) so the walk has to stand on its own. Standing still for 3 s ends the attempt and costs more than a fall. No foot pattern. It is always on `--base stand` with the `--mirror` network, the network senses a steady beat (`--beat`, 1.8 a second, 0 for none) that nothing rewards it for following, and every training episode carries a random load of up to 0.5 kg. `--base tucked` starts from the trot in `data/gait-tucked.json` instead of nothing, scored the same way, and learns corrections on top. `--tough` adds random shoves and sensor errors to training. The Gait tab only sets the start pose. The speed is a ceiling to aim for, e.g. `--speed 0.15`. Every 3 minutes the log shows a `without noise` line: four attempts as the robot would run it: their speeds, foot lift, and what its speed earned per tick, the quality (0.2-1) and tuck (0-1, how well the feet stay under the body) that scaled it, and the size of each fault.

`--symmetry` adds a reward for each left leg doing what its right partner did half a cycle earlier, which stops a lopsided gait (one weak or dragging leg). It works with the trot and the walk. Give it a weight for how strongly: `--symmetry` alone is 2, `--symmetry 10` is five times that.

`--mirror` goes further: the network is left/right symmetric by construction (`sim/mirror.py`). Each tick it also looks at the mirror image of the situation and averages the two answers, so it can't learn a limp at all. Use it instead of `--symmetry`.

**Stop and resume.** Ctrl+C in the training terminal stops the run and saves it. For a run with no terminal of its own, `pkill -INT -f "train.py.*trot-a"` does the same. Resume carries on from where it stopped, with the same settings:

```
python sim/train.py --resume trot-a --steps 2e6     # 2M more steps
```

If a run was killed without saving, resume picks up its newest checkpoint instead.

**Fine-tune a copy.** After a change to the reward in `sim/env.py`, a finished run can carry on under the new reward in a new folder, so the original stays as it was:

```
python sim/train.py --from stand-12 --name stand-12b --steps 2e6
```

It keeps the original's settings and starts from its finished model, with a lower learning rate (1e-4 instead of 3e-4; `--lr` sets it) so it adjusts the gait it has rather than relearning. Keep the reward change small: a big one can undo what the run learned. Resume a fine-tuned copy like any other run.

**Watch and score.**

```
tail -f sim/runs/trot-a/train.log        # running log: steps, return, episode length every ~20 s
mjpython sim/play.py trot-a --follow     # viewer, switches to each new checkpoint while it trains
mjpython sim/play.py trot-a              # viewer, finished run (no name = the newest run)
python sim/play.py trot-a --headless     # speed, tilt and falls vs the plain base motion
tensorboard --logdir sim/runs            # training curves at http://localhost:6006
```

The viewer's top-left corner shows the run, its base and gait, which checkpoint is playing, live speed, tilt and falls, and how high each foot got on its last step.

Other options: `--speed 0.08` sets the target walking speed in m/s (default 0.05), `--steps` the length (default 3M), `--envs` how many sims run in parallel (default 10; give each run fewer when running two at once). Without `--name` a run is called `<base>-<month><day>-<time>`, e.g. `trot-1223-0315`.

`sim/env.py` is the training environment. Every 50 Hz tick the network adds 12 joint corrections to a base motion: the dashboard trot (`--base trot`, so zero corrections = the plain trot) or the start pose held still (`--base stand`). It sees what the real robot could measure with an IMU: gravity direction and body rate, joint angles and speeds, the gait clock and its last output.

- **Reward:** forward speed up to `--speed` (default 0.05 m/s, smoothed over about 0.2 s; it only pays fully while every foot is stepping properly, so it can't be bought by dragging or skittering a leg), a bonus for every step (paid at touchdown: full for lifting the foot 25–50 mm, 0.25 s in the air and landing 40 mm or more further forward, so holding a foot up, tapping, high kicks and stepping in place earn little; a foot must clear 8 mm to earn anything), feet down at the right points of the gait clock for `--gait` (0 for standing still), each foot following a height target on that clock (25 mm mid-swing; the error is squared per foot, so one foot far off costs more than all four a little off), and staying up; minus sideways drift, turning and heading away from straight ahead, pitch and roll (10° costs about a third of a tick's reward, and a steady 3° lean about a tenth), hip (coxa) angles away from the pose, so feet are lifted with the femur and knee rather than by swinging the legs out, planted feet sliding on the floor (a foot that grips sweeps backward under the moving body, which is the push) or skimming just above it (2–8 mm up for more than a moment counts as dragging; a foot that low doesn't count as lifted for the foot pattern either), and large or jerky corrections. A tick never scores below 0, so staying up always beats falling. Falling (body below 90 mm or tilted past 35°) ends the episode with a penalty bigger than what staying up costs, so it never pays to fall on purpose.
- **Servo realism:** the network's output is low-pass filtered, targets change no faster than `servoSpec.velocityRadS` and arrive 0–2 ticks late, and every episode starts at a random point of the gait clock and varies the masses (±15%), foot friction (0.6–1.25×) and servo stiffness (±20%).

Each run is saved in its own folder, `sim/runs/<name>/`: `model.zip` and `normalize.pkl` when finished, `checkpoints/` while training (every 200k steps), `settings.txt` (base, speed, gait, symmetry and mirror, and `from` for a fine-tuned copy), `train.log`, and `curves_1/` for TensorBoard (`curves_2/` after a resume). A policy needs an IMU on the real robot; running one there isn't built yet.

## Configure the dashboard

`config.json` holds the dashboard settings: `serialPort`, `baudRate`, `scanMaxId`, `defaultSpeed`, `defaultAcc`, `pollIntervalMs`, `httpHost` and `httpPort`. You can also set the `PORT` environment variable.

## Code

```
server.js              serial port, polling, commands, web server
lib/bus.js             packet framing and a single transaction queue
lib/sts.js             STS register map and servo operations
lib/urdf.js            robot.json → URDF
lib/mjcf.js            robot.json → MuJoCo MJCF
sim/                   MuJoCo trot sim (trot.py), training (env.py, train.py, play.py, mirror.py)
public/kinematics.js   shared robot math (browser + server)
public/robot-view.js   Robot tab
public/app.js          Bench tab and app shell
data/                  calibration history
```
