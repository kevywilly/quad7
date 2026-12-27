# Working notes

Where the project stands and what's planned, for picking it up on another machine. The how-to is in `servo-dashboard/README.md`; this file holds what the code doesn't.

## The robot model

- `robot/robot.json` was measured from `full-robot.stl` (CAD with payloads, left legs only; the right legs are mirrored), then checked on the real robot: femur pivots 271.4 mm apart front to rear, knee bolt to foot-ball center 110 mm. STL to body frame: x = STL z + 153.15, y = STL x, z = STL y - 0.3 (mm).
- Masses: robot without payloads weighs 1363 g; servos 55 g each (12); the remaining 703 g is spread over the printed parts by volume. Payloads: Jetson 173 g, battery 138 g, buck converter 89 g, serial adapter 50 g, at the positions in robot.json.
- The Jetson is modelled centered (y = 0). On the real robot its mounting brackets move about 3 mm right to match; it sat 4.2 mm left of center before, which made the robot tilt left in the sim.
- Calibration stays at 90°: tibia 0 = knee at 90° to the femur (the CAD has the knee at 84°).
- With the battery on, the center of gravity is 4.5 mm ahead of the middle of the feet, so the trot's body shift is 0 (it would be -10 without the battery).
- After changing robot.json, save in the dashboard (Robot tab): that regenerates robot.urdf and robot.xml, which the sim uses.

## Training: where it stands

- **Best policy: `sim/runs/stand-12c`.** Learned from scratch (`--base stand --gait trot --mirror`, target 50 mm/s), 13.5M steps: fine-tuned from stand-12 (10M) through stand-12b. Nominal test: 58 mm/s, all four feet lift 23-29 mm, level (0°), rear feet 122 mm out from center (stand pose 98). Under randomized mass, friction and servo stiffness the rear lift sometimes drops to 4-13 mm. Next step on offer: `python sim/train.py --resume stand-12c --steps 4e6` to see if the randomized cases catch up.
- **`sim/runs/trot-3`**: corrections on the dashboard trot, 3M steps, mirrored. Slower (31-39 mm/s), rear lift 12-23 mm, walks straight. A fallback.
- Only these two runs are in git (model.zip, normalize.pkl, settings.txt, train.log). Train on the Mac: about 2M steps in 7 minutes there.

## Lessons from the runs

Each of these was seen in a run and fixed in `sim/env.py`:

- Falling on purpose, when staying up cost more than falling: fixed by the alive bonus, the fall penalty and clipping each tick's reward at 0.
- Shuffling, standing still: fixed by the step bonus (paid at touchdown), the foot pattern on the gait clock and the foot-height target.
- Front feet dragging and nose dipping: stronger slip and level penalties.
- A limping rear-left leg: `--mirror` (a left/right symmetric network, `sim/mirror.py`) cured it where a symmetry penalty didn't.
- Rear feet skimming 4-7 mm off the floor: a foot only counts as lifted above 8 mm; 2-8 mm for more than 2 ticks is penalized like slipping.
- Leaning back 2-3°: the squared level penalty is too weak near level, so a linear term was added.
- Rear legs splaying out (coxa +13°) to lift the feet sideways: a penalty for coxa angles away from the pose.
- Always drifting right: episodes always started at the same phase, so the mirrored network settled into one of two mirror-image rhythms. Episodes now start at a random phase; drift is now ±40 mm per 10 s either way.
- Fine-tuning under a big reward change wrecks a run (a trot-2 resume went wild). `--from` fine-tunes a copy at a lower learning rate; keep the reward changes small.

Not done yet, saved for a fresh run: torque/energy, vertical bounce, roll/pitch rate and joint-limit penalties.

## Plan: running a policy on the robot

The robot runs tethered, with the Jetson, battery and all components in place.

1. **IMU:** Adafruit BNO055 9-DOF (STEMMA QT). The policy needs gravity direction and body rate from it. Use IMU fusion mode, without the magnetometer.
2. **Retrain with sensor noise:** a `--noise` option in train.py that adds IMU and servo-reading noise (and maybe a little bias) to the observation, then fine-tune the chosen policy with it.
3. **Export the policy** (two 128-unit layers, 44 inputs, 12 outputs) to JSON and run it in the dashboard's JS, or in Python with numpy alone. No torch is needed to run it.
4. **Policy mode on the Gait tab:** a correction-strength slider (start well below 1), and a safety stop on tilt or a lost IMU.
5. **Bus timing test:** reading 12 servos and the IMU and writing targets must fit in a 50 Hz tick. This needs the robot connected, and Kevin's OK before it moves.

The observation and action must match `sim/env.py` exactly: the order, the scaling (body rate × 0.25, joint speed × 0.05), the gait clock, the action filter (0.5), the correction scale (0.8 rad for the stand base, 0.3 for the trot) and the speed limit.

## Later

- Turning, backward and sidestep: one policy that takes a speed and turn command as an input, rather than one policy per motion.
- Rough terrain.
- Other quadruped projects (Spot, ANYmal, Unitree): borrow their reward and penalty recipes, not their trained weights; those are for other bodies.

## Working rules

- Confirm with Kevin before anything moves the real robot.
- Fine-tune into a new run name (`--from`); don't overwrite a good run.
