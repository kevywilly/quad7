"""Gymnasium environment: the quadruped in MuJoCo, learning to walk forward.

The network outputs 12 joint corrections every control tick (50 Hz, like the dashboard). They are
added to a base motion:

    base="trot"   the dashboard's trot (data/gait.json), so all-zero corrections = the plain trot
    base="tucked" the same, with the trot in data/gait-tucked.json (feet under the body), for gait="clean"
    base="stand"  the start pose held still, so the network has to invent the gait itself

The gait clock (sin/cos of the phase) is in the observation either way, so a from-scratch policy
still has a rhythm to lock onto.

Observation (what the real robot could measure with an IMU and the servo readings):
    gravity in body frame (3), body rate (3), joint angle - pose (12), joint speed (12),
    gait clock (2), last action (12)

Reward: forward speed up to the target, a bonus for each step (paid at touchdown, for lifting the
foot 25-50 mm and moving it forward), feet down at the right points of the gait clock (trot, walk
or free), staying up; minus sideways drift, turning, tilt, sliding or skimming feet (2-8 mm up),
big or jerky corrections.

Servo realism: the network's output is low-pass filtered, targets change no faster than servoSpec.velocityRadS, arrive 0-2 ticks late, and
masses, foot friction and servo stiffness are varied a little every episode so the policy can't
depend on the exact numbers.
"""

from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from trot import load_trot, trot_targets

ROOT = Path(__file__).resolve().parent.parent
CONTROL_HZ = 50
SCALE = {"trot": 0.3, "tucked": 0.3, "stand": 0.8}   # rad of correction at action = ±1
ACTION_FILTER = 0.5
# staying up must pay more than the penalties cost, or a policy learns to fall to end the episode
# (each tick's reward is also clipped at 0, see step())
ALIVE = 1.0
FALL = 20.0
# a planted foot should grip, not skid: with the body moving forward, a foot that doesn't slip sweeps
# backward under it, which is the push. Per m/s of sliding, summed over the planted feet
SLIP = 10.0
# keep the body level: per rad² of pitch and of roll (10° costs 0.3 a tick), plus per rad, so a small
# steady lean costs something too (3° costs 0.1 a tick)
LEVEL = 10.0
LEVEL_LIN = 2.0
# keep the legs under the body: per rad² of each coxa away from the pose (13° out costs 0.1 a tick), so
# a foot is lifted with the femur and knee, not by swinging the leg out sideways
COXA = 2.0
# walk straight: sideways speed (per (vy / target speed)²), turning rate (per (rad/s)²), and heading
# away from where the episode started (per rad²)
DRIFT = 2.0
TURN = 1.0
HEADING = 2.0
# speed only pays fully while every foot is stepping properly: it's scaled by the weakest foot's
# recent step score, from SPEED_FLOOR (no foot stepping) up to 1 (all stepping at STEP_GOOD or better)
SPEED_FLOOR = 0.25
STEP_GOOD = 0.6
# left/right symmetry: each left leg should do what its right partner did half a cycle earlier (true for
# both the trot and the walk patterns). Per rad² of difference, summed over the 6 joint pairs; the
# weight is the `symmetry` argument (train.py --symmetry, 2 by default when given)
# lifting the feet: paid once per step, at touchdown, so holding a foot up or tapping earns nothing
STEP = 4.0             # reward for a full step
CLEARANCE = 0.025      # m off the floor for full pay
TOO_HIGH = 0.05        # m: pay falls off above this, back to nothing at 75 mm (no high kicks)
AIR_TIME = 0.25        # s in the air for full pay
STRIDE = 0.04          # m forward from liftoff to touchdown for full pay (no stepping in place)
# a foot only counts as lifted above LIFTED. Between touching (2 mm) and LIFTED it's scraping: no credit for
# the foot pattern, no step pay below it, and sliding there for more than SCRAPE_TICKS costs like SLIP
LIFTED = 0.008
SCRAPE_TICKS = 2
# foot pattern: which feet should be down at each point of the gait clock. Per foot (FL FR RL RR),
# where its cycle starts; a foot is down for the first `duty` of its cycle, like the dashboard trot.
GAIT = 0.5             # reward per tick for matching the pattern exactly (0 for standing still)
# and a foot-height target that follows the clock: 0 in stance, rising to CLEARANCE mid-swing. Scored
# continuously, so even a 2 mm lift at the right moment earns something and training can build on it
FOOT_TRACK = 1.0       # penalty per tick for one foot a whole CLEARANCE off; squared, per foot, so one foot
                       # far off (a high front step, a dragging rear foot) costs more than all four a bit off
GAITS = {
    "trot": ([0, 0.5, 0.5, 0], None),                # diagonal pairs; duty from the dashboard trot
    "walk": ([0.25, 0.75, 0, 0.5], 0.75),            # one foot at a time: RL, FL, RR, FR
    "free": (None, None),                            # no pattern
    "clean": (None, None),                           # no pattern, no gait clock, and only the CLEAN reward
}
# gait="clean": the reward says what the walk must be like, not how to do it: forward, straight, level, no
# sliding, jitter or hopping, low power. No foot pattern, rhythm, step height or hip position.
# (Left/right symmetry comes from the mirrored network, and carrying a load from PAYLOAD.)
CLEAN_SPEED = 3.0      # full pay at the target speed; standing still earns none of it
CLEAN_POWER = 0.02     # per W of mechanical power
CLEAN_SLIP = 5.0       # per m/s of sliding where the foot touches, summed over the feet
CLEAN_WOBBLE = 0.3     # per (rad/s)² of roll and pitch rate
CLEAN_BOUNCE = 10.0    # per (m/s)² of the body's up and down speed
CLEAN_FLIGHT = 1.0     # per tick with all four feet off the floor
CLEAN_JERK = 0.3       # per tick-to-tick change in the network's output, squared and summed
CLEAN_SHAKE = 0.05     # per tick-to-tick change in joint speed, (rad/s)², summed
CLEAN_LIFT = 1.5       # per foot whose last step didn't clear LIFT_MIN: all of it for no lift, none from LIFT_MIN up
LIFT_MIN = 0.02        # m
LIFT_AGE = 1.5         # s without a step before a foot counts as not lifted
CLEAN_LAND = 1.0       # per m/s each foot was coming down at its last landing, summed over the feet
# legs under the body: where each foot is relative to the body, averaged over about a step (so the stride itself
# is free), should be within STANCE_FREE of its spot. Front to back: the front feet as in the start pose, the rear
# feet just behind the back edge of the body box (the start pose has them 31 mm behind it; clean-6 to clean-10
# trailed them farther and splayed them wide). The legs pass through the body
# box on purpose: the real body is an open frame on two rails, and the legs fold under it freely
REAR_BACK = 0.015      # m behind the back edge: right at it, clean-12 crouched with its rear feet too far under
FEET_OUT = 0.085       # m from the center line, all four
# this scales the pay by itself, apart from the other faults: shared with them it got lost among them, and the
# policy kept its wide stance (clean-11). Pay halves when the feet are this far out in total, thirds at twice it
STANCE_HALF = 0.10     # m beyond STANCE_FREE, summed over the feet
STANCE_FREE = 0.01     # m
STANCE_TIME = 0.55     # s
CLEAN_FAST = 2.0       # for going over the target speed: per whole target speed too fast, after a 10% margin
# tough=True (train.py --tough): shoves and imperfect sensors, in training and scoring but not in the viewer
SHOVE = 0.25           # m/s: sudden change of the body's sideways and forward speed, up to this each way,
SHOVE_EVERY = (2.0, 4.0)   # s apart
# per reading, random every tick: gravity direction, body rate (rad/s), joint angle (rad), joint speed (rad/s)
SENSOR_NOISE = (0.02, 0.05, 0.01, 0.15)
# and a constant error for the whole episode, like a slightly tilted IMU or servo zero
SENSOR_BIAS = (0.02, 0.02, 0.015, 0.0)
# the faults above are never charged directly: a clumsy first try would then score below standing still, and the
# policy learns to freeze (seen in clean-3). Instead they set how much forward speed pays: all of it with no
# faults, half of the part above CLEAN_FLOOR when they add up to CLEAN_HALF, never less than CLEAN_FLOOR
CLEAN_HALF = 3.0
CLEAN_FLOOR = 0.2
# standing still ends a training episode, like a fall, and costs more than one: 3 s of standing earns 150, so
# this leaves it below even an immediate fall. Trying and falling beats not trying
STALL = 200.0
STALL_TIME = 3.0       # s: moving forward less than STALL_SPEED over this long counts as standing still
STALL_SPEED = 0.1      # of the target speed
PAYLOAD = 0.5          # kg: each clean episode carries a random load up to this, on top of the body,
PAYLOAD_OFF = 0.03     # m: and up to this far off center


class QuadEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, base="trot", target_speed=0.05, gait="trot", symmetry=0.0, episode_s=10.0,
                 randomize=True, gait_file=None, stall=False, beat=0.0, tough=False):
        assert base in SCALE and gait in GAITS
        self.base, self.target_speed, self.randomize = base, target_speed, randomize
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "robot" / "robot.xml"))
        self.data = mujoco.MjData(self.model)
        if base == "tucked" and gait_file is None:
            gait_file = ROOT / "data" / "gait-tucked.json"
        self.trot = load_trot(gait_file)
        names = [self.model.joint(self.model.actuator_trnid[i, 0]).name for i in range(self.model.nu)]
        if self.trot["joints"] != names:
            raise SystemExit("robot.xml and robot.json disagree on joints: save in the dashboard to regenerate robot.xml")
        self.key = self.model.key(self.trot["pose"]).id
        self.pose = self.model.key_qpos[self.key][7:].copy()
        self.period = self.trot["period"]
        # clean runs: a steady beat (per second) the network can sense, so something changes even when the robot
        # is motionless. Nothing rewards following it. 0 = none
        if base == "tucked":
            beat = 1 / self.period                  # the trot's own rhythm
        self.beat = beat
        self.tough = tough and randomize
        if gait == "clean" and beat:
            self.period = 1 / beat
        self.offsets, duty = GAITS[gait]
        self.clean = gait == "clean"
        self.stall = stall                          # end the episode for standing still (training only)
        self.duty = duty or self.trot["params"]["duty"]
        self.symmetry = float(symmetry)
        self.vmax = self.trot["velocityRadS"]
        self.dt = 1 / CONTROL_HZ
        self.substeps = max(1, round(self.dt / self.model.opt.timestep))
        self.max_steps = int(episode_s * CONTROL_HZ)
        self.lo, self.hi = self.model.actuator_ctrlrange.T
        self.scale = SCALE[base]
        # nominal values to randomize around
        self.mass0 = self.model.body_mass.copy()
        self.inertia0 = self.model.body_inertia.copy()
        self.ipos0 = self.model.body_ipos.copy()
        self.friction0 = self.model.geom_friction.copy()
        self.gain0 = self.model.actuator_gainprm[:, 0].copy()
        self.bias0 = self.model.actuator_biasprm[:, 1].copy()
        self.foot_geoms = [self.model.geom(f"{p}_foot").id for p in ("fl", "fr", "rl", "rr")]

        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)
        mujoco.mj_forward(self.model, self.data)
        self.stance0 = self._stance()
        body = self.model.geom("body").id
        self.stance0[2:, 0] = self.model.geom_pos[body][0] - self.model.geom_size[body][0] - REAR_BACK
        self.stance0[:, 1] = np.sign(self.stance0[:, 1]) * FEET_OUT

        self.action_space = gym.spaces.Box(-1, 1, (self.model.nu,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (44,), np.float32)

    # base motion at the current phase, eased in over the first cycle like the dashboard
    def base_targets(self):
        if self.base == "stand":
            return self.pose
        return trot_targets(self.trot, self.phase, self.amp)

    def _randomize(self):
        m, r = self.model, self.np_random
        k = r.uniform(0.85, 1.15, m.nbody)
        m.body_mass[:] = self.mass0 * k
        m.body_inertia[:] = self.inertia0 * k[:, None]
        if self.clean:
            self._load(r.uniform(0, PAYLOAD), r.uniform(-PAYLOAD_OFF, PAYLOAD_OFF, 2))
        m.geom_friction[:, 0] = self.friction0[:, 0] * r.uniform(0.6, 1.25)
        g = r.uniform(0.8, 1.2, m.nu)
        m.actuator_gainprm[:, 0] = self.gain0 * g
        m.actuator_biasprm[:, 1] = self.bias0 * g
        self.latency = int(r.integers(0, 3))

    def _load(self, kg, xy):
        """Fix a point load on top of the body: new mass, center of mass and (diagonal) inertia."""
        m, b = self.model, 1
        c0, m0 = self.ipos0[b], m.body_mass[b]
        at = np.array([c0[0] + xy[0], c0[1] + xy[1], 0.06])
        off = at - c0
        m.body_mass[b] = m0 + kg
        m.body_ipos[b] = c0 + off * kg / (m0 + kg)
        m.body_inertia[b] += m0 * kg / (m0 + kg) * (off @ off - off ** 2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.randomize:
            self._randomize()
        else:
            self.latency = 1
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)
        if self.randomize:
            self.data.qpos[7:] += self.np_random.normal(0, 0.02, self.model.nu)
        mujoco.mj_forward(self.model, self.data)
        self.phase, self.amp, self.steps, self.vx_avg, self.vy_avg = 0.0, 0.0, 0, 0.0, 0.0
        if self.randomize:
            # start anywhere in the cycle: from a fixed start the same pair always steps first, and a policy
            # settles into one of two mirror-image rhythms (always drifting the same way)
            self.phase = self.np_random.uniform()
        self.target = self.data.qpos[7:].copy()
        self.queue = deque([self.target.copy()] * (self.latency + 1), maxlen=self.latency + 1)
        self.last_action = np.zeros(self.model.nu)
        self.filtered = np.zeros(self.model.nu)
        self.air = np.zeros(4)                      # ticks each foot has been off the floor
        self.peak = np.zeros(4)                     # highest it got this swing (m)
        self.liftoff = np.zeros(4)                  # where it left the floor (world x, m)
        self.step_score = np.zeros(4)               # each foot's last step score, fading over a cycle
        self.lift_age = np.zeros(4)                 # ticks since each foot finished a real step
        self.lift = np.zeros(4)                     # height of each foot's last step, for the viewer
        self.scrape = np.zeros(4)                   # ticks each foot has been skimming, between 2 mm and LIFTED
        self.history = deque(maxlen=max(1, round(self.period / 2 * CONTROL_HZ)))   # joint angles, last half cycle
        self.sink = np.zeros(4)                     # each foot's downward speed, now and at its last landing (m/s)
        self.landing = np.zeros(4)
        self.foot_h = None
        self.stance = self.stance0.copy()
        self.next_shove = np.inf
        self.bias = np.zeros(30)
        if self.tough:
            self.next_shove = self.np_random.uniform(*SHOVE_EVERY) * CONTROL_HZ
            self.bias = self._sensor_error(SENSOR_BIAS)
        self.track_x = deque(maxlen=round(STALL_TIME * CONTROL_HZ) + 1)     # forward position, last few seconds
        # settle on the floor for half a second
        self.data.ctrl[:] = self.target
        for _ in range(int(0.5 / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        return self._obs(), {}

    def _sensor_error(self, sizes):
        """Random errors for the 30 measured values, in the units _obs gives them."""
        g, w, q, dq = sizes
        return self.np_random.normal(0, 1, 30) * np.repeat([g, w * 0.25, q, dq * 0.05], [3, 3, 12, 12])

    def _obs(self):
        d = self.data
        R = d.xmat[1].reshape(3, 3)
        grav = R.T @ np.array([0, 0, -1.0])
        clock = [0.0, 0.0] if self.clean and not self.beat else [np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)]
        measured = np.concatenate([grav, d.qvel[3:6] * 0.25, d.qpos[7:] - self.pose, d.qvel[6:] * 0.05])
        if self.tough:
            measured = measured + self.bias + self._sensor_error(SENSOR_NOISE)
        return np.concatenate([measured, clock, self.last_action]).astype(np.float32)

    def step(self, action):
        action = np.clip(action, -1, 1)
        # low-pass the network's output (~25 ms): no buzzing the servos at 50 Hz
        self.filtered += ACTION_FILTER * (action - self.filtered)
        self.phase = (self.phase + self.dt / self.period) % 1
        self.amp = min(1.0, self.amp + self.dt / self.period)
        want = np.clip(self.base_targets() + self.scale * self.filtered, self.lo, self.hi)
        # servo speed limit, then the bus delay
        self.target += np.clip(want - self.target, -self.vmax * self.dt, self.vmax * self.dt)
        self.queue.append(self.target.copy())
        self.data.ctrl[:] = self.queue[0]
        if self.steps >= self.next_shove:
            self.data.qvel[:2] += self.np_random.uniform(-SHOVE, SHOVE, 2)
            self.next_shove = self.steps + self.np_random.uniform(*SHOVE_EVERY) * CONTROL_HZ
        x0, y0, z0 = self.data.qpos[:3]
        joint_speed = self.data.qvel[6:].copy()
        power = 0.0                                 # W, averaged over the tick
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            if self.clean:
                power += np.abs(self.data.actuator_force * self.data.actuator_velocity).sum() / self.substeps
        self.steps += 1

        d = self.data
        R = d.xmat[1].reshape(3, 3)
        vx = (d.qpos[0] - x0) / self.dt             # averaged over the tick; instantaneous speed is mostly vibration
        vy = (d.qpos[1] - y0) / self.dt
        up = R[2, 2]                                # 1 = level
        tilt = np.arccos(np.clip(up, -1, 1))
        pitch = np.arcsin(np.clip(R[2, 0], -1, 1))  # < 0 = nose down
        roll = np.arctan2(R[2, 1], R[2, 2])
        feet_v = 0.0                                # foot sliding while on the floor
        steps = 0.0                                 # steps completed this tick, scored by lift, air time and stride
        down = np.zeros(4, bool)
        lifted = np.zeros(4, bool)
        for k, g in enumerate(self.foot_geoms):
            h = d.geom_xpos[g][2] - self.model.geom_size[g][0]
            x = d.geom_xpos[g][0]
            down[k], lifted[k] = h < 0.002, h > LIFTED
            # skimming: passing through on the way up or down is fine, staying there is a dragged foot
            self.scrape[k] = 0 if down[k] or lifted[k] else self.scrape[k] + 1
            if self.scrape[k] > SCRAPE_TICKS:
                feet_v += np.linalg.norm(self._geom_vel(g)[:2])
            if down[k]:
                feet_v += np.linalg.norm(self._geom_vel(g)[:2])
                if self.air[k] > 1:                 # just touched down
                    p = self.peak[k]
                    # nothing for a step that never cleared LIFTED, full pay from CLEARANCE to TOO_HIGH
                    height = (np.clip((p - LIFTED) / (CLEARANCE - LIFTED), 0, 1)
                              - max(0, (p - TOO_HIGH) / CLEARANCE))
                    score = (max(0, height) * min(self.air[k] * self.dt / AIR_TIME, 1)
                             * np.clip((x - self.liftoff[k]) / STRIDE, 0, 1))
                    steps += score
                    self.step_score[k] = score
                    if self.air[k] * self.dt >= 0.1:    # a real step, not a bounce
                        self.lift[k], self.lift_age[k] = p, 0
                self.air[k], self.peak[k] = 0, 0.0
            else:
                if self.air[k] == 0:
                    self.liftoff[k] = x
                self.air[k] += 1
                self.peak[k] = max(self.peak[k], h)
        pattern = track = 0.0
        if self.offsets is not None:
            p = (self.phase + np.array(self.offsets)) % 1
            want_down = p < self.duty
            u = np.clip((p - self.duty) / (1 - self.duty), 0, 1)
            want_h = np.where(want_down, 0.0, CLEARANCE * np.sin(np.pi * u))
            h = np.array([d.geom_xpos[g][2] - self.model.geom_size[g][0] for g in self.foot_geoms])
            track = np.sum(((np.clip(h, 0, None) - want_h) / CLEARANCE) ** 2)
            # 0 for standing still (all feet down), 1 for the pattern exactly, below 0 for worse than standing.
            # A swing foot only counts once it's above LIFTED
            pattern = (np.mean(np.where(want_down, down, lifted)) - self.duty) / (1 - self.duty)
        self.step_score *= np.exp(-self.dt / self.period)
        stepping = SPEED_FLOOR + (1 - SPEED_FLOOR) * min(1, self.step_score.min() / STEP_GOOD)
        heading = np.arctan2(R[1, 0], R[0, 0])
        # speed: every mm/s up to the target pays, nothing extra above it, scaled by how well all feet step
        self.vx_avg += 0.1 * (vx - self.vx_avg)      # ~0.2 s average
        self.vy_avg += 0.1 * (vy - self.vy_avg)
        reward = (2.0 * stepping * np.clip(self.vx_avg, -self.target_speed, self.target_speed) / self.target_speed
                  - DRIFT * (self.vy_avg / self.target_speed) ** 2 - TURN * d.qvel[5] ** 2 - HEADING * heading ** 2
                  - LEVEL * (pitch ** 2 + roll ** 2) - LEVEL_LIN * (abs(pitch) + abs(roll))
                  - COXA * np.sum((d.qpos[7::3] - self.pose[::3]) ** 2)
                  - SLIP * feet_v
                  + STEP * steps + GAIT * pattern - FOOT_TRACK * track
                  - 0.01 * np.sum(action ** 2) - 0.02 * np.sum((action - self.last_action) ** 2)
                  + ALIVE)
        sym = 0.0
        q = d.qpos[7:]
        if self.symmetry and len(self.history) == self.history.maxlen:
            old = self.history[0]                   # half a cycle ago; legs FL FR RL RR, 3 joints each
            sym = np.sum((q[0:3] - old[3:6]) ** 2) + np.sum((q[6:9] - old[9:12]) ** 2)
            reward -= self.symmetry * sym
        self.history.append(q.copy())
        terms = {}
        if self.clean:
            vz = (d.qpos[2] - z0) / self.dt
            slide = 0.0
            self.lift_age += 1
            foot_h = np.array([d.geom_xpos[g][2] - self.model.geom_size[g][0] for g in self.foot_geoms])
            if self.foot_h is not None:
                sink = np.clip((self.foot_h - foot_h) / self.dt, 0, None)
                landed = down & (self.foot_h > 0.002)
                self.landing = np.where(landed, np.maximum(sink, self.sink), self.landing)
                self.sink = sink
            self.foot_h = foot_h
            self.stance += self.dt / STANCE_TIME * (self._stance() - self.stance)
            astray = np.clip(np.linalg.norm(self.stance - self.stance0, axis=1) - STANCE_FREE, 0, None)
            lift = np.where(self.lift_age > LIFT_AGE * CONTROL_HZ, 0, self.lift)
            for k, g in enumerate(self.foot_geoms):
                if down[k] or self.scrape[k] > SCRAPE_TICKS:     # planted, or skimming just above the floor
                    slide += np.linalg.norm(self._sole_vel(g))
            terms = {
                "speed": CLEAN_SPEED * np.clip(self.vx_avg / self.target_speed, -1, 1),
                "straight": -DRIFT * (self.vy_avg / self.target_speed) ** 2 - TURN * d.qvel[5] ** 2 - HEADING * heading ** 2,
                "level": -LEVEL * (pitch ** 2 + roll ** 2) - LEVEL_LIN * (abs(pitch) + abs(roll))
                         - CLEAN_WOBBLE * np.sum(d.qvel[3:5] ** 2),
                "slide": -CLEAN_SLIP * slide,
                "hop": -CLEAN_BOUNCE * vz ** 2 - CLEAN_FLIGHT * (not down.any()),
                "jitter": -CLEAN_JERK * np.sum((action - self.last_action) ** 2)
                          - CLEAN_SHAKE * np.sum((d.qvel[6:] - joint_speed) ** 2),
                "lift": -CLEAN_LIFT * np.sum(np.clip(1 - lift / LIFT_MIN, 0, 1)),
                "land": -CLEAN_LAND * np.sum(self.landing),
                "fast": -CLEAN_FAST * max(0.0, self.vx_avg / self.target_speed - 1.1),
                "power": -CLEAN_POWER * power - 0.01 * np.sum(action ** 2),
            }
            speed = terms.pop("speed")
            quality = CLEAN_FLOOR + (1 - CLEAN_FLOOR) / (1 - sum(terms.values()) / CLEAN_HALF)
            tuck = 1 / (1 + np.sum(astray) / STANCE_HALF)
            pay = speed * quality * tuck if speed > 0 else speed
            reward = ALIVE + pay
            terms = {"pay": pay, "quality": quality, "tuck": tuck, **terms}
        # a bad tick scores 0, never below: then staying up always beats falling, however clumsy
        reward = max(reward, 0.0)
        self.last_action = action
        fell = d.qpos[2] < 0.09 or tilt > 0.6
        if fell:
            reward -= FALL
        self.track_x.append(d.qpos[0])
        stalled = (self.stall and not fell and len(self.track_x) == self.track_x.maxlen
                   and self.track_x[-1] - self.track_x[0] < STALL_SPEED * self.target_speed * STALL_TIME)
        if stalled:
            reward -= STALL
        info = {"vx": self.vx_avg, "tilt": tilt, "pitch": pitch, "lift": self.lift, "terms": terms}
        return self._obs(), float(reward), bool(fell or stalled), self.steps >= self.max_steps, info

    def _stance(self):
        """Each foot's position from the body's origin, forward and left of its heading (m)."""
        d = self.data
        rel = d.geom_xpos[self.foot_geoms][:, :2] - d.xpos[1][:2]
        h = np.arctan2(d.xmat[1][3], d.xmat[1][0])
        c, s = np.cos(h), np.sin(h)
        return rel @ np.array([[c, -s], [s, c]])

    def _sole_vel(self, g):
        """Floor-plane speed of the bottom of a foot ball: 0 when it rolls without sliding."""
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, g, vel, 0)
        r = self.model.geom_size[g][0]
        return np.array([vel[3] - vel[1] * r, vel[4] + vel[0] * r])

    def _geom_vel(self, g):
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, g, vel, 0)
        return vel[3:]
