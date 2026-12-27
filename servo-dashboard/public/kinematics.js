// Robot model math, shared by the browser (diagrams) and the server (poses, URDF export).
//
// Frames and units
//   Body frame: x forward, y left, z up. Origin at the body center. Lengths in mm, angles in degrees.
//
// Joint angle conventions (0 = calibration pose: coxa level, femur horizontal, tibia 90° to femur)
//   coxa  + = foot moves outward, away from the body (abduction)
//   femur + = knee rises
//   tibia + = knee opens (straightens)
// These read the same on every leg, so a pose like "femur -40" means the same thing left and right.
//
// Servo mapping
//   servo degrees = dir × ratio × (joint angle [+ femur angle if the tibia is linkage-driven from the hip])
//   servo position = 2048 + servo degrees × 4096 / 360

export const JOINTS = ['coxa', 'femur', 'tibia'];
export const JOINT_HELP = {
  coxa: 'foot moves outward',
  femur: 'knee rises',
  tibia: 'knee opens',
};
export const CENTER = 2048;
export const STEPS_PER_DEG = 4096 / 360;

const rad = (d) => (d * Math.PI) / 180;
const deg = (r) => (r * 180) / Math.PI;

export function defaultRobot() {
  const legs = [
    { n: 1, name: 'Front left', end: 'front', side: 'left' },
    { n: 2, name: 'Front right', end: 'front', side: 'right' },
    { n: 3, name: 'Rear left', end: 'rear', side: 'left' },
    { n: 4, name: 'Rear right', end: 'rear', side: 'right' },
  ];
  const robot = {
    schema: 1,
    name: 'quadruped',
    units: { length: 'mm', angle: 'deg', mass: 'kg' },
    conventions: {
      frame: 'Body frame: x forward, y left, z up, origin at body center',
      zeroPose: 'Calibration pose: coxa level, femur horizontal, tibia 90 deg to femur. Every servo reads 2048 here.',
      coxa: '+ = foot moves outward (abduction)',
      femur: '+ = knee rises',
      tibia: '+ = knee opens (straightens)',
      servoMapping: 'servoDeg = dir * ratio * (q + (drive == "linkage" ? q_femur : 0)); servoPos = 2048 + servoDeg * 4096/360',
    },
    body: { length: 220, width: 110, height: 50, mass: 0.9, offset: { x: 0, y: 0, z: 0 } },
    hips: { x: 95, y: 45, z: 0 },
    leg: {
      femurOffset: { x: 0, y: 30, z: 0 },
      femurLength: 100,
      tibiaLength: 110,
      footRadius: 10,
      femurPoints: { front: 'backward', rear: 'backward' },
      mirrorFrontRear: false,
      mass: { coxa: 0.06, femur: 0.08, tibia: 0.04 },
    },
    servoSpec: { effortNm: 2.9, velocityRadS: 4.7 },
    limits: {
      coxa: { min: -30, max: 30 },
      femur: { min: -90, max: 60 },
      tibia: { min: -70, max: 70 },
    },
    legs,
    servos: legs.flatMap((l) =>
      JOINTS.map((j, i) => ({ leg: l.n, joint: j, id: l.n * 10 + i + 1, dir: 1, ratio: 1, drive: 'direct' })),
    ),
    poses: [
      { name: 'zero', legs: Object.fromEntries(legs.map((l) => [l.n, { coxa: 0, femur: 0, tibia: 0 }])) },
    ],
    payloads: [],
  };
  robot.poses.push({
    name: 'stand',
    legs: Object.fromEntries(legs.map((l) => [l.n, { coxa: 0, femur: -40, tibia: tibiaForFootUnderHip(robot, l, -40) ?? 0 }])),
  });
  return robot;
}

export const ZERO_POSE = 'zero';

export function servoFor(robot, legN, joint) {
  return robot.servos.find((s) => s.leg === legN && s.joint === joint);
}

export function legName(robot, legN) {
  return robot.legs.find((l) => l.n === legN)?.name ?? `Leg ${legN}`;
}

export function legPrefix(leg) {
  return `${leg.end === 'front' ? 'f' : 'r'}${leg.side === 'left' ? 'l' : 'r'}`;
}

// Geometry of one leg in the body frame, at the calibration pose.
export function legGeometry(robot, leg) {
  const s = leg.side === 'left' ? 1 : -1;
  const e = leg.end === 'front' ? 1 : -1;
  const d = robot.leg.femurPoints[leg.end] === 'forward' ? 1 : -1;
  const mx = robot.leg.mirrorFrontRear && leg.end === 'rear' ? -1 : 1;
  const fo = robot.leg.femurOffset;
  return {
    s, d,
    hip: { x: e * robot.hips.x, y: s * robot.hips.y, z: robot.hips.z },
    femurAxis: { x: mx * fo.x, y: s * fo.y, z: fo.z },     // relative to the hip (coxa axis)
    Lf: robot.leg.femurLength,
    Lt: robot.leg.tibiaLength,
  };
}

// Forward kinematics. Returns points in the body frame, plus the leg-plane points (before coxa roll) for side views.
export function legFK(robot, leg, q) {
  const g = legGeometry(robot, leg);
  const qf = rad(q.femur);
  const qt = rad(q.femur + q.tibia);
  const F = g.femurAxis;
  const knee = { x: F.x + g.d * g.Lf * Math.cos(qf), y: F.y, z: F.z + g.Lf * Math.sin(qf) };
  const foot = { x: knee.x + g.d * g.Lt * Math.sin(qt), y: F.y, z: knee.z - g.Lt * Math.cos(qt) };
  const b = rad(g.s * q.coxa);
  const roll = (p) => ({ x: p.x, y: p.y * Math.cos(b) - p.z * Math.sin(b), z: p.y * Math.sin(b) + p.z * Math.cos(b) });
  const toBody = (p) => {
    const r = roll(p);
    return { x: g.hip.x + r.x, y: g.hip.y + r.y, z: g.hip.z + r.z };
  };
  const origin = { x: 0, y: 0, z: 0 };
  return {
    geometry: g,
    plane: { hip: origin, femurAxis: F, knee, foot },
    body: { hip: g.hip, femurAxis: toBody(F), knee: toBody(knee), foot: toBody(foot) },
  };
}

// Tibia angle that puts the foot directly under the coxa axis (x) for a given femur angle.
export function tibiaForFootUnderHip(robot, leg, femurDeg) {
  const g = legGeometry(robot, leg);
  const sinPhi = (-g.d * g.femurAxis.x - g.Lf * Math.cos(rad(femurDeg))) / g.Lt;
  if (Math.abs(sinPhi) > 1) return null;
  return Math.round((deg(Math.asin(sinPhi)) - femurDeg) * 10) / 10;
}

export function jointToServoPos(servo, q, qFemur) {
  const servoDeg = servo.dir * servo.ratio * (q + (servo.drive === 'linkage' ? qFemur : 0));
  return Math.round(CENTER + servoDeg * STEPS_PER_DEG);
}

export function servoPosToJoint(servo, pos, qFemur) {
  const servoDeg = (pos - CENTER) / STEPS_PER_DEG;
  return servoDeg / (servo.dir * servo.ratio) - (servo.drive === 'linkage' ? qFemur : 0);
}

// Servo position range that keeps a joint inside its limits, or null when it can't be
// expressed as a fixed range (a linkage-driven tibia also depends on the femur angle).
export function servoLimitRange(robot, servo) {
  if (servo.drive === 'linkage') return null;
  const lim = robot.limits[servo.joint];
  const a = jointToServoPos(servo, lim.min, 0);
  const b = jointToServoPos(servo, lim.max, 0);
  return { min: Math.max(0, Math.min(a, b)), max: Math.min(4095, Math.max(a, b)) };
}

// Joint angle a servo position would give, for limit checks of single-servo moves.
// Linkage tibias need the femur's present position (femurPos); returns null if unknown.
export function jointAngleOf(robot, servo, pos, femurPos) {
  let qFemur = 0;
  if (servo.drive === 'linkage') {
    const sf = servoFor(robot, servo.leg, 'femur');
    if (femurPos == null || !sf) return null;
    qFemur = servoPosToJoint(sf, femurPos, 0);
  }
  return servoPosToJoint(servo, pos, qFemur);
}

// Joint angles for every leg → servo targets. Returns { targets, problems }.
export function poseToTargets(robot, legsAngles) {
  const targets = [];
  const problems = [];
  for (const leg of robot.legs) {
    const q = legsAngles[leg.n];
    if (!q) continue;
    for (const j of JOINTS) {
      const servo = servoFor(robot, leg.n, j);
      if (!servo) continue;
      const lim = robot.limits[j];
      if (q[j] < lim.min || q[j] > lim.max) {
        problems.push(`${leg.name} ${j} ${q[j]}° is outside its limit ${lim.min}…${lim.max}°`);
      }
      const pos = jointToServoPos(servo, q[j], q.femur);
      if (pos < 0 || pos > 4095) problems.push(`${leg.name} ${j}: servo position ${pos} is out of range`);
      targets.push({ id: servo.id, pos, leg: leg.n, joint: j });
    }
  }
  return { targets, problems };
}

// Present servo positions (map id → pos) → joint angles per leg.
export function positionsToPose(robot, positions) {
  const legs = {};
  const missing = [];
  for (const leg of robot.legs) {
    const sf = servoFor(robot, leg.n, 'femur');
    const pf = positions[sf?.id];
    const femur = pf == null ? null : servoPosToJoint(sf, pf, 0);
    const q = {};
    for (const j of JOINTS) {
      const s = servoFor(robot, leg.n, j);
      const p = positions[s?.id];
      if (p == null || (s.drive === 'linkage' && femur == null)) {
        missing.push(s?.id ?? `${leg.n}/${j}`);
        q[j] = 0;
      } else {
        q[j] = Math.round(servoPosToJoint(s, p, femur ?? 0) * 10) / 10;
      }
    }
    legs[leg.n] = q;
  }
  return { legs, missing };
}

// Inverse kinematics in the leg plane (before coxa roll): foot point → femur and tibia angles.
// The foot point uses the same leg-plane frame as legFK().plane (origin at the coxa axis).
// Keeps the knee bent the same way as the calibration pose. Returns null if out of reach.
export function legIK(robot, leg, foot) {
  const g = legGeometry(robot, leg);
  const u = g.d * (foot.x - g.femurAxis.x);    // along the femur's pointing direction
  const w = foot.z - g.femurAxis.z;
  const c = (u * u + w * w - g.Lf * g.Lf - g.Lt * g.Lt) / (2 * g.Lf * g.Lt);
  if (Math.abs(c) > 1) return null;
  const gamma = -Math.acos(c);                   // tibia direction relative to femur, minus 90°
  const qf = Math.atan2(w, u) - Math.atan2(g.Lt * Math.sin(gamma), g.Lf + g.Lt * Math.cos(gamma));
  return { femur: deg(qf), tibia: deg(gamma) + 90 };
}

// ---------- trot gait ----------
//
// Diagonal pairs (front-left + rear-right, front-right + rear-left) step half a cycle apart.
// Each foot spends the "duty" fraction of the cycle on the ground sliding back by the step
// length (stance) and the rest in the air swinging forward (swing), measured from its position
// in the stand pose. Duty above 0.5 keeps all four feet down for part of each half cycle
// (2 × duty − 1 of the cycle), which keeps the body from rolling about the diagonal.
//
// Foot shape, after the vega trot:
//  - press: at the end of stance, while all four feet are down (the other pair has just landed),
//    the foot pushes down a little, tipping weight onto the other pair before it lifts.
//  - snap: moves the top of the lift earlier. 0 is an even cycloid arch, 1 rises fast and lands
//    gently.
//  - reach: how soon the foot moves forward. 0 lifts first, then swings forward, then lands; 1 moves
//    forward from the moment it lifts. The foot leaves and meets the ground with no vertical speed either way.
// Swing time = period × (1 − duty); keep it long enough for the servos (see trotJointSpeed).
//
// turn steers: the right feet step this much longer and the left feet this much shorter, so + turns left.
//
// bodyShift moves the body forward (+) or back (−) over the feet, by moving every foot the other
// way. Use it to put the center of gravity over the middle of the feet.

export const TROT_DEFAULTS = { stepLength: 20, stepHeight: 30, period: 1.6, duty: 0.7, press: 3, snap: 0.3, reach: 0, turn: 0, bodyShift: 0 };
export const TROT_RANGES = {
  stepLength: { min: -60, max: 60, step: 1, unit: 'mm', help: 'negative walks backward' },
  stepHeight: { min: 0, max: 50, step: 1, unit: 'mm' },
  period: { min: 0.5, max: 3, step: 0.05, unit: 's', help: 'one full cycle' },
  duty: { min: 0.5, max: 0.85, step: 0.01, unit: '', help: 'share of the cycle each foot is down' },
  press: { min: 0, max: 8, step: 0.5, unit: 'mm', help: 'push down before lifting' },
  snap: { min: 0, max: 1, step: 0.05, unit: '', help: '0 even arch, 1 fast lift' },
  reach: { min: 0, max: 1, step: 0.05, unit: '', help: '0 lift then swing, 1 swing right away' },
  turn: { min: -20, max: 20, step: 0.5, unit: 'mm', help: '+ steers left, − steers right' },
  bodyShift: { min: -40, max: 40, step: 1, unit: 'mm', help: 'body over the feet, − moves weight back' },
};

const trotPhaseOffset = (leg) => ((leg.end === 'front') === (leg.side === 'left') ? 0 : 0.5);

// Foot offset (dx forward, dz up) from the stand position at gait phase p (0..1).
export function trotFootOffset(p, stepLength, stepHeight, duty = 0.5, press = 0, snap = 0, reach = 0) {
  p = ((p % 1) + 1) % 1;
  const cyc = (t) => (1 - Math.cos(2 * Math.PI * t)) / 2;               // 0 → 1 → 0, flat at both ends
  if (p < duty) {                                                       // stance: front → back
    const pressFrom = 0.5;                                              // other pair is down from here
    const dz = p > pressFrom ? -press * cyc((p - pressFrom) / (duty - pressFrom)) : 0;
    return { dx: stepLength * (0.5 - p / duty), dz };
  }
  const u = (p - duty) / (1 - duty);                                    // swing: back → front
  const w = 1 - (1 - u) ** (1 + snap);                                  // warped time: top comes earlier
  const late = u - Math.sin(2 * Math.PI * u) / (2 * Math.PI);          // slow at both ends
  const early = Math.sin((Math.PI / 2) * u);                            // fast from the start, slow at landing
  return { dx: stepLength * ((1 - reach) * late + reach * early - 0.5), dz: stepHeight * cyc(w) };
}

// Joint angles for every leg at gait phase p, starting from a stand pose's joint angles.
// Returns { legs, problems }.
export function trotPose(robot, standLegs, p, { stepLength, stepHeight, duty, press = 0, snap = 0, reach = 0, turn = 0, bodyShift = 0 }) {
  const legs = {};
  const problems = [];
  for (const leg of robot.legs) {
    const q0 = standLegs[leg.n];
    if (!q0) continue;
    const home = legFK(robot, leg, q0).plane.foot;
    const o = trotFootOffset(p + trotPhaseOffset(leg), stepLength + (leg.side === 'right' ? turn : -turn), stepHeight, duty, press, snap, reach);
    const q = legIK(robot, leg, { x: home.x + o.dx - bodyShift, y: home.y, z: home.z + o.dz });
    if (!q) {
      problems.push(`${leg.name}: foot out of reach`);
      continue;
    }
    legs[leg.n] = { coxa: q0.coxa, femur: q.femur, tibia: q.tibia };
  }
  return { legs, problems };
}

// Check a whole cycle against reach and joint limits before running it.
export function checkTrot(robot, standLegs, params) {
  const problems = new Set();
  for (let i = 0; i < 40; i++) {
    const { legs, problems: reach } = trotPose(robot, standLegs, i / 40, params);
    reach.forEach((m) => problems.add(m));
    for (const [n, q] of Object.entries(legs)) {
      for (const j of JOINTS) {
        const lim = robot.limits[j];
        if (q[j] < lim.min || q[j] > lim.max) problems.add(`${legName(robot, Number(n))} ${j} reaches ${q[j].toFixed(1)}°, outside ${lim.min}…${lim.max}°`);
      }
    }
  }
  return [...problems];
}

// Fastest joint speed (deg/s) a trot asks for, and roughly what the servos can do (servoSpec).
export function trotJointSpeed(robot, standLegs, params) {
  const N = 400;
  let peak = 0;
  let prev = trotPose(robot, standLegs, 0, params).legs;
  for (let i = 1; i <= N; i++) {
    const cur = trotPose(robot, standLegs, i / N, params).legs;
    for (const n of Object.keys(cur)) {
      for (const j of JOINTS) if (prev[n]) peak = Math.max(peak, (Math.abs(cur[n][j] - prev[n][j]) * N) / params.period);
    }
    prev = cur;
  }
  return { peak, servoMax: deg(robot.servoSpec?.velocityRadS ?? 4.7) };
}

// ---------- mass ----------
//
// Payloads are extra masses fixed to the body (computer, battery, sensors):
//   { name, mass (kg), x, y, z (mm, body frame), enabled }
// Leg link masses sit at the middle of each link, the same as in the URDF and MJCF.

export function centerOfMass(robot, legsAngles) {
  const parts = [];
  const bo = { x: 0, y: 0, z: 0, ...robot.body.offset };
  parts.push([robot.body.mass, bo]);
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 });
  for (const leg of robot.legs) {
    const b = legFK(robot, leg, legsAngles[leg.n] || { coxa: 0, femur: 0, tibia: 0 }).body;
    const m = robot.leg.mass;
    parts.push([m.coxa, mid(b.hip, b.femurAxis)], [m.femur, mid(b.femurAxis, b.knee)], [m.tibia, mid(b.knee, b.foot)]);
  }
  for (const p of robot.payloads ?? []) if (p.enabled !== false) parts.push([p.mass, p]);
  const mass = parts.reduce((a, [w]) => a + w, 0);
  const avg = (k) => parts.reduce((a, [w, p]) => a + w * p[k], 0) / (mass || 1);
  return { mass, x: avg('x'), y: avg('y'), z: avg('z') };
}

// Middle of the four feet on the ground (body frame, mm).
export function feetCenter(robot, legsAngles) {
  const feet = robot.legs.map((leg) => legFK(robot, leg, legsAngles[leg.n] || { coxa: 0, femur: 0, tibia: 0 }).body.foot);
  return { x: feet.reduce((a, f) => a + f.x, 0) / feet.length, y: feet.reduce((a, f) => a + f.y, 0) / feet.length };
}
