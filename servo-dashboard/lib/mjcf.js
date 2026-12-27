// robot.json → MuJoCo MJCF. Same joints, angles and masses as the URDF, plus what a walking
// sim needs: a free-floating base, a floor, a position servo per joint, payload masses, and a
// keyframe per pose (named after the pose) with the robot standing on the floor.
//
// Servo model: position actuator, kp chosen so the servo reaches its stall torque at
// SERVO_FULL_TORQUE_DEG of error. MuJoCo doesn't limit actuator speed; sim/trot.py rate-limits
// the targets to servoSpec.velocityRadS instead.

import { legGeometry, legPrefix, legFK, JOINTS } from '../public/kinematics.js';

const SERVO_FULL_TORQUE_DEG = 8;
const LINK_RADIUS = 8;              // mm, capsule radius for the leg links
const FOOT_FRICTION = 1.0;

const m = (mm) => +(mm / 1000).toFixed(5);
const rad = (d) => (d * Math.PI) / 180;
const v = (...a) => a.map((x) => +(+x).toFixed(5)).join(' ');
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');

// Box inertia (kg·m²) for a mass spread over a box of the given size (m).
function boxInertia(mass, [x, y, z]) {
  const k = mass / 12;
  return [k * (y * y + z * z), k * (x * x + z * z), k * (x * x + y * y)].map((i) => Math.max(1e-8, i).toExponential(4)).join(' ');
}

// A link from the joint origin to `end` (mm): a capsule, with its mass at the middle.
function linkXml(mass, end, indent) {
  const len = Math.hypot(end.x, end.y, end.z);
  const c = [m(end.x / 2), m(end.y / 2), m(end.z / 2)];
  const box = [Math.abs(m(end.x)), Math.abs(m(end.y)), Math.abs(m(end.z))].map((s) => Math.max(s, m(2 * LINK_RADIUS)));
  const geom = len < 1
    ? `<geom type="sphere" size="${m(LINK_RADIUS)}" material="link"/>`
    : `<geom type="capsule" fromto="0 0 0 ${v(m(end.x), m(end.y), m(end.z))}" size="${m(LINK_RADIUS)}" material="link"/>`;
  return `${indent}<inertial pos="${v(...c)}" mass="${mass}" diaginertia="${boxInertia(mass, box)}"/>
${indent}${geom}`;
}

// Joint order in qpos/ctrl: legs in robot.legs order, coxa, femur, tibia.
export function mjcfJointNames(robot) {
  return robot.legs.flatMap((leg) => JOINTS.map((j) => `${legPrefix(leg)}_${j}_joint`));
}

export function toMjcf(robot) {
  const L = robot.leg;
  const lim = robot.limits;
  const effort = robot.servoSpec.effortNm;
  const kp = +(effort / rad(SERVO_FULL_TORQUE_DEG)).toFixed(3);
  const range = (j) => `${v(rad(lim[j].min), rad(lim[j].max))}`;
  const bo = { x: 0, y: 0, z: 0, ...robot.body.offset };
  const bodySize = [m(robot.body.length), m(robot.body.width), m(robot.body.height)];

  const legsXml = robot.legs.map((leg) => {
    const g = legGeometry(robot, leg);
    const p = legPrefix(leg);
    const F = g.femurAxis;
    const i = '      ';
    return `${i}<!-- ${esc(leg.name)} -->
${i}<body name="${p}_coxa" pos="${v(m(g.hip.x), m(g.hip.y), m(g.hip.z))}">
${i}  <joint name="${p}_coxa_joint" axis="${v(g.s, 0, 0)}" range="${range('coxa')}"/>
${linkXml(L.mass.coxa, F, `${i}  `)}
${i}  <body name="${p}_femur" pos="${v(m(F.x), m(F.y), m(F.z))}">
${i}    <joint name="${p}_femur_joint" axis="${v(0, -g.d, 0)}" range="${range('femur')}"/>
${linkXml(L.mass.femur, { x: g.d * g.Lf, y: 0, z: 0 }, `${i}    `)}
${i}    <body name="${p}_tibia" pos="${v(m(g.d * g.Lf), 0, 0)}">
${i}      <joint name="${p}_tibia_joint" axis="${v(0, -g.d, 0)}" range="${range('tibia')}"/>
${linkXml(L.mass.tibia, { x: 0, y: 0, z: -g.Lt }, `${i}      `)}
${i}      <geom name="${p}_foot" type="sphere" pos="${v(0, 0, -m(g.Lt))}" size="${m(L.footRadius)}" friction="${FOOT_FRICTION} 0.02 0.001" material="foot"/>
${i}      <site name="${p}_foot" pos="${v(0, 0, -m(g.Lt))}" size="0.004"/>
${i}    </body>
${i}  </body>
${i}</body>`;
  }).join('\n');

  const payloadsXml = (robot.payloads ?? []).filter((p) => p.enabled !== false && p.mass > 0).map((p) => {
    const size = [0.06, 0.06, 0.02];   // inertia spread; payloads are drawn as small boxes
    return `      <body name="payload_${esc(p.name).replace(/\s+/g, '_')}" pos="${v(m(p.x), m(p.y), m(p.z))}">
        <inertial pos="0 0 0" mass="${p.mass}" diaginertia="${boxInertia(p.mass, size)}"/>
        <geom class="visual" type="box" size="${v(...size.map((s) => s / 2))}" material="payload"/>
      </body>`;
  }).join('\n');

  const joints = mjcfJointNames(robot);
  const actuators = joints.map((j) => `    <position name="${j.replace(/_joint$/, '')}" joint="${j}" kp="${kp}" forcerange="${v(-effort, effort)}" inheritrange="1"/>`).join('\n');

  // one keyframe per pose, feet resting on the floor
  const keys = robot.poses.map((pose) => {
    const q = robot.legs.flatMap((leg) => JOINTS.map((j) => rad(pose.legs[leg.n]?.[j] ?? 0)));
    const lowest = Math.min(...robot.legs.map((leg) => legFK(robot, leg, pose.legs[leg.n] ?? { coxa: 0, femur: 0, tibia: 0 }).body.foot.z));
    const z = m(-lowest + L.footRadius + 1);
    return `    <key name="${esc(pose.name)}" qpos="0 0 ${z} 1 0 0 0 ${v(...q)}" ctrl="${v(...q)}"/>`;
  }).join('\n');

  return `<!-- Generated from robot.json by servo-dashboard. Edit robot.json, not this file. -->
<!-- Joint angles match robot.json (radians here). Keyframes are the poses. Run: sim/trot.py -->
<mujoco model="${esc(robot.name)}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>

  <default>
    <joint damping="0.08" armature="0.005" frictionloss="0.02"/>
    <!-- robot geoms touch the floor but not each other -->
    <geom contype="2" conaffinity="1" condim="3" friction="0.8 0.02 0.001"/>
    <default class="visual"><geom contype="0" conaffinity="0" group="1"/></default>
  </default>

  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/></visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.16 0.17 0.18" rgb2="0.22 0.23 0.24" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
    <material name="body" rgba="0.2 0.22 0.24 1"/>
    <material name="link" rgba="1 0.69 0.13 1"/>
    <material name="foot" rgba="0.1 0.1 0.1 1"/>
    <material name="payload" rgba="0.48 0.65 0.79 0.9"/>
  </asset>

  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="2"/>
    <body name="base_link" pos="0 0 0.3">
      <freejoint name="root"/>
      <inertial pos="${v(m(bo.x), m(bo.y), m(bo.z))}" mass="${robot.body.mass}" diaginertia="${boxInertia(robot.body.mass, bodySize)}"/>
      <geom name="body" type="box" pos="${v(m(bo.x), m(bo.y), m(bo.z))}" size="${v(...bodySize.map((s) => s / 2))}" material="body"/>
      <site name="imu" pos="0 0 0" size="0.005"/>
${payloadsXml ? payloadsXml + '\n' : ''}${legsXml}
    </body>
  </worldbody>

  <actuator>
${actuators}
  </actuator>

  <keyframe>
${keys}
  </keyframe>
</mujoco>
`;
}
