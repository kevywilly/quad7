// robot.json → URDF. Joint axes are chosen so URDF joint angles equal the robot.json angles
// (coxa + = outward, femur + = knee up, tibia + = knee opens), all zero at the calibration pose.

import { legGeometry, legPrefix } from '../public/kinematics.js';

const m = (mm) => +(mm / 1000).toFixed(5);
const r = (d) => +((d * Math.PI) / 180).toFixed(5);
const v = (...a) => a.map((x) => +(+x).toFixed(5)).join(' ');

function boxInertia(mass, x, y, z) {
  const k = mass / 12;
  return `<inertial><mass value="${mass}"/><inertia ixx="${(k * (y * y + z * z)).toExponential(4)}" ixy="0" ixz="0" iyy="${(k * (x * x + z * z)).toExponential(4)}" iyz="0" izz="${(k * (x * x + y * y)).toExponential(4)}"/></inertial>`;
}

function boxLink(name, mass, size, center, color) {
  const [sx, sy, sz] = size.map((s) => Math.max(0.005, Math.abs(s)));
  const geo = `<geometry><box size="${v(sx, sy, sz)}"/></geometry>`;
  const origin = `<origin xyz="${v(...center)}" rpy="0 0 0"/>`;
  return `  <link name="${name}">
    <visual>${origin}${geo}<material name="${color}"/></visual>
    <collision>${origin}${geo}</collision>
    ${boxInertia(mass, sx, sy, sz).replace('<inertial>', `<inertial>${origin}`)}
  </link>`;
}

export function toUrdf(robot) {
  const L = robot.leg;
  const lim = robot.limits;
  const spec = robot.servoSpec;
  const t = m(20);   // link thickness for visuals
  const out = [];
  out.push(`<?xml version="1.0"?>
<!-- Generated from robot.json by servo-dashboard. Edit robot.json, not this file. -->
<robot name="${robot.name}">
  <material name="body"><color rgba="0.2 0.22 0.24 1"/></material>
  <material name="link"><color rgba="1 0.69 0.13 1"/></material>
  <material name="foot"><color rgba="0.1 0.1 0.1 1"/></material>
${boxLink('base_link', robot.body.mass, [m(robot.body.length), m(robot.body.width), m(robot.body.height)], ['x', 'y', 'z'].map((k) => m(robot.body.offset?.[k] || 0)), 'body')}`);

  for (const leg of robot.legs) {
    const g = legGeometry(robot, leg);
    const p = legPrefix(leg);
    const F = g.femurAxis;
    const joint = (name, parent, child, xyz, axis, l) => `  <joint name="${name}" type="revolute">
    <parent link="${parent}"/><child link="${child}"/>
    <origin xyz="${v(...xyz)}" rpy="0 0 0"/>
    <axis xyz="${v(...axis)}"/>
    <limit lower="${r(l.min)}" upper="${r(l.max)}" effort="${spec.effortNm}" velocity="${spec.velocityRadS}"/>
  </joint>`;

    out.push(`
  <!-- ${leg.name} -->`);
    out.push(boxLink(`${p}_coxa`, L.mass.coxa, [m(F.x) || t, m(F.y) || t, m(F.z) || t], [m(F.x / 2), m(F.y / 2), m(F.z / 2)], 'link'));
    out.push(joint(`${p}_coxa_joint`, 'base_link', `${p}_coxa`, [m(g.hip.x), m(g.hip.y), m(g.hip.z)], [g.s, 0, 0], lim.coxa));
    out.push(boxLink(`${p}_femur`, L.mass.femur, [m(g.Lf), t, t], [m((g.d * g.Lf) / 2), 0, 0], 'link'));
    out.push(joint(`${p}_femur_joint`, `${p}_coxa`, `${p}_femur`, [m(F.x), m(F.y), m(F.z)], [0, -g.d, 0], lim.femur));
    out.push(boxLink(`${p}_tibia`, L.mass.tibia, [t, t, m(g.Lt)], [0, 0, -m(g.Lt) / 2], 'link'));
    out.push(joint(`${p}_tibia_joint`, `${p}_femur`, `${p}_tibia`, [m(g.d * g.Lf), 0, 0], [0, -g.d, 0], lim.tibia));
    out.push(`  <link name="${p}_foot">
    <visual><geometry><sphere radius="${m(L.footRadius)}"/></geometry><material name="foot"/></visual>
    <collision><geometry><sphere radius="${m(L.footRadius)}"/></geometry></collision>
    <inertial><mass value="0.005"/><inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="1e-7"/></inertial>
  </link>
  <joint name="${p}_foot_joint" type="fixed">
    <parent link="${p}_tibia"/><child link="${p}_foot"/>
    <origin xyz="${v(0, 0, -m(g.Lt))}" rpy="0 0 0"/>
  </joint>`);
  }
  out.push('</robot>\n');
  return out.join('\n');
}
