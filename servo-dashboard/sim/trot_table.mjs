// Prints the trot as joint-angle tables for sim/trot.py, from the same gait code the dashboard
// runs, so the sim walks exactly what the robot walks.
//
//   node sim/trot_table.mjs [gait.json]
//
// Uses data/gait.json (the dashboard's last Gait settings) unless another file is given.
// Output: { joints, pose, params, period, velocityRadS, amps, tables } where tables[a][i] is
// the 12 joint angles (radians, MJCF joint order) at phase i/N with the step scaled by amps[a],
// matching the dashboard's ease-in and ease-out.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { trotPose, JOINTS, TROT_DEFAULTS } from '../public/kinematics.js';
import { mjcfJointNames } from '../lib/mjcf.js';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const robot = JSON.parse(fs.readFileSync(path.join(ROOT, 'robot/robot.json'), 'utf8'));
const gaitFile = process.argv[2] || path.join(ROOT, 'data/gait.json');
const saved = fs.existsSync(gaitFile) ? JSON.parse(fs.readFileSync(gaitFile, 'utf8')) : {};
const poseName = saved.pose || 'stand';
const params = { ...TROT_DEFAULTS, ...saved.params };
const pose = robot.poses.find((p) => p.name === poseName);
if (!pose) {
  console.error(`Pose "${poseName}" not found in robot.json`);
  process.exit(1);
}

const N = 200;
const amps = Array.from({ length: 11 }, (_, i) => i / 10);
const rad = (d) => (d * Math.PI) / 180;
const tables = amps.map((a) =>
  Array.from({ length: N }, (_, i) => {
    // scaled the way server.js scales them during the ease-in/out
    const { legs, problems } = trotPose(robot, pose.legs, i / N, {
      ...params,
      stepLength: params.stepLength * a,
      stepHeight: params.stepHeight * a,
      press: params.press * a,
      turn: params.turn * a,
      bodyShift: params.bodyShift * a,
    });
    if (problems.length) throw new Error(problems.join('; '));
    return robot.legs.flatMap((leg) => JOINTS.map((j) => +rad(legs[leg.n][j]).toFixed(6)));
  }),
);

process.stdout.write(JSON.stringify({
  joints: mjcfJointNames(robot),
  pose: poseName,
  params,
  period: params.period,
  velocityRadS: robot.servoSpec.velocityRadS,
  amps,
  tables,
}));
