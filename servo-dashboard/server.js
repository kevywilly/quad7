// Servo dashboard server: owns the serial port, polls servos, serves the UI,
// and runs commands sent from the browser over a WebSocket.

import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { exec } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { WebSocketServer } from 'ws';
import { SerialPort } from 'serialport';
import { Bus } from './lib/bus.js';
import { STS, CENTER, clampPos, decodeErrors } from './lib/sts.js';
import { toUrdf } from './lib/urdf.js';
import { toMjcf } from './lib/mjcf.js';
import { defaultRobot, poseToTargets, positionsToPose, JOINTS, servoLimitRange, jointAngleOf, servoFor, trotPose, checkTrot, trotJointSpeed, legFK, legName, TROT_DEFAULTS, TROT_RANGES } from './public/kinematics.js';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC = path.join(ROOT, 'public');
const DATA = path.join(ROOT, 'data');
const HISTORY_FILE = path.join(DATA, 'calibration-history.json');
const ROBOT_DIR = path.join(ROOT, 'robot');
const ROBOT_FILE = path.join(ROBOT_DIR, 'robot.json');
const URDF_FILE = path.join(ROBOT_DIR, 'robot.urdf');
const MJCF_FILE = path.join(ROBOT_DIR, 'robot.xml');
const GAIT_FILE = path.join(DATA, 'gait.json');

const config = JSON.parse(await fs.readFile(path.join(ROOT, 'config.json'), 'utf8'));
await fs.mkdir(DATA, { recursive: true });

await fs.mkdir(ROBOT_DIR, { recursive: true });

// ---------- robot model ----------

function validateRobot(r) {
  const num = (v, what) => {
    if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`${what} must be a number`);
  };
  if (!Array.isArray(r.legs) || r.legs.length !== 4) throw new Error('Robot needs 4 legs');
  for (const k of ['length', 'width', 'height', 'mass']) num(r.body[k], `body.${k}`);
  r.body.offset = { x: 0, y: 0, z: 0, ...r.body.offset };
  for (const k of ['x', 'y', 'z']) num(r.body.offset[k], `body.offset.${k}`);
  for (const k of ['x', 'y', 'z']) num(r.hips[k], `hips.${k}`), num(r.leg.femurOffset[k], `femurOffset.${k}`);
  for (const k of ['femurLength', 'tibiaLength', 'footRadius']) num(r.leg[k], k);
  if (r.leg.femurLength <= 0 || r.leg.tibiaLength <= 0) throw new Error('Link lengths must be > 0');
  for (const j of JOINTS) {
    num(r.limits[j].min, `${j} min`), num(r.limits[j].max, `${j} max`);
    if (r.limits[j].min >= r.limits[j].max) throw new Error(`${j} limit min must be below max`);
  }
  const ids = new Set();
  for (const s of r.servos) {
    if (!Number.isInteger(s.id) || s.id < 1 || s.id > 253) throw new Error(`Servo ID ${s.id} must be 1-253`);
    if (ids.has(s.id)) throw new Error(`Servo ID ${s.id} is used twice`);
    ids.add(s.id);
    if (s.dir !== 1 && s.dir !== -1) throw new Error(`Servo ${s.id} direction must be +1 or -1`);
    num(s.ratio, `Servo ${s.id} ratio`);
    if (!s.ratio) throw new Error(`Servo ${s.id} ratio cannot be 0`);
    if (!['direct', 'linkage'].includes(s.drive)) throw new Error(`Servo ${s.id} drive must be direct or linkage`);
  }
  r.payloads ??= [];
  if (!Array.isArray(r.payloads)) throw new Error('payloads must be a list');
  for (const p of r.payloads) {
    if (!p.name || typeof p.name !== 'string') throw new Error('Every payload needs a name');
    for (const k of ['mass', 'x', 'y', 'z']) num(p[k], `Payload "${p.name}" ${k}`);
    if (p.mass < 0) throw new Error(`Payload "${p.name}" mass can't be negative`);
    p.enabled = p.enabled !== false;
  }
  const names = new Set();
  for (const p of r.poses) {
    if (!p.name || names.has(p.name)) throw new Error(`Pose names must be unique and not empty`);
    names.add(p.name);
    for (const q of Object.values(p.legs)) for (const j of JOINTS) num(q[j], `Pose "${p.name}" ${j}`);
  }
  return r;
}

async function loadRobot() {
  try {
    return validateRobot(JSON.parse(await fs.readFile(ROBOT_FILE, 'utf8')));
  } catch (e) {
    if (e.code !== 'ENOENT') console.error(`robot.json: ${e.message}. Using defaults (file not overwritten).`);
    const r = defaultRobot();
    if (e.code === 'ENOENT') await saveRobotFiles(r);
    return r;
  }
}

async function saveRobotFiles(r) {
  await writeJson(ROBOT_FILE, r);
  await fs.writeFile(URDF_FILE, toUrdf(r));
  await fs.writeFile(MJCF_FILE, toMjcf(r));
}

let robot = await loadRobot();
await fs.writeFile(MJCF_FILE, toMjcf(robot));   // generated: keep it in step with robot.json
let robotIds = robot.servos.map((s) => s.id);
const bus = new Bus({ timeoutMs: config.replyTimeoutMs });
const sts = new STS(bus);
const servos = new Map();   // id -> { id, online, misses, info, t (telemetry) }
let pollPaused = 0;
let pollCycle = 0;

// ---------- persistence ----------

async function readJson(file, fallback) {
  try {
    return JSON.parse(await fs.readFile(file, 'utf8'));
  } catch {
    return fallback;
  }
}
function writeJson(file, value) {
  return fs.writeFile(file, JSON.stringify(value, null, 2));
}

// ---------- broadcast / logging ----------

const clients = new Set();
const recentLog = [];
function send(ws, msg) {
  if (ws.readyState === 1) ws.send(JSON.stringify(msg));
}
function broadcast(msg) {
  for (const ws of clients) send(ws, msg);
}
function log(msg, level = 'info') {
  const line = { t: 'log', level, msg, time: Date.now() };
  console.log(`[${level}] ${msg}`);
  recentLog.push(line);
  if (recentLog.length > 100) recentLog.shift();
  broadcast(line);
}

function snapshot() {
  return {
    t: 'telemetry',
    connected: bus.isOpen,
    port: bus.path,
    baud: bus.baudRate,
    servos: [...servos.values()].map((s) => ({
      id: s.id,
      online: s.online,
      info: s.info,
      ...s.t,
      errors: s.t ? decodeErrors(s.t.status) : [],
    })),
  };
}

// ---------- polling ----------

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function refreshInfo(id) {
  const s = servos.get(id);
  if (!s) return null;
  s.info = await sts.info(id);
  return s.info;
}

async function pollOnce() {
  pollCycle++;
  for (const s of servos.values()) {
    if (pollPaused || !bus.isOpen) return;
    if (!s.online && pollCycle % 10 !== 0) continue;   // retry offline servos occasionally
    try {
      s.t = await sts.telemetry(s.id);
      if (!s.online) log(`Servo ${s.id} back online`);
      s.online = true;
      s.misses = 0;
      if (!s.info) await refreshInfo(s.id).catch(() => {});
    } catch {
      s.misses = (s.misses || 0) + 1;
      if (s.online && s.misses >= 3) {
        s.online = false;
        log(`Servo ${s.id} not responding`, 'warn');
      }
    }
  }
}

async function pollLoop() {
  for (;;) {
    const started = Date.now();
    if (bus.isOpen && !pollPaused) await pollOnce();
    broadcast(snapshot());
    await sleep(Math.max(20, config.pollIntervalMs - (Date.now() - started)));
  }
}

async function paused(fn) {
  pollPaused++;
  try {
    return await fn();
  } finally {
    pollPaused--;
  }
}

// ---------- operations ----------

async function scan(maxId = config.scanMaxId, timeout = 20) {
  return paused(async () => {
    const found = [];
    for (let id = 0; id <= maxId; id++) {
      try {
        await sts.ping(id, { timeout });
        found.push(id);
      } catch {}
    }
    return found;
  });
}

async function scanAndTrack(maxId) {
  const found = await scan(maxId);
  for (const [id, s] of servos) if (!found.includes(id)) s.online = false;
  for (const id of found) {
    const s = servos.get(id) || { id, misses: 0 };
    s.online = true;
    s.misses = 0;
    servos.set(id, s);
    await refreshInfo(id).catch(() => {});
  }
  // keep offline entries only for robot IDs, so the grid shows what's missing
  for (const [id, s] of servos) if (!s.online && !robotIds.includes(id)) servos.delete(id);
  log(found.length ? `Scan found: ${found.join(', ')}` : 'Scan found no servos', found.length ? 'info' : 'warn');
  return found;
}

async function recordCalibration(records) {
  for (const rec of records) {
    const s = robot.servos.find((x) => x.id === rec.id);
    if (s) s.calibration = { offset: rec.offset, previousOffset: rec.previousOffset, time: new Date(rec.time).toISOString(), ...(rec.undo ? { undone: true } : {}) };
  }
  await saveRobotFiles(robot);
  broadcast({ t: 'robot', robot });
}

// Which servo should "New servo" set up?
//  - only one servo on the bus: that one, whatever its ID
//  - several: the first (lowest) one whose ID isn't a planned robot ID; assigned servos can stay connected
function pickPrepTarget(found, newId) {
  if (!found.length) throw new Error('No servos found on the bus. Check power and the cable.');
  if (found.length === 1) return found[0];
  const unassigned = found.filter((id) => !robotIds.includes(id));
  if (!unassigned.length) {
    throw new Error(`All ${found.length} servos on the bus already have planned IDs (${found.join(', ')}). Connect the new servo; if it shares an ID with one of these, unplug the others.`);
  }
  const target = unassigned[0];
  if (found.includes(newId) && newId !== target) {
    throw new Error(`ID ${newId} is already used by a servo on the bus. Pick another ID or unplug that servo.`);
  }
  const assigned = found.filter((id) => robotIds.includes(id));
  log(`Prep: ${assigned.length} assigned servo(s) ignored (${assigned.join(', ')}); setting up servo ${target}${unassigned.length > 1 ? ` (also unassigned: ${unassigned.slice(1).join(', ')})` : ''}`);
  return target;
}

function requireOnline(id) {
  const s = servos.get(id);
  if (!s || !s.online) throw new Error(`Servo ${id} is not online`);
  return s;
}

async function holdAll() {
  if (gait.state !== 'stopped') gait.abort = true;
  const held = [];
  for (const s of servos.values()) {
    if (!s.online || !s.t?.torque) continue;
    try {
      await sts.hold(s.id, config.defaultSpeed, config.defaultAcc, { urgent: true });
      held.push(s.id);
    } catch {}
  }
  log(`Hold all: ${held.length ? held.join(', ') : 'no powered servos'}`, 'warn');
  return held;
}

// Joint angles → servo moves. Speeds are scaled so every joint arrives at the same time.
async function moveJoints({ legs, robot: r = robot, speed = config.defaultSpeed, acc = config.defaultAcc, quiet = false }) {
  const { targets, problems } = poseToTargets(r, legs);
  if (problems.length) throw new Error(problems.join('; '));
  const ready = [];
  const skipped = [];
  for (const t of targets) {
    const s = servos.get(t.id);
    if (!s?.online || !s.t) skipped.push(t.id);
    else if (s.info && s.info.mode !== 0) throw new Error(`Servo ${t.id} is not in position mode`);
    else ready.push({ ...t, dist: Math.abs(t.pos - s.t.pos) });
  }
  if (!ready.length) throw new Error('None of the pose servos are online');
  const maxDist = Math.max(1, ...ready.map((t) => t.dist));
  for (const t of ready) t.speed = Math.max(40, Math.round((speed * t.dist) / maxDist));
  await sts.syncPos(ready, acc);
  for (const t of ready) if (!servos.get(t.id).t.torque) await sts.setTorque(t.id, true);
  if (!quiet) log(`Moved ${ready.length} servo(s)${skipped.length ? ` (offline, skipped: ${skipped.join(', ')})` : ''}`);
  return { moved: ready.map((t) => t.id), skipped };
}

// ---------- trot gait ----------
//
// Starts from the chosen pose ("stand" by default), ramps the step up over one cycle, streams
// joint targets at GAIT_HZ, and on stop ramps the step back down and settles in that pose.

const GAIT_HZ = 50;
const GAIT_SPEED = 4000;                       // servo speed cap while trotting: as fast as it can go
const TRACK_LOG_MS = 3000;
const gait = { state: 'stopped', pose: 'stand', params: { ...TROT_DEFAULTS }, stopRequested: false, abort: false };
{
  const saved = await readJson(GAIT_FILE, null);
  if (saved?.pose) gait.pose = saved.pose;
  if (saved?.params) gait.params = { ...TROT_DEFAULTS, ...saved.params };
}

function gaitStatus() {
  return { t: 'gait', state: gait.state, pose: gait.pose, params: gait.params };
}
// The last gait settings, kept for the next start and for the MuJoCo sim (sim/trot.py).
function saveGaitSettings() {
  writeJson(GAIT_FILE, { pose: gait.pose, params: gait.params }).catch((e) => log(`gait.json: ${e.message}`, 'warn'));
}

function setGaitState(state) {
  gait.state = state;
  broadcast(gaitStatus());
}
function assertGaitIdle() {
  if (gait.state !== 'stopped') throw new Error('The trot is running. Stop it first.');
}

function cleanGaitParams(p) {
  const out = { ...gait.params };
  for (const [k, r] of Object.entries(TROT_RANGES)) {
    if (p[k] == null) continue;
    const v = Number(p[k]);
    if (!Number.isFinite(v)) throw new Error(`${k} must be a number`);
    out[k] = Math.max(r.min, Math.min(r.max, v));
  }
  return out;
}

function standLegs(name = gait.pose) {
  const pose = robot.poses.find((p) => p.name === name);
  if (!pose) throw new Error(`Pose "${name}" not found (Robot › Poses)`);
  return pose.legs;
}

// Wait until every servo in ids reports it has stopped moving (or the timeout runs out).
async function settle(ids, timeoutMs) {
  const end = Date.now() + timeoutMs;
  await sleep(150);
  while (Date.now() < end) {
    if (gait.abort || (gait.stopRequested && gait.state === 'starting')) return;
    if (ids.every((id) => !servos.get(id)?.t?.moving)) return;
    await sleep(50);
  }
}

async function runGait() {
  const stand = standLegs();
  const dt = 1000 / GAIT_HZ;
  let phase = 0;
  let amp = 0;                                 // 0..1, scales step length and height
  let last = performance.now();
  const homeZ = Object.fromEntries(robot.legs.map((l) => [l.n, legFK(robot, l, stand[l.n]).plane.foot.z]));
  let track = null;                            // per-cycle peak lift: commanded vs measured
  let lastTrackLog = 0;
  for (;;) {
    if (gait.abort) return;
    if (!bus.isOpen) throw new Error('Serial port closed');
    const now = performance.now();
    const elapsed = (now - last) / 1000;
    last = now;
    const { period } = gait.params;
    const wrapped = phase + elapsed / period >= 1;
    phase = (phase + elapsed / period) % 1;
    if (wrapped) {
      if (track && amp === 1 && now - lastTrackLog > TRACK_LOG_MS) {
        lastTrackLog = now;
        log(`Trot lift (commanded → measured from servo positions): ${robot.legs
          .map((l) => `${legName(robot, l.n)} ${track.cmd[l.n].toFixed(0)} → ${track.meas[l.n].toFixed(0)} mm`)
          .join(', ')}`);
      }
      track = { cmd: {}, meas: {} };
      for (const l of robot.legs) track.cmd[l.n] = track.meas[l.n] = 0;
    }
    // ramp in/out over one cycle
    amp = gait.stopRequested ? Math.max(0, amp - elapsed / period) : Math.min(1, amp + elapsed / period);
    if (gait.stopRequested && amp === 0) return;

    const { legs, problems } = trotPose(robot, stand, phase, {
      stepLength: gait.params.stepLength * amp,
      stepHeight: gait.params.stepHeight * amp,
      duty: gait.params.duty,
      press: gait.params.press * amp,
      snap: gait.params.snap,
      reach: gait.params.reach,
      turn: gait.params.turn * amp,
      bodyShift: gait.params.bodyShift * amp,
    });
    const { targets, problems: limits } = poseToTargets(robot, legs);
    if (problems.length || limits.length) throw new Error([...problems, ...limits].join('; '));
    const ready = targets.filter((t) => servos.get(t.id)?.online);
    if (ready.length < targets.length) {
      const off = targets.filter((t) => !servos.get(t.id)?.online).map((t) => t.id);
      throw new Error(`Servo(s) offline: ${off.join(', ')}`);
    }
    for (const t of ready) t.speed = GAIT_SPEED;
    if (track) {
      const positions = Object.fromEntries([...servos.values()].filter((x) => x.t).map((x) => [x.id, x.t.pos]));
      const live = positionsToPose(robot, positions).legs;
      for (const l of robot.legs) {
        const lift = (q) => legFK(robot, l, q).plane.foot.z - homeZ[l.n];
        track.cmd[l.n] = Math.max(track.cmd[l.n], lift(legs[l.n]));
        track.meas[l.n] = Math.max(track.meas[l.n], lift(live[l.n]));
      }
    }
    if (gait.abort) return;
    await sts.syncPos(ready, 0, { urgent: true });
    await sleep(Math.max(1, dt - (performance.now() - now)));
  }
}

async function startGait(params, pose = gait.pose) {
  if (gait.state !== 'stopped') throw new Error('The trot is already running');
  if (!bus.isOpen) throw new Error('Not connected');
  const stand = standLegs(pose);
  gait.pose = pose;
  gait.params = cleanGaitParams(params || {});
  saveGaitSettings();
  const problems = checkTrot(robot, stand, gait.params);
  if (problems.length) throw new Error(`Trot can't run with these settings: ${problems.slice(0, 3).join('; ')}`);
  gait.stopRequested = false;
  gait.abort = false;
  setGaitState('starting');
  log(`Trot: moving to "${gait.pose}" pose`);
  (async () => {
    try {
      const { moved } = await moveJoints({ legs: stand, speed: config.defaultSpeed, quiet: true });
      if (moved.length < robot.servos.length) throw new Error('Not every leg servo is online');
      await settle(moved, 4000);
      if (!gait.stopRequested && !gait.abort) {
        setGaitState('running');
        log(`Trot: step ${gait.params.stepLength} mm, height ${gait.params.stepHeight} mm, ${gait.params.period} s cycle, ground time ${gait.params.duty}, press ${gait.params.press} mm, snap ${gait.params.snap}, reach ${gait.params.reach}, turn ${gait.params.turn} mm, body shift ${gait.params.bodyShift} mm`);
        const sp = trotJointSpeed(robot, stand, gait.params);
        if (sp.peak > sp.servoMax * 0.75) log(`Trot needs joints up to ${sp.peak.toFixed(0)}°/s; the servos manage about ${sp.servoMax.toFixed(0)}°/s unloaded, so the feet won't reach full height. Use a longer cycle or lower ground time.`, 'warn');
        await runGait();
      }
      if (gait.abort) {
        log('Trot aborted', 'warn');
      } else {
        // finish exactly in the stand pose
        await moveJoints({ legs: stand, speed: config.defaultSpeed, quiet: true });
        log(`Trot stopped in "${gait.pose}" pose`);
      }
    } catch (e) {
      log(`Trot stopped: ${e.message}`, 'error');
      if (bus.isOpen && !gait.abort) await holdAll().catch(() => {});
    } finally {
      gait.stopRequested = false;
      gait.abort = false;
      setGaitState('stopped');
    }
  })();
  return gaitStatus();
}

function stopGait() {
  if (gait.state === 'stopped') return gaitStatus();
  gait.stopRequested = true;
  setGaitState('stopping');
  return gaitStatus();
}

const handlers = {
  async listPorts() {
    const ports = await SerialPort.list();
    return ports
      .map((p) => ({
        path: process.platform === 'darwin' ? p.path.replace('/dev/tty.', '/dev/cu.') : p.path,
        label: p.manufacturer || p.friendlyName || '',
      }))
      .filter((p) => !/Bluetooth|debug-console/i.test(p.path));
  },

  async connect({ path: portPath = config.serialPort, baud = config.baudRate }) {
    if (bus.isOpen) await bus.close();
    await bus.open(portPath, Number(baud));
    log(`Connected to ${portPath} at ${baud}`);
    const found = await scanAndTrack(config.scanMaxId);
    return { port: portPath, baud, found };
  },

  async disconnect() {
    if (gait.state !== 'stopped') gait.abort = true;
    await bus.close();
    for (const s of servos.values()) s.online = false;
    log('Disconnected');
    return true;
  },

  scan({ maxId }) {
    return scanAndTrack(Math.min(253, Number(maxId) || config.scanMaxId));
  },

  async info({ id }) {
    requireOnline(id);
    return refreshInfo(id);
  },

  async move({ id, pos, speed = config.defaultSpeed, acc = config.defaultAcc, ignoreLimits = false }) {
    assertGaitIdle();
    const s = requireOnline(id);
    if (s.info && s.info.mode !== 0) throw new Error(`Servo ${id} is in mode ${s.info.mode}, not position mode`);
    const target = clampPos(pos);
    // robot joints: refuse moves outside the joint limits in robot.json
    const rs = robot.servos.find((x) => x.id === id);
    if (rs && !ignoreLimits) {
      const femurPos = servos.get(servoFor(robot, rs.leg, 'femur')?.id)?.t?.pos;
      const q = jointAngleOf(robot, rs, target, femurPos);
      const lim = robot.limits[rs.joint];
      if (q == null) throw new Error(`Servo ${id}: femur servo is offline, can't check the ${rs.joint} limit`);
      if (q < lim.min - 0.05 || q > lim.max + 0.05) {
        throw new Error(`${rs.joint} ${q.toFixed(1)}° is outside its limit ${lim.min}…${lim.max}° (Robot › Joints)`);
      }
    }
    await sts.writePos(id, target, speed, acc);
    if (!s.t?.torque) await sts.setTorque(id, true);
    return target;
  },

  // Store each joint's range in its servo (angle-limit registers), so the servo enforces it itself.
  async writeLimits({ robot: r = robot, clear = false }) {
    const results = [];
    for (const s of r.servos) {
      const live = servos.get(s.id);
      if (!live?.online) { results.push({ id: s.id, skipped: 'offline' }); continue; }
      const range = clear ? { min: 0, max: 4095 } : servoLimitRange(r, s);
      if (!range) { results.push({ id: s.id, skipped: 'linkage drive: depends on femur angle' }); continue; }
      if (range.min > CENTER || range.max < CENTER) {
        results.push({ id: s.id, skipped: `range ${range.min}–${range.max} excludes 0° (2048): the servo couldn't reach the jig pose` });
        continue;
      }
      await sts.setAngleLimits(s.id, range.min, range.max);
      const info = await refreshInfo(s.id);
      results.push({ id: s.id, min: info.minLimit, max: info.maxLimit });
    }
    const done = results.filter((x) => !x.skipped);
    log(`${clear ? 'Cleared' : 'Wrote'} servo limits: ${done.map((x) => `${x.id} ${x.min}–${x.max}`).join(', ') || 'none'}${results.length > done.length ? ` (skipped ${results.length - done.length})` : ''}`);
    return results;
  },

  async torque({ ids, on }) {
    for (const id of ids) {
      requireOnline(id);
      if (on) await sts.hold(id, config.defaultSpeed, config.defaultAcc);
      else await sts.setTorque(id, false);
    }
    log(`Torque ${on ? 'on' : 'off'}: ${ids.join(', ')}`);
    return true;
  },

  holdAll,

  async relaxAll() {
    if (gait.state !== 'stopped') gait.abort = true;
    const ids = [...servos.values()].filter((s) => s.online).map((s) => s.id);
    for (const id of ids) await sts.setTorque(id, false, { urgent: true }).catch(() => {});
    log(`Relax all: ${ids.join(', ') || 'none online'}`, 'warn');
    return ids;
  },

  async prep({ newId }) {
    newId = Number(newId);
    if (!(newId >= 1 && newId <= 253)) throw new Error('ID must be 1-253');
    log(`Prep: scanning the bus for the servo to set up...`);
    const found = await scan(253, 15);
    const oldId = pickPrepTarget(found, newId);
    await paused(async () => {
      if (oldId !== newId) {
        await sts.changeId(oldId, newId);
        log(`Changed ID ${oldId} → ${newId}`);
      } else {
        log(`Servo already has ID ${newId}`);
      }
      const info = await sts.info(newId);
      if (info.mode !== 0) {
        await sts.setMode(newId, 0);
        log(`Servo ${newId}: switched mode ${info.mode} → position mode`);
      }
      await sts.writePos(newId, CENTER, config.defaultSpeed, config.defaultAcc);
      await sts.setTorque(newId, true);
    });
    servos.delete(oldId);
    servos.set(newId, { id: newId, online: true, misses: 0 });
    await refreshInfo(newId).catch(() => {});
    log(`Servo ${newId} moving to ${CENTER} (0°) and holding. Attach the link in its 0 pose.`);
    return { oldId, newId };
  },

  // Give a servo a new ID. If another servo already has that ID, swap the two via a spare ID.
  async changeId({ id, newId }) {
    id = Number(id);
    newId = Number(newId);
    if (!(newId >= 1 && newId <= 253)) throw new Error('ID must be 1-253');
    if (id === newId) return { swapped: false };
    requireOnline(id);
    const alive = async (x) => { try { await sts.ping(x, { timeout: 40 }); return true; } catch { return false; } };
    return paused(async () => {
      const occupied = await alive(newId);
      if (!occupied) {
        await sts.changeId(id, newId);
      } else {
        let spare = null;
        for (let x = 253; x > 0 && spare == null; x--) {
          if (x !== id && x !== newId && !robotIds.includes(x) && !servos.has(x) && !(await alive(x))) spare = x;
        }
        if (spare == null) throw new Error('No spare ID found for the swap');
        await sts.changeId(id, spare);
        await sts.changeId(newId, id);
        await sts.changeId(spare, newId);
        if (await alive(spare)) throw new Error(`Swap incomplete: a servo is still on spare ID ${spare}`);
      }
      // swap the live entries so the tiles follow the servos
      const a = servos.get(id), b = servos.get(newId);
      servos.delete(id);
      servos.delete(newId);
      if (a) servos.set(newId, { ...a, id: newId });
      if (b && occupied) servos.set(id, { ...b, id });
      await refreshInfo(newId).catch(() => {});
      if (occupied) await refreshInfo(id).catch(() => {});
      log(occupied ? `Swapped IDs ${id} ↔ ${newId}` : `Changed ID ${id} → ${newId}`);
      return { swapped: occupied };
    });
  },

  async calibrate({ ids }) {
    const entry = { time: Date.now(), servos: [] };
    for (const id of ids) {
      requireOnline(id);
      const before = await sts.info(id);
      const prePos = (await sts.telemetry(id)).pos;
      await paused(() => sts.calibrateCenter(id));
      const pos = await sts.hold(id, config.defaultSpeed, config.defaultAcc);
      const after = await refreshInfo(id);
      entry.servos.push({ id, prePos, oldOffset: before.offset, newOffset: after.offset, pos });
      log(`Calibrated ${id}: pos ${prePos} → ${pos}, offset ${before.offset} → ${after.offset}`);
    }
    await recordCalibration(entry.servos.map((c) => ({ id: c.id, offset: c.newOffset, previousOffset: c.oldOffset, time: entry.time })));
    const history = await readJson(HISTORY_FILE, []);
    history.unshift(entry);
    await writeJson(HISTORY_FILE, history);
    broadcast({ t: 'history', history });
    return entry;
  },

  async setOffset({ id, value }) {
    requireOnline(id);
    value = Number(value);
    if (!(Math.abs(value) <= 2047)) throw new Error('Offset must be -2047..2047');
    await sts.setOffset(id, value);
    const info = await refreshInfo(id);
    log(`Servo ${id} offset set to ${info.offset}`);
    return info;
  },

  async undoCalibration({ time }) {
    const history = await readJson(HISTORY_FILE, []);
    const entry = history.find((e) => e.time === time);
    if (!entry) throw new Error('Calibration entry not found');
    for (const s of entry.servos) {
      requireOnline(s.id);
      await sts.setOffset(s.id, s.oldOffset);
      await refreshInfo(s.id);
      log(`Servo ${s.id} offset restored to ${s.oldOffset}`);
    }
    await recordCalibration(entry.servos.map((c) => ({ id: c.id, offset: c.oldOffset, previousOffset: c.newOffset, time: Date.now(), undo: true })));
    entry.undone = Date.now();
    await writeJson(HISTORY_FILE, history);
    broadcast({ t: 'history', history });
    return true;
  },

  async setMode({ id, mode }) {
    requireOnline(id);
    await sts.setMode(id, Number(mode));
    const info = await refreshInfo(id);
    log(`Servo ${id} mode set to ${info.mode}`);
    return info;
  },

  // ----- robot model -----

  getRobot() {
    return robot;
  },

  async saveRobot({ robot: next }) {
    validateRobot(next);
    // calibration records are owned by the server; keep them
    for (const s of next.servos) {
      const old = robot.servos.find((o) => o.id === s.id);
      if (old?.calibration) s.calibration = old.calibration;
      else delete s.calibration;
    }
    robot = next;
    robotIds = robot.servos.map((s) => s.id);
    await saveRobotFiles(robot);
    broadcast({ t: 'robot', robot });
    log(`Saved robot.json, robot.urdf and robot.xml`);
    return { robotFile: ROBOT_FILE, urdfFile: URDF_FILE, mjcfFile: MJCF_FILE };
  },

  urdf({ robot: r }) {
    return toUrdf(validateRobot(r || robot));
  },

  mjcf({ robot: r }) {
    return toMjcf(validateRobot(r || robot));
  },

  // Present positions → joint angles, using the given (possibly unsaved) servo mapping.
  captureJoints({ robot: r = robot }) {
    const positions = {};
    for (const s of servos.values()) if (s.online && s.t) positions[s.id] = s.t.pos;
    return positionsToPose(r, positions);
  },

  applyJoints(args) {
    assertGaitIdle();
    return moveJoints(args);
  },

  async goPose({ name, speed, acc }) {
    const pose = robot.poses.find((p) => p.name === name);
    if (!pose) throw new Error(`Pose "${name}" not found`);
    assertGaitIdle();
    log(`Go to pose "${name}"`);
    return moveJoints({ legs: pose.legs, speed, acc });
  },

  // ----- gait -----

  startGait({ params, pose }) {
    return startGait(params, pose);
  },

  stopGait,

  gaitParams({ params }) {
    if (gait.state === 'stopped') gait.params = cleanGaitParams(params);
    else {
      const next = cleanGaitParams(params);
      const problems = checkTrot(robot, standLegs(), next);
      if (problems.length) throw new Error(`Not applied: ${problems[0]}`);
      gait.params = next;
    }
    saveGaitSettings();
    broadcast(gaitStatus());
    return gait.params;
  },
};

// ---------- HTTP + WebSocket ----------

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml' };

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  const file = path.normalize(path.join(PUBLIC, url.pathname === '/' ? 'index.html' : url.pathname));
  if (!file.startsWith(PUBLIC)) {
    res.writeHead(403).end();
    return;
  }
  try {
    const body = await fs.readFile(file);
    res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
    res.end(body);
  } catch {
    res.writeHead(404).end('Not found');
  }
});

const wss = new WebSocketServer({ server });
wss.on('connection', async (ws) => {
  clients.add(ws);
  ws.on('close', () => clients.delete(ws));
  send(ws, {
    t: 'hello',
    config,
    robot,
    robotFile: ROBOT_FILE,
    history: await readJson(HISTORY_FILE, []),
    gait: gaitStatus(),
  });
  for (const line of recentLog) send(ws, line);
  send(ws, snapshot());

  ws.on('message', async (raw) => {
    let msg;
    try {
      msg = JSON.parse(raw);
    } catch {
      return;
    }
    if (msg.t !== 'rpc') return;
    const handler = handlers[msg.cmd];
    try {
      if (!handler) throw new Error(`Unknown command ${msg.cmd}`);
      const data = await handler(msg.args || {});
      send(ws, { t: 'reply', id: msg.id, ok: true, data });
    } catch (e) {
      log(`${msg.cmd}: ${e.message}`, 'error');
      send(ws, { t: 'reply', id: msg.id, ok: false, error: e.message });
    }
  });
});

bus.on('close', () => {
  for (const s of servos.values()) s.online = false;
  log('Serial port closed', 'warn');
});
bus.on('error', (e) => log(`Serial error: ${e.message}`, 'error'));

const host = config.httpHost || '127.0.0.1';   // "::" = every network interface, IPv4 and IPv6
const port = Number(process.env.PORT) || config.httpPort;
server.on('error', (e) => {
  if (e.code === 'EADDRINUSE') {
    console.error(`Port ${port} is already in use by another program. Change "httpPort" in config.json or run: PORT=<other> npm start`);
    process.exit(1);
  }
  throw e;
});
server.listen(port, host, () => {
  const url = `http://127.0.0.1:${port}`;
  console.log(`Servo dashboard: ${url}`);
  if (host === '::' || host === '0.0.0.0') console.log(`On the network: http://${os.hostname()}.local:${port}`);
  if (!process.env.NO_OPEN && process.platform === 'darwin') exec(`open ${url}`);
});

pollLoop();

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, async () => {
    console.log('\nShutting down (servos keep their current state)');
    await bus.close();
    process.exit(0);
  });
}
