// Robot tab: edit robot.json (geometry, servo mapping, limits, joint-angle poses),
// with a rotatable 3D sketch and a side view drawn from the same kinematics the URDF uses.

import {
  JOINTS, JOINT_HELP, STEPS_PER_DEG, ZERO_POSE, legFK, legPrefix, tibiaForFootUnderHip, positionsToPose, servoFor, servoLimitRange, defaultRobot,
  centerOfMass, feetCenter,
} from './kinematics.js';

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const SVG = 'http://www.w3.org/2000/svg';
const clone = (o) => JSON.parse(JSON.stringify(o));
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const f1 = (n) => (Math.round(n * 10) / 10).toFixed(1);
const getPath = (o, p) => p.split('.').reduce((a, k) => a?.[k], o);
function setPath(o, p, v) {
  const keys = p.split('.');
  const last = keys.pop();
  keys.reduce((a, k) => a[k], o)[last] = v;
}
function svgEl(tag, attrs, parent) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

// ---------- 3D sketch (reusable) ----------

// ---------- 3D sketch ----------

export const DEFAULT_CAM = { yaw: -0.6, pitch: 0.42 };

function projector(cam) {
  return (p) => project(p, cam);
}

function project(p, cam) {
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  const x1 = p.x * cy - p.y * sy;
  const y1 = p.x * sy + p.y * cy;
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  return { X: x1, Y: -(p.z * cp + y1 * sp), depth: y1 * cp - p.z * sp };
}

// Draw the robot into an SVG with viewBox "-320 -230 640 460".
// opts.highlight = { leg, joint } emphasises one joint; opts.dim = Set of leg numbers to fade (offline).
export function drawSketch(svg, r, angles, cam, opts = {}) {
  const project = projector(cam);
  svg.innerHTML = '';
  const defs = svgEl('defs', {}, svg);
  const arrowId = `${svg.id || 'sk'}-arrow`;
  const marker = svgEl('marker', { id: arrowId, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' }, defs);
  svgEl('path', { d: 'M0 0 L10 5 L0 10 z', fill: 'var(--accent)' }, marker);

  const legs = r.legs.map((leg) => ({ leg, fk: legFK(r, leg, angles[leg.n] || { coxa: 0, femur: 0, tibia: 0 }) }));
  const groundZ = Math.min(...legs.map((l) => l.fk.body.foot.z)) - r.leg.footRadius;

  // fixed scale from model size, so rotating doesn't zoom
  const reach = Math.hypot(r.body.length / 2 + Math.abs(r.hips.x), r.body.width / 2 + Math.abs(r.hips.y))
    + r.leg.femurLength + r.leg.tibiaLength;
  const k = 390 / Math.max(120, reach);
  const P = (p) => {
    const q = project(p);
    return { x: q.X * k, y: q.Y * k - 10, d: q.depth };
  };

  // ground grid
  const gx = r.body.length / 2 + r.leg.femurLength + 40;
  const gy = r.body.width / 2 + Math.abs(r.hips.y) + 60;
  const step = 50;
  const g = svgEl('g', {}, svg);
  for (let x = -Math.ceil(gx / step) * step; x <= gx; x += step) {
    const a = P({ x, y: -gy, z: groundZ }), b = P({ x, y: gy, z: groundZ });
    svgEl('line', { class: `sk-ground${x === 0 ? ' axis' : ''}`, x1: a.x, y1: a.y, x2: b.x, y2: b.y }, g);
  }
  for (let y = -Math.ceil(gy / step) * step; y <= gy; y += step) {
    const a = P({ x: -gx, y, z: groundZ }), b = P({ x: gx, y, z: groundZ });
    svgEl('line', { class: `sk-ground${y === 0 ? ' axis' : ''}`, x1: a.x, y1: a.y, x2: b.x, y2: b.y }, g);
  }

  // drawables, painted far to near
  const items = [];
  const seg = (a, b, cls) => {
    const A = P(a), B = P(b);
    items.push({ d: (A.d + B.d) / 2, draw: (pg) => svgEl('line', { class: cls, x1: A.x, y1: A.y, x2: B.x, y2: B.y }, pg) });
  };
  const dot = (p, rr, cls) => {
    const A = P(p);
    items.push({ d: A.d - 0.01, draw: (pg) => svgEl('circle', { class: cls, cx: A.x, cy: A.y, r: rr }, pg) });
  };

  // shadows on the ground
  for (const { fk } of legs) {
    const s = (p) => ({ ...p, z: groundZ });
    const b = fk.body;
    const A = P(s(b.hip)), K = P(s(b.knee)), F = P(s(b.foot));
    svgEl('polyline', { class: 'sk-shadow', points: `${A.x},${A.y} ${K.x},${K.y} ${F.x},${F.y}`, fill: 'none', 'stroke-width': 6 }, svg);
  }

  // body box: faces sorted by depth
  const L = r.body.length / 2, W = r.body.width / 2, H = r.body.height / 2;
  const bo = { x: 0, y: 0, z: 0, ...r.body.offset };
  const c = (sx, sy, sz) => ({ x: bo.x + sx * L, y: bo.y + sy * W, z: bo.z + sz * H });
  const faces = [
    [c(1, 1, 1), c(1, -1, 1), c(-1, -1, 1), c(-1, 1, 1)],
    [c(1, 1, -1), c(1, -1, -1), c(-1, -1, -1), c(-1, 1, -1)],
    [c(1, 1, 1), c(1, -1, 1), c(1, -1, -1), c(1, 1, -1)],
    [c(-1, 1, 1), c(-1, -1, 1), c(-1, -1, -1), c(-1, 1, -1)],
    [c(1, 1, 1), c(-1, 1, 1), c(-1, 1, -1), c(1, 1, -1)],
    [c(1, -1, 1), c(-1, -1, 1), c(-1, -1, -1), c(1, -1, -1)],
  ];
  for (const f of faces) {
    const pts = f.map(P);
    const d = pts.reduce((a, p) => a + p.d, 0) / 4;
    items.push({ d: d + 1e-3, draw: (pg) => svgEl('polygon', { class: 'sk-body', points: pts.map((p) => `${p.x},${p.y}`).join(' ') }, pg) });
  }
  const front0 = P({ x: bo.x, y: bo.y, z: bo.z + H }), front1 = P({ x: bo.x + L * 0.8, y: bo.y, z: bo.z + H });
  items.push({ d: -1e9, draw: (pg) => svgEl('line', { class: 'sk-front', 'marker-end': `url(#${arrowId})`, x1: front0.x, y1: front0.y, x2: front1.x, y2: front1.y }, pg) });

  for (const { leg, fk } of legs) {
    const b = fk.body;
    const hl = (j) => (opts.highlight?.leg === leg.n && opts.highlight?.joint === j ? ' sk-hl' : '');
    const dim = opts.dim?.has(leg.n) ? ' sk-dim' : '';
    seg(b.hip, b.femurAxis, 'sk-coxa' + dim + hl('coxa'));
    seg(b.femurAxis, b.knee, 'sk-femur' + dim + hl('femur'));
    seg(b.knee, b.foot, 'sk-tibia' + dim + hl('tibia'));
    dot(b.hip, 5, 'sk-joint' + hl('coxa'));
    dot(b.femurAxis, 5, 'sk-joint' + hl('femur'));
    dot(b.knee, 5, 'sk-joint' + hl('tibia'));
    dot(b.foot, Math.max(4, r.leg.footRadius * k), 'sk-foot');
    const lp = P({ x: b.hip.x, y: b.hip.y + Math.sign(b.hip.y) * 40, z: b.hip.z + 30 });
    items.push({ d: -1e9, draw: (pg) => {
      const t = svgEl('text', { class: 'sk-label', x: lp.x, y: lp.y }, pg);
      t.textContent = legPrefix(leg).toUpperCase();
    } });
  }

  // center of gravity, dropped to the ground
  const cg = centerOfMass(r, angles);
  const C = P(cg), Cg = P({ ...cg, z: groundZ });
  items.push({ d: C.d - 0.02, draw: (pg) => {
    svgEl('line', { class: 'sk-cog-drop', x1: C.x, y1: C.y, x2: Cg.x, y2: Cg.y }, pg);
    svgEl('circle', { class: 'sk-cog', cx: C.x, cy: C.y, r: 6 }, pg);
    svgEl('circle', { class: 'sk-cog-ground', cx: Cg.x, cy: Cg.y, r: 4 }, pg);
  } });

  items.sort((a, b) => b.d - a.d);
  const pg = svgEl('g', {}, svg);
  for (const it of items) it.draw(pg);

  // axis triad
  const o = { x: 280, y: 190 };
  const ax = svgEl('g', {}, svg);
  for (const [v, label, color] of [[{ x: 1, y: 0, z: 0 }, 'x', 'var(--accent)'], [{ x: 0, y: 1, z: 0 }, 'y', 'var(--cold)'], [{ x: 0, y: 0, z: 1 }, 'z', 'var(--ok)']]) {
    const q = project(v);
    svgEl('line', { class: 'sk-axis', x1: o.x, y1: o.y, x2: o.x + q.X * 24, y2: o.y + q.Y * 24, stroke: color }, ax);
    const t = svgEl('text', { class: 'sk-axis-label', x: o.x + q.X * 34, y: o.y + q.Y * 34 + 3, fill: color, 'text-anchor': 'middle' }, ax);
    t.textContent = label;
  }
}

// Drag to orbit, double-click to reset. Mutates cam and calls redraw().
export function enableOrbit(svg, cam, redraw) {
  let drag = null;
  svg.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, y: e.clientY, yaw: cam.yaw, pitch: cam.pitch };
    svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener('pointermove', (e) => {
    if (!drag) return;
    cam.yaw = drag.yaw - (e.clientX - drag.x) * 0.01;
    cam.pitch = Math.max(-0.2, Math.min(1.45, drag.pitch + (e.clientY - drag.y) * 0.01));
    redraw();
  });
  const end = () => (drag = null);
  svg.addEventListener('pointerup', end);
  svg.addEventListener('pointercancel', end);
  svg.addEventListener('dblclick', () => {
    Object.assign(cam, DEFAULT_CAM);
    redraw();
  });
}


export function createRobotView(ctx) {
  const st = {
    saved: null,
    work: null,
    dirty: false,
    poseIdx: 0,
    source: 'pose',
    leg: 1,
    yaw: -0.6,
    pitch: 0.42,
    liveTimer: null,
  };

  // ---------- data ----------

  function setRobot(robot) {
    const first = !st.work;
    st.saved = clone(robot);
    if (first || !st.dirty) {
      st.work = clone(robot);
      setDirty(false);
    } else {
      // keep unsaved edits, take server-owned calibration records
      for (const s of st.work.servos) {
        const srv = robot.servos.find((x) => x.id === s.id);
        if (srv?.calibration) s.calibration = srv.calibration;
      }
    }
    st.work.body.offset = { x: 0, y: 0, z: 0, ...st.work.body.offset };
    st.work.payloads ??= [];
    st.poseIdx = Math.min(st.poseIdx, st.work.poses.length - 1);
    renderAll();
  }

  function setDirty(d) {
    st.dirty = d;
    const el = $('#rv-dirty');
    el.classList.toggle('dirty', d);
    el.textContent = d ? 'Unsaved changes' : 'Saved · robot/robot.json';
  }

  function changed() {
    setDirty(true);
    draw();
  }

  const pose = () => st.work.poses[st.poseIdx];

  function livePositions() {
    const positions = {};
    for (const s of ctx.servos().values()) if (s.online && s.pos != null) positions[s.id] = s.pos;
    return positions;
  }

  function shownAngles() {
    if (st.source === 'live') return positionsToPose(st.work, livePositions());
    return { legs: pose().legs, missing: [] };
  }

  // ---------- 3D sketch ----------

  const draw3d = (angles) => drawSketch($('#rv-3d'), st.work, angles, st);
  const initDrag = () => enableOrbit($('#rv-3d'), st, draw);

  // ---------- side view ----------

  function drawSide(angles) {
    const r = st.work;
    const leg = r.legs.find((l) => l.n === st.leg);
    const q = angles[leg.n] || { coxa: 0, femur: 0, tibia: 0 };
    const now = legFK(r, leg, q);
    const zero = legFK(r, leg, { coxa: 0, femur: 0, tibia: 0 });
    const svg = $('#rv-side');
    svg.innerHTML = '';

    const pts = [now.plane, zero.plane].flatMap((p) => [p.hip, p.femurAxis, p.knee, p.foot]);
    const R = r.leg.femurLength + r.leg.tibiaLength + Math.hypot(r.leg.femurOffset.x, r.leg.femurOffset.z);
    let minX = Math.min(-R * 0.6, ...pts.map((p) => p.x)) - 40, maxX = Math.max(R * 0.6, ...pts.map((p) => p.x)) + 40;
    let minZ = Math.min(...pts.map((p) => p.z)) - 30, maxZ = Math.max(40, ...pts.map((p) => p.z)) + 30;
    svg.setAttribute('viewBox', `${minX} ${-maxZ} ${maxX - minX} ${maxZ - minZ}`);
    svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    const s = (maxX - minX) / 700;   // text/stroke scale in model units
    const P = (p) => [p.x, -p.z];

    const groundZ = now.plane.foot.z - r.leg.footRadius;
    svgEl('line', { class: 'sv-ground', x1: minX, y1: -groundZ, x2: maxX, y2: -groundZ, 'stroke-width': 1.5 * s }, svg);

    const z = zero.plane;
    svgEl('polyline', { class: 'sv-ghost', points: [z.hip, z.femurAxis, z.knee, z.foot].map((p) => P(p).join(',')).join(' '), 'stroke-width': 2 * s, 'stroke-dasharray': `${5 * s} ${5 * s}` }, svg);

    const n = now.plane;
    const line = (a, b, cls, w) => svgEl('line', { class: cls, x1: P(a)[0], y1: P(a)[1], x2: P(b)[0], y2: P(b)[1], 'stroke-width': w * s }, svg);
    line(n.hip, n.femurAxis, 'sv-offset', 4);
    line(n.femurAxis, n.knee, 'sv-femur', 8);
    line(n.knee, n.foot, 'sv-tibia', 6);
    svgEl('circle', { class: 'sv-hip', cx: 0, cy: 0, r: 5 * s }, svg);
    for (const p of [n.femurAxis, n.knee]) svgEl('circle', { class: 'sv-joint', cx: P(p)[0], cy: P(p)[1], r: 6 * s, 'stroke-width': 2 * s }, svg);
    svgEl('circle', { class: 'sv-joint', cx: P(n.foot)[0], cy: P(n.foot)[1], r: Math.max(r.leg.footRadius, 5 * s), 'stroke-width': 2 * s }, svg);

    const text = (p, dx, dy, str, strong) => {
      const t = svgEl('text', { class: `sv-text${strong ? ' strong' : ''}`, x: P(p)[0] + dx * s, y: P(p)[1] + dy * s, 'font-size': 12 * s }, svg);
      t.textContent = str;
    };
    // put labels on the side away from the leg so they don't sit on the links
    const out = (p) => (p.x < n.femurAxis.x ? -1 : 1);
    const textAt = (p, side, dy, str, strong) => {
      const t = svgEl('text', {
        class: `sv-text${strong ? ' strong' : ''}`,
        x: P(p)[0] + side * 14 * s, y: P(p)[1] + dy * s, 'font-size': 12 * s,
        'text-anchor': side < 0 ? 'end' : 'start',
      }, svg);
      t.textContent = str;
    };
    const kSide = out(n.knee) || -1;
    const overlap = Math.hypot(n.femurAxis.x, n.femurAxis.z) < 15;
    textAt(n.femurAxis, -kSide, -12, `femur ${f1(q.femur)}°`, true);
    if (!overlap) textAt(n.hip, -kSide, 18, 'coxa axis');
    textAt(n.knee, kSide, -10, `tibia ${f1(q.tibia)}°`, true);
    textAt(n.foot, -out(n.foot) || 1, 4, 'foot');
    const mid = (a, b) => ({ x: (a.x + b.x) / 2, z: (a.z + b.z) / 2 });
    textAt(mid(n.femurAxis, n.knee), 0, 24, `${r.leg.femurLength} mm`);
    textAt(mid(n.knee, n.foot), -kSide, 0, `${r.leg.tibiaLength} mm`);

    // readouts
    const foot = now.body.foot;
    const height = -(foot.z - r.leg.footRadius);
    $('#ro-height').textContent = `${f1(height)} mm`;
    $('#ro-clear').textContent = `${f1(height - r.body.height / 2)} mm`;
    $('#ro-knee').textContent = `${f1(90 + q.tibia)}°`;
    $('#ro-foot').textContent = `${Math.round(foot.x)} · ${Math.round(foot.y)} · ${Math.round(foot.z)}`;
    const cg = centerOfMass(r, angles), fc = feetCenter(r, angles);
    const sgn = (n) => (Math.round(n) > 0 ? '+' : '') + Math.round(n);
    $('#ro-cog').textContent = `${sgn(cg.x - fc.x)} · ${sgn(cg.y - fc.y)} mm`;
    $('#pl-cog').textContent = `Total ${cg.mass.toFixed(3)} kg. In this pose the center of gravity is ${Math.abs(Math.round(cg.x - fc.x))} mm ${cg.x >= fc.x ? 'ahead of' : 'behind'} the middle of the feet (the dot in the 3D view; its shadow is on the ground).`;
  }

  function draw() {
    if (!st.work || $('#robot-view').hidden) return;
    const { legs, missing } = shownAngles();
    $('#rv-source-note').textContent =
      st.source === 'live'
        ? (missing.length === st.work.servos.length ? 'No servos online, showing zeros' : missing.length ? `Offline: ${missing.join(', ')}` : 'Live from servos')
        : `Pose "${pose().name}"`;
    draw3d(legs);
    drawSide(legs);
  }

  // ---------- calibrate tab ----------

  function renderCalStatus() {
    $('#cal-femur-dir').textContent = st.work.leg.femurPoints.front === st.work.leg.femurPoints.rear
      ? st.work.leg.femurPoints.front
      : `${st.work.leg.femurPoints.front} (front) / ${st.work.leg.femurPoints.rear} (rear)`;
    const body = $('#cal-status tbody');
    const live = positionsToPose(st.work, livePositions()).legs;
    const servos = ctx.servos();
    body.innerHTML = '';
    for (const s of st.work.servos) {
      const tr = document.createElement('tr');
      const online = servos.get(s.id)?.online;
      tr.classList.toggle('offline', !online);
      const now = online ? `${f1(live[s.leg][s.joint])}°` : '—';
      const cal = s.calibration;
      tr.innerHTML = `<td class="mono">${s.id}</td><td></td><td class="mono">${now}</td><td class="mono">${servos.get(s.id)?.info?.offset ?? '—'}</td><td></td>`;
      tr.children[1].textContent = `${legPrefix(st.work.legs.find((l) => l.n === s.leg)).toUpperCase()} ${s.joint}`;
      tr.children[4].textContent = cal ? `${cal.undone ? 'undone ' : ''}${new Date(cal.time).toLocaleDateString()}` : 'not yet';
      body.appendChild(tr);
    }
  }

  // ---------- geometry tab ----------

  function fillGeometry() {
    for (const input of $$('[data-path]')) {
      const v = getPath(st.work, input.dataset.path);
      if (input.dataset.type === 'bool') input.checked = !!v;
      else if (document.activeElement !== input) input.value = v ?? '';
    }
  }

  function initGeometry() {
    for (const input of $$('[data-path]')) {
      const ev = input.tagName === 'SELECT' || input.type === 'checkbox' ? 'change' : 'input';
      input.addEventListener(ev, () => {
        let v;
        if (input.dataset.type === 'bool') v = input.checked;
        else if (input.dataset.type === 'text') v = input.value;
        else {
          v = Number(input.value);
          if (input.value === '' || !Number.isFinite(v)) return;
        }
        setPath(st.work, input.dataset.path, v);
        if (input.dataset.path.startsWith('leg.femurPoints')) renderCalStatus();
        changed();
      });
    }
  }

  // ---------- payloads ----------

  function renderPayloads() {
    const body = $('#payloads-table tbody');
    body.innerHTML = '';
    st.work.payloads.forEach((p, i) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td><input type="checkbox" data-k="enabled" aria-label="Include"></td>
        <td><input type="text" data-k="name" aria-label="Name"></td>
        <td><input type="number" step="0.01" min="0" data-k="mass" aria-label="Mass kg"></td>
        <td><input type="number" data-k="x" aria-label="x mm"></td>
        <td><input type="number" data-k="y" aria-label="y mm"></td>
        <td><input type="number" data-k="z" aria-label="z mm"></td>
        <td><button class="mini-btn" aria-label="Remove">✕</button></td>`;
      for (const input of $$('input', tr)) {
        const k = input.dataset.k;
        if (k === 'enabled') input.checked = p.enabled !== false;
        else input.value = p[k];
        input.addEventListener(k === 'enabled' ? 'change' : 'input', () => {
          if (k === 'enabled') p.enabled = input.checked;
          else if (k === 'name') p.name = input.value;
          else {
            const v = Number(input.value);
            if (input.value === '' || !Number.isFinite(v)) return;
            p[k] = v;
          }
          changed();
        });
      }
      $('button', tr).addEventListener('click', () => {
        st.work.payloads.splice(i, 1);
        renderPayloads();
        changed();
      });
      body.appendChild(tr);
    });
  }

  function initPayloads() {
    $('#pl-add').addEventListener('click', () => {
      st.work.payloads.push({ name: `payload ${st.work.payloads.length + 1}`, mass: 0.1, x: 0, y: 0, z: 30, enabled: true });
      renderPayloads();
      changed();
    });
  }

  // ---------- joints tab ----------

  // Live joint angle for limit capture: the leg picked in the side view, else any online leg.
  function liveJointAngle(joint) {
    const servos = ctx.servos();
    const { legs } = positionsToPose(st.work, livePositions());
    const order = [st.leg, ...st.work.legs.map((l) => l.n).filter((n) => n !== st.leg)];
    for (const n of order) {
      const sv = servoFor(st.work, n, joint);
      const femur = servoFor(st.work, n, 'femur');
      const needFemur = sv?.drive === 'linkage';
      if (servos.get(sv?.id)?.online && (!needFemur || servos.get(femur?.id)?.online)) {
        return { q: Math.round(legs[n][joint] * 2) / 2, leg: n, id: sv.id };
      }
    }
    return null;
  }

  function renderLimits() {
    const body = $('#limits-table tbody');
    body.innerHTML = '';
    for (const j of JOINTS) {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${cap(j)}</td>
        <td><input type="number" step="1" data-k="min"> <button class="mini-btn needs-bus" data-cap="min" title="Set min to this joint's current angle">← now</button></td>
        <td><input type="number" step="1" data-k="max"> <button class="mini-btn needs-bus" data-cap="max" title="Set max to this joint's current angle">← now</button></td>`;
      for (const input of $$('input', tr)) {
        input.value = st.work.limits[j][input.dataset.k];
        input.addEventListener('input', () => {
          const v = Number(input.value);
          if (input.value === '' || !Number.isFinite(v)) return;
          st.work.limits[j][input.dataset.k] = v;
          changed();
        });
      }
      for (const btn of $$('[data-cap]', tr)) {
        btn.addEventListener('click', () => {
          const live = liveJointAngle(j);
          if (!live) return ctx.toast(`No ${j} servo online to read`, 'error');
          const k = btn.dataset.cap;
          const other = st.work.limits[j][k === 'min' ? 'max' : 'min'];
          if ((k === 'min' && live.q >= other) || (k === 'max' && live.q <= other)) {
            return ctx.toast(`${cap(j)} is at ${live.q}°, which would put ${k} on the wrong side of ${k === 'min' ? 'max' : 'min'} (${other}°)`, 'error');
          }
          st.work.limits[j][k] = live.q;
          $(`input[data-k="${k}"]`, tr).value = live.q;
          changed();
          const leg = st.work.legs.find((l) => l.n === live.leg);
          ctx.toast(`${cap(j)} ${k} = ${live.q}° (read from ${leg.name}, servo ${live.id}). Save to keep it.`, 'ok');
        });
      }
      body.appendChild(tr);
    }
  }

  function renderServos() {
    const body = $('#servos-table tbody');
    body.innerHTML = '';
    for (const leg of st.work.legs) {
      const head = document.createElement('tr');
      head.className = 'leg-row';
      head.innerHTML = '<td colspan="7"></td>';
      head.firstChild.textContent = leg.name;
      body.appendChild(head);
      for (const j of JOINTS) {
        const s = servoFor(st.work, leg.n, j);
        const tr = document.createElement('tr');
        tr.dataset.id = s.id;
        tr.innerHTML = `
          <td>${cap(j)}</td>
          <td><input type="number" min="1" max="253" class="id-in"></td>
          <td><button class="dir-btn" title="Flip direction"></button></td>
          <td><button class="mini-btn needs-bus test-btn" title="Move +5°, confirm, move back">Test</button></td>
          <td><input type="number" step="0.1" class="ratio-in"></td>
          <td>${j === 'tibia' ? '<select class="drive-in"><option value="direct">direct</option><option value="linkage">linkage</option></select>' : '<span class="hint">direct</span>'}</td>
          <td class="mono now">—</td>`;
        const idIn = $('.id-in', tr);
        idIn.value = s.id;
        idIn.addEventListener('change', () => {
          const v = Number(idIn.value);
          if (!Number.isInteger(v) || v < 1 || v > 253) return ctx.toast('ID must be 1–253', 'error');
          s.id = v;
          tr.dataset.id = v;
          changed();
        });
        const dirBtn = $('.dir-btn', tr);
        const showDir = () => {
          dirBtn.textContent = s.dir > 0 ? '+1' : '−1';
          dirBtn.classList.toggle('neg', s.dir < 0);
        };
        showDir();
        dirBtn.addEventListener('click', () => {
          s.dir = -s.dir;
          showDir();
          changed();
        });
        $('.test-btn', tr).addEventListener('click', (e) => testDirection(s, j, showDir, e.currentTarget));
        const ratioIn = $('.ratio-in', tr);
        ratioIn.value = s.ratio;
        ratioIn.addEventListener('input', () => {
          const v = Number(ratioIn.value);
          if (!v || !Number.isFinite(v)) return;
          s.ratio = v;
          changed();
        });
        const drive = $('.drive-in', tr);
        if (drive) {
          drive.value = s.drive;
          drive.addEventListener('change', () => {
            s.drive = drive.value;
            changed();
          });
        }
        body.appendChild(tr);
      }
    }
    updateServoNow();
  }

  function updateServoNow() {
    const live = positionsToPose(st.work, livePositions()).legs;
    const servos = ctx.servos();
    for (const tr of $$('#servos-table tbody tr[data-id]')) {
      const s = st.work.servos.find((x) => x.id === Number(tr.dataset.id));
      if (!s) continue;
      $('.now', tr).textContent = servos.get(s.id)?.online ? `${f1(live[s.leg][s.joint])}°` : '—';
    }
  }

  async function testDirection(s, joint, showDir, btn) {
    const sv = ctx.servos().get(s.id);
    if (!sv?.online) return ctx.toast(`Servo ${s.id} is not online`, 'error');
    const start = sv.torque ? sv.goal : sv.pos;
    const delta = Math.round(5 * s.ratio * s.dir * STEPS_PER_DEG);
    btn.disabled = true;
    try {
      await ctx.rpc('move', { id: s.id, pos: start + delta, speed: 400, acc: 30 });
      await new Promise((r) => setTimeout(r, 700));
      const ok = await ctx.confirmDialog(`Test ${cap(joint)} · servo ${s.id}`,
        `<p>The joint was sent <b>+5°</b>.</p><p>Did the <b>${JOINT_HELP[joint]}</b>?</p>
         <p class="hint">Confirm = yes, keep direction ${s.dir > 0 ? '+1' : '−1'}. Cancel = no, flip it.</p>`);
      if (!ok) {
        s.dir = -s.dir;
        showDir();
        changed();
        ctx.toast(`Servo ${s.id} direction flipped. Save to keep it.`, 'ok');
      }
    } catch (e) {
      ctx.toast(e.message, 'error');
    } finally {
      await ctx.rpc('move', { id: s.id, pos: start, speed: 400, acc: 30, ignoreLimits: true }).catch(() => {});
      btn.disabled = false;
    }
  }

  // ---------- poses tab ----------

  function renderPoseSelect() {
    const sel = $('#pz-select');
    sel.innerHTML = '';
    st.work.poses.forEach((p, i) => {
      const o = document.createElement('option');
      o.value = i;
      o.textContent = p.name;
      sel.appendChild(o);
    });
    sel.value = st.poseIdx;
  }

  function renderPoseEditor() {
    const p = pose();
    const locked = p.name === ZERO_POSE;
    // all legs
    const all = $('#pz-all');
    all.innerHTML = locked
      ? '<p class="hint">The <b>zero</b> pose is the calibration pose and can\'t be edited. Use <b>New</b> or <b>Copy</b> to make a pose.</p>'
      : '';
    for (const id of ['#pz-under', '#pz-capture', '#pz-rename', '#pz-delete']) $(id).disabled = locked;
    $('#pz-live').disabled = locked;
    for (const j of JOINTS) {
      const vals = st.work.legs.map((l) => p.legs[l.n]?.[j] ?? 0);
      const same = vals.every((v) => v === vals[0]);
      const lim = st.work.limits[j];
      const row = document.createElement('div');
      row.className = 'jrow';
      row.innerHTML = `<span>${cap(j)}</span><input type="range" step="0.5" min="${lim.min}" max="${lim.max}"><input type="number" step="0.5">`;
      const [range, num] = $$('input', row);
      range.disabled = num.disabled = locked;
      range.value = same ? vals[0] : 0;
      num.value = same ? vals[0] : '';
      num.placeholder = same ? '' : 'mixed';
      const apply = (v) => {
        for (const l of st.work.legs) (p.legs[l.n] ||= { coxa: 0, femur: 0, tibia: 0 })[j] = v;
        renderPoseTable();
        poseChanged();
      };
      range.addEventListener('input', () => {
        num.value = range.value;
        num.placeholder = '';
        apply(Number(range.value));
      });
      num.addEventListener('input', () => {
        const v = Number(num.value);
        if (num.value === '' || !Number.isFinite(v)) return;
        range.value = v;
        apply(v);
      });
      all.appendChild(row);
    }
    renderPoseTable();
  }

  function renderPoseTable() {
    const p = pose();
    const body = $('#pz-table tbody');
    body.innerHTML = '';
    for (const leg of st.work.legs) {
      const q = (p.legs[leg.n] ||= { coxa: 0, femur: 0, tibia: 0 });
      const tr = document.createElement('tr');
      tr.innerHTML = `<td></td>${JOINTS.map((j) => `<td><input type="number" step="0.5" data-j="${j}"></td>`).join('')}`;
      tr.firstChild.textContent = leg.name;
      for (const input of $$('input', tr)) {
        const j = input.dataset.j;
        input.disabled = p.name === ZERO_POSE;
        input.value = q[j];
        const lim = st.work.limits[j];
        input.title = `limit ${lim.min}…${lim.max}`;
        input.style.borderColor = q[j] < lim.min || q[j] > lim.max ? 'var(--danger)' : '';
        input.addEventListener('input', () => {
          const v = Number(input.value);
          if (input.value === '' || !Number.isFinite(v)) return;
          q[j] = v;
          input.style.borderColor = v < lim.min || v > lim.max ? 'var(--danger)' : '';
          poseChanged();
        });
      }
      body.appendChild(tr);
    }
  }

  function poseChanged() {
    changed();
    if ($('#pz-live').checked) scheduleLive();
  }

  function scheduleLive() {
    if (st.liveTimer || !ctx.connected()) return;
    st.liveTimer = setTimeout(async () => {
      st.liveTimer = null;
      try {
        await ctx.rpc('applyJoints', { legs: pose().legs, robot: st.work, speed: 1500, acc: 50, quiet: true });
      } catch (e) {
        ctx.toast(e.message, 'error');
      }
    }, 120);
  }

  function initPoses() {
    $('#pz-select').addEventListener('change', (e) => {
      st.poseIdx = Number(e.target.value);
      renderPoseEditor();
      draw();
    });
    const ask = (msg, def = '') => {
      const name = prompt(msg, def)?.trim();
      if (!name) return null;
      if (st.work.poses.some((p) => p.name === name)) {
        ctx.toast(`A pose named "${name}" already exists`, 'error');
        return null;
      }
      return name;
    };
    const add = (p) => {
      st.work.poses.push(p);
      st.poseIdx = st.work.poses.length - 1;
      renderPoseSelect();
      renderPoseEditor();
      changed();
    };
    $('#pz-new').addEventListener('click', () => {
      const name = ask('New pose name (e.g. stand, crouch, sit):');
      if (name) add({ name, legs: Object.fromEntries(st.work.legs.map((l) => [l.n, { coxa: 0, femur: 0, tibia: 0 }])) });
    });
    $('#pz-dup').addEventListener('click', () => {
      const name = ask('Name for the copy:', `${pose().name} copy`);
      if (name) add({ ...clone(pose()), name });
    });
    $('#pz-rename').addEventListener('click', () => {
      const name = ask('Rename pose:', pose().name);
      if (!name) return;
      pose().name = name;
      renderPoseSelect();
      changed();
    });
    $('#pz-delete').addEventListener('click', async () => {
      if (st.work.poses.length === 1) return ctx.toast('Keep at least one pose', 'error');
      if (!(await ctx.confirmDialog('Delete pose', `<p>Delete "${pose().name.replace(/</g, '&lt;')}"? It's removed from robot.json when you save.</p>`))) return;
      st.work.poses.splice(st.poseIdx, 1);
      st.poseIdx = 0;
      renderPoseSelect();
      renderPoseEditor();
      changed();
    });
    $('#pz-under').addEventListener('click', () => {
      const p = pose();
      const failed = [];
      for (const leg of st.work.legs) {
        const q = p.legs[leg.n];
        const t = tibiaForFootUnderHip(st.work, leg, q.femur);
        if (t == null) failed.push(leg.name);
        else q.tibia = t;
      }
      if (failed.length) ctx.toast(`Can't reach under the hip: ${failed.join(', ')}`, 'error');
      renderPoseEditor();
      poseChanged();
    });
    $('#pz-capture').addEventListener('click', async (e) => {
      const res = await ctx.act(() => ctx.rpc('captureJoints', { robot: st.work }), { busy: e.currentTarget });
      if (!res) return;
      pose().legs = res.legs;
      renderPoseEditor();
      changed();
      ctx.toast(res.missing.length ? `Captured. Offline servos set to 0: ${res.missing.join(', ')}` : 'Captured from robot', res.missing.length ? 'error' : 'ok');
    });
    const sp = $('#pz-speed');
    $('#pz-speed-val').textContent = sp.value;
    sp.addEventListener('input', () => ($('#pz-speed-val').textContent = sp.value));
    $('#pz-go').addEventListener('click', (e) =>
      ctx.act(() => ctx.rpc('applyJoints', { legs: pose().legs, robot: st.work, speed: Number(sp.value) }), { busy: e.currentTarget }));
  }

  // ---------- save / urdf ----------

  function initLimitButtons() {
    $('#lim-defaults').addEventListener('click', async () => {
      const d = defaultRobot().limits;
      const rows = JOINTS.map((j) => `<tr><td>${cap(j)}</td><td>${st.work.limits[j].min}…${st.work.limits[j].max}°</td><td>→ ${d[j].min}…${d[j].max}°</td></tr>`).join('');
      if (!(await ctx.confirmDialog('Reset joint limits', `<p>Put the joint limits back to the defaults? Nothing is stored until you Save.</p><table>${rows}</table>`))) return;
      st.work.limits = d;
      renderLimits();
      changed();
    });
    const run = async (clear, btn) => {
      if (st.dirty) return ctx.toast('Save first, so the servos get the limits you see', 'error');
      const rows = st.work.servos.map((s) => {
        const r = clear ? { min: 0, max: 4095 } : servoLimitRange(st.work, s);
        return `<tr><td>${s.id}</td><td>${legPrefix(st.work.legs.find((l) => l.n === s.leg)).toUpperCase()} ${s.joint}</td><td>${r ? `${r.min}–${r.max}` : 'skipped (linkage)'}</td></tr>`;
      }).join('');
      const ok = await ctx.confirmDialog(clear ? 'Clear servo limits' : 'Write limits to servos',
        `<p>${clear ? 'Resets every online servo to the full range 0–4095.' : 'Stores each joint\'s range in its servo. The servo will refuse to go outside it.'} Offline servos are skipped.</p>
         <table><tr><th>ID</th><th>Joint</th><th>Servo range</th></tr>${rows}</table>
         <p class="hint">Stored permanently in each servo (EEPROM).</p>`);
      if (!ok) return;
      const res = await ctx.act(() => ctx.rpc('writeLimits', { clear }), { busy: btn });
      if (!res) return;
      const done = res.filter((r) => !r.skipped).length;
      ctx.toast(`${clear ? 'Cleared' : 'Wrote'} limits on ${done} servo(s)${res.length > done ? `, skipped ${res.length - done} (offline or linkage)` : ''}`, 'ok');
    };
    $('#lim-write').addEventListener('click', (e) => run(false, e.currentTarget));
    $('#lim-clear').addEventListener('click', (e) => run(true, e.currentTarget));
  }

  function initSaveBar() {
    $('#rv-save').addEventListener('click', async (e) => {
      const res = await ctx.act(() => ctx.rpc('saveRobot', { robot: st.work }), { busy: e.currentTarget });
      if (res) {
        setDirty(false);
        ctx.toast('Saved robot.json, robot.urdf and robot.xml', 'ok');
      }
    });
    $('#rv-revert').addEventListener('click', async () => {
      if (st.dirty && !(await ctx.confirmDialog('Revert', '<p>Discard unsaved changes?</p>'))) return;
      st.work = clone(st.saved);
      setDirty(false);
      renderAll();
    });
    const showFile = async (cmd, file, note) => {
      const text = await ctx.act(() => ctx.rpc(cmd, { robot: st.work }));
      if (text == null) return;
      $('#urdf-title').textContent = file;
      $('#urdf-text').textContent = text;
      $('#urdf-path').textContent = st.dirty
        ? `Preview of unsaved changes. Save writes robot/${file}.`
        : `Saved at robot/${file}. ${note}`;
      $('#urdf-dialog').showModal();
    };
    $('#rv-urdf').addEventListener('click', () => showFile('urdf', 'robot.urdf', 'Joint angles match robot.json.'));
    $('#rv-mjcf').addEventListener('click', () => showFile('mjcf', 'robot.xml', 'MuJoCo model with a floor, servos and a keyframe per pose. Run it with sim/trot.py.'));
    $('#urdf-copy').addEventListener('click', () => {
      navigator.clipboard?.writeText($('#urdf-text').textContent).then(() => ctx.toast('Copied', 'ok'));
    });
    window.addEventListener('beforeunload', (e) => {
      if (st.dirty) e.preventDefault();
    });
  }

  // ---------- wiring ----------

  function renderLegPick() {
    const wrap = $('#rv-leg-pick');
    wrap.innerHTML = '';
    for (const leg of st.work.legs) {
      const b = document.createElement('button');
      b.textContent = legPrefix(leg).toUpperCase();
      b.title = leg.name;
      b.classList.toggle('active', leg.n === st.leg);
      b.addEventListener('click', () => {
        st.leg = leg.n;
        renderLegPick();
        draw();
      });
      wrap.appendChild(b);
    }
  }

  function renderAll() {
    fillGeometry();
    renderPayloads();
    renderLegPick();
    renderCalStatus();
    renderLimits();
    renderServos();
    renderPoseSelect();
    renderPoseEditor();
    draw();
  }

  function showTab(name) {
    for (const t of $$('[data-rtab]')) t.classList.toggle('active', t.dataset.rtab === name);
    for (const p of $$('[data-rpanel]')) p.classList.toggle('active', p.dataset.rpanel === name);
    if (name === 'poses' && st.source !== 'pose') setSource('pose');
  }

  function setSource(src) {
    st.source = src;
    for (const b of $$('#rv-source button')) b.classList.toggle('active', b.dataset.src === src);
    draw();
  }

  for (const t of $$('[data-rtab]')) t.addEventListener('click', () => showTab(t.dataset.rtab));
  for (const b of $$('#rv-source button')) b.addEventListener('click', () => setSource(b.dataset.src));
  initDrag();
  initGeometry();
  initPayloads();
  initPoses();
  initSaveBar();
  initLimitButtons();

  let lastLive = 0;
  return {
    setRobot,
    showTab,
    draw,
    // the robot as currently edited (may include unsaved changes)
    get working() {
      return st.work;
    },
    get dirty() {
      return st.dirty;
    },
    get saved() {
      return st.saved;
    },
    onTelemetry() {
      if (!st.work || $('#robot-view').hidden) return;
      const now = Date.now();
      if (now - lastLive < 200) return;   // 5 Hz is plenty for the panel
      lastLive = now;
      renderCalStatus();
      updateServoNow();
      if (st.source === 'live') draw();
    },
  };
}
