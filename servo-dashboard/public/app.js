// Servo Bench UI. Talks to server.js over a WebSocket: RPC calls out, telemetry/log events in.

import { createRobotView, drawSketch, enableOrbit, DEFAULT_CAM } from './robot-view.js';
import { positionsToPose, servoLimitRange, TROT_RANGES, trotJointSpeed, centerOfMass, feetCenter } from './kinematics.js';

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const SVG = 'http://www.w3.org/2000/svg';
const CENTER = 2048;
const posToDeg = (p) => ((p - CENTER) * 360) / 4096;
const degToPos = (d) => Math.max(0, Math.min(4095, Math.round(CENTER + (d * 4096) / 360)));
const fmtDeg = (d) => (d > 0 ? '+' : d < 0 ? '−' : '') + Math.abs(d).toFixed(1);

const state = {
  config: null,
  robot: null,
  robotIds: [],
  servos: new Map(),
  connected: false,
  selected: null,
  poses: [],
  history: [],
  calibChecked: new Set(),
  tiles: new Map(),
  target: 0,
};

// ---------- WebSocket + RPC ----------

let ws;
let rpcSeq = 0;
const pending = new Map();

function connectWs() {
  ws = new WebSocket(`ws://${location.host}`);
  ws.onopen = () => setLink(true);
  ws.onclose = () => {
    setLink(false);
    for (const p of pending.values()) p.reject(new Error('Server disconnected'));
    pending.clear();
    setTimeout(connectWs, 1000);
  };
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.t === 'reply') {
      const p = pending.get(m.id);
      if (!p) return;
      pending.delete(m.id);
      m.ok ? p.resolve(m.data) : p.reject(new Error(m.error));
    } else if (m.t === 'hello') onHello(m);
    else if (m.t === 'telemetry') onTelemetry(m);
    else if (m.t === 'log') addLog(m);
    else if (m.t === 'robot') onRobot(m.robot);
    else if (m.t === 'gait') onGait(m);
    else if (m.t === 'history') { state.history = m.history; renderHistory(); }
  };
}

function rpc(cmd, args = {}) {
  return new Promise((resolve, reject) => {
    if (!ws || ws.readyState !== 1) return reject(new Error('Server not reachable'));
    const id = ++rpcSeq;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ t: 'rpc', id, cmd, args }));
  });
}

async function act(fn, { busy } = {}) {
  if (busy) busy.disabled = true;
  try {
    return await fn();
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    if (busy) busy.disabled = false;
  }
}

function setLink(up) {
  $('#link-state').textContent = up ? 'server online' : 'server offline';
}

// ---------- naming ----------

const cap = (x) => x[0].toUpperCase() + x.slice(1);
const servoEntry = (id) => state.robot?.servos.find((s) => s.id === id);

function jointName(id) {
  const e = servoEntry(id);
  const leg = e && state.robot.legs.find((l) => l.n === e.leg);
  return leg ? `${leg.name} · ${cap(e.joint)}` : `Servo ${id}`;
}

// ---------- dials ----------

function el(tag, attrs = {}, parent) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function buildDial(svg, { r, labels }) {
  svg.innerHTML = '';
  el('circle', { class: 'face', r }, svg);
  const limitLayer = el('g', { class: 'limits' }, svg);
  for (let a = 0; a < 360; a += labels ? 15 : 45) {
    const major = a % 45 === 0;
    const rad = (a * Math.PI) / 180;
    const r1 = r - (major ? (labels ? 12 : 14) : 6);
    el('line', {
      class: a === 0 ? 'tick major zero' : major ? 'tick major' : 'tick',
      x1: Math.sin(rad) * r1, y1: -Math.cos(rad) * r1,
      x2: Math.sin(rad) * (r - 2), y2: -Math.cos(rad) * (r - 2),
    }, svg);
    if (labels && major) {
      const lr = r - 24;
      const t = el('text', { class: 'tick-label', x: Math.sin(rad) * lr, y: -Math.cos(rad) * lr }, svg);
      t.textContent = a > 180 ? a - 360 : a;
    }
  }
  const ghost = el('line', { class: 'ghost', x1: 0, y1: 0, x2: 0, y2: -(r - 8) }, svg);
  const goal = el('path', { class: 'goal', d: `M0 ${-(r - 3)} l-5 -8 h10 z` }, svg);
  const needle = el('line', { class: 'needle', x1: 0, y1: r * 0.12, x2: 0, y2: -(r * (labels ? 0.62 : 0.7)) }, svg);
  el('circle', { class: 'hub', r: labels ? 5 : 9 }, svg);
  for (const n of [ghost, goal, needle]) n.style.transformOrigin = '0px 0px';

  // track a continuous angle so 179° → -179° turns the short way
  const make = (node) => {
    let last = 0;
    return (deg) => {
      if (deg == null) { node.style.visibility = 'hidden'; return; }
      node.style.visibility = '';
      let d = deg;
      while (d - last > 180) d -= 360;
      while (d - last < -180) d += 360;
      last = d;
      node.style.transform = `rotate(${d}deg)`;
    };
  };
  // Limits drawn on the dial, in dial degrees (0 = 2048, clockwise +).
  //   soft: dashboard joint limits → allowed arc + shaded no-go arc
  //   hard: range stored in the servo → solid end stops
  let limitKey = '';
  const pt = (a, rr) => [Math.sin((a * Math.PI) / 180) * rr, -Math.cos((a * Math.PI) / 180) * rr];
  const arc = (a1, a2, rr, cls, w) => {
    if (a2 - a1 >= 359.9) return el('circle', { class: cls, r: rr, fill: 'none', 'stroke-width': w }, limitLayer);
    const [x1, y1] = pt(a1, rr), [x2, y2] = pt(a2, rr);
    el('path', { class: cls, d: `M${x1} ${y1} A${rr} ${rr} 0 ${a2 - a1 > 180 ? 1 : 0} 1 ${x2} ${y2}`, fill: 'none', 'stroke-width': w }, limitLayer);
  };
  const setLimits = (soft, hard) => {
    const key = JSON.stringify([soft, hard]);
    if (key === limitKey) return;
    limitKey = key;
    limitLayer.innerHTML = '';
    const band = labels ? 7 : 9, rr = r - (labels ? 5 : 6);
    if (soft) {
      arc(soft.min, soft.max, rr, 'lim-ok', band);
      arc(soft.max, soft.min + 360, rr, 'lim-no', band);
    }
    if (hard) {
      for (const a of [hard.min, hard.max]) {
        const [x1, y1] = pt(a, r * 0.55), [x2, y2] = pt(a, r + 2);
        el('line', { class: 'lim-hard', x1, y1, x2, y2, 'stroke-width': labels ? 3 : 5 }, limitLayer);
      }
    }
  };
  return { needle: make(needle), goal: make(goal), ghost: make(ghost), setLimits };
}

// Limits for a servo, in dial degrees: soft = joint limits from robot.json, hard = stored in the servo.
function dialLimits(id, s) {
  const e = servoEntry(id);
  // preview unsaved limit edits from the Robot tab (same servo mapping, edited limits)
  const r = robotView.working || state.robot;
  const we = e && r?.servos.find((x) => x.leg === e.leg && x.joint === e.joint);
  const range = we && r ? servoLimitRange(r, we) : null;
  const soft = range && { min: posToDeg(range.min), max: posToDeg(range.max) };
  const i = s?.info;
  const hard = i && !(i.minLimit === 0 && i.maxLimit === 4095) && i.minLimit < i.maxLimit
    ? { min: posToDeg(i.minLimit), max: posToDeg(i.maxLimit), raw: [i.minLimit, i.maxLimit] }
    : null;
  return { soft, hard, entry: e };
}

// ---------- joint tiles ----------

function makeTile(id) {
  const btn = document.createElement('button');
  btn.className = 'joint offline';
  btn.type = 'button';
  btn.innerHTML = `
    <svg class="dial mini" viewBox="-50 -50 100 100" aria-hidden="true"></svg>
    <div>
      <div class="joint-top"><span class="joint-name"></span><span class="joint-id">${id}</span></div>
      <div class="joint-deg">--</div>
      <div class="joint-meta"><span class="joint-state offline">not found</span><span class="t"></span><span class="v"></span></div>
      <div class="loadbar"><i></i></div>
    </div>`;
  const e = servoEntry(id);
  $('.joint-name', btn).textContent = e ? cap(e.joint) : `Servo ${id}`;
  const dial = buildDial($('svg', btn), { r: 44, labels: false });
  btn.addEventListener('click', () => select(id));
  const tile = { btn, dial, id };
  state.tiles.set(id, tile);
  return tile;
}

function servoStatus(s) {
  if (!s || !s.online) return 'offline';
  if (s.errors?.length) return 'fault';
  if (s.moving) return 'moving';
  return s.torque ? 'holding' : 'relaxed';
}

function updateTile(tile, s) {
  const status = servoStatus(s);
  const b = tile.btn;
  b.classList.toggle('offline', status === 'offline');
  b.classList.toggle('moving', status === 'moving');
  b.classList.toggle('fault', status === 'fault');
  b.classList.toggle('selected', state.selected === tile.id);
  $('svg', b).classList.toggle('relaxed', status === 'relaxed');
  const label = $('.joint-state', b);
  label.className = `joint-state ${status === 'moving' ? 'holding' : status}`;
  label.textContent = status === 'offline' ? (s ? 'offline' : 'not found') : status;
  const lim = dialLimits(tile.id, s);
  tile.dial.setLimits(lim.soft, lim.hard);
  if (lim.soft && s?.online && s.pos != null) {
    const d = posToDeg(s.pos);
    if (d < lim.soft.min - 0.2 || d > lim.soft.max + 0.2) {
      label.className = 'joint-state fault';
      label.textContent = 'past limit';
    }
  }
  if (!s || !s.online || s.pos == null) {
    $('.joint-deg', b).textContent = '--';
    $('.t', b).textContent = '';
    $('.v', b).textContent = '';
    tile.dial.needle(null);
    tile.dial.goal(null);
    return;
  }
  const deg = posToDeg(s.pos);
  $('.joint-deg', b).innerHTML = `${fmtDeg(deg)}<small>°</small>`;
  $('.t', b).textContent = `${s.temp}°C`;
  $('.v', b).textContent = `${s.voltage.toFixed(1)}V`;
  const load = Math.min(100, Math.abs(s.load));
  const bar = $('.loadbar i', b);
  bar.style.width = `${load}%`;
  bar.style.background = load > 70 ? 'var(--danger)' : load > 40 ? 'var(--accent)' : 'var(--ok)';
  tile.dial.needle(deg);
  tile.dial.goal(s.torque ? posToDeg(s.goal) : null);
}

function buildLegs() {
  const wrap = $('#legs');
  wrap.innerHTML = '';
  for (const t of state.tiles.values()) t.btn.remove();
  state.tiles.clear();
  state.robot.legs.forEach((leg, li) => {
    const col = document.createElement('section');
    col.className = 'leg';
    col.innerHTML = `<h3><span></span><small></small></h3><div class="leg-joints"></div>`;
    $('h3 span', col).textContent = leg.name;
    ['coxa', 'femur', 'tibia'].forEach((j, ji) => {
      const tile = makeTile(state.robot.servos.find((s) => s.leg === leg.n && s.joint === j).id);
      tile.btn.style.animationDelay = `${(li * 3 + ji) * 35}ms`;
      $('.leg-joints', col).appendChild(tile.btn);
    });
    wrap.appendChild(col);
  });
}

function syncOthers() {
  const others = [...state.servos.values()].filter((s) => !state.robotIds.includes(s.id));
  $('#others-wrap').hidden = !others.length;
  const list = $('#others');
  for (const s of others) {
    if (!state.tiles.has(s.id)) list.appendChild(makeTile(s.id).btn);
  }
  for (const [id, tile] of state.tiles) {
    if (!state.robotIds.includes(id) && !state.servos.has(id)) {
      tile.btn.remove();
      state.tiles.delete(id);
      if (state.selected === id) select(null);
    }
  }
}

// ---------- inspector ----------

let bigDial;

// ---------- live model (Bench) ----------

const benchCam = { ...DEFAULT_CAM };
let lmHidden = false;
try { lmHidden = localStorage.getItem('liveModel') === 'hidden'; } catch {}

// joint angles of every leg from the present servo positions, via the saved robot.json mapping
function livePose() {
  const positions = {};
  for (const s of state.servos.values()) if (s.online && s.pos != null) positions[s.id] = s.pos;
  return positionsToPose(state.robot, positions);
}

function drawBenchModel() {
  if (!state.robot || lmHidden || $('#bench-view').hidden) return;
  const { legs, missing } = livePose();
  const dim = new Set(state.robot.servos.filter((s) => missing.includes(s.id)).map((s) => s.leg));
  const e = servoEntry(state.selected);
  drawSketch($('#bench-3d'), state.robot, legs, benchCam, { dim, highlight: e && { leg: e.leg, joint: e.joint } });
  const total = state.robot.servos.length;
  $('#lm-note').textContent = missing.length === total
    ? 'No robot servos online: showing every joint at 0. Drag to rotate.'
    : `${total - missing.length} of ${total} joints live${missing.length ? ', faded legs have servos offline (shown at 0)' : ''}. Drag to rotate.`;
}

function setLiveModelHidden(h) {
  lmHidden = h;
  $('#lm-wrap').hidden = h;
  $('#lm-toggle').textContent = h ? 'Show' : 'Hide';
  try { localStorage.setItem('liveModel', h ? 'hidden' : 'shown'); } catch {}
  drawBenchModel();
}

function select(id) {
  state.selected = id;
  $('#servo-empty').hidden = id != null;
  $('#servo-panel').hidden = id == null;
  for (const t of state.tiles.values()) t.btn.classList.toggle('selected', t.id === id);
  drawBenchModel();
  if (id == null) return;
  showTab('servo');
  $('#sv-id').textContent = id;
  $('#sv-name').textContent = jointName(id);
  $('#sv-newid').value = id;
  const s = state.servos.get(id);
  setTarget(s?.online ? posToDeg(s.torque ? s.goal : s.pos) : 0);
  updateInspector();
}

function setTarget(deg) {
  deg = Math.max(-180, Math.min(180, Math.round(deg * 2) / 2));
  state.target = deg;
  $('#sv-slider').value = deg;
  $('#sv-target').value = deg;
}

function updateInspector() {
  const id = state.selected;
  if (id == null) return;
  const s = state.servos.get(id);
  const status = servoStatus(s);
  const pill = $('#sv-state');
  pill.className = `pill ${status}`;
  pill.textContent = s ? status : 'not found';
  const on = s?.online && s.pos != null;
  $('#big-dial').classList.toggle('relaxed', status === 'relaxed');
  $('#sv-deg').textContent = on ? `${fmtDeg(posToDeg(s.pos))}°` : '--';
  $('#sv-pos').textContent = on ? s.pos : '--';
  $('#sv-goal').textContent = on ? s.goal : '--';
  const entry = servoEntry(id);
  $('#sv-joint-line').hidden = !entry;
  if (entry) {
    $('#sv-joint-name').textContent = cap(entry.joint);
    const q = on ? livePose().legs[entry.leg]?.[entry.joint] : null;
    $('#sv-joint').textContent = q == null ? '--' : `${fmtDeg(q)}°`;
  }
  const lim = dialLimits(id, s);
  bigDial.setLimits(lim.soft, lim.hard);
  const limLine = $('#sv-limit-line');
  limLine.hidden = !lim.soft && !lim.hard;
  const wr = robotView.working || state.robot;
  const lr = wr && lim.entry ? wr.limits[lim.entry.joint] : null;
  const unsaved = lr && state.robot && JSON.stringify(lr) !== JSON.stringify(state.robot.limits[lim.entry.joint]);
  $('#sv-limit-soft').textContent = lr ? `${lr.min}…${lr.max}°${unsaved ? ' (unsaved)' : ''}` : 'none';
  $('#sv-limit-hard').textContent = lim.hard ? `${lim.hard.raw[0]}–${lim.hard.raw[1]}` : 'not set';
  bigDial.needle(on ? posToDeg(s.pos) : null);
  bigDial.goal(on && s.torque ? posToDeg(s.goal) : null);
  $('#sv-torque').textContent = s?.torque ? 'Torque off' : 'Torque on';
  $('#sv-speed-now').textContent = on ? s.speed : '--';
  $('#sv-load').textContent = on ? `${s.load.toFixed(1)}%` : '--';
  $('#sv-current').textContent = on ? `${s.current} mA` : '--';
  $('#sv-volt').textContent = on ? `${s.voltage.toFixed(1)} V` : '--';
  $('#sv-temp').textContent = on ? `${s.temp} °C` : '--';
  const errs = $('#sv-errors');
  errs.textContent = on ? (s.errors.length ? s.errors.join(', ') : 'none') : '--';
  errs.classList.toggle('bad', !!(on && s.errors.length));

  const info = s?.info;
  $('#sv-model').textContent = info ? info.model : '--';
  $('#sv-mode').textContent = info ? ['position', 'wheel', 'PWM', 'step'][info.mode] ?? info.mode : '--';
  $('#sv-offset').textContent = info ? info.offset : '--';
  $('#sv-limits').textContent = info ? `${info.minLimit}–${info.maxLimit}` : '--';
  $('#sv-dead').textContent = info ? `${info.cwDead} / ${info.ccwDead}` : '--';
  $('#sv-posmode').hidden = !info || info.mode === 0;
  const offIn = $('#sv-offset-input');
  if (info && document.activeElement !== offIn && offIn.dataset.id !== String(id)) {
    offIn.value = info.offset;
    offIn.dataset.id = id;
  }
}

function moveSelected(deg) {
  const id = state.selected;
  if (id == null) return;
  setTarget(deg);
  return act(() =>
    rpc('move', {
      id,
      pos: degToPos(state.target),
      speed: Number($('#sv-speed').value),
      acc: Number($('#sv-acc').value),
    }),
  );
}

function initInspector() {
  bigDial = buildDial($('#big-dial'), { r: 100, labels: true });
  const svg = $('#big-dial');
  const angleAt = (e) => {
    const r = svg.getBoundingClientRect();
    const dx = e.clientX - (r.left + r.width / 2);
    const dy = e.clientY - (r.top + r.height / 2);
    return Math.round((Math.atan2(dx, -dy) * 180) / Math.PI * 2) / 2;
  };
  svg.addEventListener('mousemove', (e) => bigDial.ghost(angleAt(e)));
  svg.addEventListener('click', (e) => moveSelected(angleAt(e)));

  $('#sv-slider').addEventListener('input', (e) => {
    $('#sv-target').value = e.target.value;
    bigDial.ghost(Number(e.target.value));
  });
  $('#sv-slider').addEventListener('change', (e) => moveSelected(Number(e.target.value)));
  $('#sv-go').addEventListener('click', () => moveSelected(Number($('#sv-target').value)));
  $('#sv-target').addEventListener('keydown', (e) => { if (e.key === 'Enter') moveSelected(Number(e.target.value)); });
  $('#sv-zero').addEventListener('click', () => moveSelected(0));
  for (const chip of $$('[data-nudge]')) {
    chip.addEventListener('click', () => {
      const s = state.servos.get(state.selected);
      const base = s?.online ? posToDeg(s.torque ? s.goal : s.pos) : state.target;
      moveSelected(base + Number(chip.dataset.nudge));
    });
  }
  $('#sv-torque').addEventListener('click', (e) => {
    const s = state.servos.get(state.selected);
    act(() => rpc('torque', { ids: [state.selected], on: !s?.torque }), { busy: e.currentTarget });
  });
  $('#sv-offset-set').addEventListener('click', async (e) => {
    const id = state.selected;
    const value = Number($('#sv-offset-input').value);
    const old = state.servos.get(id)?.info?.offset;
    if (!(await confirmDialog('Set offset', `<p>Servo <b>${id}</b> offset ${old} → <b>${value}</b>.</p><p>This is stored permanently in the servo and shifts where every position is.</p>`))) return;
    act(() => rpc('setOffset', { id, value }), { busy: e.currentTarget });
  });
  $('#sv-changeid').addEventListener('click', async (e) => {
    const id = state.selected;
    const newId = Number($('#sv-newid').value);
    if (!(newId >= 1 && newId <= 253) || newId === id) return toast('Enter a different ID, 1–253', 'error');
    const other = state.servos.get(newId)?.online;
    const ok = await confirmDialog(other ? `Swap IDs ${id} ↔ ${newId}` : `Change ID ${id} → ${newId}`,
      other
        ? `<p>Servo ${id} becomes <b>${newId}</b> and servo ${newId} becomes <b>${id}</b>, through a spare ID so they never clash.</p>`
        : `<p>Servo ${id} becomes <b>${newId}</b>.</p>`) ;
    if (!ok) return;
    const res = await act(() => rpc('changeId', { id, newId }), { busy: e.currentTarget });
    if (res) {
      toast(res.swapped ? `Swapped ${id} ↔ ${newId}` : `Servo ${id} is now ${newId}`, 'ok');
      setTimeout(() => select(newId), 300);
    }
  });
  $('#sv-posmode').addEventListener('click', (e) =>
    act(() => rpc('setMode', { id: state.selected, mode: 0 }), { busy: e.currentTarget }));
}

// ---------- setup tab ----------

function buildSetup() {
  const sel = $('#prep-id');
  sel.innerHTML = '';
  for (const id of state.robotIds) {
    const o = document.createElement('option');
    o.value = id;
    o.textContent = `${id} · ${jointName(id)}`;
    sel.appendChild(o);
  }
  const custom = document.createElement('option');
  custom.value = 'custom';
  custom.textContent = 'Other ID…';
  sel.appendChild(custom);
  for (const id of state.robotIds) state.calibChecked.add(id);
  $('#scan-max').value = state.config.scanMaxId;
  suggestNextPrepId();
}

// Preselect the first planned ID that isn't on the bus yet.
function suggestNextPrepId() {
  const next = state.robotIds.find((id) => !state.servos.get(id)?.online);
  if (next != null) $('#prep-id').value = next;
}

function calibIds() {
  const ids = new Set(state.robotIds);
  for (const s of state.servos.values()) if (s.online) ids.add(s.id);
  return [...ids].sort((a, b) => a - b);
}

let calibKey = '';
function renderCalib() {
  const ids = calibIds();
  const body = $('#calib-rows');
  const key = ids.join(',');
  if (key !== calibKey) {
    calibKey = key;
    body.innerHTML = '';
    for (const id of ids) {
      const tr = document.createElement('tr');
      tr.dataset.id = id;
      tr.innerHTML = `<td><input type="checkbox" aria-label="Select ${id}"></td><td class="mono">${id}</td><td></td><td class="mono deg"></td><td class="mono ofs"></td>`;
      tr.children[2].textContent = jointName(id).replace(' · ', ' ');
      const cb = $('input', tr);
      cb.checked = state.calibChecked.has(id);
      cb.addEventListener('change', () => (cb.checked ? state.calibChecked.add(id) : state.calibChecked.delete(id)));
      body.appendChild(tr);
    }
  }
  for (const tr of body.children) {
    const s = state.servos.get(Number(tr.dataset.id));
    const on = s?.online && s.pos != null;
    tr.classList.toggle('offline', !on);
    $('.deg', tr).textContent = on ? `${fmtDeg(posToDeg(s.pos))}°` : '—';
    $('.ofs', tr).textContent = s?.info ? s.info.offset : '—';
  }
}

function selectedCalibIds() {
  return calibIds().filter((id) => state.calibChecked.has(id) && state.servos.get(id)?.online);
}

function renderHistory() {
  const list = $('#history');
  list.innerHTML = '';
  if (!state.history.length) {
    list.innerHTML = '<li class="empty-note">No calibrations yet.</li>';
    return;
  }
  for (const entry of state.history.slice(0, 20)) {
    const li = document.createElement('li');
    li.classList.toggle('undone', !!entry.undone);
    const when = new Date(entry.time).toLocaleString();
    const detail = entry.servos.map((s) => `${s.id}: ${s.oldOffset}→${s.newOffset}`).join('  ');
    li.innerHTML = `<div><span></span><small></small></div>`;
    $('span', li).textContent = `${when}${entry.undone ? ' (undone)' : ''}`;
    $('small', li).textContent = detail;
    if (!entry.undone) {
      const b = document.createElement('button');
      b.className = 'btn ghost';
      b.textContent = 'Undo';
      b.addEventListener('click', async () => {
        const rows = entry.servos.map((s) => `<tr><td>${s.id}</td><td>${s.newOffset}</td><td>→ ${s.oldOffset}</td></tr>`).join('');
        if (!(await confirmDialog('Restore old offsets', `<p>Writes these offsets back to the servos:</p><table>${rows}</table>`))) return;
        act(() => rpc('undoCalibration', { time: entry.time }), { busy: b });
      });
      li.appendChild(b);
    }
    list.appendChild(li);
  }
}

function initSetup() {
  $('#prep-go').addEventListener('click', async (e) => {
    let id = $('#prep-id').value;
    if (id === 'custom') {
      id = prompt('New servo ID (1–253):');
      if (!id) return;
    }
    id = Number(id);
    const ok = await confirmDialog(`Set up servo as ID ${id}`,
      `<p><b>${jointName(id)}</b></p>
       <p>The servo to set up is the only one on the bus, or else the first one without a planned ID. It will get ID ${id}, switch to position mode and move to 0° (2048).</p>
       <p class="hint">Connect only <b>one</b> new servo at a time: new servos all ship as ID 1, and two with the same ID would both be renamed.</p>`);
    if (!ok) return;
    const res = await act(() => rpc('prep', { newId: id }), { busy: e.currentTarget });
    if (res) {
      toast(`ID ${res.oldId} → ${res.newId}, centered. Attach the link now.`, 'ok');
      select(res.newId);
      setTimeout(suggestNextPrepId, 1500);   // after the next telemetry shows the new servo
    }
  });

  $('#calib-all').addEventListener('change', (e) => {
    for (const id of calibIds()) e.target.checked ? state.calibChecked.add(id) : state.calibChecked.delete(id);
    calibKey = '';
    renderCalib();
  });

  $('#calib-relax').addEventListener('click', (e) => {
    const ids = selectedCalibIds();
    if (!ids.length) return toast('No online servos selected', 'error');
    act(() => rpc('torque', { ids, on: false }), { busy: e.currentTarget });
  });

  $('#calib-go').addEventListener('click', async (e) => {
    const ids = selectedCalibIds();
    if (!ids.length) return toast('No online servos selected', 'error');
    const rows = ids.map((id) => {
      const s = state.servos.get(id);
      return `<tr><td>${id}</td><td>${s.pos}</td><td>${fmtDeg(posToDeg(s.pos))}°</td><td>${s.info?.offset ?? '?'}</td></tr>`;
    }).join('');
    const ok = await confirmDialog('Calibrate to jig',
      `<p>Each servo's current position becomes 2048 (0°). Legs must be in the jig at their 0 pose.</p>
       <table><tr><th>ID</th><th>Pos</th><th>From 0</th><th>Offset</th></tr>${rows}</table>
       <p>Stored permanently in each servo. Old offsets are saved in the history so you can undo.</p>`);
    if (!ok) return;
    const res = await act(() => rpc('calibrate', { ids }), { busy: e.currentTarget });
    if (res) toast(`Calibrated ${res.servos.length} servo(s)`, 'ok');
  });

  $('#scan-go').addEventListener('click', (e) =>
    act(() => rpc('scan', { maxId: Number($('#scan-max').value) }), { busy: e.currentTarget }));
}

// ---------- poses ----------

function renderPoses() {
  const list = $('#poses');
  list.innerHTML = '';
  for (const p of state.robot?.poses ?? []) {
    const li = document.createElement('li');
    li.innerHTML = `<span class="pose-name"><span></span><small></small></span>`;
    $('.pose-name > span', li).textContent = p.name;
    const q = Object.values(p.legs)[0] || {};
    $('small', li).textContent = `coxa ${q.coxa} · femur ${q.femur} · tibia ${q.tibia}`;
    const go = document.createElement('button');
    go.className = 'btn';
    go.textContent = 'Go';
    go.addEventListener('click', () =>
      act(() => rpc('goPose', { name: p.name, speed: Number($('#pose-speed').value), acc: state.config.defaultAcc }), { busy: go }));
    li.append(go);
    list.appendChild(li);
  }
}

function initPoses() {
  const sp = $('#pose-speed');
  sp.addEventListener('input', () => ($('#pose-speed-val').textContent = sp.value));
  for (const b of $$('[data-goto-robot]')) b.addEventListener('click', () => {
    showView('robot');
    robotView.showTab(b.dataset.gotoRobot);
  });
}

// ---------- gait ----------

const GAIT_LABELS = { stepLength: 'Step length', stepHeight: 'Step height', period: 'Cycle time', duty: 'Ground time', press: 'Press', snap: 'Snap', reach: 'Reach', turn: 'Turn', bodyShift: 'Body shift' };
const GAIT_STATES = { stopped: 'stopped', starting: 'going to stand', running: 'trotting', stopping: 'stopping' };
let gaitSendTimer;

function gaitParamsFromInputs() {
  return Object.fromEntries($$('#gait-params input').map((i) => [i.dataset.key, Number(i.value)]));
}

// Swing time and the joint speed the settings need, against what the servos can do.
function renderGaitLoad() {
  const out = $('#gait-load');
  const stand = state.robot?.poses.find((p) => p.name === $('#gait-pose').value);
  if (!stand) return (out.textContent = 'Pick a start pose (create one in Robot › Poses).');
  out.classList.remove('warn');
  const p = gaitParamsFromInputs();
  const { peak, servoMax } = trotJointSpeed(state.robot, stand.legs, p);
  out.innerHTML = `Swing <b></b> · joints up to <b></b> of about <b></b> the servos can do`;
  const [swing, need, max] = $$('b', out);
  swing.textContent = `${(p.period * (1 - p.duty)).toFixed(2)} s`;
  need.textContent = `${peak.toFixed(0)}°/s`;
  max.textContent = `${servoMax.toFixed(0)}°/s`;
  out.classList.toggle('warn', peak > servoMax * 0.75);

  // body shift moves the body (and its center of gravity) over the feet
  const ahead = centerOfMass(state.robot, stand.legs).x - feetCenter(state.robot, stand.legs).x;
  const now = ahead + p.bodyShift;
  const where = (d) => `${Math.abs(Math.round(d))} mm ${d >= 0 ? 'ahead of' : 'behind'}`;
  $('#gait-cog').textContent = `Center of gravity (from robot.json masses and payloads): ${where(ahead)} the middle of the feet in "${stand.name}". `
    + `Body shift ${-Math.round(ahead)} centers it${Math.round(p.bodyShift) ? `; at ${p.bodyShift} it's ${where(now)}` : ''}.`;
}

function initGait() {
  const wrap = $('#gait-params');
  for (const [key, r] of Object.entries(TROT_RANGES)) {
    const label = document.createElement('label');
    label.className = 'field';
    label.innerHTML = `<span></span><input type="range">`;
    $('span', label).innerHTML = `${GAIT_LABELS[key]} <b></b>${r.help ? ` <small></small>` : ''}`;
    if (r.help) $('small', label).textContent = `· ${r.help}`;
    const input = $('input', label);
    Object.assign(input, { min: r.min, max: r.max, step: r.step });
    input.dataset.key = key;
    input.addEventListener('input', () => {
      $('b', label).textContent = `${input.value} ${r.unit}`;
      renderGaitLoad();
      clearTimeout(gaitSendTimer);
      gaitSendTimer = setTimeout(() => act(() => rpc('gaitParams', { params: gaitParamsFromInputs() })), 150);
    });
    wrap.appendChild(label);
  }
  $('#gait-pose').addEventListener('change', renderGaitLoad);
  $('#gait-start').addEventListener('click', (e) =>
    act(() => rpc('startGait', { params: gaitParamsFromInputs(), pose: $('#gait-pose').value }), { busy: e.currentTarget }));
  $('#gait-stop').addEventListener('click', () => act(() => rpc('stopGait')));
}

// Start-pose choices from robot.json; keeps the current choice if it still exists.
function renderGaitPoses(want) {
  const sel = $('#gait-pose');
  const keep = want ?? sel.value ?? 'stand';
  sel.innerHTML = '';
  for (const p of state.robot?.poses ?? []) sel.add(new Option(p.name, p.name));
  const names = [...sel.options].map((o) => o.value);
  sel.value = names.includes(keep) ? keep : names.includes('stand') ? 'stand' : names[0] ?? '';
  renderGaitLoad();
}

function onGait({ state: gs, pose, params }) {
  if (pose && gs !== 'stopped') renderGaitPoses(pose);
  $('#gait-pose').disabled = gs !== 'stopped';
  $('#gait-state').textContent = GAIT_STATES[gs] ?? gs;
  $('#gait-state').classList.toggle('on', gs !== 'stopped');
  $('#gait-start').hidden = gs !== 'stopped';
  $('#gait-stop').hidden = gs === 'stopped';
  $('#gait-stop').disabled = gs === 'stopping';
  for (const input of $$('#gait-params input')) {
    if (document.activeElement === input) continue;
    input.value = params[input.dataset.key];
    $('b', input.closest('label')).textContent = `${input.value} ${TROT_RANGES[input.dataset.key].unit}`;
  }
  renderGaitLoad();
}

// ---------- views ----------

function showView(name) {
  for (const t of $$('.view-tab')) t.classList.toggle('active', t.dataset.view === name);
  $('#bench-view').hidden = name !== 'bench';
  $('#robot-view').hidden = name !== 'robot';
  try { localStorage.setItem('view', name); } catch {}
  if (name === 'robot') robotView.draw();
  else drawBenchModel();
}

function onRobot(robot) {
  const key = (r) => JSON.stringify(r && [r.legs, r.servos.map((s) => [s.id, s.leg, s.joint])]);
  const changed = key(robot) !== key(state.robot);
  state.robot = robot;
  state.robotIds = robot.servos.map((s) => s.id);
  if (changed) {
    buildLegs();
    buildSetup();
    calibKey = '';
    if (state.selected != null) select(state.selected);
  }
  robotView.setRobot(robot);
  drawBenchModel();
  renderPoses();
  renderGaitPoses();
}

// ---------- connection bar ----------

async function loadPorts() {
  const ports = (await act(() => rpc('listPorts'))) || [];
  const sel = $('#port-select');
  const current = sel.value || state.config?.serialPort;
  sel.innerHTML = '';
  const paths = ports.map((p) => p.path);
  if (current && !paths.includes(current)) ports.unshift({ path: current, label: 'not present' });
  for (const p of ports) {
    const o = document.createElement('option');
    o.value = p.path;
    o.textContent = p.label ? `${p.path}  (${p.label})` : p.path;
    sel.appendChild(o);
  }
  if (current) sel.value = current;
}

function initConnBar() {
  $('#refresh-ports').addEventListener('click', loadPorts);
  $('#conn-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = $('#connect-btn');
    if (state.connected) return act(() => rpc('disconnect'), { busy: btn });
    const res = await act(() => rpc('connect', { path: $('#port-select').value, baud: Number($('#baud-select').value) }), { busy: btn });
    if (res) {
      toast(`Connected · ${res.found.length} servo(s) found`, 'ok');
      setTimeout(suggestNextPrepId, 500);
    }
  });
  $('#hold-all').addEventListener('click', () => act(() => rpc('holdAll')));
  $('#relax-all').addEventListener('click', async () => {
    if (await confirmDialog('Relax all servos', '<p>Turns torque off on every servo. Anything holding weight will drop.</p>')) act(() => rpc('relaxAll'));
  });
  // Esc = hold all (when no dialog is open)
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !$('#confirm').open && state.connected) act(() => rpc('holdAll'));
  });
}

// ---------- events from server ----------

function onHello(m) {
  const first = !state.config;
  state.config = m.config;
  state.history = m.history;
  if (first) {
    $('#sv-speed').value = m.config.defaultSpeed;
    $('#sv-acc').value = m.config.defaultAcc;
    $('#pose-speed').value = m.config.defaultSpeed;
    $('#pose-speed-val').textContent = m.config.defaultSpeed;
    $('#baud-select').value = m.config.baudRate;
  }
  state.robot = null;
  onRobot(m.robot);
  renderHistory();
  onGait(m.gait);
  loadPorts();
}

function onTelemetry(m) {
  if (!state.robot) return;
  state.connected = m.connected;
  document.body.classList.toggle('disconnected', !m.connected);
  $('#connect-btn').textContent = m.connected ? 'Disconnect' : 'Connect';
  const bs = $('#bus-state');
  bs.classList.toggle('on', m.connected);
  const online = m.servos.filter((s) => s.online).length;
  $('b', bs).textContent = m.connected ? `${online} online` : 'Not connected';
  if (m.connected && m.port && $('#port-select').value !== m.port) $('#port-select').value = m.port;

  state.servos = new Map(m.servos.map((s) => [s.id, s]));
  syncOthers();
  for (const [id, tile] of state.tiles) updateTile(tile, state.servos.get(id));
  updateInspector();
  renderCalib();
  robotView.onTelemetry();
  drawBenchModel();
}

// ---------- log / toast / dialog ----------

function addLog({ msg, level = 'info', time = Date.now() }) {
  const li = document.createElement('li');
  li.className = level;
  li.innerHTML = '<time></time><span></span>';
  $('time', li).textContent = new Date(time).toLocaleTimeString([], { hour12: false });
  $('span', li).textContent = msg;
  const log = $('#log');
  log.prepend(li);
  while (log.children.length > 300) log.lastChild.remove();
}

function toast(msg, kind = '') {
  const t = document.createElement('div');
  t.className = `toast ${kind}`;
  t.textContent = msg;
  $('#toasts').appendChild(t);
  setTimeout(() => t.remove(), kind === 'error' ? 6000 : 3500);
}

function confirmDialog(title, html) {
  const d = $('#confirm');
  $('#confirm-title').textContent = title;
  $('#confirm-body').innerHTML = html;
  d.returnValue = '';
  d.showModal();
  return new Promise((resolve) => {
    d.addEventListener('close', () => resolve(d.returnValue === 'ok'), { once: true });
  });
}

function showTab(name) {
  for (const t of $$('.tab[data-tab]')) t.classList.toggle('active', t.dataset.tab === name);
  for (const p of $$('.panel[data-panel]')) p.classList.toggle('active', p.dataset.panel === name);
}

// ---------- boot ----------

enableOrbit($('#bench-3d'), benchCam, drawBenchModel);
$('#lm-toggle').addEventListener('click', () => setLiveModelHidden(!lmHidden));
setLiveModelHidden(lmHidden);

const robotView = createRobotView({
  rpc, act, toast, confirmDialog,
  servos: () => state.servos,
  connected: () => state.connected,
});

for (const t of $$('.tab[data-tab]')) t.addEventListener('click', () => showTab(t.dataset.tab));
for (const t of $$('.view-tab')) t.addEventListener('click', () => showView(t.dataset.view));
$('#cal-goto-setup').addEventListener('click', () => { showView('bench'); showTab('setup'); });
try { if (localStorage.getItem('view') === 'robot') showView('robot'); } catch {}
$('#clear-log').addEventListener('click', () => ($('#log').innerHTML = ''));
initConnBar();
initInspector();
initSetup();
initPoses();
initGait();
connectWs();
