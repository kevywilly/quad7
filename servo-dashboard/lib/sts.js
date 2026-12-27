// Feetech STS / SMS register map and servo operations (little-endian, sign-magnitude values).

export const REG = {
  MODEL: 3,
  ID: 5,
  BAUD: 6,
  MIN_LIMIT: 9,
  MAX_LIMIT: 11,
  CW_DEAD: 26,
  CCW_DEAD: 27,
  OFFSET: 31,
  MODE: 33,
  TORQUE: 40,
  ACC: 41,
  GOAL_POS: 42,
  LOCK: 55,
  PRESENT_POS: 56,
};

const INST = { PING: 1, READ: 2, WRITE: 3, SYNC_WRITE: 0x83 };
const BROADCAST = 0xfe;

export const CENTER = 2048;
export const MAX_POS = 4095;
export const STEPS_PER_REV = 4096;
const CALIBRATE_CMD = 128;          // written to TORQUE: current position becomes 2048

export const ERROR_BITS = { 1: 'voltage', 2: 'sensor', 4: 'overheat', 8: 'overcurrent', 32: 'overload' };

const u16 = (lo, hi) => (lo & 0xff) | ((hi & 0xff) << 8);
const fromSignMag = (v, bit) => (v & (1 << bit) ? -(v & ~(1 << bit)) : v);
const toSignMag = (v, bit) => (v < 0 ? -v | (1 << bit) : v);
const lo = (v) => v & 0xff;
const hi = (v) => (v >> 8) & 0xff;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export const clampPos = (p) => Math.max(0, Math.min(MAX_POS, Math.round(p)));

export function decodeErrors(bits) {
  return Object.entries(ERROR_BITS).filter(([b]) => bits & b).map(([, name]) => name);
}

export class STS {
  constructor(bus) {
    this.bus = bus;
  }

  async ping(id, opts = {}) {
    const p = await this.bus.txrx(id, INST.PING, [], opts);
    return p.error;
  }

  async read(id, addr, len, opts = {}) {
    const p = await this.bus.txrx(id, INST.READ, [addr, len], opts);
    if (p.params.length < len) throw new Error(`Short reply from servo ${id}`);
    return p.params;
  }

  write(id, addr, bytes, opts = {}) {
    return this.bus.txrx(id, INST.WRITE, [addr, ...bytes], opts);
  }

  syncWrite(addr, dataLen, entries, opts = {}) {
    const params = [addr, dataLen];
    for (const { id, bytes } of entries) params.push(id, ...bytes);
    return this.bus.txrx(BROADCAST, INST.SYNC_WRITE, params, { ...opts, reply: false });
  }

  // Live values: one read of registers 40..70
  async telemetry(id, opts = {}) {
    const d = await this.read(id, REG.TORQUE, 31, opts);
    return {
      torque: d[0],
      acc: d[1],
      goal: u16(d[2], d[3]),
      goalSpeed: u16(d[6], d[7]),
      pos: fromSignMag(u16(d[16], d[17]), 15),
      speed: fromSignMag(u16(d[18], d[19]), 15),
      load: fromSignMag(u16(d[20], d[21]), 10) / 10,          // percent
      voltage: d[22] / 10,
      temp: d[23],
      status: d[25],
      moving: d[26],
      current: Math.round(fromSignMag(u16(d[29], d[30]), 15) * 6.5),  // mA (approx.)
    };
  }

  // Stored settings: one read of registers 0..33
  async info(id, opts = {}) {
    const d = await this.read(id, 0, 34, opts);
    return {
      model: u16(d[3], d[4]),
      minLimit: u16(d[9], d[10]),
      maxLimit: u16(d[11], d[12]),
      cwDead: d[26],
      ccwDead: d[27],
      offset: fromSignMag(u16(d[31], d[32]), 11),
      mode: d[33],
    };
  }

  posBytes(pos, speed, acc) {
    const p = clampPos(pos);
    const s = Math.max(0, Math.min(32767, Math.round(speed)));
    return [acc & 0xff, lo(p), hi(p), 0, 0, lo(s), hi(s)];
  }

  writePos(id, pos, speed, acc, opts = {}) {
    return this.write(id, REG.ACC, this.posBytes(pos, speed, acc), opts);
  }

  syncPos(targets, acc, opts = {}) {
    return this.syncWrite(
      REG.ACC,
      7,
      targets.map((t) => ({ id: t.id, bytes: this.posBytes(t.pos, t.speed, acc) })),
      opts,
    );
  }

  setTorque(id, on, opts = {}) {
    return this.write(id, REG.TORQUE, [on ? 1 : 0], opts);
  }

  // Goal = present position, then torque on: holds without jumping.
  async hold(id, speed, acc, opts = {}) {
    const d = await this.read(id, REG.PRESENT_POS, 2, opts);
    const pos = fromSignMag(u16(d[0], d[1]), 15);
    await this.writePos(id, pos, speed, acc, opts);
    await this.setTorque(id, true, opts);
    return pos;
  }

  async withEeprom(id, fn, lockId = id) {
    await this.write(id, REG.LOCK, [0]);
    try {
      return await fn();
    } finally {
      await sleep(20);
      await this.write(lockId, REG.LOCK, [1]).catch(() => {});
    }
  }

  // The servo switches ID as soon as it takes the write, so its reply may come back under either ID.
  // Don't wait for that reply; confirm the change by pinging the new ID instead.
  async changeId(oldId, newId) {
    await this.write(oldId, REG.LOCK, [0]);
    await this.write(oldId, REG.ID, [newId], { reply: false });
    await sleep(60);
    try {
      await this.ping(newId, { timeout: 100 });
    } catch {
      await this.write(oldId, REG.LOCK, [1]).catch(() => {});   // didn't take: relock under the old ID
      throw new Error(`Servo ${oldId} did not answer as ${newId} after the ID change`);
    }
    await this.write(newId, REG.LOCK, [1]);
  }

  setMode(id, mode) {
    return this.withEeprom(id, () => this.write(id, REG.MODE, [mode]));
  }

  setOffset(id, value) {
    const v = toSignMag(Math.round(value), 11);
    return this.withEeprom(id, () => this.write(id, REG.OFFSET, [lo(v), hi(v)]));
  }

  // Position limits enforced by the servo itself (registers 9-12, EEPROM). 0..4095 = no limit.
  setAngleLimits(id, min, max) {
    const a = clampPos(min), b = clampPos(max);
    if (a >= b) throw new Error(`Servo ${id}: min limit ${a} must be below max ${b}`);
    return this.withEeprom(id, () => this.write(id, REG.MIN_LIMIT, [lo(a), hi(a), lo(b), hi(b)]));
  }

  async calibrateCenter(id) {
    await this.withEeprom(id, () => this.write(id, REG.TORQUE, [CALIBRATE_CMD]));
    await sleep(100);
  }
}

export const posToDeg = (pos) => ((pos - CENTER) * 360) / STEPS_PER_REV;
export const degToPos = (deg) => clampPos(CENTER + (deg * STEPS_PER_REV) / 360);
