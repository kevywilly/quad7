// Serial transport for the Feetech STS protocol.
// Every transaction goes through one queue so packets never overlap on the bus.
// "Urgent" jobs (hold/stop) jump ahead of polling.

import { EventEmitter } from 'node:events';
import { SerialPort } from 'serialport';

export class TimeoutError extends Error {
  constructor(id) {
    super(`No reply from servo ${id}`);
    this.code = 'TIMEOUT';
  }
}

export class Bus extends EventEmitter {
  constructor({ timeoutMs = 30 } = {}) {
    super();
    this.port = null;
    this.path = null;
    this.baudRate = null;
    this.timeoutMs = timeoutMs;
    this.rx = Buffer.alloc(0);
    this.waiter = null;
    this.lastTx = null;
    this.queue = [];
    this.urgent = [];
    this.running = false;
  }

  get isOpen() {
    return !!this.port && this.port.isOpen;
  }

  open(path, baudRate) {
    return new Promise((resolve, reject) => {
      const port = new SerialPort({ path, baudRate, autoOpen: false });
      port.open((err) => {
        if (err) return reject(err);
        this.port = port;
        this.path = path;
        this.baudRate = baudRate;
        port.on('data', (d) => this._onData(d));
        port.on('close', () => {
          this.port = null;
          this.emit('close');
        });
        port.on('error', (e) => this.emit('error', e));
        resolve();
      });
    });
  }

  close() {
    return new Promise((resolve) => {
      const port = this.port;
      this.port = null;
      if (!port || !port.isOpen) return resolve();
      port.close(() => resolve());
    });
  }

  // Send one instruction packet; resolves with the status packet (or null if no reply expected).
  txrx(id, instruction, params = [], { reply = true, timeout = this.timeoutMs, urgent = false } = {}) {
    return this._enqueue(() => this._txrx(id, instruction, params, reply, timeout), urgent);
  }

  _enqueue(fn, urgent) {
    return new Promise((resolve, reject) => {
      (urgent ? this.urgent : this.queue).push({ fn, resolve, reject });
      this._pump();
    });
  }

  async _pump() {
    if (this.running) return;
    this.running = true;
    while (this.urgent.length || this.queue.length) {
      const job = this.urgent.shift() || this.queue.shift();
      try {
        job.resolve(await job.fn());
      } catch (e) {
        job.reject(e);
      }
    }
    this.running = false;
  }

  async _txrx(id, instruction, params, reply, timeout) {
    if (!this.isOpen) throw new Error('Not connected');
    const length = params.length + 2;
    const body = [id, length, instruction, ...params];
    const checksum = ~body.reduce((a, b) => a + b, 0) & 0xff;
    const packet = Buffer.from([0xff, 0xff, ...body, checksum]);

    this.rx = Buffer.alloc(0);
    this.lastTx = packet;
    await new Promise((resolve, reject) => {
      this.port.write(packet, (err) => {
        if (err) return reject(err);
        this.port.drain((err2) => (err2 ? reject(err2) : resolve()));
      });
    });
    if (!reply) return null;

    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.waiter = null;
        reject(new TimeoutError(id));
      }, timeout);
      this.waiter = {
        id,
        done: (pkt) => {
          clearTimeout(timer);
          this.waiter = null;
          resolve(pkt);
        },
      };
      this._parse();
    });
  }

  _onData(data) {
    this.rx = Buffer.concat([this.rx, data]);
    this._parse();
  }

  // Status packet: FF FF ID LEN ERR PARAMS... CHK
  _parse() {
    while (this.waiter) {
      const start = this.rx.indexOf(Buffer.from([0xff, 0xff]));
      if (start < 0) {
        if (this.rx.length && this.rx[this.rx.length - 1] === 0xff) this.rx = this.rx.subarray(-1);
        else this.rx = Buffer.alloc(0);
        return;
      }
      if (start > 0) this.rx = this.rx.subarray(start);
      if (this.rx.length >= 3 && this.rx[2] === 0xff) {       // FF FF FF: skip one header byte
        this.rx = this.rx.subarray(1);
        continue;
      }
      if (this.rx.length < 4) return;
      const length = this.rx[3];
      if (length < 2) {
        this.rx = this.rx.subarray(1);
        continue;
      }
      const total = length + 4;
      if (this.rx.length < total) return;

      const pkt = this.rx.subarray(0, total);
      let sum = 0;
      for (let i = 2; i < total - 1; i++) sum += pkt[i];
      if ((~sum & 0xff) !== pkt[total - 1]) {
        this.rx = this.rx.subarray(1);
        continue;
      }
      this.rx = this.rx.subarray(total);
      if (this.lastTx && pkt.equals(this.lastTx)) continue;   // echo on half-duplex adapters
      if (pkt[2] !== this.waiter.id) continue;
      this.waiter.done({ id: pkt[2], error: pkt[4], params: [...pkt.subarray(5, total - 1)] });
      return;
    }
  }
}
