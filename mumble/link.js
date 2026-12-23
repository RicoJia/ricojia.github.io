// BLE link messages and statistics; mirrors ble_link/protocol.py. No page or Bluetooth code.
(function (root) {
  const SERVICE = "6d756d62-6c65-0001-8000-00805f9b34fb";
  const INFO = "6d756d62-6c65-0002-8000-00805f9b34fb";
  const UPLINK = "6d756d62-6c65-0003-8000-00805f9b34fb";
  const DOWNLINK = "6d756d62-6c65-0004-8000-00805f9b34fb";
  const T = { LOGIN_RESULT: 0, POSE: 1, ECHO: 2, CORRECTION: 3, SCAN: 4, MAP: 5, FILLER: 6, DRIVE: 16, REPORT: 17, LOGIN: 18, COMMAND: 19 };
  const YAW_STEP = 1e-4;
  const HEADER_BYTES = 4;

  function pose2d(view, at) {
    return {
      x: view.getInt32(at, true) / 1000,
      y: view.getInt32(at + 4, true) / 1000,
      yaw: view.getInt16(at + 8, true) * YAW_STEP,
    };
  }

  const viewOf = (bytes) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  function parsePose(bytes) {
    const view = viewOf(bytes);
    return {
      ...pose2d(view, 4),
      v: view.getInt16(14, true) / 1000,
      w: view.getInt16(16, true) / 1000,
      battery: view.getUint16(18, true) / 1000,
    };
  }

  function parseScan(bytes) {
    return { pose: pose2d(viewOf(bytes), 0), ranges: Array.from(bytes.subarray(10), (s) => s * 0.05) };
  }

  function parseCorrection(bytes) {
    const view = viewOf(bytes);
    return { mapId: view.getUint16(0, true), ...pose2d(view, 2) };
  }

  async function inflate(bytes) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  async function parseMap(bytes) {
    const view = viewOf(bytes);
    const width = view.getUint16(2, true);
    const height = view.getUint16(4, true);
    const packed = await inflate(bytes.slice(16));
    const cells = new Uint8Array(width * height);
    for (let i = 0; i < cells.length; i++) cells[i] = (packed[i >> 2] >> (2 * (i & 3))) & 3;
    return {
      mapId: view.getUint16(0, true), width, height, cells,
      resolution: view.getUint16(6, true) / 1000,
      originX: view.getInt32(8, true) / 1000,
      originY: view.getInt32(12, true) / 1000,
    };
  }

  function packDrive(packetNumber, timeMs, v, w, flags, lastPacketNumber) {
    const bytes = new Uint8Array(HEADER_BYTES + 10);
    const view = viewOf(bytes);
    bytes.set([T.DRIVE, packetNumber & 255, 0, 1]);
    view.setUint32(4, timeMs >>> 0, true);
    view.setInt16(8, Math.round(v * 1000), true);
    view.setInt16(10, Math.round(w * 1000), true);
    bytes[12] = flags;
    bytes[13] = lastPacketNumber;
    return bytes;
  }

  function packReport(text) {
    const data = new TextEncoder().encode(text);
    const step = 100;
    const count = Math.ceil(data.length / step);
    return Array.from({ length: count }, (_, i) => {
      const part = data.subarray(i * step, (i + 1) * step);
      const bytes = new Uint8Array(HEADER_BYTES + part.length);
      bytes.set([T.REPORT, i, i, count]);
      bytes.set(part, HEADER_BYTES);
      return bytes;
    });
  }

  function packLogin(code) {
    return Uint8Array.from([T.LOGIN, 0, 0, 1, ...new TextEncoder().encode(code)]);
  }

  function packCommand(command) {
    return Uint8Array.from([T.COMMAND, 0, 0, 1, command]);
  }

  function parseLoginResult(bytes) {
    return { accepted: bytes[0] === 1, secondsLocked: viewOf(bytes).getUint16(1, true) };
  }

  // Joins fragments; a new first fragment discards the old message.
  class Reassembler {
    constructor() { this.parts = {}; }
    add(packet) {
      const [type, , index, count] = packet;
      const parts = index === 0 ? (this.parts[type] = []) : this.parts[type] || [];
      if (index !== parts.length || index >= count) { this.parts[type] = []; return null; }
      parts.push(packet.slice(HEADER_BYTES));
      if (parts.length < count) return null;
      this.parts[type] = [];
      const payload = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
      let at = 0;
      for (const part of parts) { payload.set(part, at); at += part.length; }
      return { type, payload };
    }
  }

  class Stats {
    constructor(nowMs) {
      this.startMs = nowMs; this.bytes = 0; this.lost = 0; this.skippedWrites = 0;
      this.roundTrips = []; this.longestPoseGapMs = 0; this.counts = {};
      this.lastPacketNumber = null; this.lastPoseMs = null;
    }
    addPacket(packet) {
      this.bytes += packet.length;
      if (this.lastPacketNumber !== null) this.lost += (packet[1] - this.lastPacketNumber - 1) & 255;
      this.lastPacketNumber = packet[1];
    }
    addMessage(type, nowMs) {
      this.counts[type] = (this.counts[type] || 0) + 1;
      if (type !== T.POSE) return;
      if (this.lastPoseMs !== null) this.longestPoseGapMs = Math.max(this.longestPoseGapMs, nowMs - this.lastPoseMs);
      this.lastPoseMs = nowMs;
    }
    summary(nowMs) {
      const sorted = [...this.roundTrips].sort((a, b) => a - b);
      const at = (q) => sorted.length ? Math.round(sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]) : null;
      return {
        seconds: Math.round((nowMs - this.startMs) / 100) / 10,
        kbps: Math.round((this.bytes * 8) / (nowMs - this.startMs) * 10) / 10,
        rtt_p50: at(0.5), rtt_p95: at(0.95), rtt_max: at(1), echoes: sorted.length,
        pose_gap: Math.round(this.longestPoseGapMs), lost: this.lost, skipped_writes: this.skippedWrites,
        poses: this.counts[T.POSE] || 0, scans: this.counts[T.SCAN] || 0, maps: this.counts[T.MAP] || 0,
      };
    }
  }

  const api = { SERVICE, INFO, UPLINK, DOWNLINK, T, parsePose, parseScan, parseCorrection, parseMap, packDrive, packReport, packLogin, parseLoginResult, packCommand, STOP: 1, ENABLE_NAVIGATION: 2, VERSION: 3, Reassembler, Stats, THUMB_DOWN: 1, SPEED_TEST: 2 };
  if (typeof module !== "undefined") module.exports = api; else root.Link = api;
})(this);
