// BLE link messages and statistics; mirrors ble_link/protocol.py. No page or Bluetooth code.
(function (root) {
  const SERVICE = "6d756d62-6c65-0001-8000-00805f9b34fb";
  const INFO = "6d756d62-6c65-0002-8000-00805f9b34fb";
  const UPLINK = "6d756d62-6c65-0003-8000-00805f9b34fb";
  const DOWNLINK = "6d756d62-6c65-0004-8000-00805f9b34fb";
  const T = { LOGIN_RESULT: 0, POSE: 1, ECHO: 2, CORRECTION: 3, WAYPOINTS: 4, ROUTE: 5, SCAN: 6, MAP: 7,
    DRIVE: 16, LOGIN: 18, COMMAND: 19, ADD_WAYPOINT: 20, REMOVE_WAYPOINT: 21 };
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

  // A waypoint's number is its place in the list, from 1.
  function parseWaypoints(bytes) {
    const view = viewOf(bytes), waypoints = [];
    for (let at = 1; at + 11 <= bytes.length; at += 11) {
      waypoints.push({ ...pose2d(view, at), hasHeading: bytes[at + 10] === 1 });
    }
    return { isDriving: bytes[0] === 1, waypoints };
  }

  function parseRoute(bytes) {
    const view = viewOf(bytes), points = [];
    for (let at = 0; at + 4 <= bytes.length; at += 4) {
      points.push({ x: view.getInt16(at, true) / 100, y: view.getInt16(at + 2, true) / 100 });
    }
    return points;
  }

  const mm = (meters) => Math.round(meters * 1000);

  function packAddWaypoint(x, y, yaw) {
    const bytes = new Uint8Array(HEADER_BYTES + 10), view = viewOf(bytes);
    bytes.set([T.ADD_WAYPOINT, 0, 0, 1]);
    view.setInt32(4, mm(x), true);
    view.setInt32(8, mm(y), true);
    view.setInt16(12, Math.round(Math.atan2(Math.sin(yaw), Math.cos(yaw)) / YAW_STEP), true);
    return bytes;
  }

  function packRemoveWaypoint(x, y) {
    const bytes = new Uint8Array(HEADER_BYTES + 8), view = viewOf(bytes);
    bytes.set([T.REMOVE_WAYPOINT, 0, 0, 1]);
    view.setInt32(4, mm(x), true);
    view.setInt32(8, mm(y), true);
    return bytes;
  }

  const isSamePlace = (a, b) => Math.hypot(a.x - b.x, a.y - b.y) < 0.002;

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

  // Left on the turn stick goes to the robot's left, also when backing up, as in a car and as on
  // the gamepad. A robot that backs up while turning counterclockwise goes to its right.
  const steer = (v, turn) => (v < 0 ? -turn : turn);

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
      this.startMs = nowMs; this.bytes = 0; this.lost = 0;
      this.roundTrips = []; this.lastPacketNumber = null;
    }
    addPacket(packet) {
      this.bytes += packet.length;
      if (this.lastPacketNumber !== null) this.lost += (packet[1] - this.lastPacketNumber - 1) & 255;
      this.lastPacketNumber = packet[1];
    }
    addRoundTrip(ms) {
      this.roundTrips.push(ms);
      if (this.roundTrips.length > 300) this.roundTrips.shift();
    }
    summary(nowMs) {
      const sorted = [...this.roundTrips].sort((a, b) => a - b);
      const at = (q) => sorted.length ? Math.round(sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]) : "-";
      return {
        kbps: Math.round((this.bytes * 8) / (nowMs - this.startMs) * 10) / 10,
        rtt_p50: at(0.5), rtt_p95: at(0.95), lost: this.lost,
      };
    }
  }

  const api = { SERVICE, INFO, UPLINK, DOWNLINK, T, parsePose, parseScan, parseCorrection, parseMap, parseWaypoints, parseRoute, packAddWaypoint, packRemoveWaypoint, isSamePlace, steer, packDrive, packLogin, parseLoginResult, packCommand, STOP: 1, ENABLE_NAVIGATION: 2, CLEAR_WAYPOINTS: 3, VERSION: 4, Reassembler, Stats, THUMB_DOWN: 1 };
  if (typeof module !== "undefined") module.exports = api; else root.Link = api;
})(this);
