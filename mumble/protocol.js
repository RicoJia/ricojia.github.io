// Packs and unpacks the phone's messages; mirrors phone_link/protocol.py. No page or Bluetooth code.
(function (root) {
  const PROTOCOL_VERSION = 4;
  const MESSAGE_TYPES = {
    LOGIN_RESULT: 0,
    POSE: 1,
    CORRECTION: 3,
    WAYPOINTS: 4,
    ROUTE: 5,
    SCAN: 6,
    MAP: 7,
    MAP_NAMES: 8,
    SWITCH_MAP_RESULT: 2,
    DRIVER: 9,
    CAMERA_ANSWER: 10,
    MAP_UPDATES_ENABLED: 11,
    RELOCALIZING: 12,
    SENSOR_STATUS: 13,
    DRIVE: 16,
    LOGIN: 18,
    COMMAND: 19,
    ADD_WAYPOINT: 20,
    REMOVE_WAYPOINT: 21,
    SET_ROBOT_POSE: 22,
    SWITCH_MAP: 23,
    TAKE_CONTROL: 24,
    OPEN_CAMERA: 25,
    CLOSE_CAMERA: 26,
    SET_MAP_UPDATES: 27,
    REQUEST_MAP: 28,
  };
  // Who drives, as seen by the browser that gets the DRIVER message
  const DRIVERS = { NOBODY: 0, YOU: 1, ANOTHER: 2 };
  const COMMANDS = { STOP: 1, ENABLE_NAVIGATION: 2, CLEAR_WAYPOINTS: 3 };
  const HEADER_BYTES = 4;
  const WAYPOINT_BYTES = 11;
  const ROUTE_POINT_BYTES = 4;
  const SCAN_POSE_BYTES = 10;
  const MAP_INFO_BYTES = 16;
  const RANGE_STEP_M = 0.05;
  const YAW_STEP_RAD = 1e-4;
  // The robot compares positions in whole mm
  const SAME_PLACE_DISTANCE_M = 0.002;

  function parsePlanarPose(view, offset) {
    return {
      x: view.getInt32(offset, true) / 1000,
      y: view.getInt32(offset + 4, true) / 1000,
      yaw: view.getInt16(offset + 8, true) * YAW_STEP_RAD,
    };
  }

  const viewBytes = (bytes) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  function parsePose(bytes) {
    const view = viewBytes(bytes);
    return {
      ...parsePlanarPose(view, 4),
      linearSpeed: view.getInt16(14, true) / 1000,
      turnRate: view.getInt16(16, true) / 1000,
      cpuTemperature: bytes[20] || null, // in °C, unknown if 0
      batteryPercent: bytes[21] <= 100 ? bytes[21] : null, // unknown if 255
    };
  }

  function parseScan(bytes) {
    const rangeSteps = bytes.subarray(SCAN_POSE_BYTES);
    return {
      pose: parsePlanarPose(viewBytes(bytes), 0),
      ranges: Array.from(rangeSteps, (steps) => steps * RANGE_STEP_M),
    };
  }

  function parseCorrection(bytes) {
    const view = viewBytes(bytes);
    return { mapNumber: view.getUint16(0, true), ...parsePlanarPose(view, 2) };
  }

  // A waypoint's number is its place in the list, from 1.
  function parseWaypoints(bytes) {
    const view = viewBytes(bytes);
    const waypoints = [];
    for (let offset = 1; offset + WAYPOINT_BYTES <= bytes.length; offset += WAYPOINT_BYTES) {
      waypoints.push({ ...parsePlanarPose(view, offset), hasHeading: bytes[offset + 10] === 1 });
    }
    return { isNavigating: bytes[0] === 1, waypoints };
  }

  function parseRoute(bytes) {
    const view = viewBytes(bytes);
    const route = [];
    for (let offset = 0; offset + ROUTE_POINT_BYTES <= bytes.length; offset += ROUTE_POINT_BYTES) {
      route.push({
        x: view.getInt16(offset, true) / 100,
        y: view.getInt16(offset + 2, true) / 100,
      });
    }
    return route;
  }

  const isSamePlace = (a, b) => Math.hypot(a.x - b.x, a.y - b.y) < SAME_PLACE_DISTANCE_M;

  async function inflate(bytes) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  async function parseMap(bytes) {
    const view = viewBytes(bytes);
    const width = view.getUint16(2, true);
    const height = view.getUint16(4, true);
    const packedLevels = await inflate(bytes.slice(MAP_INFO_BYTES));
    const levels = new Uint8Array(width * height); // 0 = unknown, 1 = free, 2 = occupied
    for (let i = 0; i < levels.length; i++) levels[i] = (packedLevels[i >> 2] >> (2 * (i & 3))) & 3;
    return {
      mapNumber: view.getUint16(0, true),
      width,
      height,
      levels,
      resolution: view.getUint16(6, true) / 1000,
      originX: view.getInt32(8, true) / 1000,
      originY: view.getInt32(12, true) / 1000,
    };
  }

  function parseMapNames(bytes) {
    const [currentName, ...names] = new TextDecoder().decode(bytes).split("\n");
    return { currentName, names };
  }

  const parseSwitchMapResult = (bytes) => ({
    isSwitched: bytes[0] === 1,
    text: new TextDecoder().decode(bytes.subarray(1)),
  });

  const parseSensorStatus = (bytes) => ({
    isImuWorking: bytes[0] === 1,
    isLidarWorking: bytes[1] === 1,
    isPositionKnown: bytes[2] === 1,
    isMotorBoardWorking: bytes[3] === 1,
  });

  // What to tell the user, one line each. A sensorStatus of null is unknown.
  function describeProblems(sensorStatus, isRelocalizing) {
    const problems = [];
    if (sensorStatus) {
      const { isImuWorking, isLidarWorking, isPositionKnown, isMotorBoardWorking } = sensorStatus;
      if (!isImuWorking) problems.push("IMU is frozen or unplugged. Replug it, then tap Go");
      if (!isLidarWorking) problems.push("Lidar sends no data. Check its cable, then tap Go");
      if (!isMotorBoardWorking) problems.push("Motor board doesn't answer");
      // Without the IMU or the lidar, this is only a consequence
      if (!isPositionKnown && isImuWorking && isLidarWorking)
        problems.push("Odometry sends no position");
    }
    if (isRelocalizing) problems.push("Relocalizing, the position may be wrong");
    return problems;
  }

  const parseCameraAnswer = (bytes) => ({
    requestNumber: bytes[0],
    isOpen: bytes[1] === 1,
    text: new TextDecoder().decode(bytes.subarray(2)),
  });

  // Left on the turn stick goes to the robot's left, also when backing up, as in a car and as on
  // the gamepad. A robot that backs up while turning counterclockwise goes to its right.
  const computeTurnRate = (linearSpeed, turnInput) => (linearSpeed < 0 ? -turnInput : turnInput);

  const toThousandths = (value) => Math.round(value * 1000);

  // Every uplink message goes in one packet; only the long OPEN_CAMERA wouldn't fit in BLE's.
  function createPacket(messageType, payloadBytes, packetNumber = 0) {
    const packet = new Uint8Array(HEADER_BYTES + payloadBytes);
    packet.set([messageType, packetNumber & 255, 0, 1]);
    return packet;
  }

  function packDrive(packetNumber, timeMs, linearSpeed, turnRate, isThumbDown, lastPacketNumber) {
    const packet = createPacket(MESSAGE_TYPES.DRIVE, 10, packetNumber);
    const view = viewBytes(packet);
    view.setUint32(4, timeMs >>> 0, true);
    view.setInt16(8, toThousandths(linearSpeed), true);
    view.setInt16(10, toThousandths(turnRate), true);
    packet[12] = isThumbDown ? 1 : 0;
    packet[13] = lastPacketNumber;
    return packet;
  }

  function packText(messageType, text) {
    const bytes = new TextEncoder().encode(text);
    const packet = createPacket(messageType, bytes.length);
    packet.set(bytes, HEADER_BYTES);
    return packet;
  }

  const packLogin = (accessCode) => packText(MESSAGE_TYPES.LOGIN, accessCode);
  const packSwitchMap = (mapName) => packText(MESSAGE_TYPES.SWITCH_MAP, mapName);

  const packTakeControl = () => createPacket(MESSAGE_TYPES.TAKE_CONTROL, 0);

  // The robot repeats the request number in its answer.
  function packOpenCamera(requestNumber, offer) {
    const bytes = new TextEncoder().encode(offer);
    const packet = createPacket(MESSAGE_TYPES.OPEN_CAMERA, 1 + bytes.length);
    packet[HEADER_BYTES] = requestNumber;
    packet.set(bytes, HEADER_BYTES + 1);
    return packet;
  }

  const packCloseCamera = () => createPacket(MESSAGE_TYPES.CLOSE_CAMERA, 0);

  const packRequestMap = () => createPacket(MESSAGE_TYPES.REQUEST_MAP, 0);

  function packCommand(command) {
    const packet = createPacket(MESSAGE_TYPES.COMMAND, 1);
    packet[HEADER_BYTES] = command;
    return packet;
  }

  function packSetMapUpdates(isEnabled) {
    const packet = createPacket(MESSAGE_TYPES.SET_MAP_UPDATES, 1);
    packet[HEADER_BYTES] = isEnabled ? 1 : 0;
    return packet;
  }

  function packPlanarPose(messageType, x, y, yaw) {
    const packet = createPacket(messageType, 10);
    const view = viewBytes(packet);
    view.setInt32(4, toThousandths(x), true);
    view.setInt32(8, toThousandths(y), true);
    view.setInt16(12, Math.round(Math.atan2(Math.sin(yaw), Math.cos(yaw)) / YAW_STEP_RAD), true);
    return packet;
  }

  const packAddWaypoint = (x, y, yaw) => packPlanarPose(MESSAGE_TYPES.ADD_WAYPOINT, x, y, yaw);
  const packSetRobotPose = (x, y, yaw) => packPlanarPose(MESSAGE_TYPES.SET_ROBOT_POSE, x, y, yaw);

  function packRemoveWaypoint(x, y) {
    const packet = createPacket(MESSAGE_TYPES.REMOVE_WAYPOINT, 8);
    const view = viewBytes(packet);
    view.setInt32(4, toThousandths(x), true);
    view.setInt32(8, toThousandths(y), true);
    return packet;
  }

  function parseLoginResult(bytes) {
    return {
      isAccepted: bytes[0] === 1,
      remainingLockoutSeconds: viewBytes(bytes).getUint16(1, true),
    };
  }

  // Joins packets back into messages; a new first fragment discards the old message.
  class MessageReassembler {
    constructor() {
      this.fragmentsByType = {};
    }
    addPacket(packet) {
      const [type, , fragmentIndex, fragmentCount] = packet;
      const fragments =
        fragmentIndex === 0 ? (this.fragmentsByType[type] = []) : this.fragmentsByType[type] || [];
      if (fragmentIndex !== fragments.length || fragmentIndex >= fragmentCount) {
        this.fragmentsByType[type] = [];
        return null;
      }
      fragments.push(packet.slice(HEADER_BYTES));
      if (fragments.length < fragmentCount) return null;
      this.fragmentsByType[type] = [];
      const payload = new Uint8Array(
        fragments.reduce((byteCount, fragment) => byteCount + fragment.length, 0),
      );
      let offset = 0;
      for (const fragment of fragments) {
        payload.set(fragment, offset);
        offset += fragment.length;
      }
      return { type, payload };
    }
  }

  const Protocol = {
    PROTOCOL_VERSION,
    MESSAGE_TYPES,
    COMMANDS,
    DRIVERS,
    parseLoginResult,
    parsePose,
    parseCorrection,
    parseWaypoints,
    parseRoute,
    parseScan,
    parseMap,
    parseMapNames,
    parseSwitchMapResult,
    parseCameraAnswer,
    parseSensorStatus,
    describeProblems,
    packDrive,
    packLogin,
    packCommand,
    packTakeControl,
    packOpenCamera,
    packCloseCamera,
    packAddWaypoint,
    packRemoveWaypoint,
    packSetRobotPose,
    packSwitchMap,
    packSetMapUpdates,
    packRequestMap,
    computeTurnRate,
    isSamePlace,
    MessageReassembler,
  };
  if (typeof module !== "undefined") module.exports = Protocol;
  else root.Protocol = Protocol;
})(this);
