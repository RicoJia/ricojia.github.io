// Carries packets between the page and the robot over Bluetooth. Knows nothing about the page.
(function (root) {
  const Protocol = typeof module !== "undefined" ? require("./protocol.js") : root.Protocol;
  // ble_link/gatt_server.py has the same ones
  const SERVICE_UUID = "6d756d62-6c65-0001-8000-00805f9b34fb";
  const INFO_UUID = "6d756d62-6c65-0002-8000-00805f9b34fb";
  const UPLINK_UUID = "6d756d62-6c65-0003-8000-00805f9b34fb";
  const DOWNLINK_UUID = "6d756d62-6c65-0004-8000-00805f9b34fb";
  const HEADER_BYTES = 4;
  const RECONNECT_TIMEOUT_MS = 8000;

  // 1. connect(accessCode) lets the user pick the robot, logs in, and throws if either fails. If the
  //    last login worked, it connects to the same robot again instead of searching for it.
  // 2. onPacket(packet) gets every packet from the robot, also those during the login.
  // 3. onStatus(text) gets what to tell the user while connecting.
  // 4. onDisconnect() runs when the connection ends, also after a failed login.
  class BluetoothTransport {
    constructor({ onPacket, onStatus, onDisconnect }) {
      this.onPacket = onPacket;
      this.onStatus = onStatus;
      this.onDisconnect = onDisconnect;
      this.mustTakeControl = false; // only one phone can connect
      this.hasCamera = false; // far too slow for video
      this.device = null;
      this.mustPickDevice = true;
      this.uplink = null; // set while logged in
      this.resolveLogin = null;
      // A device keeps its listeners between connections, so always add the same function
      this.handleDisconnect = () => {
        this.uplink = null;
        this.onDisconnect();
      };
    }

    static isSupported() {
      return Boolean(navigator.bluetooth);
    }

    get isConnected() {
      return this.uplink !== null;
    }

    async connect(accessCode) {
      const service = await (await this.connectDevice()).getPrimaryService(SERVICE_UUID);
      this.onStatus("Tap Pair if the iPhone asks");
      const info = await (await service.getCharacteristic(INFO_UUID)).readValue();
      if (info.getUint8(0) !== Protocol.PROTOCOL_VERSION)
        throw new Error("robot speaks protocol version " + info.getUint8(0));
      const uplink = await service.getCharacteristic(UPLINK_UUID);
      const downlink = await service.getCharacteristic(DOWNLINK_UUID);
      downlink.addEventListener("characteristicvaluechanged", (event) => {
        const value = event.target.value;
        this.receive(new Uint8Array(value.buffer, value.byteOffset, value.byteLength));
      });
      await downlink.startNotifications();
      let answer = await this.login(uplink, accessCode, 2000);
      if (!answer) {
        // The robot's Bluetooth service remembers a paired phone's old subscription and ignores
        // a repeated one. Unsubscribing first makes it a new one.
        this.onStatus("Connecting again...");
        await downlink.stopNotifications();
        await downlink.startNotifications();
        answer = await this.login(uplink, accessCode, 8000);
      }
      if (!answer) throw new Error("the robot didn't answer the login");
      const { isAccepted, remainingLockoutSeconds } = answer;
      if (!isAccepted) {
        throw new Error(
          remainingLockoutSeconds
            ? `too many wrong codes, wait ${remainingLockoutSeconds} s`
            : "wrong code",
        );
      }
      this.uplink = uplink;
      this.mustPickDevice = false;
    }

    // Returns the connected GATT server. If this fails, the next call searches for the robot.
    async connectDevice() {
      if (this.mustPickDevice) {
        this.onStatus('Pick "mumble"...');
        this.device = await navigator.bluetooth.requestDevice({
          filters: [{ services: [SERVICE_UUID] }],
        });
        this.device.addEventListener("gattserverdisconnected", this.handleDisconnect);
        this.onStatus("Connecting...");
        return this.device.gatt.connect();
      }
      this.mustPickDevice = true;
      this.onStatus("Connecting to the same robot...");
      // iOS itself would wait forever for a robot that is out of reach
      const { gatt } = this.device;
      let timer = null;
      const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => {
          gatt.disconnect();
          reject(new Error("the robot is out of reach. Tap Connect to search for it"));
        }, RECONNECT_TIMEOUT_MS);
      });
      return Promise.race([gatt.connect(), timeout]).finally(() => clearTimeout(timer));
    }

    disconnect() {
      if (this.device && this.device.gatt.connected) this.device.gatt.disconnect();
    }

    send(packet) {
      return write(this.uplink, packet);
    }

    // Returns the robot's answer, or null if there is none within timeoutMs.
    async login(uplink, accessCode, timeoutMs) {
      const answer = new Promise((resolve) => {
        this.resolveLogin = resolve;
        setTimeout(() => resolve(null), timeoutMs);
      });
      await write(uplink, Protocol.packLogin(accessCode));
      return answer;
    }

    receive(packet) {
      // The answer to a login fits in one packet
      if (packet[0] === Protocol.MESSAGE_TYPES.LOGIN_RESULT && this.resolveLogin)
        this.resolveLogin(Protocol.parseLoginResult(packet.subarray(HEADER_BYTES)));
      this.onPacket(packet);
    }
  }

  async function write(characteristic, bytes) {
    if (characteristic.writeValueWithoutResponse)
      await characteristic.writeValueWithoutResponse(bytes);
    else await characteristic.writeValue(bytes);
  }

  if (typeof module !== "undefined") module.exports = BluetoothTransport;
  else root.BluetoothTransport = BluetoothTransport;
})(this);
