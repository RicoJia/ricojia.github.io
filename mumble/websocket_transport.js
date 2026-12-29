// Carries packets between the page and the robot over WiFi. Has the same functions as
// BluetoothTransport.
(function (root) {
  const Protocol = typeof module !== "undefined" ? require("./protocol.js") : root.Protocol;
  const CONNECT_TIMEOUT_MS = 8000;

  class WebSocketTransport {
    constructor({ onPacket, onStatus, onDisconnect }) {
      this.onPacket = onPacket;
      this.onStatus = onStatus;
      this.onDisconnect = onDisconnect;
      this.mustTakeControl = true; // several browsers can connect, but only one drives
      this.hasCamera = true;
      this.isConnected = false;
      this.socket = null;
    }

    static isSupported() {
      return true;
    }

    // Resolves once the robot accepted the access code. Otherwise, the robot closes the
    // connection and gives the reason.
    connect(accessCode) {
      this.onStatus("Connecting...");
      const scheme = location.protocol === "https:" ? "wss:" : "ws:";
      const address = `${scheme}//${location.host}/ws?protocol=${Protocol.PROTOCOL_VERSION}`;
      const socket = new WebSocket(address);
      socket.binaryType = "arraybuffer";
      this.socket = socket;
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          reject(new Error("the robot didn't answer"));
          socket.close();
        }, CONNECT_TIMEOUT_MS);
        socket.onopen = () => socket.send(Protocol.packLogin(accessCode));
        socket.onmessage = (event) => {
          const packet = new Uint8Array(event.data);
          if (packet[0] === Protocol.MESSAGE_TYPES.LOGIN_RESULT) {
            clearTimeout(timer);
            this.isConnected = true;
            resolve();
          }
          this.onPacket(packet);
        };
        socket.onclose = (event) => {
          clearTimeout(timer);
          reject(new Error(event.reason || "can't reach the robot"));
          const wasConnected = this.isConnected;
          this.isConnected = false;
          if (wasConnected) this.onDisconnect();
        };
      });
    }

    disconnect() {
      if (this.socket) this.socket.close();
    }

    async send(packet) {
      this.socket.send(packet);
    }
  }

  if (typeof module !== "undefined") module.exports = WebSocketTransport;
  else root.WebSocketTransport = WebSocketTransport;
})(this);
