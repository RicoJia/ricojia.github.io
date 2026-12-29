// Shows the robot's camera in a video element. The page's own connection only carries the request
// and its answer; the video comes straight from the robot's camera server over WebRTC.
(function (root) {
  const Protocol = root.Protocol;
  const ANSWER_TIMEOUT_MS = 10000;
  const OLD_PICTURE_MS = 500;
  const MAX_LATENESS_MS = 300;
  const REOPEN_AFTER_LATE_MS = 2000;
  // A finger that moves less than this taps
  const DRAG_START_PX = 8;
  // The robot's and the browser's clocks may drift apart by this much
  const CLOCK_DRIFT = 2e-4;

  // 1. open() asks the robot for the video, and receiveAnswer() starts it.
  // 2. onChange() runs when the window opens or closes.
  // 3. onStatus(text) gets what to tell the user.
  // 4. After a gap in the connection, the browser plays the waiting pictures fast to catch up. The
  //    class "old" hides them, and also a picture that stands still, so that nobody drives by it.
  // 5. If the pictures stay late, the window asks for the video again.
  // 6. A tap enlarges the window, and a drag moves it within its parent element.
  class CameraWindow {
    constructor(element, { send, onChange, onStatus }) {
      this.element = element;
      this.video = element.querySelector("video");
      this.send = send;
      this.onChange = onChange;
      this.onStatus = onStatus;
      this.connection = null; // set while the window is open
      this.requestNumber = 0;
      this.lastPictureMs = -Infinity; // the last one that was not late
      setInterval(() => this.markOldPicture(), 100);
      this.corner = null; // top left in the parent, once the user moved the window
      this.drag = null;
      element.addEventListener("pointerdown", (event) => this.startDrag(event));
      element.addEventListener("pointermove", (event) => this.continueDrag(event));
      element.addEventListener("pointerup", (event) => this.endDrag(event));
      element.addEventListener("pointercancel", () => (this.drag = null));
      new ResizeObserver(() => this.placeWindow()).observe(element.parentElement);
    }

    get isOpen() {
      return this.connection !== null;
    }

    async open() {
      const connection = new RTCPeerConnection();
      this.connection = connection;
      this.requestNumber = (this.requestNumber + 1) & 255;
      this.lastPictureMs = -Infinity;
      this.onChange();
      this.onStatus("Opening the camera...");
      connection.addTransceiver("video", { direction: "recvonly" });
      connection.ontrack = ({ track, receiver }) => {
        // Show each picture as soon as possible, even if the video then runs less smoothly
        if ("jitterBufferTarget" in receiver) receiver.jitterBufferTarget = 0;
        this.video.srcObject = new MediaStream([track]);
        this.video.play().catch(() => {}); // closed before the first picture
        this.watchPictures(connection);
      };
      connection.onconnectionstatechange = () => {
        if (connection.connectionState === "failed") this.fail(connection, "The camera stopped");
      };
      setTimeout(() => {
        if (this.lastPictureMs === -Infinity) this.fail(connection, "No picture from the camera");
      }, ANSWER_TIMEOUT_MS);
      try {
        await connection.setLocalDescription(await connection.createOffer());
        // Closed in the meantime
        if (connection !== this.connection) return;
        await this.send(
          Protocol.packOpenCamera(this.requestNumber, connection.localDescription.sdp),
        );
      } catch (error) {
        this.fail(connection, "Can't open the camera: " + error.message);
      }
    }

    async receiveAnswer({ requestNumber, isOpen, text }) {
      const connection = this.connection;
      if (!connection || requestNumber !== this.requestNumber) return;
      if (!isOpen) return this.fail(connection, text);
      try {
        await connection.setRemoteDescription({ type: "answer", sdp: text });
      } catch (error) {
        this.fail(connection, "Can't show the camera: " + error.message);
      }
    }

    fail(connection, text) {
      if (connection !== this.connection) return;
      this.close();
      this.onStatus(text);
    }

    // Tells the robot too, unless the connection to it is gone; it then closes the video itself.
    close(isRobotConnected = true) {
      if (!this.connection) return;
      this.connection.close();
      this.connection = null;
      this.video.srcObject = null;
      if (isRobotConnected) Promise.resolve(this.send(Protocol.packCloseCamera())).catch(() => {});
      this.onChange();
    }

    watchPictures(connection) {
      // The robot's clock isn't the browser's, so compare with the fastest picture so far
      let fastestDelayMs = Infinity;
      let lastMs = 0;
      const handlePicture = (nowMs, { rtpTimestamp }) => {
        if (connection !== this.connection) return;
        if (this.lastPictureMs === -Infinity) this.onStatus("Camera on");
        // Browsers that don't tell when the robot took the picture can't find late ones
        const delayMs = rtpTimestamp === undefined ? 0 : nowMs - rtpTimestamp / 90;
        fastestDelayMs = Math.min(delayMs, fastestDelayMs + (nowMs - lastMs) * CLOCK_DRIFT);
        lastMs = nowMs;
        if (delayMs - fastestDelayMs <= MAX_LATENESS_MS) this.lastPictureMs = nowMs;
        else if (nowMs - this.lastPictureMs > REOPEN_AFTER_LATE_MS) {
          this.close();
          this.open();
          return;
        }
        this.video.requestVideoFrameCallback(handlePicture);
      };
      this.video.requestVideoFrameCallback(handlePicture);
    }

    startDrag({ pointerId, clientX, clientY }) {
      if (this.drag) return; // a second finger
      this.element.setPointerCapture(pointerId);
      const { offsetLeft, offsetTop } = this.element;
      this.drag = { pointerId, clientX, clientY, offsetLeft, offsetTop, hasMoved: false };
    }

    continueDrag({ pointerId, clientX, clientY }) {
      const drag = this.drag;
      if (!drag || pointerId !== drag.pointerId) return;
      const dx = clientX - drag.clientX;
      const dy = clientY - drag.clientY;
      if (Math.hypot(dx, dy) >= DRAG_START_PX) drag.hasMoved = true;
      if (!drag.hasMoved) return;
      this.corner = { left: drag.offsetLeft + dx, top: drag.offsetTop + dy };
      this.placeWindow();
    }

    endDrag({ pointerId }) {
      if (!this.drag || pointerId !== this.drag.pointerId) return;
      const { hasMoved } = this.drag;
      this.drag = null;
      if (hasMoved) return;
      this.element.classList.toggle("large");
      this.placeWindow();
    }

    // Keeps the whole window inside its parent, also after the phone was turned.
    placeWindow() {
      if (!this.corner || !this.isOpen) return;
      const { element, corner } = this;
      const parent = element.parentElement;
      const clamp = (value, max) => Math.max(0, Math.min(value, max));
      const left = clamp(corner.left, parent.clientWidth - element.offsetWidth);
      const top = clamp(corner.top, parent.clientHeight - element.offsetHeight);
      Object.assign(element.style, {
        left: `${left}px`,
        top: `${top}px`,
        right: "auto",
        bottom: "auto",
      });
    }

    markOldPicture() {
      const isOld = performance.now() - this.lastPictureMs > OLD_PICTURE_MS;
      this.element.classList.toggle("old", isOld);
    }
  }

  root.CameraWindow = CameraWindow;
})(this);
