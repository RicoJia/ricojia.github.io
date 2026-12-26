---
layout: post
title: "[Mumble Robot] Camera Pipeline"
date: 2026-10-01 13:19
subtitle: IMX519, RPi ISP, MJPEG Over TCP, nsenter, H264 Over RTSP, WiFi Bandwidth
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - mumble-robot
---

Mumble's camera is an Arducam IMX519 on a Raspberry Pi 4. It went through two versions:

- **Version 1, MJPEG through ROS** (`MUMB-13/1-camera-driver`, `fe42759`): the Pi encodes JPEGs, a ROS node publishes them, and the wireless relay carries them to the laptop.
- **Version 2, H264 over RTSP** (`MUMB-14/further-camera-improvements`, `9bcc57d`): mediamtx streams H264 straight to the laptop, outside ROS.

Steps 1–2 are the same in both.

---

## Version 1: MJPEG Through ROS

**Step 1 - The sensor captures light.** Each pixel on the IMX519 sits under a red, green or blue filter, so it records one color only. The filters repeat in a 2×2 RGGB block (a Bayer pattern), which has two greens because our eyes are most sensitive to green. The raw 10-bit values go over the MIPI CSI-2 ribbon cable into the Pi's RAM.

**Step 2 - The Pi's image signal processor (ISP) turns them into a picture.** This is dedicated hardware, so it costs no CPU. It:

- fills in the two missing colors at each pixel from its neighbors (demosaicing)
- corrects white balance, removes noise and sharpens
- resizes the image (and can flip it)
- converts the colors to YUV420, not RGB: brightness at full resolution, color at a quarter, which is half the size of RGB and what JPEG and H264 encoders take as input

`libcamera` tunes the ISP every frame (exposure, gain, white balance gains).

**Step 3 - The CPU compresses each frame into a JPEG.** `libcamera-vid --codec mjpeg` does this in software with libjpeg. This is the only step that costs real CPU, so resolution, fps and JPEG quality are the knobs: at 640x480, 15 fps, quality 50 it took about 9% of a core. The branch now runs 640x480 at 10 fps and quality 35 (`configs/arducam_imx519.yaml`).

The result is MJPEG: a stream of independent JPEG photos. Each frame can be decoded alone, so losing one doesn't hurt the next. H264 and H265 instead store most frames as changes from earlier ones, which makes them much smaller (H265 smaller again than H264), but a lost frame breaks the ones that depend on it.

**Step 4 - `libcamera-vid` runs on the host, not in our container.** It serves the MJPEG stream on TCP port 18519, and the camera node connects to it.

- The ROS 2 Humble container ships `libcamera` 0.1.0. The Pi host has 0.3.2, which matches its kernel (6.6). With the old version, the container finds 0 cameras (`Unable to acquire a Unicam instance`).
- Therefore the node starts it through `sudo nsenter -t 1 -m -- libcamera-vid ...`: this runs `libcamera-vid` in the host's filesystem (the mount namespace of PID 1), so it loads the host's libcamera. It works because the container is privileged.

**Step 5 - The camera node cuts the byte stream into JPEGs** (`arducam_imx519_node.cpp`, `jpeg_stream.hpp`).

- TCP delivers a continuous stream of bytes. It doesn't keep image boundaries: one read can end in the middle of a JPEG or hold several.
- JPEGs have markers we can search for: `FF D8` starts an image and `FF D9` ends it.
- After each read, the node finds the last `FF D9`, then the last `FF D8` before it, and publishes that JPEG on `/camera/image_raw/compressed`. Older complete JPEGs in the buffer are dropped, so we always publish the newest one.
- Bytes after the last `FF D9` are the start of the next image, so they stay in the buffer for the next read.
- The node does NOT compress anything. It forwards the JPEGs `libcamera-vid` made.

It also publishes an uncalibrated `/camera/camera_info` once a second.

---

## Version 2: H264 Over RTSP

Version 2 replaces Steps 3–5:

**Step 3 - Encode H264 in hardware.** The Pi 4 has a hardware H264 encoder, so the CPU only moves buffers. Because frames are stored as changes, 960x540 at 30 fps fits in about 1.3–2 Mbps. A full frame goes out every second (`rpiCameraIDRPeriod: 30`), so a lost packet smears the picture for at most 1 s.

**Step 4 - Serve it with mediamtx** (`mumble_drivers/configs/mediamtx.yml`). mediamtx runs the camera, the encoder and an RTSP server on port 8554 in one container. It ships its own libcamera, so there's no more `nsenter`.

**Step 5 - Decode on the laptop.** `camera_stream_node` (in `mumble_ground_station`) pulls `rtsp://10.77.0.2:8554/camera` over TCP, decodes it with FFmpeg and publishes `/camera/image_raw`. The stream never goes through ROS or the wireless relay.

### Why RTSP?

1. **Plain RTP** has no server and no reconnect, and the robot would have to know the laptop's address. With RTSP the laptop just connects, and reconnects when the robot comes back.
2. **WebRTC** on its own is a lot of work on the ROS side, and mediamtx gives it to us anyway (`http://<robot>:8889/camera` in a browser).
3. **Keeping H264 inside ROS** won't work: our relay drops frames on purpose (10 Hz limit, short queue), and H264 frames depend on the earlier ones. MJPEG survived the drops only because every frame stands alone.

---

## WiFi Bandwidth

From the Pi to the laptop, my WiFi carries about **48 Mbps, or 6 MB/s**.

- **How I tested:** a small Python script on the Pi sent data over TCP as fast as it could for 10 s. The laptop counted what arrived each second: 36 to 55 Mbps, 48.1 on average. (The script isn't in the repo.)
- **Path:** Pi WiFi (signal -62 dBm) → router → laptop WiFi (5 GHz, 80 MHz channel). WireGuard wasn't up during the test, so this went over the LAN. WireGuard would cost a few percent more.
- **Budget:** a 3 Mbps camera stream plus scans and `/tf` is under 10% of the link. The current stream is 2 Mbps, so even 1080p at 15 fps should fit easily (not tested).
