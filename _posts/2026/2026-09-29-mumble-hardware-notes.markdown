---
layout: post
title: "[Mumble Robot] Hardware Notes"
date: 2026-09-29 13:19
subtitle: Wave Rover Battery Voltage, ESP32 Base Feedback, Hardware Status
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - mumble-robot
---

## Battery Voltage

The battery voltage comes from the general base status call. `{"T":130}` ([CMD_BASE_FEEDBACK](https://www.waveshare.com/wiki/WAVE_ROVER#Chassis_Information_Feedback_-_CMD_BASE_FEEDBACK)) asks the Wave Rover's ESP32 for one status line, and the voltage is one field in it. Code: `motor_battery_driver.cpp` on `MUMB-12/4-battery-status`.

1. **Ask once a second.** A 1 s timer sends `{"T": 130}` over the same UART as the wheel commands (`/dev/ttyS0`, 115200 baud).
2. **The board replies with a `T:1001` line.**

    ```json
    {"T":1001,"L":0,"R":0,"r":-0.178,"p":-0.174,"y":5.36,"temp":80,"v":11.62259007}
    ```

    - The wiki doesn't document this reply; the format is from a real line off Mumble's board, which the unit test also uses.
    - In Waveshare's [demo firmware](https://files.waveshare.com/upload/e/e6/WAVE_ROVER_demo.zip), `L`/`R` are wheel speeds, `r`/`p`/`y` are IMU roll, pitch and yaw, and `v` is the voltage. Only `v` is used.
3. **A reader thread picks out the voltage.** It reads lines (so the blocking read doesn't hold up wheel commands), keeps only `"T":1001` lines, and parses the number after `"v":`.
4. **Volts to percent.** Linear between 9.0 V (3 cells × 3.0 V, empty) and 12.6 V (3 × 4.2 V, full), so 11.62 V ≈ 73%. This is rough: Li-ion voltage isn't linear in charge and sags under load.
5. **Publish.** A `battery` status goes to `/hardware_status`: WARN at ≤ 25% (9.9 V), ERROR at ≤ 10% (9.36 V).

---

## Why Not Continuous Mode

The board can push status on its own (`{"T":131,"cmd":1}`, off by default). We don't use it, because it can delay a wheel command by up to about 8 ms. From the demo firmware's `loop()`:

1. **One loop, one thing at a time:** read serial, wheel speeds and PID, OLED, IMU, status print, heartbeat, repeat.
2. **Commands are read only at the top of the loop.** A command that arrives just after that waits for the next pass.
3. **In continuous mode a pass takes about 8 ms.** Each pass prints a ~95-byte line; at 115200 baud (11.5 bytes/ms) that's about 8.3 ms. The 128-byte hardware send buffer fills after a line or two, so each print waits for the previous one to finish.
4. **So a wheel command waits up to about 8 ms, about 4 ms on average.** With the 1 s request, that happens at most once a second.
