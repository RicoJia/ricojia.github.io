---
layout: post
title: "[Mumble Robot] Hardware Notes"
date: 2026-09-29 13:19
subtitle: Wave Rover Battery Voltage, ESP32 Base Feedback, Raspberry Pi Health Monitor, C++ Wireless Relay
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

---

## Raspberry Pi Health Monitor

Before, checking whether the Pi was overheating meant SSHing in. Now `hardware_status_node.py` (on `MUMB-12/3-hardware-status`) reads the Pi's health once a second and shows it in RViz, above the map, next to the battery:

```
bat11.6V|73%|62C|cpu35%|1800MHz|mem42%
```

That's battery voltage and charge, CPU temperature, CPU load, clock speed and memory use (example values). Any active throttle flags go on a second line.

### Where do the numbers come from?

1. **Docker starts the node.** The `mumble_hardware_status` container runs `mumble_drivers/launch/hardware_status.launch.py`, which loads `configs/hardware_status.yaml` (`publish_rate_hz: 1.0`).
2. **Once a second, it reads plain files** that Linux and the Pi firmware keep up to date:

    | What            | File                                                    | Unit           |
    | --------------- | ------------------------------------------------------- | -------------- |
    | Temperature     | `/sys/class/thermal/thermal_zone0/temp`                 | m°C, so ÷ 1000 |
    | Clock speed     | `/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq` | kHz, so ÷ 1000 |
    | Throttle flags  | `/sys/devices/platform/soc/soc:firmware/get_throttled`  | bit flags      |
    | CPU load        | `/proc/stat`                                            | ticks          |
    | Memory          | `/proc/meminfo`                                         | kB             |

3. **It grades them and publishes only numbers** on `/hardware_status` (as the `raspberry_pi` status, next to the motor driver's `battery` status). Numbers are small, so they cost almost nothing on the wireless link.
4. **The ground station draws the text.** On the laptop, `robot_status_visualization_node` (in `mumble_ground_station`) turns both statuses into the `/hardware_status/marker` text that RViz shows.

### What is throttling?

**Throttling means the Raspberry Pi intentionally slows itself down to protect its hardware.** In Chinese, it's called **过热降频** ("overheating, so lower the frequency"). The Chinese name only covers heat, but the Pi also slows down when its supply voltage is too low.

The firmware reports what it's doing as bit flags in `get_throttled`. The node reads bits 0–3, which mean "happening right now" (bits 16–19 mean "happened since boot"):

| Bit | Flag              | Meaning                              |
| --- | ----------------- | ------------------------------------ |
| 0   | `UNDERVOLTAGE`    | Supply voltage is too low            |
| 1   | `FREQ_CAPPED`     | The clock is capped below its max    |
| 2   | `THROTTLED`       | The clock is lowered right now       |
| 3   | `SOFT_TEMP_LIMIT` | The soft temperature limit is active |

### What's the 1800 MHz?

It's the clock speed read from core 0 (`scaling_cur_freq`). All 4 cores on a Pi 4 share one clock, so one number covers them all. It drops when:

- **The Pi is too hot.** From 80 °C the firmware lowers the clock in steps, e.g. 1500, then 1000 MHz.
- **The supply voltage is low.** The clock gets capped too.

### How is CPU load calculated?

Linux counts how long the CPUs have spent busy and idle (`/proc/stat`). The node reads those counters twice, one second apart:

$$
\begin{gather*}
\text{CPU load}=\frac{\Delta\text{busy time}}{\Delta\text{total time}}\times100\%
\end{gather*}
$$

It's summed over all 4 cores, so one fully busy core reads 25%.

### When does it warn?

| Condition                          | Level   |
| ---------------------------------- | ------- |
| Below 70 °C, no throttle flags     | OK      |
| 70 °C or higher                    | WARN    |
| 80 °C or higher                    | ERROR   |
| Any active throttle flag           | WARN    |
| Under-voltage                      | ERROR   |
| Battery status older than 5 s      | shows `bat?` |

We warn at 70 °C so we hear about it before the firmware starts throttling at 80 °C. The text turns green, yellow or red with the worse of the Pi and battery levels.

---

## Networking: Rewriting The Comms Manager In C++

The comms manager relays ROS topics between the robot and the laptop over WiFi. We rewrote it in C++ (`MUMB-13/2-wireless-mgr-optimization`) for one reason: **the Python version ate a third of a Pi core.**

The old Python relay used 31–34% of a core, all in its main thread, to relay about 105 messages a second: `/tf` 50 Hz, `/odom` 20, the twist marker 20, the camera 15. Where did it go? In a Python benchmark with the same 5 topics:

| Work                                                  | CPU |
| ----------------------------------------------------- | --: |
| Converting each message to a Python object and back   | 27% |
| Just receiving the raw bytes (rclpy's executor)       | 17% |

After the rewrite: **3.9%**. (The same change also stopped relaying the twist marker and capped each topic at 10 Hz, so not all of that is C++.)

### Step 1 - One program, one connection

The robot and the laptop run the same program, with a different `role`. One config file, `wireless_link.yaml`, lists every topic and which way it goes.

They talk over **one TCP connection**. The robot listens on port 9876; the laptop connects to `10.77.0.2` and retries every second. **A new connection replaces the old one**, so a restarted laptop takes over right away instead of waiting for the dead connection to time out.

Why not ZMQ, like before? ZMQ in C++ needs the `libzmq3-dev` headers in the Docker image, and **the Pi has no Docker build cache**: adding them means rebuilding the image from scratch, which takes hours.

### Step 2 - Deliver the envelope, don't read the letter

Imagine you're a mailman. You don't open each envelope, read the letter, rewrite it and put it in a new envelope. You just deliver the original envelope.

The relay does the same:

1. Receive each message as serialized bytes (`GenericSubscription`).
2. Wrap them in a frame: `[4-byte length][topic name]\0[message bytes]`. The length lets the other side split the TCP byte stream back into messages.
3. Send the frame over TCP.
4. On the other side, republish the bytes as they are (`GenericPublisher`).

No message is ever converted, so the 27% is gone. `/tf` is the one exception (Step 4).

### Step 3 - Send at most 10 Hz per topic

The robot needs high-rate data internally. The laptop only displays it, so 10 updates a second is plenty, and fewer messages means less CPU and WiFi.

| Topic                   | Robot rate | Sent to laptop |
| ----------------------- | ---------: | -------------: |
| Camera                  |      15 Hz |         ~10 Hz |
| `/odom`                 |      20 Hz |         ~10 Hz |
| `odom → base_link` (`/tf`) | 50 Hz   |         ~10 Hz |
| `map → odom` (`/tf`)    |      20 Hz |         ~10 Hz |
| `/map`, `/tf_static`    |       Once | Once, plus on every reconnect |

Odometry and localization still run at their full rates on the robot. Only the WiFi copy is thinned.

#### Timing jitter

Say the camera publishes at exactly 10 Hz, one frame every 100 ms. Linux scheduling means frames arrive a little early or late. A strict "at least 100 ms apart" rule would drop every frame that's 2 ms early, which can be half of them.

So the limiter keeps a fixed schedule (0, 100, 200 ms, ...) and lets a message through **up to 20% of a period (20 ms) early**:

| Arrival | Next slot | Decision |
| ------: | --------: | -------- |
|    0 ms |      0 ms | Send     |
|   98 ms |    100 ms | Send (2 ms early) |
|  201 ms |    200 ms | Send     |
|  295 ms |    300 ms | Send (5 ms early) |
|  340 ms |    400 ms | Drop (60 ms early) |
|  399 ms |    400 ms | Send     |

Each send moves the slot forward by exactly 100 ms, so the long-run rate never goes over 10 Hz. After a gap longer than 100 ms, the schedule restarts from now.

### Step 4 - Treat each TF transform separately

`/tf` carries two different transforms in one topic:

- `odom → base_link`, 50 Hz, from odometry
- `map → odom`, 20 Hz, from the localizer

One 10 Hz limit on the whole topic would mostly pass `odom → base_link`, the more frequent one, and starve `map → odom`. RViz would see the robot move but its map pose barely update.

So each **child frame** (`base_link`, `odom`) gets its own 10 Hz allowance, and the whole `/tf` topic can go over 10 Hz. When only some transforms in a message are due, the relay rebuilds the message with just those; otherwise it forwards the bytes as they are.

### Step 5 - Don't let messages pile up

Imagine Mumble drives into a spot with bad WiFi. The camera keeps producing images, but the link can't send them fast enough. Without a limit, they pile up, and RViz ends up showing where the robot was several seconds ago.

So the relay never waits:

| Situation                                                      | What happens |
| -------------------------------------------------------------- | ------------ |
| No connection                                                  | Drop the message |
| 10 frames already waiting behind the 256 KB TCP send buffer    | Drop the new message |
| Otherwise                                                      | Queue it; the I/O thread sends it |

256 KB is about 1 s of camera plus scan, so **a stalled link never blocks the ROS callbacks, and the backlog stays under about 1 s.** Note that it drops the *new* message and keeps the older queued ones.

A separate I/O thread does all the socket work, and sends small frames like `/gamepad/cmd_vel` immediately instead of batching them (`TCP_NODELAY`).

### Step 6 - Reconnect on its own

Over WiFi a connection can die silently, and TCP alone may take minutes to notice. So both sides send tiny "I'm alive" messages (heartbeats):

- Every 2 s, send an empty heartbeat frame.
- After 10 s with nothing received, close the connection (a fixed constant, not a config setting).
- The laptop retries every second.
- On every new connection, resend `/map` and `/tf_static` first.

Why resend those two? They're latched: the map server publishes the map once at startup. Without the resend, a restarted laptop would have no map, and the old relay needed the robot side restarted too. So latched topics skip the rate limit and the queue limit, and the relay keeps the last 4 messages of each to resend. (Why 4 rather than 1: probably because `/tf_static` can come from more than one publisher. Not verified.)

### Step 7 - Republish with the right QoS

Camera, scan, `/odom` and the status marker are republished **best effort**. RViz's displays had to switch to Best Effort too: a Reliable subscriber doesn't receive from a best-effort publisher.

Every 5 s the relay reports drops. "No peer connected" is logged once, until a peer connects. "Link stalled" is logged only if the same connection lasted the whole 5 s, so drops during a reconnect don't raise false alarms.

### Before And After

| | Before | After |
| --- | --- | --- |
| Language | Python | C++ |
| Transport | ZMQ, two sockets | One TCP connection |
| Relay CPU | 31–34% of a core | 3.9% |
| Messages | Converted to Python objects | Forwarded as bytes |
| Rate to laptop | Full topic rate | At most 10 Hz per topic (per child frame on `/tf`) |
| Stalled link | — | Backlog capped at about 1 s |
| Restarted laptop | Robot side also needed a restart | Map resent on reconnect |
