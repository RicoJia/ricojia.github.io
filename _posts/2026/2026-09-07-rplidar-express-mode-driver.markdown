---
layout: post
title: "[Mumble Robot] RPLidar A1 Driver: Express Mode, Capsule Decoding and Sample Timing"
date: 2026-09-07 13:19
subtitle: Express Capsules, Angle Correction, Sweep Start, Sample Time Line Fit, Gyro Deskewing, Line Snapping
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
  - mumble-robot
---

## Introduction

This robot uses a Slamtec RPLidar A1. It talks to us over a serial line and streams measurements back. We have our own driver, which closely follows the official one ([Slamtec's SDK](https://github.com/Slamtec/rplidar_sdk); all SDK links below are pinned at commit `99478e5`). Our code is in `mumble_drivers`, on branch `MUMB-6/lidar-motor-express-mode`.

Update: the driver has since moved to Boost mode (capsules of 96 samples, about 12 ms apart, about 1130 samples per turn) and 1440 bins of 0.25°, and it now deskews each scan with the gyro. That's the last section, checked against branch `MUMB-7/lidar-timestamp-and-deskew` (`2233e32`). The decoding steps below describe Express mode.

The lidar reports this device info: model code `0x18` (A1 series, 12 m range), firmware 1.25, hardware 5. It lists 3 scan modes:

- **Mode 0: Standard**
    - Sample rate: 2,000/s
    - Answer type: `0x81`
- **Mode 1: Express** (what we use)
    - Sample rate: 4,000/s
    - Answer type: `0x82`
- **Mode 2: Boost**
    - Sample rate: 8,000/s
    - Answer type: `0x84`

Two kinds of code numbers show up here, and they overlap, so don't mix them up:

- **Answer types** label what the lidar sends back. In [`sl_lidar_cmd.h`](https://github.com/Slamtec/rplidar_sdk/blob/master/sdk/include/sl_lidar_cmd.h), the answer carrying the 84-byte packets of 32 samples ("capsules") is `0x82`.
- **Commands** are what we send. Express scan is `0x82` (firmware 1.17+), and asking for the mode list (`GET_LIDAR_CONF`) is `0x84` (firmware 1.24+).
- In our driver: `CMD_EXPRESS_SCAN = 0x82`, `RESP_EXPRESS_SCAN = 0x82`, and `EXPRESS_MODE_ID = 1` (`rplidar_serial_driver.hpp`). The firmware minimums are from the SDK, not checked on the robot.

---

## How The Lidar Streams

In short, the lidar just streams bytes nonstop.

- Its head spins steadily, about 6 turns/s.
- It measures at a fixed rate: nominally 4000 samples/s. Ours measures 272 µs per sample, so about 3700/s.
- It sends capsule after capsule without pausing: 32 samples × 272 µs = 8.7 ms per capsule, so about 115 capsules per second.

We use Express mode, described in [a section of Slamtec's interface protocol document (LR001)](https://cdn.robotshop.com/media/r/rpk/rb-rpk-07/pdf/lr001_slamtec_rplidar_protocol_v2.2_en.pdf):

- The lidar sends 84-byte packets ("capsules"). A capsule contains 32 samples; one sample is one laser distance measurement.
- A sample takes 2.5 bytes (20 bits): a distance (14 bits) and an angle correction (6 bits).
- A sample's angle is rebuilt as `start angle + k × step − correction`.

### Why Express Is Faster

The bottleneck is the serial link, not the laser.

- At 115200 baud, a byte takes 10 bits on the wire (start + 8 data + stop), so the link carries 11520 bytes/s.
- The old Standard format uses 5 bytes per sample, each with a full angle. So at most about 2300 samples/s fit.
- Express uses 84 bytes for 32 samples, about 2.6 bytes per sample. 4000 samples/s needs about 10500 bytes/s, so it fits.
- Per turn, on our recording that is about 19 capsules, so 32 × 19 ≈ 608 samples per turn, roughly 0.58° per sample.

### The Angle Correction

There is a fixed sideways offset `b` between the laser emitter and the spin axis. So the direction the head points and the direction from the spin center to the hit differ, by a variable angle:

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/mumble-lidar/emitter-offset.png" height="600" alt="Offset emitter: the bearing offset delta = arctan(b/d) is large for a near hit and small for a far hit"/>
    </figure>
</p>
</div>

- This `δ = arctan(b/d)` is what lets the beam's angle be read as if it truly came from the spin center. It is large up close and near zero far away.
- The raw correction comes from the lidar directly: **we read it from the bytes and don't compute it.** The decoder only subtracts it.
- **What I observed in the recording** (38,944 samples):
    - Samples at the same distance carry the same correction, to within one 1/8° step.
    - The correction rises steadily from 4.1° at 0.4 m to 7.75° beyond 4 m.
    - Beyond 0.5 m, a curve fit gives `correction ≈ 8.05° − 1.44° / d`, with `d` in meters (RMS residual 0.05°).
    - **This is NOT a rule, and nothing in the driver uses it.** It's a correlation in the data, not documented by Slamtec.
- One interpretation of this observation:
    - The angle we compute is where the spinning head points.
    - If the laser leaves the head offset sideways from the spin axis by `b`, a hit at range `d` appears at a slightly different angle from the center. The difference is roughly `b/d` radians. 1.44° = 0.025 rad, so `b ≈ 2.5 cm` (unverified: I haven't measured the head).
    - The 8.05° part is a second, fixed offset: the angle between the head's zero mark and where the beam actually points. So `correction ≈ 8.05° − δ`.
- What if we skip the correction? The whole scan rotates by about 7.5° (about 40 cm sideways at 3 m). Shapes also bend, because near and far points get rotated by different amounts (4.1° at 0.4 m vs 7.75° far away).

---

## Capsule Layout

Each capsule is:

- Bytes 0–1: sync marks and the checksum.
- Bytes 2–3: the angle where this capsule starts.
- Bytes 4–83: 16 groups of 5 bytes ("cabins"), each holding 2 samples, so 32 samples per capsule.

A capsule's start angle is larger than the last one's, until it passes 360° and starts again near 0°.

In the SDK, this layout is [defined here](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/include/sl_lidar_cmd.h#L200-L221). Our decoder is `ExpressCapsuleDecoder` in `mumble_drivers/include/mumble_drivers/rplidar_driver.hpp`.

---

## Step 1: Decoding A Capsule

1. **Find where a capsule starts.**
    - Byte 0's top 4 bits are always `0xA` and byte 1's are always `0x5`.
    - Why: the serial line is a plain byte stream. If we start reading mid-packet, this tells us where the next packet begins.
    - In the SDK, these two bytes are checked [here](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/src/dataunpacker/unpacker/handler_capsules.cpp#L115) and [here](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/src/dataunpacker/unpacker/handler_capsules.cpp#L128); when they don't match, the byte is skipped.
    - Ours: `starts_with_sync_marks`, called from `RplidarDriver::read_next_valid_capsule` (`rplidar_serial_driver.cpp`). When out of step, it slides forward one byte at a time until the sync nibbles line up.
2. **Check the bytes arrived intact (checksum).**
    - **The low 4 bits of bytes 0 and 1** together form one byte, the checksum. **It must equal bytes 2–83 combined with XOR.**
    - If it doesn't match, the capsule is thrown away. The decoder also drops the capsule it was holding (step 4), because that one needed this capsule's start angle.
    - SDK: [L146–L155](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/src/dataunpacker/unpacker/handler_capsules.cpp#L146-L155). Ours: `matches_capsule_checksum`.
3. **Read the start angle and the restart flag.** ([SDK reference](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/src/dataunpacker/unpacker/handler_capsules.cpp#L167))
    - Bytes 2–3 are a 16-bit number. The low 15 bits are the start angle in 1/64°.
    - The top bit (bit 15) means "the lidar just started or restarted scanning". When it is set, the capsule held from before is dropped, because the two don't connect.
4. **Hold the capsule until the next one arrives.** ([SDK reference](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/src/dataunpacker/unpacker/handler_capsules.cpp#L262))
    - A capsule gives only its start angle. Where its 32 samples end is the next capsule's start angle.
    - Therefore a capsule is decoded one capsule late: 32 samples × 272 µs ≈ 8.7 ms.
5. **Spread the 32 samples evenly between the two start angles.**
    - Angle span = next start − this start. Add 360° if the turn wrapped past 0°.
    - Example: on our recording a capsule spans about 18.7°, so the step is about 0.58°.
6. **Unpack each sample's distance (14 bits) and angle correction (6 bits).** A cabin holds two 16-bit distance words and one extra byte.
    - **Distance:** the top 14 bits of each word, in 1/4 mm, so 0 to about 16 m. A value of 0 means no return.
        - Are the two distance words distances at two angles? Yes. Each word is one sample: cabin `j` holds samples `2j` and `2j+1`, one step (about 0.58°) apart.
    - **Angle correction:** 6 bits in 1/8°, so 0 to 7.875°. ([SDK reference](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/src/dataunpacker/unpacker/handler_capsules.cpp#L225-L238))
        - Its 2 high bits are the distance word's bottom 2 bits.
        - Its 4 low bits are half of the extra byte: the low half for the first sample, the high half for the second.
    - Why split this way: it packs 2 samples into 5 bytes (2 × 20 bits = 40 bits).
    - The correction is subtracted from the evenly spread angle.
    - Worked example, one cabin `0B 39 07 38 DD`:
        - First word: bytes `0B 39`, little endian, so `0x390B`. Distance = `0x390B` with the low 2 bits cleared (`0x3908` = 14600), /4, so 3650 mm.
        - Correction: the low nibble of the extra byte, `0xD` = 13, plus `0x390B`'s low 2 bits (3) shifted up by 4 = 48, gives 61. /8 gives 7.625°.
        - The fit above predicts 7.66° at 3.65 m.
7. **Wrap to 0–360° and mark the start of each sweep (one turn).** ([SDK reference](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/src/dataunpacker/unpacker/handler_capsules.cpp#L234))
    - Angles outside 0–360° get 360° added or removed.
    - The node later turns each sample's angle into its time within the sweep. That only works if a sweep's angles run 0 → 360° in measurement order.
    - The SDK marks "new turn" where the evenly spread (uncorrected) angle passes 0°. But a far wall gets a 7.6° correction, so those first samples land at about 353° and go into the last bins, with a time one whole sweep (about 168 ms) too late.
        - Turning at 1.3 rad/s, that rotates those points by about 1.3 × 0.168 = 0.22 rad = 12.5°, about 65 cm at 3 m.
    - Therefore, ours starts a sweep where the uncorrected angle reaches 7.875°, the largest correction. After correction, the sweep's first samples land near 0°.
    - Near returns still slip through: their correction is small (4.1° at 0.4 m), so at the end of a sweep a few of them pass 360° and wrap to 0–4°.
        - The decoder marks those `belongs_to_next_sweep`: angle past the sweep start + 7.875° − correction ≥ 360°.
        - The serial driver (`RplidarDriver::get_scan`) holds them and adds them to the next sweep, right after its first point, where their angle-based time is right.
    - Same 10 s raw recording from the parked robot, 62 full sweeps:

    | | SDK-style start (uncorrected 0°) | Start at 7.875° | Plus carry to next sweep |
    |---|---|---|---|
    | First sample of a sweep, after correction | ~354° | ~1° | ~1° |
    | Returns a whole sweep late, per sweep: median (max) | 9 (10) | 2 (2) | 0 (0) |

    <div style="text-align: center;">
    <p align="center">
        <figure>
            <img src="/img/mumble-lidar/sweep-start-before-after.png" height="600" alt="Sweep start before and after: starting at 7.875 deg uncorrected moves the late returns from 9 to 2"/>
        </figure>
    </p>
    </div>

8. **Output.**
    - Each sample leaves as an angle in degrees, a distance in mm, and the new-sweep / next-sweep flags.
    - Signal strength: Express doesn't send one. The SDK fills in a fixed `0x2F` (47) for any return ([SDK reference](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/src/dataunpacker/unpacker/handler_capsules.cpp#L251)). We do the same; nothing downstream reads it.
    - The node (`rplidar_node.cpp`) puts the samples into 720 half-degree bins (about one sample per bin) and publishes `/scan/raw`.
        - Returns outside the range limits are dropped. If two samples land in one bin, the closer one is kept.

---

## Step 2: Estimating Each Sample's Time

We fit a line to capsule arrivals over the last 256 capsules (about 2 s). This is `SampleTimeEstimator` in `rplidar_driver.hpp`.

1. The lidar sends no timestamps. The only clock event is when a capsule arrives on the Pi.
2. The lidar sends capsules at a perfectly steady rate, but arrival times on the Pi jitter by a few ms (USB, scheduling).
3. Therefore, we line-fit: take each capsule's number (0, 1, 2, …) and the time it arrived on the Pi, and fit `arrival time = first arrival + capsule number × capsule period` by least squares.
    - This gives a smoothed arrival time for the latest capsule, and the real capsule period: 272 µs per sample on our A1, not the specified 250 µs.
    - If capsules are dropped, the gap in arrival time advances the capsule number to match.
    - The window can be long because the sample rate comes from the lidar's ranging clock, not the motor, so it doesn't drift with motor speed.
4. Each sample's time is counted back from the latest capsule's smoothed arrival:
    - minus the latest capsule's transmit time on the wire (84 bytes × 10 bits / 115200 ≈ 7.3 ms), which puts us at its last sample,
    - minus one sample period for each sample after this one: the rest of the held capsule, plus all 32 of the latest capsule. For sample `k` of the held capsule, that's `63 − k` periods.
5. In the published scan, `header.stamp` is the time of the sweep's first sample, and `scan_time` is the sweep's duration. Each bin's time follows from its angle (see "Two Clocks" below).
6. Result: the stamp jitter went from 2.06 ms to 0.15 ms. Times still run late by a constant few ms of USB latency, which isn't known and isn't subtracted. But the spacing within a sweep is accurate to well under 1 ms.

### Two Clocks: Steady Time vs ROS Time

One subtle point is clocking.

- The steady clock is useful for timing measurements because it never jumps backward and isn't affected by system clock corrections.
- ROS time is useful for synchronizing messages across nodes, but it can jump, pause, or run at a different speed in simulation.
- So the driver times every sample on the steady clock (each capsule's arrival is read with `std::chrono::steady_clock`) and converts to ROS time only when it publishes a `LaserScan`.

For one turn:

- **Start time** is the time of the sweep's first sample (steady clock). That's where the uncorrected angle reaches 7.875° (step 7 above), so after correction it sits near 0°.
- **End time** is the time of the first sample of the next turn (steady clock), so `scan_time = end − start ≈ 0.14 s`.
- **Publish time** is when the node reads both clocks. Their difference converts the start time into `header.stamp` on the ROS clock: `stamp = ros_now − (steady_now − start)`.

The bins are spaced by `time_increment = ±scan_time / 1440`.

- It's negative on our inverted mount (`inverted: true` in `configs/rplidar.yaml`), because bin angles then run against the lidar's rotation, so bin 0 is measured last.
- So a bin's time is:
    - not inverted: `t(bin i) = stamp + (i + 0.5) × time_increment`
    - inverted: `t(bin i) = stamp + scan_time + (i + 0.5) × time_increment`

`/scan/deskewed` is stamped at mid-turn with `time_increment = 0`, because every point has already been moved to that moment (see the deskewing section below).

---

## Before And After

Standard on `main` vs Express, robot still, 20 s per mode:

| | Standard | Express |
|---|---|---|
| Bins | 360 × 1° | 720 × 0.5° |
| Returns per scan, median | 169 | **389** |
| Scans per second | 6.91 | 6.94 |

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/mumble-lidar/standard-vs-express.png" height="400" alt="One scan in Standard mode (168 returns) next to one in Express mode (393 returns)"/>
    </figure>
</p>
</div>

Note: the 6.94 scans/s here would mean 144 ms sweeps, but the 10 s sweep-start recording above shows about 168 ms sweeps (about 6 turns/s, 19 capsules per turn). The two recordings may have had different motor speeds; I haven't checked.

---

## Step 3: Deskewing With The Gyro

We are moving motion distortion correction (deskewing) into the lidar driver, using the IMU gyro. Here is an example.

### Setup

Suppose:

- One lidar revolution takes 140 ms.
- The robot's angular velocity is 1.3 rad/s.
- The robot's forward velocity is 0.3 m/s.

Each lidar measurement contains:

- Angle
- Range
- Intensity: Boost, like Express, doesn't send one. The driver fills in the SDK's fixed 47 for any return, so this field carries no information.
- Measurement time, from the line fit in the timing section above.

### How Much Does the Robot Move During One Revolution?

During one revolution, the robot rotates by

$$
\begin{gather*}
\Delta\theta = 1.3 \times 0.14 = 0.182\ \text{rad} = 10.43^\circ
\end{gather*}
$$

and translates by

$$
\begin{gather*}
\Delta x = 0.3 \times 0.14 = 4.2\ \text{cm}
\end{gather*}
$$

### Integrating the Gyro

The IMU runs at 125 Hz, so its measurements are 8 ms apart. To get how much the robot has rotated by the time of measurement `i`, we integrate the angular velocity:

$$
\begin{gather*}
\Delta\theta_i = \int_{t_{\text{ref}}}^{t_i} \omega(t)\,dt
\end{gather*}
$$

- Which `ω`: the gyro's yaw rate in `base_link`. The gyro reading is rotated from the IMU frame into `base_link` with the IMU mount from TF, then only the yaw component is kept.
- How it's integrated: with the trapezoid rule between gyro samples (`GyroYawHistory::integrate_turn` in `mumble_utils/scan_deskew.hpp`). The rates at the turn's start and end are interpolated.
- If the gyro has a gap over 50 ms anywhere in the turn, or the laser mount isn't in TF yet, the driver doesn't deskew. `/scan/deskewed` then carries the raw scan, and the driver warns every 5 s.

One nuanced point: we choose the middle of the revolution as the reference time. This way, no measurement is more than half a revolution (70 ms) away from the reference.

$$
\begin{gather*}
t_{\text{ref}} = t_{\text{start}} + \frac{T}{2}
\end{gather*}
$$

Because of that, translation moves a point by at most 0.3 × 0.07 = 2.1 cm, while rotation moves a point 2 m away by up to 18 cm (below). That's why the driver corrects rotation only, with the gyro. There's a second reason: odometry would feed the scan odometer's own errors back into its input.

### Correcting One Point

Suppose the first laser measurement detects a point 2 m directly ahead:

$$
\begin{gather*}
p_i = \begin{bmatrix} 2 \\ 0 \end{bmatrix}
\end{gather*}
$$

By the middle of the scan, the robot has turned left by 1.3 × 0.07 = 0.091 rad = 5.21°. The integral runs backward in time (`t_i` is before `t_ref`), so `Δθ_i = −5.21°`. From the robot's new perspective, that same point is now slightly to the right.

Assuming the lidar is centered on the robot (the driver also accounts for the lidar's mount offset, from TF):

$$
\begin{gather*}
p_i' = \begin{bmatrix} \cos\Delta\theta_i & -\sin\Delta\theta_i \\ \sin\Delta\theta_i & \cos\Delta\theta_i \end{bmatrix} p_i
\end{gather*}
$$

Substituting:

$$
\begin{gather*}
p_i' = \begin{bmatrix} \cos(-5.21^\circ) & -\sin(-5.21^\circ) \\ \sin(-5.21^\circ) & \cos(-5.21^\circ) \end{bmatrix} \begin{bmatrix} 2 \\ 0 \end{bmatrix} \approx \begin{bmatrix} 1.992 \\ -0.182 \end{bmatrix}
\end{gather*}
$$

That's an **18.2 cm lateral correction** for a single point!

- With the mount offset, the rotation is applied about the spin center, not the lidar: the driver moves the point into `base_link`, rotates it there, and moves it back (`deskew_points`).
- The figure below shows the same idea around a whole room. Points measured before mid-turn rotate one way, points after it the other way, and the 70 ms point stays in place. For example, a point 55 ms from mid-turn rotates by 1.3 × 0.055 = 0.0715 rad = 4.10°.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/mumble-lidar/deskew-one-point.png" height="500" alt="Deskewing a 140 ms sweep at 1.3 rad/s: points before mid-turn rotate clockwise, points after rotate counterclockwise, and the 70 ms point stays"/>
    </figure>
</p>
</div>

### Putting Points Back Into Bins

Now we need to put the corrected points into angular bins for publishing. The driver publishes 1440 angular bins, and each bin covers

$$
\begin{gather*}
\frac{360^\circ}{1440} = 0.25^\circ
\end{gather*}
$$

After deskewing, each point has a new angle, so its bin is

$$
\begin{gather*}
i = \left\lfloor \frac{\theta - \theta_{\min}}{\Delta\theta_{\text{bin}}} \right\rfloor
\end{gather*}
$$

- The driver bins the moved samples themselves, each with its own time, not the raw scan's bins.
- Collisions can happen: after the correction, two points can land in the same bin. When they do, we keep the closest return.
- Bins can also stay empty, since Boost mode gives about 1130 samples per revolution for 1440 bins.
    - In `/scan/deskewed`, empty bins stay empty.
    - In `/scan/raw`, they don't: with `angle_compensate` on (the default), each empty bin copies the nearest filled neighbor's range.

### Publishing

Finally, we publish the scan. The driver now publishes two topics:

| Topic | `header.stamp` | `time_increment` |
|---|---|---|
| `/scan/raw` | start of the revolution | time between bins |
| `/scan/deskewed` | middle of the revolution | 0 |

`time_increment` is 0 for `/scan/deskewed` because all its points are as seen at one time, so the scan odometer and the localizer don't deskew it again.

For bag replays, `scan_deskew_node` does the same deskewing on a recorded `/scan/raw`. The bag no longer has the individual samples, so it takes each return at its bin's center angle and bin time.

---

## Step 4 (After The Driver): Line Snapping

Line snapping runs after deskewing, in both the ICP odometer and the localizer (`snap_lines` in `icp_odometer.yaml`, `snap_scan_lines` in `mumble_global_localizer.yaml`, both on). It's `snap_ranges_to_lines` in `mumble_utils/scan_line_snap.hpp`, checked against `97c0a2a` on branch `MUMB-6/fix2-line-snapping`.

Why: range noise makes a straight wall come out as a band about 1–1.5 cm thick. Snapping moves the returns on a straight wall onto one line. It runs after deskewing, so the lines land where the walls are.

1. **Get laser-frame points:** `p_i = [r cos θ, r sin θ]`. Bins with no return (0, negative or NaN) are skipped and pass through unchanged.
2. **Separate objects.** Before fitting any line, we cut the scan into pieces, so a door edge or a chair in front of a wall isn't joined to the wall.
    - We compute the distance `d` between neighboring returns. If `d > max(0.08 m, 4 r Δθ)`, a new piece starts.
    - `Δθ` is the angle between those two returns, so empty bins between them count, and `r` is the range of the second return. `r Δθ` is the spacing between neighboring beams at that range.
    - The threshold grows with range, so it works for near and far objects alike. Pieces with fewer than 5 returns are dropped.
3. **Split into straight runs (Ramer–Douglas–Peucker).**
    - We draw the chord from the first return of a piece to its last, then find the return farthest from that chord.
    - If it's off by more than the tolerance, we split there and repeat on both halves. The two halves share the split return.
    - Tolerance = `max(0.02 m, 0.01 r̄)`, where `r̄` is the run's mean range. So it's 2 cm up to 2 m and 10 cm at 10 m, growing with range like the range noise.
4. **Fit a line to each straight run** by 2D PCA (orthogonal least squares): the line goes through the run's mean, along the main axis of its scatter.
5. **Reject unreliable lines and outliers.**
    - A run with fewer than 5 returns, or under 12 cm long along the fitted line, isn't a line.
    - Next, we drop returns farther from the line than their own tolerance (corner or edge returns of the next surface), then refit on the rest. That refit still needs at least 5 returns.
6. **Snap each point onto the line along its own beam**, because the beam angle is exact and the range is the noisy part. With `n` the line's unit normal, `c` a point on the line (its center) and `u` the beam's unit direction:

    $$
    \begin{gather*}
    r' = \frac{n^T c}{n^T u} = \frac{n^T c}{\cos\beta}
    \end{gather*}
    $$

    - `β` is the angle between the beam and the line's normal: 0 when the beam hits the wall head-on.
    - A return where two runs meet goes to whichever line it moves least to reach.
7. **Guard grazing beams.** At grazing angles the denominator goes to 0, so `r'` blows up.
    - We keep the original range when `|cos β| < 1e-6`.
    - The main guard, though, is that we also keep it whenever the move would exceed the return's own tolerance, or `r' ≤ 0`.

Returns on no line pass through unchanged.

Work in progress (uncommitted on that branch): deskewing and snapping are moving into one `ScanCorrector` node in `mumble_drivers`, which takes `/scan/raw` and the gyro and publishes `/scan/corrected`.

---

## What This Driver Does NOT Do

- It doesn't remove the USB latency from the stamps; all times run late by the same few ms.
- It doesn't use the correction-vs-distance fit; the correction is always read from the bytes.
- It doesn't correct for translation during a turn: at 0.3 m/s that's at most 2.1 cm from mid-turn.
