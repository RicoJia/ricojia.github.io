---
layout: post
title: "[Mumble Robot] RPLidar A1 Driver: Express Mode, Capsule Decoding and Sample Timing"
date: 2026-09-13 13:19
subtitle: Express Capsules, Angle Correction, Sweep Start, Sample Time Line Fit
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
---

## Introduction

This robot uses a Slamtec RPLidar A1. It talks to us over a serial line and streams measurements back. We have our own driver, which closely follows the official one ([Slamtec's SDK](https://github.com/Slamtec/rplidar_sdk); all SDK links below are pinned at commit `99478e5`). Our code is in `mumble_drivers`, on branch `MUMB-6/lidar-motor-express-mode`.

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
        <img src="/img/mumble-lidar/emitter-offset.png" height="400" alt="Offset emitter: the bearing offset delta = arctan(b/d) is large for a near hit and small for a far hit"/>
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

## Capsule Layout

Each capsule is:

- Bytes 0–1: sync marks and the checksum.
- Bytes 2–3: the angle where this capsule starts.
- Bytes 4–83: 16 groups of 5 bytes ("cabins"), each holding 2 samples, so 32 samples per capsule.

A capsule's start angle is larger than the last one's, until it passes 360° and starts again near 0°.

In the SDK, this layout is [defined here](https://github.com/Slamtec/rplidar_sdk/blob/99478e5fb90de3b4a6db0080acacd373f8b36869/sdk/include/sl_lidar_cmd.h#L200-L221). Our decoder is `ExpressCapsuleDecoder` in `mumble_drivers/include/mumble_drivers/rplidar_driver.hpp`.

## Decoding A Capsule, Step By Step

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

## Estimating Each Sample's Time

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
5. In the published scan, `header.stamp` is the time of the sweep's first sample, and `scan_time` is the sweep's duration. Each bin's time follows from its angle: `t(bin i) = stamp + (i + 0.5) × time_increment`.
6. Result: the stamp jitter went from 2.06 ms to 0.15 ms. Times still run late by a constant few ms of USB latency, which isn't known and isn't subtracted. But the spacing within a sweep is accurate to well under 1 ms.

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

## What This Driver Does NOT Do

- It doesn't use Boost mode (8000 samples/s, answer `0x84`); it decodes only Express capsules.
- It doesn't remove the USB latency from the stamps; all times run late by the same few ms.
- It doesn't use the correction-vs-distance fit; the correction is always read from the bytes.
