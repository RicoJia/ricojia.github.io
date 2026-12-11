---
layout: post
title: "Ground Robot Hands-On Notes"
date: 2026-11-30 13:19
subtitle: Sensor Loss, Stationary Detection, Sensor Health Monitoring
comments: true
header-img: "img/post-bg-beach-1.jpg"
tags:
  - Robotics
  - SLAM
---

## Loss of Sensors

When all odometry sources have stopped, we should stop publishing odom. In the meantime, the EKF should keep integrating with a constant velocity (zero-order hold). Of course, this is not great for long periods of sensor loss. When that happens, it'd be nice to have a global sensor to pull it back.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/sensor-loss-timeline.png" height="300" alt="Once both IMU and RF2O stop, the EKF stops predicting and /odom stops publishing"/>
       </figure>
    </p>
</div>

## Stationary Detection and RF2O

We have a stationary detector. In RF2O, when the stationary detector is active, it returns early:

```cpp
if (stationary_detector_->stationary()) { return; }
```

But when the vehicle starts moving, the IMU will show a non-stationary signal (especially in rotation, since it's more accurate), and RF2O will start moving again.

## Lidar Velocity vs Base Velocity When Spinning in Place

Previously, all speeds were in the lidar frame. But the lidar is mounted ahead of `base_link`, so when the robot spins in place, the lidar moves on a circle around `base_link`.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/lidar-lever-arm-spin.png" height="300" alt="Spinning in place: the lidar, ahead of base_link, moves sideways on a circle"/>
       </figure>
    </p>
</div>

1. From RF2O: because the lidar is spinning around `base_link`, RF2O sees a translational velocity of `ω * r`, sideways. It also sees the rotation `ω`.
    - Yes, both. `ω` is the same for every point of a rigid body, so the lidar's `ω` is also the base's `ω`.
    - Only the translation depends on where you measure it.
2. Therefore, with `r` the lever arm from `base_link` to the lidar:

$$
\begin{gather*}
v_{lidar} = v_{base} + \omega \times r \\
v_{base} = v_{lidar} - \omega \times r
\end{gather*}
$$

- In 2D, `ω × r = ω (-r_y, r_x)`. For a lidar `r` ahead on x, this is `(0, ω r)`: purely sideways, which matches the green arrow above.
- Spinning in place, `v_base = 0`, so RF2O's `v_lidar` is entirely the `ω × r` term. Without the correction, the EKF would think the robot is sliding sideways.
- If the lidar is also yawed relative to `base_link`, first rotate `v_lidar` into the base frame, then subtract `ω × r`.

## Future Improvements

- Sensor health monitor
    - The stationary detector should be set to unknown, or something similar.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/sensor-health-monitor.png" height="350" alt="Sensor health monitor: normal, lidar only, IMU only, odometry lost"/>
       </figure>
    </p>
</div>

- Stationary freshness: what if the IMU disconnects?
