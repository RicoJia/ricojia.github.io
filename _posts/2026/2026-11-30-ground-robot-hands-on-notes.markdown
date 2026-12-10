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
