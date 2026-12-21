---
layout: post
title: "[Mumble Robot] Ground Robot Hands-On Notes"
date: 2026-09-04 13:19
subtitle: Runtime Speed And Delays, Sensor Loss, Stationary Detection, ZUPT, Gyro Bias, Lidar Lever Arm, Nonholonomic Constraint, Sensor Health Monitoring
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
  - mumble-robot
---

## How Fast Things Are

If you ever care about runtime speed. Below, a speed command follows the path through the robot until it shows up in `/odom`. Delays were measured on bag 2, with the commanded speed (`/wheel_speeds`) as time zero. The analysis script isn't in the repo, so those numbers are from my notes.

### The Path Of One Speed Command

1. The motor controller sends the command to the motors (`/cmd_vel` → `/wheel_speeds` → UART).
    - The controller runs at 23 Hz (unverified, I couldn't find where it came from).
    - The wheels respond about **100 ms** after the command. That's physical: motor and drive train, not software.
2. The IMU streams to the EKF at 124 Hz (measured; the driver asks for `data_interval_ms: 8`, i.e. 125 Hz).
    - The EKF predicts on every IMU message, so its state moves in ~8 ms steps.
    - Predict is constant velocity: position moves by `v Δt`, but `v` itself doesn't change. The IMU only corrects yaw rate.
    - Therefore, between scans the EKF's forward speed is frozen.
3. The lidar finishes a turn about every **145 ms** (~6.9 scans/s). Only then does the point-to-line ICP (PL-ICP) scan odometer turn it into a speed (`/icp/twist`).
    - That speed, read at its own stamp, follows the command by **110 ms**. So the lidar sees the change only 10 ms after the wheels.
    - But the message only exists once the turn is complete, ~145 ms after the moment it describes.
    - Wallfit scan matching takes 3.5 ms on my laptop vs 28 ms on the Pi 4 (unverified, no source found). Either way it's small next to the 145 ms turn.
4. The EKF updates with that speed when the message arrives.
    - The observation update itself takes microseconds (unverified).
    - It applies the speed as current: the filter isn't rewound to the scan's stamp.
5. The EKF publishes `/odom` at 20 Hz (`ekf_rate_hz: 20.0`), stamped with its latest predict time.
    - Its speed follows the command by **380 ms**. So the EKF adds about 270 ms on top of PL-ICP's 110 ms:
        - ~145 ms from step 3-4: the scan arrives one turn late and is used as if it were current.
        - ~72 ms from step 2: each speed is held for one 145 ms scan gap, which is half a gap late on average.
        - ~50 ms left over for the filter smoothing (380 − 110 − 145 − 72).
    - Therefore, the fix is to predict speed from the motor command (or the accel) between scans, so step 2 stops freezing the speed.

### What The IMU Acceleration Looks Like

Measurement: while driving, the forward accelerometer reads about 1.2 m/s² RMS. The sensor's spec noise is about 0.02 m/s² (2 mg, `accel_variance: 3.8e-4` in `phidget1044.yaml`). So roughly 99% of what we see is vibration from the robot.

Where that vibration power sits:

| Band | Share |
|---|---|
| 0–2 Hz | 14% |
| 2–5 Hz | 10% |
| 5–10 Hz | 27% |
| 10–20 Hz | 36% |
| 20–63 Hz | 13% |

There's a strong peak at ~10.3 Hz that doesn't move with speed. A wheel would shift with speed, so it's probably the frame or the IMU mount resonating.

Therefore, before the accel can help the fix above:

1. Fix the mount: stiff, or on a foam pad. This likely is the biggest win, because it removes the 10 Hz ringing at the source (see [Physical IMU Damping](#physical-imu-damping)).
2. Low-pass filter the accelerometer before the EKF uses it. Real acceleration is mostly a few Hz, and 76% of the vibration is above 5 Hz.
    - 5 Hz is the sweet spot: noise drops from 1.20 to 0.55 m/s² for about 64 ms of delay (filter lag: the filtered signal lags the real one by ~64 ms, roughly where a step response gets halfway). That's still well under the EKF's 380 ms.
    - Even filtered, the accel predicts the next 150 ms of speed change no better than the motor command (correlation 0.61 vs 0.59). So it's a side input, not a replacement for the command.
3. Use the Phidget's own timestamps. The driver stamps each message on arrival (`this->now()`; the Phidget `timestamp` argument is ignored), so the spacing jitters 5.8–10.2 ms instead of a steady 8 ms.
4. Remove gravity leaking in from tilt. It's small on a flat floor.

What this does NOT cover: none of these fixes are in the code yet. Today the EKF uses the accelerometer only for standstill detection, and it never uses the motor command.

## Loss of Sensors

When all odometry sources have stopped, we should stop publishing odom. In the meantime, the EKF should keep integrating with a constant velocity (zero-order hold). Of course, this is not great for long periods of sensor loss. When that happens, it'd be nice to have a global sensor to pull it back.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/sensor-loss-timeline.png" height="300" alt="Once both IMU and RF2O stop, the EKF stops predicting and /odom stops publishing"/>
       </figure>
    </p>
</div>

## Stationary Detection and Update

### Stationary Detection

We measured that when Mumble stands still, the accelerometer still vibrates, and the lidar is noisy as well. The EKF would integrate all these small velocities into drift. So here we use the IMU to determine when Mumble is stationary.

When stationary, the accelerometer standard deviation is about 0.05 m/s². When driving on carpet, it's 0.3 m/s² or higher (05-26 bag). So with a threshold of 0.12 m/s², we can tell when the robot is stationary.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/stationary-accel-vibration.svg" width="626" alt="Accelerometer: low vibration when stationary, high vibration when moving on carpet"/>
       </figure>
    </p>
</div>

1. We use a sliding window of 0.4 s, and find the mean and standard deviation of the accelerometer in there.
    - The std is per axis (x, y, z). The largest of the three must be ≤ 0.12 m/s².
2. A subtle point: Mumble could spin in place without producing significant chassis vibration. So we also check every gyro sample in the window:

$$
\begin{gather*}
\|\omega_i\| \le 0.05 \text{ rad/s}
\end{gather*}
$$

3. Another subtle point: the window may not be full yet, e.g. right after startup, or after the IMU timestamps jump back on a bag restart (the window is then cleared). So we require at least 3 samples, spanning at least 90% of the window (0.36 s).
    - This is a span check only. A gap in the middle of the window is not detected.

Parameters: `stationary_window_sec: 0.4`, `stationary_max_accel_std: 0.12`, `stationary_max_gyro: 0.05` (`mumble_odometry_node.yaml`).

### Zero-Velocity Update (ZUPT)

We update through an EKF observation instead of hard-resetting the velocity to 0. That way the covariance shrinks consistently with the state.

The EKF state is `[x, y, yaw, vx, vy, wz]`. When the stationary detector returns true, on every IMU message the EKF receives the measurement

$$
\begin{gather*}
z = [0, 0, 0]
\end{gather*}
$$

of body velocity and yaw rate. Its observation model just picks those states out:

$$
\begin{gather*}
h(x) = [v_x, v_y, \omega_z] \\
\text{innovation} = z - h(x) = -[v_x, v_y, \omega_z]
\end{gather*}
$$

With a covariance:

$$
\begin{gather*}
R_{zero} = 10^{-4} I_3
\end{gather*}
$$

- The third entry is the yaw rate `wz`, not `vz`. A ground robot has no `vz` state.
- Units: (m/s)² for the velocities, (rad/s)² for the yaw rate (`zero_velocity_cov`).
- The update is not outlier-gated: the detector already decided.

While stationary, RF2O measurements are ignored entirely. The RF2O callback returns before the EKF predict:

```cpp
if (stationary_detector_->stationary()) { return; }
```

This prevents noisy lidar velocity estimates from fighting against the zero-velocity update. When the vehicle starts moving, the IMU shows a non-stationary signal (especially the gyro in rotation, since it's more accurate), and RF2O updates resume.

### Correct Gyro Bias

$$
\begin{gather*}
\omega_{meas} = \omega_{true} + b + \text{noise}
\end{gather*}
$$

When stationary, `ω_true = 0`, so the gyro reads its bias plus noise. Therefore, we can low-pass filter it to get the bias out (basically an exponential moving average, EMA):

$$
\begin{gather*}
b_k = b_{k-1} + \alpha (\omega_{meas,k} - b_{k-1}) \\
\alpha = \text{clamp}(\Delta t / \tau, 0, 1)
\end{gather*}
$$

- `Δt` is the time since the previous IMU message. `τ` is `gyro_bias_time_constant: 2.0` s, so the bias follows over about 2 s and the noise averages out.
- Only the z (yaw) bias is estimated, in `base_link`. Afterwards, every IMU yaw-rate update uses `ω_z - b`, also while moving.

## Physical IMU Damping

The carpet vibration above (0.3 m/s² std or more) raises the question: should the IMU be mechanically isolated? What other platforms do:

- Drones:
    - [PX4](https://docs.px4.io/main/en/assembly/vibration_isolation#overview) and ArduPilot both recommend foam, gel or wire-rope mounts for the flight controller, and logging vibration levels so you can check them.
    - Propellers spin at 50–300 Hz, far above the frequencies the vehicle actually moves at. So a soft mount can remove the vibration without affecting the real motion.
    - As a last resort, [PX4 recommends changing the software filters](https://docs.px4.io/main/en/config_mc/filter_tuning).
- Cars and survey vehicles with high-grade IMUs: engineered isolators, tuned to the vehicle.
- Quadrupeds: rigid body mounting, sometimes isolation.
- Wheeled robots, the usual practice:
    - Mount the IMU rigidly, on the stiffest part of the chassis: not on a mast, a thin plate or a long bracket, which ring at their own resonance.
    - Mount it near the center of rotation. An IMU at lever arm `r` from the rotation center also measures the turning acceleration, `ω² r` toward the center plus `α × r` when the turn rate changes. That may be part of the 12–31% accelerometer scale error we saw.
    - Use filtering and sensor fusion (wheel odometry, lidar) instead of isolation. Most ground robots use the accelerometer only for tilt or standstill, so the vibration rarely matters.

Our EKF uses the accelerometer only for standstill detection: it isn't integrated, and it isn't used for tilt. So for us, vibration only matters through the 0.12 m/s² stationary threshold, which it is well above when driving.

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
- This is what `mumble_odometry_node.cpp` does: `v_base = v_base_rot - w_base.cross(p_base_to_rf2o_)`, with `r` looked up from TF.

## Nonholonomic Constraint

Mumble is a skid-steered robot: `base_link` does not slide sideways. Its ideal kinematic constraint is:

$$
\begin{gather*}
\boxed{v_y^B = 0}
\end{gather*}
$$

We add this as an observation (a pseudo-measurement) to the EKF whenever an RF2O observation comes in, right after the RF2O twist update.

1. The innovation, the difference between the measurement and our current prediction, is:

$$
\begin{gather*}
e = z - h(\mathbf{x}) = 0 - v_y
\end{gather*}
$$

2. The measurement Jacobian is `H = ∂h/∂x`. Since `h(x) = v_y`, and the state is `[x, y, yaw, vx, vy, wz]`, we obtain:

$$
\begin{gather*}
\boxed{H = \begin{bmatrix} 0 & 0 & 0 & 0 & 1 & 0 \end{bmatrix}}
\end{gather*}
$$

3. For its covariance, we add a small artificial variance `R_nh = 0.0025` (m/s)², i.e. a std of 0.05 m/s (`nonholonomic_vy_cov`).
    - Why not 0: real skid steering does slip sideways a little, e.g. in a turn. A small nonzero `R_nh` lets RF2O still move `vy` when the slip is real.
4. Then the rest is just a regular Kalman update:

$$
\begin{gather*}
S = H P H^T + R_{nh} \\
K = P H^T (H P H^T + R_{nh})^{-1} \\
\mathbf{x}^+ = \mathbf{x}^- + K e
\end{gather*}
$$

Because the innovation is `-v_y`:

$$
\begin{gather*}
\boxed{\mathbf{x}^+ = \mathbf{x}^- - K v_y}
\end{gather*}
$$

- `K` is a full column, so pulling `vy` toward 0 also nudges any state correlated with it, e.g. `yaw` and `wz`.
- The covariance update uses the Joseph form, `P = (I - KH) P (I - KH)^T + K R K^T`, to keep `P` symmetric and positive semi-definite.
- The update is not outlier-gated. While stationary it doesn't run either, because the RF2O callback returns early and ZUPT already pins `vy` to 0.

## Exact (ZOH) Integration vs Forward Euler

The EKF's predict step (`mumble_odometry_node.cpp`, run on every IMU and RF2O message) uses forward Euler: it rotates the body-frame velocity by the yaw at the start of the step and moves in a straight line.

$$
\begin{gather*}
x_{k+1} = x_k + (v_x \cos\psi - v_y \sin\psi)\, \Delta t \\
y_{k+1} = y_k + (v_x \sin\psi + v_y \cos\psi)\, \Delta t \\
\psi_{k+1} = \psi_k + \omega\, \Delta t
\end{gather*}
$$

The alternative is exact integration under a zero-order hold (ZOH) of the body-frame velocity: hold `v_x`, `v_y` and `ω` constant over `Δt`, and integrate along the arc the robot actually drives. For `ω ≠ 0`:

$$
\begin{gather*}
x_{k+1} = x_k + \frac{v_x}{\omega}\left(\sin\psi_{k+1} - \sin\psi_k\right) + \frac{v_y}{\omega}\left(\cos\psi_{k+1} - \cos\psi_k\right) \\
y_{k+1} = y_k - \frac{v_x}{\omega}\left(\cos\psi_{k+1} - \cos\psi_k\right) + \frac{v_y}{\omega}\left(\sin\psi_{k+1} - \sin\psi_k\right)
\end{gather*}
$$

It falls back to Euler as `ω → 0`.

- I tried it: its performance is the same as Euler integration, so it's not worth adding.
- Why: the two differ only by the heading change within one step. Euler's error per step is about `½ v ω Δt²`, i.e. Euler lags half a step of heading. With predicts at sensor rate, `Δt` is a few to tens of milliseconds, so this is sub-millimeter per step, far below RF2O's noise.

## Future Improvements

- Look into missing RF2O messages: why they happen, and plot how often they happen.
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
