---
layout: post
title: "[Mumble Robot] Correcting EKF Gyro Drift Using Global Localization Feedback"
date: 2026-09-28 13:19
subtitle: Stationary Gyro Bias, map → odom Yaw Drift, Driving-Time Window, Integral Correction, First-Order Convergence
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
  - mumble-robot
---

## How Mumble learns to correct heading drift while driving

Standing still, Mumble's gyro reads about −0.0025 rad/s. We know the robot isn't turning, so the odometry node learns that value as the gyro bias and subtracts it before feeding the yaw rate into the EKF.

So far, so good.

While driving, though, the gyro's average error on our two bags is close to zero. Say Mumble is driving straight and the gyro reads zero. What are we feeding into the EKF?

$$
\begin{gather*}
0-(-0.0025)=+0.0025\ \text{rad/s}\approx+0.14^\circ/\text{s}
\end{gather*}
$$

Wait a second. **We just made a robot driving straight look like it's turning left.**

That quick calculation gives us about +0.14°/s. The heading drift we saw in the EKF was closer to +0.2°/s. Same direction, slightly different numbers.

Now, the [global localizer](/2026/09/25/runtime-global-search/) is already correcting for this drift. Can we use those corrections to figure out how much we should subtract from the gyro while driving?

That's the feedback loop we're building.

Checked against `HeadingDriftCorrector` (`heading_drift_corrector.hpp`), `mumble_odometry_node.cpp` and `mumble_odometry_node.yaml` on `MUMB-11/ekf-localizer-heading-feedback` (`5c5c552`).

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/heading-drift-feedback-flow.svg" height="600" alt="Heading drift feedback: the gyro feeds the stationary bias estimate and the yaw-rate correction, which feeds the EKF along with PL-ICP velocity; the EKF's odom → base_link goes to the global localizer's scan-to-map matching, which updates map → odom; at 2 Hz the heading drift corrector samples map → odom yaw, estimates the remaining drift, integrates it over driving time, and feeds the correction back to the yaw rate while driving"/>
       </figure>
    </p>
</div>

---

## Why does `map → odom` tell us how much we're drifting?

Say Mumble turns 90°. Odometry thinks it turned 92°, and the scan matches the map at 90°. How much does the localizer have to correct?

$$
\begin{gather*}
90^\circ-92^\circ=-2^\circ
\end{gather*}
$$

The actual 90° turn cancels out. What's left is the correction for the extra 2° odometry picked up.

Let's write that out. For planar motion, the yaws along the TF chain add up.

$$
\begin{gather*}
\theta_{\text{map,base}} = \theta_{\text{map,odom}}+\theta_{\text{odom,base}}
\end{gather*}
$$

Say the odometry heading error is `e_θ`. If we line up the map and odom headings at the start, we can write

$$
\begin{gather*}
\theta_{\text{odom,base}}=\theta_{\text{true}}+e_\theta
\end{gather*}
$$

Assuming the global localizer gives us a good estimate of the true heading,

$$
\begin{gather*}
\theta_{\text{map,odom}} =\theta_{\text{map,base}}-\theta_{\text{odom,base}} \approx-e_\theta
\end{gather*}
$$

Taking the derivative,

$$
\begin{gather*}
\boxed{\dot\theta_{\text{map,odom}}\approx-\dot e_\theta}
\end{gather*}
$$

So the rate at which `map → odom` yaw falls is roughly the rate at which the odom heading drifts up. Even if the two frames start out pointing in different directions, a constant offset drops out when we take the difference over time.

---

## How do we implement this?

### Step 1 - Sample `map → odom` twice a second

Every 0.5 s, the odometry node looks up the latest available `map → odom` transform in TF. We keep the yaw, the sample time and how long Mumble has spent driving so far.

### Step 2 - Handle angle wrapping

Imagine the reported yaw changes from 179° to −179°. A naive subtraction gives us

$$
\begin{gather*}
-179^\circ-179^\circ=-358^\circ
\end{gather*}
$$

Did Mumble just spin almost a full turn? We wrap that difference to +2° and add it to the previous unwrapped yaw. So the angle we store goes from 179° to 181°.

### Step 3 - Reject sudden relocalization jumps

Suppose the global localizer suddenly realizes Mumble is facing the wrong direction and corrects its heading by 30°. Should we interpret that as gyro drift? Probably not.

If the wrapped yaw change between consecutive samples exceeds 0.05 rad, or about 2.86°, we discard the sample history and start collecting fresh samples. We keep the correction we've learned so far.

### Step 4 - Estimate the drift over a sliding window

The corrector keeps about 10 s of samples in a deque. Within that window, **how long did Mumble actually move?**

Say we drove for 4 s and stood still for 6 s. During that window, `map → odom` yaw dropped by 0.8°. Dividing by the full 10 s gives us 0.08°/s. But if the drift accumulated while driving, we should get

$$
\begin{gather*}
-\frac{-0.8^\circ}{4\ \text{s}}=+0.2^\circ/\text{s}
\end{gather*}
$$

So we skip the update if the window contains less than 3 s of driving. Otherwise, we estimate the remaining heading drift rate as

$$
\begin{gather*}
\boxed{ \hat d_k=-\frac{ \theta_{\text{map,odom}}(t_k)-\theta_{\text{map,odom}}(t_0) }{T_{\text{moving}}} }
\end{gather*}
$$

Here `t_0` is the oldest sample in the window, `t_k` is the latest, and `T_moving` is the driving time between them.

### Step 5 - Gradually learn the driving correction

Now that we've estimated the drift rate, why don't we immediately subtract the whole thing from the gyro?

**Because the global localizer is noisy too, LOL.** One bad scan match could instantly throw off our odometry.

Instead, we slowly accumulate the correction.

$$
\begin{gather*}
\boxed{ c_{k+1}=\operatorname{clamp}\left( c_k+\frac{\Delta T_{\text{moving},k}}{\tau}\hat d_k, \;-c_{\max},\;c_{\max} \right) }
\end{gather*}
$$

| Parameter          | Value                           | Meaning                                    |
| ------------------ | ------------------------------- | ------------------------------------------ |
| `c_k`              | Learned                         | Current yaw-rate correction                |
| `ΔT_moving,k`      | About 0.5 s driving, 0 s stopped | Driving time since the last sample         |
| `τ`                | 30 s                            | Adaptation time constant in driving time   |
| `c_max`            | 0.02 rad/s                      | Maximum correction magnitude               |

Notice that we use driving time **twice**. The denominator in step 4 covers the whole window. The numerator in step 5 covers only the time since our last update.

Why does that matter? Say Mumble drives for 5 s and stops for 7 s. For a while, the window still contains enough driving history to report a drift. If we kept integrating every 0.5 s, we'd keep adding that old drift while Mumble was sitting there doing absolutely nothing.

With `ΔT_moving,k = 0`, the correction stays exactly where we left it.

#### Numerical example

Suppose `d̂_k = 0.0035 rad/s` and we start with `c_0 = 0`. After 3 s of driving, the first eligible update gives us

$$
\begin{gather*}
c_1=0+\frac{0.5}{30}\times0.0035 =\boxed{0.0000583\ \text{rad/s}}
\end{gather*}
$$

Each half-second of driving, we add about 0.5 / 30 = 1.67% of the **remaining** drift rate.

### Step 6 - Apply the correction only while driving

When stationary, we keep learning the stationary bias.

$$
\begin{gather*}
\omega_{\text{EKF}}=\omega_{\text{measured}}-b_{\text{stationary}}
\end{gather*}
$$

When driving, we also subtract the correction we've learned from the localizer.

$$
\begin{gather*}
\boxed{ \omega_{\text{EKF}}=\omega_{\text{measured}}-b_{\text{stationary}}-c_{\text{driving}} }
\end{gather*}
$$

Let's go back to our original example. Say `b_stationary = −0.0025 rad/s` and we've learned `c_driving = +0.0025 rad/s`. Mumble is driving straight again.

$$
\begin{gather*}
\omega_{\text{EKF}}=0-(-0.0025)-0.0025=\boxed{0\ \text{rad/s}}
\end{gather*}
$$

We've changed the yaw rate going into the EKF. The odometry pose stays continuous, and the global localizer needs no changes.

---

## Wait, isn't this an integral controller?

Yep. Let `b` be the yaw-rate error left over after subtracting the stationary bias, and let `c` be our learned correction. The remaining heading drift rate is `d = b − c`.

For a moment, assume `b` is constant and ignore the sliding-window delay, startup period and clamp. Let `t` count driving time. In continuous time,

$$
\begin{gather*}
\dot c=\frac{1}{\tau}d=\frac{1}{\tau}(b-c) \quad\Rightarrow\quad \tau\dot c+c=b
\end{gather*}
$$

This is a first-order system with solution

$$
\begin{gather*}
\boxed{c(t)=b+(c_0-b)e^{-t/\tau}}
\end{gather*}
$$

If `c_0 = 0`, the learned correction grows as

$$
\begin{gather*}
c(t)=b\left(1-e^{-t/\tau}\right)
\end{gather*}
$$

and the remaining drift rate decays as

$$
\begin{gather*}
\boxed{d(t)=b\,e^{-t/\tau}}
\end{gather*}
$$

So with ideal, immediate feedback, the closed loop behaves like a first-order low-pass filter on the unknown bias.

---

## How fast does the actual implementation converge?

Let's simulate the `HeadingDriftCorrector` update with continuous driving, a constant initial drift of 0.0035 rad/s and perfect localizer feedback. This time we keep the actual 10 s window and 3 s minimum driving time.

| Driving time | Learned correction (rad/s) | Remaining drift (rad/s) | Drift rate removed |
| -----------: | -------------------------: | ----------------------: | -----------------: |
|          0 s |                   0.000000 |                0.003500 |                 0% |
|          3 s |                   0.000058 |                0.003442 |               1.7% |
|         10 s |                   0.000842 |                0.002658 |              24.0% |
|         30 s |                   0.002331 |                0.001169 |              66.6% |
|         60 s |                   0.003161 |                0.000339 |              90.3% |
|         90 s |                   0.003402 |                0.000098 |              97.2% |
|        120 s |                   0.003471 |                0.000029 |              99.2% |

After a minute of driving, we've removed about 90% of the simulated drift **rate**. What about the heading error we already accumulated during that minute?

That's still there in odometry. The global localizer keeps correcting the map pose through `map → odom`. What we've taught the EKF is how to stop making the same mistake on the next stretch of hallway.

---

## Does it work on our bags?

We replayed both static bags with PL-ICP and the wall-fit localizer, and compared against the same replays with the feedback off. "EKF alone" starts the EKF at the reference pose and never lets the localizer correct it, so we see the raw heading drift.

| Bag                             | EKF alone, heading error at end | EKF alone, position error at end | Localizer error, median / p95 |
| ------------------------------- | ------------------------------: | -------------------------------: | ----------------------------: |
| static_bag-2 (142 s), off       |                          +22.7° |                           125 cm |                  1.2 / 3.6 cm |
| static_bag-2, on (two replays)  |                **+4.0° / +7.3°** |                     **36 / 10 cm** |              1.2 / 3.5–3.6 cm |
| static_bag-0 (183 s), off       |                          +33.2° |                           174 cm |                  1.1 / 3.4 cm |
| static_bag-0, on                |                       **+4.1°** |                        **55 cm** |                  1.1 / 3.4 cm |

The learned correction ends at about +0.002 to +0.003 rad/s, which roughly cancels the −0.0025 rad/s stationary bias, just like our back-of-the-envelope example. Most of the heading error that's left builds up in the first ~30 s, while the correction is still being learned. The localizer itself barely changes, because it was already absorbing the drift into `map → odom`; what we've fixed is how fast the map pose drifts whenever scans are rejected.
