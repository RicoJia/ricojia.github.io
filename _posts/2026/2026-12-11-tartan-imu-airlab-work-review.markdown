---
layout: post
title: "[SLAM] Tartan IMU - AirLab, Shibo Zhao Work Review"
date: 2026-12-11 13:19
subtitle: MSO Multi-Spectral Odometry, SuperLoc, Tartan IMU, LoRA Adaptation, Self-Improving SLAM, SuperMap
comments: true
header-img: "img/post-bg-aurora-2.jpg"
tags:
  - SLAM
  - Robotics
---

## Introduction

These are my notes from a review of Shibo Zhao's work at CMU AirLab. The common thread is robustness: what to do when one sensor degrades (MSO), how to spot degeneracy early (SuperLoc), and what to do when lidar and vision both fail (Tartan IMU).

The details below are from the talk. I haven't checked them against the papers yet.

## MSO (Uncertainty-Aware Multi-Spectral Inertial Odometry)

The idea of MSO is to fuse RGB and infrared (thermal) cameras selectively for visual odometry. RGB degrades in fumes, smoke, dust or darkness, while thermal images still see through them. So the system should lean on whichever camera is currently reliable.

1. Each camera's images go through an image backbone (for thermal, "ThermalPoint" as I noted it), which gives feature maps at several scales (an image pyramid).
2. Features are tracked between frames (KLT, Kanade-Lucas-Tomasi optical flow tracking).
3. Each camera's uncertainty is estimated, and turned into a covariance matrix.
    - The features are compressed with PCA first, which I noted but didn't catch the reason for.
4. The covariance goes into the factor graph. Factors are added dynamically, e.g. camera-only factors, or camera + infrared factors, depending on which sensor is currently trustworthy.

How is the uncertainty computed? My note was `H = J^T J`:

$$
\begin{gather*}
H = J^T J, \qquad \Sigma \approx H^{-1}
\end{gather*}
$$

- `J` stacks, per feature, the derivative of that feature's residual (e.g. its reprojection error) with respect to the state `x`: `J_k = ∂r_k / ∂x`.
- `H` is the information matrix, i.e. how much the features constrain each direction of the state. Its inverse is the covariance. A degraded image has few or poor features, so `H` is small and the covariance is large. (See also my [Hessian degeneracy test post](/2026/05/14/Hessian-Degeneracy-Test/).)

So online we get adaptive covariance adjustment, and choose the right sensor to trust. We can combine this with lidar odometry as well: we just add lidar factors to the factor graph.

## SuperLoc

The question here: how do you detect degeneracy before optimization, rather than after the solver has already slid along a corridor?

- I didn't get the answer in my notes. My guess is that it predicts the alignment risk from the scan's geometry (e.g. how the surface normals are distributed) before running ICP, but that's unverified.
- For the after-the-fact check, see my posts on the [Hessian degeneracy test](/2026/05/14/Hessian-Degeneracy-Test/) and [why the Schur complement is a better indicator of translational degeneracy](/2026/12/05/Schur-Complement-Translational-Degeneracy/).

## Tartan IMU: When Lidar and Visual Odometry Are Both Degenerate

When both lidar and vision degrade at once (complete degeneracy), the IMU is all that's left. Plain IMU integration drifts fast:

$$
\begin{gather*}
\mathbf{p} = \mathbf{p}_0 + \mathbf{v}\Delta t + \frac{1}{2}\left(R(\mathbf{a} - \mathbf{b}_a) + \mathbf{g}\right)\Delta t^2
\end{gather*}
$$

- The IMU doesn't know the initial velocity `v`, and any bias error in `b_a` grows quadratically in position.
- But motion patterns are platform-specific, so a network can infer velocity better from a window of IMU readings:
    - A robot dog's gait pattern indicates certain walking speeds.
    - A wheeled robot doesn't slide sideways, so the model can reject lateral drift.

Therefore, we learn the IMU integration (velocity) instead of only double-integrating.

### One Shared Backbone, One Head per Platform

Tartan IMU is trained on multiple platforms (cars, quadrupeds, etc.), and its backbone is shared:

1. The backbone learns generalized IMU features that work across platforms.
    - On a t-SNE plot of the features, data from each platform forms its own cluster (as I remember the slide).
2. There are 4 heads, each outputting a velocity for one platform type: `v_quad`, `v_car`, etc.
3. Training: for a quadruped data entry, only the quadruped head's loss is used, `‖v_quad - v_gt‖`. Backprop updates that head and the shared backbone together.
    - The ground-truth velocity `v_gt` comes from high-fidelity sources such as VIO or motion capture.
4. At run time, you just keep the one head you need.

### LoRA: Adapting to a New Vehicle Online

To accommodate a new vehicle of a trained type (a different car, a different dog), LoRA (Low-Rank Adaptation) is used. Instead of retraining a weight matrix `W` (`d × k`), it is frozen, and a low-rank update is learned on top:

$$
\begin{gather*}
W' = W + BA, \qquad B \in \mathbb{R}^{d \times r}, \quad A \in \mathbb{R}^{r \times k}, \quad r \ll \min(d, k)
\end{gather*}
$$

- `A` and `B` are the two small matrices, the "adapters". With `r` small, they are a tiny fraction of the weights, so they can be trained online on the robot.
- Backprop is run every few IMU ticks, once a batch has come in.
- Open question: what is the training signal online, where there's no motion capture? Presumably whichever other odometry is healthy at the time (e.g. VIO before it degrades). I didn't verify this.

## Future Directions

### Self-Improving SLAM

How to improve robustness over time?

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/kGDhRs9v/Screenshot-from-2026-11-12-09-04-59.png" height="400" alt="Self-improving SLAM: feedforward motion models vs factor graph optimization"/>
    </figure>
</p>
</div>

- One paradigm is a learned feedforward motion model. It can learn from new data and experience, but when the input is out of the training distribution, it fails.
- Another paradigm is factor graph optimization: a generalizable solution with geometric consistency, but it doesn't scale with experience.
- **A combination of both** would get the best of each.

Going beyond exteroception (camera + lidar), interoception (torque sensors, the IMU, wheel encoders) could be combined to estimate motion as well.

**CMU has an IMU odometry challenge.**

### SuperMap

A map in layers:

1. SLAM (geometric layer).
2. Instance layer: individual objects, e.g. one crab trap, one boat.
3. Time and space: tracking instances over time, so we know whether we are seeing the same trash bin again.

Together they form a scene graph, which enables VLN (vision-language navigation).

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/sxQCCsBz/Screenshot-from-2026-11-12-09-17-06.png" height="400" alt="SuperMap: geometric layer, instance layer, and time and space layer forming a scene graph"/>
    </figure>
</p>
</div>
