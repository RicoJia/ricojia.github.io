---
layout: post
title: "RF2O Hands-On: Grazing-Angle Outlier Rejection"
date: 2026-12-08 13:19
subtitle: Incidence Angle, Angular Range Derivative, Rejecting Grazing-Angle Beams
comments: true
header-img: img/post-bg-infinity.jpg
tags:
  - Robotics
  - SLAM
---

This post collects practical notes from implementing RF2O. For the derivation of the range-flow equation itself, see [RF2O: Range Flow Lidar Odometry](/2026/12/06/rf2o-range-flow-odometry/).

## Grazing-Angle Outlier Rejection

When the incidence angle is large, the laser beam is nearly parallel to the observed surface. This is a **grazing-angle measurement**.

Under these conditions, the angular range derivative

$$
R_\theta = \frac{\partial r}{\partial\theta}
$$

can become very large. Its numerical estimate is then sensitive to angular sampling, measurement noise, and surface discontinuities. Therefore, we reject measurements whose estimated incidence angle exceeds a threshold.

At a grazing angle, two neighboring beams hit the wall far apart, so the range changes a lot between them:

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/rf2o/grazing-angle-beams.png" height="200" alt="At a grazing angle, two neighboring beams hit the wall far apart"/>
       </figure>
    </p>
</div>

Near normal incidence, the same two beams hit the wall close together:

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/rf2o/normal-incidence-beams.png" height="300" alt="Near normal incidence, two neighboring beams hit the wall close together"/>
       </figure>
    </p>
</div>

### Relating the incidence angle to $$R_\theta$$

Suppose the lidar is a distance $$d$$ away from an arbitrarily oriented wall. Let:

- $$\theta$$: the laser beam angle relative to the lidar x-axis.
- $$\phi$$: the wall normal orientation relative to the x-axis, choosing the normal that points toward the wall.
- $$\beta$$: the incidence angle between the laser beam and the surface normal.
- $$d$$: the perpendicular distance from the lidar to the wall.
- $$r$$: the measured range.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/rf2o/incidence-angle-geometry.png" height="300" alt="Lidar beam at angle theta hitting a wall with normal angle phi, incidence angle beta, perpendicular distance d"/>
       </figure>
    </p>
</div>

The incidence angle is

$$
\beta = |\theta - \phi|
$$

From the geometry,

$$
d = r\cos\beta = r\cos(\theta - \phi)
$$

Therefore,

$$
r(\theta) = \frac{d}{\cos(\theta - \phi)}
$$

Differentiating with respect to $$\theta$$ while keeping the wall fixed:

$$
R_\theta = \frac{\partial r}{\partial\theta} = \frac{d\sin(\theta - \phi)}{\cos^2(\theta - \phi)}
$$

Substituting $$d = r\cos(\theta - \phi)$$:

$$
R_\theta = r\tan(\theta - \phi)
$$

Since $$\beta = |\theta - \phi|$$,

$$
|R_\theta| = r\tan\beta
$$

Rearranging:

$$
\boxed{\tan\beta = \frac{|R_\theta|}{r}}
$$

This relationship holds regardless of the wall's orientation.

### Estimating the incidence angle in RF2O

Both $$r$$ and $$R_\theta$$ are available from the lidar scan. The angular range derivative can be approximated with a central difference across neighboring beams:

$$
R_\theta(i) \approx \frac{r_{i+1} - r_{i-1}}{2\Delta\theta}
$$

In RF2O notation, where $$\alpha$$ is the beam index and $$R_\alpha$$ is the derivative with respect to it,

$$
R_\theta = k_\alpha R_\alpha = \frac{R_\alpha}{\Delta\theta}
$$

Therefore, the incidence angle can be estimated directly:

$$
\boxed{\beta = \operatorname{atan2}\left(|k_\alpha R_\alpha|,\ r\right)}
$$

We do not need to explicitly estimate the surface normal.

### Rejecting grazing-angle measurements

To avoid computing the angle at all, we can compare the ratio directly against a threshold:

$$
\boxed{\frac{|k_\alpha R_\alpha|}{r} > \tan\beta_{\max}}
$$

Measurements that satisfy this condition are rejected.

This test assumes neighboring beams observe the same locally smooth surface. At depth discontinuities, a large angular range derivative may instead come from neighboring beams observing different surfaces. Rejecting those measurements is also desirable for range-flow estimation.
