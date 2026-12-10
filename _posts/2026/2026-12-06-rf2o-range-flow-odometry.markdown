---
layout: post
title: "[Going Back To The Classics] RF2O: Range Flow Lidar Odometry"
date: 2026-12-06 13:19
subtitle: Range-Flow Constraint, Radial and Tangential Projections, Least Squares Twist Estimation
comments: true
header-img: "img/post-bg-architecture-3.jpg"
tags:
  - Robotics
  - SLAM
---

RF2O (Range Flow-based 2D Odometry) estimates a planar lidar's twist $$[v_x, v_y, \omega_z]$$ directly from how consecutive scans change, without matching points between them. This post derives its range-flow equation from scratch.

## Setup

Assume there is one **static object point** in the lidar's view. Define:

- $$\theta$$: the beam angle pointing at the object point.
- $$\rho$$: the beam length at $$\theta$$.
- $$r$$: the instantaneous distance from the object point to the robot.
- $$[x, y]$$: the object point's position in the robot frame.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="https://i.postimg.cc/YqjfPt23/Screenshot-from-2026-12-06-22-14-21.png" height="300" alt="Lidar beam to a static object point"/>
       </figure>
    </p>
</div>

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/rf2o/translation-bearing-change.png" height="300" alt="As the robot translates, the bearing and range to a fixed point change"/>
       </figure>
    </p>
</div>

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/rf2o/rotation-bearing-change.png" height="300" alt="Pure rotation changes the bearing to a stationary point"/>
       </figure>
    </p>
</div>

(Pure rotation without translation: you can see $$\Delta\theta$$ is still with respect to the object point.)

### 1. The range-flow constraint

The same physical point moves to a different beam angle as the lidar moves. So $$r$$ is the beam length $$\rho$$, which changes with both $$t$$ and $$\theta$$, and $$\theta$$ itself changes with $$t$$:

$$
r = \rho(t, \theta(t))
$$

So, by the chain rule:

$$
\frac{dr}{dt} = \rho_t + \rho_\theta \frac{d\theta}{dt}
$$

where we can measure the rate of beam length change over time:

$$
\rho_t = \frac{\partial \rho}{\partial t} \approx \frac{\rho_{new} - \rho_{old}}{\Delta t}
$$

and the beam length change with respect to beam angle (central difference across neighboring beams):

$$
\rho_\theta = \frac{\partial \rho}{\partial \theta} \approx \frac{\rho_{i+1} - \rho_{i-1}}{2\Delta \theta}
$$

**This is the range-flow constraint.** Our goal below is to express it in terms of $$[v_x, v_y, \omega_z]$$ using only measured quantities: $$\rho_t$$, $$\rho_\theta$$, $$\theta$$, and $$r = \rho$$. No more $$\frac{dr}{dt}$$ or $$\frac{d\theta}{dt}$$.

### 2. The point's apparent velocity

The robot has linear velocity $$[v_x, v_y]$$, so the static point moves relative to the robot at $$-[v_x, v_y]$$. But the robot also rotates, which adds:

$$
\dot{\mathbf p}_{\text{rot}} = -\boldsymbol{\omega}\times\mathbf p
$$

Expand the cross product in 3D:

$$
\begin{bmatrix}0\\0\\\omega_z\end{bmatrix}
\times
\begin{bmatrix}x\\y\\0\end{bmatrix}
=
\begin{bmatrix}-\omega_z y\\ \omega_z x\\ 0\end{bmatrix}
$$

Therefore, the point's apparent velocity is:

$$
\boxed{
\begin{aligned}
\dot x &= -v_x + \omega_z y\\
\dot y &= -v_y - \omega_z x
\end{aligned}
}
$$

Remember, we want the robot twist $$[v_x, v_y, \omega_z]$$. How do we get it?

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/rf2o/radial-tangential.png" height="300" alt="Radial and tangential unit vectors at point P"/>
       </figure>
    </p>
</div>

Through radial and tangential projections.

### 3. Radial projection: $$\dot r$$

Radially:

$$
\dot{r} = \dot{x} \cos\theta + \dot{y} \sin\theta
$$

Substitute the point's apparent velocity:

$$
\dot r = (-v_x + \omega_z y)\cos\theta + (-v_y - \omega_z x)\sin\theta
$$

Remember:

$$
\begin{aligned}
x &= r \cos\theta\\
y &= r \sin\theta
\end{aligned}
$$

so the rotational terms cancel:

$$
\omega_z(y\cos\theta - x\sin\theta) = \omega_z r(\sin\theta\cos\theta - \cos\theta\sin\theta) = 0
$$

Therefore:

$$
\boxed{\dot r = -v_x\cos\theta - v_y\sin\theta}
$$

### 4. Tangential projection: $$\dot\theta$$

Similarly, tangentially:

$$
v_{tangential} = r \dot{\theta} = -\dot{x} \sin\theta + \dot{y} \cos\theta
$$

Substitute:

$$
\begin{aligned}
r\dot\theta &= -(-v_x + \omega_z y)\sin\theta + (-v_y - \omega_z x)\cos\theta\\
&= v_x\sin\theta - v_y\cos\theta - \omega_z(y\sin\theta + x\cos\theta)
\end{aligned}
$$

Since:

$$
y\sin\theta + x\cos\theta = r(\sin^2\theta + \cos^2\theta) = r
$$

we get:

$$
\boxed{\dot\theta = \frac{v_x\sin\theta - v_y\cos\theta}{r} - \omega_z}
$$

This is the angular velocity at which the object point sweeps across the beams. It's caused by both the translation and the rotation of the robot. Also note that a near object point has a larger instantaneous angular shift than a farther one.

### 5. The full range-flow equation

Now combine everything. We have 3 equations:

$$
\begin{aligned}
\frac{dr}{dt} &= \rho_t + \rho_\theta \frac{d\theta}{dt}\\
\dot\theta &= \frac{v_x\sin\theta - v_y\cos\theta}{r} - \omega_z\\
\dot r &= -v_x\cos\theta - v_y\sin\theta
\end{aligned}
$$

Substitute the last two equations into the first:

$$
-v_x\cos\theta - v_y\sin\theta = \rho_t + \rho_\theta \left( \frac{v_x\sin\theta - v_y\cos\theta}{r} - \omega_z \right)
$$

Rearrange to isolate $$\rho_t$$:

$$
\rho_t = -v_x\cos\theta - v_y\sin\theta - \frac{\rho_\theta}{r}v_x\sin\theta + \frac{\rho_\theta}{r}v_y\cos\theta + \rho_\theta\omega_z
$$

Group the coefficients:

$$
\boxed{
\begin{aligned}
\rho_t ={}& \left(-\cos\theta - \frac{\rho_\theta}{r}\sin\theta\right)v_x\\
&+ \left(-\sin\theta + \frac{\rho_\theta}{r}\cos\theta\right)v_y\\
&+ \rho_\theta\,\omega_z
\end{aligned}
}
$$

This is the complete planar range-flow equation, equivalent to Equation 8 in the original RF2O paper. The only unknowns are $$[v_x, v_y, \omega_z]$$; we know $$r$$, $$\theta$$, $$\rho_t$$, and $$\rho_\theta$$.

### 6. Solving with least squares

For each valid lidar beam $$i$$, we construct one row:

$$
\boxed{
A_i = \begin{bmatrix}
-\cos\theta_i - \frac{\rho_{\theta,i}}{r_i}\sin\theta_i &
-\sin\theta_i + \frac{\rho_{\theta,i}}{r_i}\cos\theta_i &
\rho_{\theta,i}
\end{bmatrix}
}
$$

The observation is:

$$
b_i = \rho_{t,i}
$$

With the twist $$\boldsymbol{\xi} = [v_x, v_y, \omega_z]^T$$:

$$
A_i\boldsymbol{\xi} = b_i
$$

Stack all $$N$$ valid beams:

$$
\underbrace{\begin{bmatrix} A_1\\ A_2\\ \vdots\\ A_N \end{bmatrix}}_{N\times 3}
\underbrace{\begin{bmatrix} v_x\\ v_y\\ \omega_z \end{bmatrix}}_{3\times 1}
=
\underbrace{\begin{bmatrix} \rho_{t,1}\\ \rho_{t,2}\\ \vdots\\ \rho_{t,N} \end{bmatrix}}_{N\times 1}
$$
## Final Note: The Older, Simplified Range Flow

I had an older version of range flow that used a simplified Jacobian. Writing $$c = \cos\theta_i$$ and $$s = \sin\theta_i$$:

**Simplified Jacobian:**

$$
A_i = \begin{bmatrix} -c & -s & \rho_\theta \end{bmatrix}
$$

**Complete Jacobian:**

$$
A_i = \begin{bmatrix}
-c \color{#16a34a}{-\frac{\rho_\theta}{r}s} &
-s \color{#16a34a}{+\frac{\rho_\theta}{r}c} &
\rho_\theta
\end{bmatrix}
$$

The green terms account for translation-induced changes in bearing.

The simplified equation effectively assumes:

$$
\dot\theta \approx -\omega_z
$$

But the actual angular velocity is:

$$
\dot\theta = \frac{v_x\sin\theta - v_y\cos\theta}{r} - \omega_z
$$

The missing term scales with $$\frac{1}{r}$$, so it can be significant when $$r$$ is small, that is, near walls and nearby obstacles.
