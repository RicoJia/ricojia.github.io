---
layout: post
title: "[Mumble Robot] RF2O Hands-On: Grazing-Angle Outlier Rejection"
date: 2026-09-10 13:19
subtitle: Incidence Angle, Angular Range Derivative, Rejecting Grazing-Angle Beams, IRLS
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
  - mumble-robot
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

## IRLS (Iteratively Reweighted Least Squares)

### Refresher: vector derivatives

**Linear term:**

$$
\nabla_x(c^Tx)=c
$$

Since $$b^TAx=(A^Tb)^Tx$$:

$$
\boxed{\nabla_x(b^TAx)=A^Tb}
$$

We write it as $$A^Tb$$ because we want the final derivative to be a column vector.

**Quadratic term:**

$$
\nabla_x(x^TMx)=(M+M^T)x
$$

If $$M$$ is symmetric, this is simply $$2Mx$$.

### Ordinary least squares

Each measurement gives one linear equation $$a_i^T x = b_i$$. Define the error

$$
e_i = a_i^T x - b_i
$$

Stacking all measurements gives $$Ax = b$$. We want to minimize

$$
(Ax - b)^T (Ax - b) = x^T A^T A x - 2b^T A x + b^T b
$$

Taking the derivative w.r.t. $$x$$ and setting it to zero:

$$
2 A^T A x - 2 A^T b = 0
\quad\Rightarrow\quad
x = (A^T A)^{-1} A^T b
$$

### Weighted least squares

In weighted least squares, instead of treating each error equally, we add a weight to each error: $$\sum_i w_i e_i^2$$. With $$W = \operatorname{diag}(w_1, \dots, w_n)$$, the cost is

$$
(Ax - b)^T W (Ax - b) = x^T A^T W A x - 2 b^T W A x + b^T W b
$$

Since $$A^T W A$$ is symmetric and $$W^T = W$$, taking the derivative gives

$$
2A^T W A x - 2 A^T W b = 0
\quad\Rightarrow\quad
x = (A^T W A)^{-1} A^T W b
$$

### How do we determine the weights?

We first set every weight $$w_i = 1$$ and solve for $$x_1$$. Then we can find the actual residuals $$e_i$$, update the weights, solve again, and repeat until convergence.

In general, we want to downweight a residual $$e_i$$ if it's too large. So the total cost is

$$
J = \sum_i F(e_i)
$$

where $$F$$ is a "kernel function". Ordinary least squares is the special case $$F(e) = e^2/2$$.

In RF2O, we use a Cauchy kernel function:

$$
F(e) = \frac{k^2}{2}\ln\left(1 + \frac{e^2}{k^2}\right)
$$

where $$k$$ is a tunable parameter. Compared to a quadratic kernel function, the Cauchy kernel grows only logarithmically for large errors, so outliers have much less influence on the solution.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="https://i.postimg.cc/GhjpM3dx/Screenshot-from-2026-12-09-09-31-10.png" height="300" alt="Cauchy kernel compared to a quadratic kernel"/>
       </figure>
    </p>
</div>

### From a kernel function to weights

Take the derivative of $$J$$:

$$
\frac{\partial J}{\partial x} = \sum_i F'(e_i)\, a_i
$$

At the minimum, $$\sum_i F'(e_i)\, a_i = 0$$. Multiply and divide by $$e_i$$:

$$
\sum_i \frac{F'(e_i)}{e_i}\, e_i\, a_i = 0
$$

Define

$$
w_i = \frac{F'(e_i)}{e_i}
$$

Then the condition becomes $$\sum_i w_i\, e_i\, a_i = A^T W (Ax - b) = 0$$, which is exactly the weighted least-squares equation from above. This is how we achieve the Cauchy-penalized residuals in the form of weighted LS! The weights depend on $$x$$ through $$e_i$$, which is why we iterate.

### Apply to the Cauchy loss

$$
F(e)=\frac{k^2}{2}\ln \left(1+\frac{e^2}{k^2}\right)
$$

Differentiate:

$$
F'(e)= \frac{k^2}{2} \cdot \frac{1}{1+\frac{e^2}{k^2}} \cdot \frac{2e}{k^2}
$$

Simplify:

$$
F'(e)=\frac{e}{1+\frac{e^2}{k^2}}
$$

Therefore:

$$
\boxed{ w(e)=\frac{1}{1+(e/k)^2} }
$$
