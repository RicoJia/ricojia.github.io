---
layout: post
title: Why the Schur Complement Is a Better Indicator of Translational Degeneracy
date: 2026-12-05 13:19
subtitle: Coupled Degeneracy, Schur Complement, Eigen-Decomposition, Degeneracy-Aware Fusion
comments: true
header-img: "img/post-bg-aurora-2.jpg"
tags:
  - Robotics
  - SLAM
---

The Schur complement is a better indicator of translational degeneracy because it considers the coupling between $$\delta t$$ and $$\delta\theta$$.

**How well does LiDAR constrain the robot's position when the robot is also allowed to rotate?**

Previously, in the [pose graph backend](/2025/03/12/hands-on-lab-records-pose-graph-backend/) degeneracy check, we looked at the translation part of the Hessian, $$H_{tt}$$. However, this only tells us how well translation is constrained **assuming rotation is fixed**. (For eigen-analysis of the full 6×6 Hessian, see [Hessian Degeneracy Test](/2026/05/14/Hessian-Degeneracy-Test/).)

The Schur complement removes that assumption. It accounts for the possibility that rotation can compensate for translation, making a seemingly well-constrained position actually poorly constrained.

Imagine a robot observing a small section of a wall.

Suppose the robot moves slightly away from the wall.

- If it only translates, the matching error increases.
- If it only rotates, the matching error increases.
- If it translates and rotates together, the two effects may partially cancel each other for a small observed surface patch.

Therefore, checking translation and rotation independently can miss a degenerate motion that combines both. This is called **coupled degeneracy**.

## 1. Start with the original 6×6 Hessian

In HALO, the pose increment is rotation first:

$$
\delta x=
\begin{bmatrix}
\delta\theta\\
\delta t
\end{bmatrix}
$$

where:

- $$\delta\theta$$: rotation increment, 3×1.
- $$\delta t$$: translation increment, 3×1.

The Gauss–Newton Hessian is:

$$
H=
\begin{bmatrix}
H_{RR}&H_{Rt}\\
H_{tR}&H_{tt}
\end{bmatrix}
$$

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="https://i.postimg.cc/44vX982N/download-1.png" height="300" alt="6x6 Hessian blocks: rotation-rotation, rotation-translation coupling, and translation-translation"/>
       </figure>
    </p>
</div>

Previously, the backend degeneracy check only looked at the green block:

$$
H_{tt}=\sum_i n_i n_i^T
$$

For unweighted point-to-plane ICP, this is the sum of the outer products of surface normals. However, it completely ignores the orange blocks, which describe the coupling between translation and rotation.

## 2. Deriving the Schur complement

Near the scan-matching solution, we consider the quadratic change in cost described by the Gauss–Newton Hessian:

$$
E(\delta x)=\frac12\delta x^TH\delta x
$$

Expand the blocks:

$$
\begin{aligned}
E=\frac12\big(
&\delta\theta^TH_{RR}\delta\theta\\
&+2\delta\theta^TH_{Rt}\delta t\\
&+\delta t^TH_{tt}\delta t
\big)
\end{aligned}
$$

Now we ask:

**For a given translation $$\delta t$$, what rotation $$\delta\theta$$ minimizes the cost?**

Take the derivative with respect to rotation:

$$
\frac{\partial E}{\partial\delta\theta}
=H_{RR}\delta\theta+H_{Rt}\delta t
$$

Set it to zero:

$$
H_{RR}\delta\theta+H_{Rt}\delta t=0
$$

Rearrange:

$$
H_{RR}\delta\theta=-H_{Rt}\delta t
$$

Assuming $$H_{RR}$$ is invertible, the best compensating rotation is:

$$
\boxed{
\delta\theta^*=-H_{RR}^{-1}H_{Rt}\delta t
}
$$

Now substitute this rotation back into the original cost function:

$$
\begin{aligned}
E_{\min}=\frac12\big(
&\delta t^TH_{tR}H_{RR}^{-1}H_{Rt}\delta t\\
&-2\delta t^TH_{tR}H_{RR}^{-1}H_{Rt}\delta t\\
&+\delta t^TH_{tt}\delta t
\big)
\end{aligned}
$$

Combine the terms:

$$
E_{\min}=
\frac12\delta t^T
\left(
H_{tt}-H_{tR}H_{RR}^{-1}H_{Rt}
\right)
\delta t
$$

And there it is:

$$
\boxed{
S=H_{tt}-H_{tR}H_{RR}^{-1}H_{Rt}
}
$$

This is the **Schur complement**.

We can see that it not only considers $$H_{tt}$$, but also includes a term involving $$H_{tR}$$, $$H_{RR}$$, and $$H_{Rt}$$.

$$
S=
\underbrace{H_{tt}}_{\text{Original information}}
-
\underbrace{H_{tR}H_{RR}^{-1}H_{Rt}}_{\text{Information lost to coupling}}
$$

Essentially, we are subtracting the amount of translation information that is lost when rotation is allowed to compensate.

If $$H_{RR}$$ itself is singular, we can use the Moore–Penrose pseudoinverse $$H_{RR}^{+}$$ for the positive semidefinite Gauss–Newton Hessian.

### When is $$H_{RR}$$ singular? Rotational degeneracy

Rotational degeneracy does exist in practice. In these cases, rotating about some axis does not change the point-to-plane residuals:

- **Only the floor plane is visible:** yaw is unconstrained, because rotating about the floor normal maps the plane onto itself.
- **A round tunnel or pipe:** roll about the tunnel axis is unconstrained.
- **Inside a sphere:** all three rotation directions are unconstrained.

For the tunnel and the sphere, the degenerate rotation is about the tunnel axis or the sphere's center. If the sensor is not on that axis or at that center, the degenerate motion is a rotation combined with a translation, so it also shows up as coupled degeneracy in the Schur complement.

## 3. What does this mean?

Recall:

$$
\boxed{
E_{\min}=\frac12\delta t^TS\delta t
}
$$

This is the minimum cost associated with a given translation $$\delta t$$, after finding the best compensating rotation.

Take the derivative with respect to $$\delta t$$:

$$
\frac{\partial E_{\min}}{\partial\delta t}
=S\delta t
$$

Set it to zero:

$$
S\delta t=0
$$

### Case 1: S is nonsingular

Since $$S$$ is invertible:

$$
S^{-1}S\delta t=0
$$

Therefore:

$$
\boxed{\delta t=0}
$$

Since $$S$$ is positive semidefinite and nonsingular, it is positive definite.

This means that any nonzero $$\delta t$$ will lead to a positive $$E_{\min}$$, even when rotation is allowed to optimally compensate.

$$
\delta t\neq0
\quad\Rightarrow\quad
E_{\min}>0
$$

In other words, there is no translation direction along which the robot can move without increasing the local quadratic matching cost.

All three translation directions are locally observable.

### Case 2: S is singular

If $$S$$ is singular, there exists at least one nonzero direction $$v$$ such that:

$$
Sv=0
$$

Let $$\delta t$$ be a scalar multiple of $$v$$:

$$
\delta t=av
$$

where $$a$$ is an arbitrary scalar.

Substitute this into the cost function:

$$
\begin{aligned}
E_{\min}
&=\frac12(av)^TS(av)\\
&=\frac12a^2v^TSv\\
&=0
\end{aligned}
$$

Therefore, translation along $$v$$, combined with the corresponding compensating rotation, does not increase the local quadratic matching cost.

**That is a degenerate translation direction!**

### Case 3: S is nearly singular

Suppose:

$$
S=
\begin{bmatrix}
100&0&0\\
0&50&0\\
0&0&0.001
\end{bmatrix}
$$

Consider translation along each of the three axes:

| Translation increment | $$E_{\min}$$ |
| --------------------- | ------------ |
| $$[1,0,0]^T$$           | 50           |
| $$[0,1,0]^T$$           | 25           |
| $$[0,0,1]^T$$           | 0.0005       |

We can see that:

$$
\delta t=
\begin{bmatrix}
0\\0\\1
\end{bmatrix}
$$

yields:

$$
E_{\min}=0.0005
$$

So changing $$\delta t$$ along the Z direction barely increases $$E_{\min}$$ compared with the other two directions.

Even though $$S$$ is nonsingular, LiDAR is not very sensitive to translation along this direction.

**This is a weak translation direction, or near-degeneracy.**

## 4. Finding the weakest translation direction

Now we want to find the direction of $$\delta t$$ that minimizes $$E_{\min}$$.

However, if we simply minimize:

$$
\min_{\delta t}\frac12\delta t^TS\delta t
$$

then $$\delta t=0$$ is always a solution.

What we really want is to compare different translation directions using the same magnitude of displacement.

Therefore, we constrain $$\delta t$$ to be a unit vector:

$$
\min_{\delta t}
\frac12\delta t^TS\delta t
\quad
\text{subject to }
\delta t^T\delta t=1
$$

Introduce a Lagrange multiplier $$\lambda$$:

$$
\mathcal L=
\frac12\delta t^TS\delta t
-\frac{\lambda}{2}(\delta t^T\delta t-1)
$$

Take the derivative with respect to $$\delta t$$ and set it to zero:

$$
S\delta t-\lambda\delta t=0
$$

Rearrange:

$$
\boxed{S\delta t=\lambda\delta t}
$$

This is exactly the eigenvalue equation.

Therefore, the translation direction that minimizes the cost is the eigenvector corresponding to the smallest eigenvalue of the Schur complement:

$$
\boxed{\delta t^*=v_{\min}}
$$

The corresponding minimum cost is:

$$
\begin{aligned}
E_{\min}(v_{\min})
&=\frac12v_{\min}^TSv_{\min}\\
&=\frac12\lambda_{\min}v_{\min}^Tv_{\min}\\
&=\frac12\lambda_{\min}
\end{aligned}
$$

This is why we perform eigen-decomposition on the Schur complement.

Each eigenvector represents a translation direction, and its corresponding eigenvalue tells us how well LiDAR constrains translation along that direction, after rotation is allowed to optimally compensate.

## 5. Recovering the coupled degenerate motion

Once we find the weakest translation direction, we can also recover the corresponding compensating rotation.

Recall:

$$
\delta\theta^*=-H_{RR}^{-1}H_{Rt}\delta t
$$

Substitute $$v_{\min}$$ into the equation:

$$
\boxed{
\delta\theta^*=-H_{RR}^{-1}H_{Rt}v_{\min}
}
$$

Therefore, the combined motion that produces the smallest cost for a unit translation is:

$$
\boxed{
\delta x^*=
\begin{bmatrix}
-H_{RR}^{-1}H_{Rt}v_{\min}\\
v_{\min}
\end{bmatrix}
}
$$

This is useful because we can now distinguish between two types of translational degeneracy:

- **Pure translational degeneracy:** Translation along $$v_{\min}$$ barely increases the cost, even without rotation.
- **Coupled degeneracy:** Translation along $$v_{\min}$$ barely increases the cost when combined with a corresponding rotation.

For example, moving along a featureless straight hallway is a typical pure translational degeneracy. Moving around the center of a circular structure while simultaneously rotating can produce coupled degeneracy.

## 6. Using the Schur complement for degeneracy-aware fusion

We can perform eigen-decomposition:

$$
S=V\Lambda V^T
$$

where:

$$
\Lambda=
\begin{bmatrix}
\lambda_1&0&0\\
0&\lambda_2&0\\
0&0&\lambda_3
\end{bmatrix}
$$

We can use the condition number of $$S$$ as an indicator of relative translational degeneracy:

$$
\kappa(S)=
\frac{\lambda_{\max}}{\lambda_{\min}}
$$

A high condition number indicates that at least one translation direction is much more weakly constrained than the strongest direction.

However, a low condition number does not necessarily mean good observability. All three eigenvalues could be small. Therefore, the absolute magnitudes of the eigenvalues matter as well.

More importantly, we can use the eigenvalues and eigenvectors of the Schur complement to construct a translation information matrix.

Under the local Gaussian approximation, assuming properly weighted residuals:

$$
\boxed{\Omega_t=S=V\Lambda V^T}
$$

When $$S$$ is invertible, the corresponding marginal translation covariance is:

$$
\boxed{
\Sigma_t=S^{-1}=V\Lambda^{-1}V^T
}
$$

A small eigenvalue corresponds to a large variance along its eigenvector.

For LiDAR-inertial fusion, this means that we can trust LiDAR less along weak translation directions and allow the inertial estimate to have more influence.

The absolute covariance still needs to be properly calibrated. If we are fusing the full 6-DOF pose, we also need to account for the original rotation-translation correlations.

## 7. Takeaway

The difference between $$H_{tt}$$ and the Schur complement is essentially the difference between these two optimization problems:

$$
\boxed{
E(0,\delta t)=\frac12\delta t^TH_{tt}\delta t
}
$$

How much does translation increase the matching cost when rotation is fixed?

Versus:

$$
\boxed{
\min_{\delta\theta}E(\delta\theta,\delta t)
=\frac12\delta t^TS\delta t
}
$$

How much does translation increase the matching cost when rotation is allowed to optimally compensate?

The second one is a better indicator of translational degeneracy because it considers the coupling between translation and rotation.

Another benefit is that we can analyze the effect of combined 6-DOF motion using a 3×3 matrix whose eigenvectors are purely translational, without having to compare rotation in radians against translation in meters.
