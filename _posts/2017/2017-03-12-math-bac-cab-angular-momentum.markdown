---
layout: post
title: Math - Angular Momentum
subtitle: Angular Velocity, Inertia Tensor
date: '2017-03-12 13:19'
header-img: "img/post-bg-2015.jpg"
tags:
    - Math
---

For the cross product, skew-symmetric matrix and the BAC-CAB rule used below, see [Math - Cross Product](https://ricojia.github.io/2017/03/11/math-cross-product/).

## Angular Velocity

- Linear momentum: $$\mathbf p = m \mathbf v$$
- Angular velocity $$\boldsymbol\omega$$ relates to the linear velocity of a point at position $$\mathbf r$$ by:

$$
\boxed{\mathbf v=\boldsymbol\omega\times\mathbf r}
$$

![](https://i.postimg.cc/tT0cRspb/download.jpg)

So for a rigid body translating with $$\mathbf v_0$$ while rotating, the instantaneous velocity of a point is:

$$
\mathbf v = \mathbf v_0 + \boldsymbol\omega \times \mathbf r
$$

## Angular Momentum

Angular momentum is defined as:

$$
\mathbf L = \mathbf r \times \mathbf p, \quad \mathbf p = m \mathbf v
$$

Plug in $$\mathbf v = \boldsymbol\omega \times \mathbf r$$ and apply the BAC-CAB rule:

$$
\begin{aligned}
\mathbf L &= m\, \mathbf r \times (\boldsymbol\omega \times \mathbf r) \\
&= m\, \boldsymbol\omega (\mathbf r \cdot \mathbf r) - m\, \mathbf r (\mathbf r \cdot \boldsymbol\omega) \\
&= m \|\mathbf r\|^2 \boldsymbol\omega - m\, \mathbf r \mathbf r^T \boldsymbol\omega \\
&= m \left( \|\mathbf r\|^2 I - \mathbf r \mathbf r^T \right) \boldsymbol\omega
\end{aligned}
$$

The trick is rewriting $$\mathbf r (\mathbf r \cdot \boldsymbol\omega)$$ as the matrix product $$\mathbf r \mathbf r^T \boldsymbol\omega$$, which lets us factor out $$\boldsymbol\omega$$. So:

$$
\mathbf L = \mathbf I \boldsymbol\omega
$$

where $$\mathbf I$$ is the **inertia tensor**:

$$
\mathbf I = m
\begin{bmatrix}
y^2 + z^2 & -xy & -xz \\
-xy & x^2 + z^2 & -yz \\
-xz & -yz & x^2 + y^2
\end{bmatrix}
$$

The inertia tensor can be thought of as the "rotating mass": just as $$\mathbf p = m \mathbf v$$ for linear motion, $$\mathbf L = \mathbf I \boldsymbol\omega$$ for rotational motion.

### Conservation of Angular Momentum

![](https://nuclear-power.com/wp-content/uploads/2016/11/conservation-angular-momentum-min.png)
