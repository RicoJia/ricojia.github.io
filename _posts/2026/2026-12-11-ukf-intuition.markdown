---
layout: post
title: "[SLAM] UKF Intuition: Why It Can Beat EKF in Nonlinear Systems"
date: 2026-12-11 15:19
subtitle: Unscented Kalman Filter, Sigma Points, Weights, A Worked x² Example, Prediction and Update
comments: true
header-img: "img/post-bg-aurora-2.jpg"
tags:
  - SLAM
---

## 1. The Problem With Linearizing

Suppose your nonlinear motion model is:

$$
\begin{gather*}
f(x) = x^2
\end{gather*}
$$

and your current state estimate is `x̂ = 2`, with variance `P = 1`.

With an Extended Kalman Filter (EKF), the predicted mean is `f(2) = 4`. The EKF pushes the mean through the nonlinear function, then linearizes around that mean to update the covariance:

$$
\begin{gather*}
F = f'(\hat{x}) = 2\hat{x} = 4, \qquad P^- = F P F^T = 16
\end{gather*}
$$

But if `x` really is Gaussian with mean 2 and variance 1, then `x²` has:

$$
\begin{gather*}
E[x^2] = \hat{x}^2 + P = 5, \qquad \mathrm{Var}[x^2] = 4\hat{x}^2 P + 2P^2 = 18
\end{gather*}
$$

So the EKF's mean is off by 1, and its variance is too small (16 vs 18). Both errors come from the curvature: the parabola bends the distribution's right tail up more than its left tail, which shifts the mean. A tangent line can't see that.

This is often good enough for mild nonlinearities and small uncertainty, because over a small spread the function looks straight. When uncertainty is larger, the local linear approximation misses how the full distribution bends through the nonlinear dynamics.

## 2. Core UKF Idea

The Unscented Kalman Filter (UKF) asks:

> What happens to the entire uncertainty shape, not just the mean, when it passes through a nonlinear model?

Instead of linearizing `f(·)`, the UKF builds a small set of deterministically chosen samples around the mean, called sigma points. These points are propagated through the nonlinear model, and a mean and covariance are fitted to where they land.

- Each sigma point captures a direction and magnitude of uncertainty.
- No Jacobians are needed: `f` is only evaluated, never differentiated.
- Unlike a particle filter, the points are not random, and there are only `2n + 1` of them for an `n`-dimensional state.

## 3. Sigma Points

Typical UKF parameters:

$$
\begin{gather*}
\alpha = 10^{-3}, \quad \beta = 2, \quad \kappa = 0, \qquad \lambda = \alpha^2 (n + \kappa) - n
\end{gather*}
$$

- `α` sets how far the points spread from the mean.
- `κ` is a secondary spread parameter, usually 0.
- `β = 2` is optimal when the distribution is Gaussian. It only affects the covariance weight of the center point.

The sigma points are centered at the mean and spread by the covariance:

$$
\begin{gather*}
\mathcal{X}_0 = \hat{x} \\
\mathcal{X}_i = \hat{x} + \left[\sqrt{(n+\lambda)P}\right]_i, \quad \mathcal{X}_{i+n} = \hat{x} - \left[\sqrt{(n+\lambda)P}\right]_i, \quad i = 1, \dots, n
\end{gather*}
$$

- `[√M]_i` is the `i`-th column of a matrix square root, usually the Cholesky factor.

Each point gets a weight for the mean and one for the covariance:

$$
\begin{gather*}
W_0^{(m)} = \frac{\lambda}{n+\lambda}, \qquad W_0^{(c)} = W_0^{(m)} + (1 - \alpha^2 + \beta), \qquad W_i^{(m)} = W_i^{(c)} = \frac{1}{2(n+\lambda)}
\end{gather*}
$$

The mean weights sum to 1.

### 1D Example

For a 1D state, `n = 1`, so there are three points:

$$
\begin{gather*}
\mathcal{X}_0 = \hat{x}, \quad \hat{x} + \Delta, \quad \hat{x} - \Delta, \qquad \Delta = \sqrt{(n+\lambda)P}
\end{gather*}
$$

`Δ` grows with covariance: large covariance means a wider sigma point spread; small covariance means the points stay close to the mean.

Back to `f(x) = x²` with `x̂ = 2`, `P = 1`:

1. `λ = 10⁻⁶ - 1`, so `n + λ = 10⁻⁶` and `Δ = 0.001`. The points are 1.999, 2, 2.001.
2. Weights: `W_0^(m) ≈ -999,999`, `W_0^(c) ≈ -999,996`, and `W_1 = W_2 = 500,000`.
3. Push them through `f`: 3.996001, 4, 4.004001.
4. Weighted mean: 5. Weighted variance: 18.

Both match the true values exactly, where the EKF gave 4 and 16. (I checked this numerically, and with a Monte Carlo run of 2 million samples: 5.00 and 18.02.)

- Why exact: the sigma points and weights are chosen so that the weighted points have the same mean and covariance as the Gaussian. For a quadratic `f`, the output mean depends only on those two moments, so it comes out exactly. With `β = 2`, the variance comes out exactly too, in this case.
- A practical caveat: with `α = 10⁻³`, the points are only 0.001 apart and the weights are about ±10⁶. The UKF is then effectively measuring the local curvature very precisely, and the huge, opposite-sign weights can lose precision in floating point. Many implementations use a larger `α` (e.g. 0.1 to 1) for that reason.

## 4. Geometric Intuition in Higher Dimensions

In a state such as:

$$
\begin{gather*}
[p_x, p_y, p_z, v_x, v_y, v_z, \theta_x, \theta_y, \theta_z, \omega_x, \omega_y, \omega_z]
\end{gather*}
$$

(`n = 12`, so 25 sigma points), the sigma points are arranged along the covariance ellipsoid:

- High uncertainty in one dimension (for example yaw) places the sigma points farther in that direction.
- Correlations (for example between position and yaw) tilt the sigma point cloud, because the Cholesky columns are tilted.

So the UKF approximates how the uncertainty ellipsoid deforms through the nonlinear dynamics.

- Careful with the angles: adding and averaging `θ` like a vector only works for small angles. For a full 3D rotation, sigma points are usually built as small rotation perturbations around the mean (on the manifold), and the mean is computed iteratively.

## 5. Prediction Step

After generating sigma points `𝒳_i`, push each one through the motion model:

$$
\begin{gather*}
\mathcal{X}_i^- = f(\mathcal{X}_i)
\end{gather*}
$$

Predicted mean:

$$
\begin{gather*}
\hat{x}^- = \sum_{i=0}^{2n} W_i^{(m)} \mathcal{X}_i^-
\end{gather*}
$$

Predicted covariance, plus the process noise `Q`:

$$
\begin{gather*}
P^- = \sum_{i=0}^{2n} W_i^{(c)} \left(\mathcal{X}_i^- - \hat{x}^-\right)\left(\mathcal{X}_i^- - \hat{x}^-\right)^T + Q
\end{gather*}
$$

## 6. Update Step

The measurement model `h` is handled the same way: no Jacobian `H`, just sigma points.

1. Redraw sigma points from `x̂⁻` and `P⁻` (or reuse the propagated ones), and push them through the measurement model: `𝒵_i = h(𝒳_i)`.
2. Predicted measurement, its covariance (plus measurement noise `R`), and the state-measurement cross covariance:

$$
\begin{gather*}
\hat{z} = \sum_i W_i^{(m)} \mathcal{Z}_i \\
S = \sum_i W_i^{(c)} (\mathcal{Z}_i - \hat{z})(\mathcal{Z}_i - \hat{z})^T + R \\
P_{xz} = \sum_i W_i^{(c)} (\mathcal{X}_i - \hat{x}^-)(\mathcal{Z}_i - \hat{z})^T
\end{gather*}
$$

3. The usual Kalman update. `P_xz` plays the role of the EKF's `P Hᵀ`:

$$
\begin{gather*}
K = P_{xz} S^{-1}, \qquad \hat{x}^+ = \hat{x}^- + K (z - \hat{z}), \qquad P^+ = P^- - K S K^T
\end{gather*}
$$

## EKF vs UKF (One-Line Contrast)

- EKF: propagate the mean, and linearize the covariance around that mean (needs Jacobians).
- UKF: propagate a deterministic set of sigma points, capturing the nonlinear transformation of the uncertainty directly (no Jacobians, about `2n + 1` function evaluations per step).

What the UKF does NOT do: it still represents the result as one Gaussian. If the true distribution becomes multimodal (e.g. two possible positions in a symmetric corridor), the UKF can't represent that either; that's what a particle filter is for.
