---
layout: post
title: "2D Lidar Scan-to-Map Matching: Global Search and Gauss-Newton Refinement"
date: 2026-12-11 13:19
subtitle: Offline Tool Review, Truncated Signed Distance Field, Grid Search, Huber-Weighted Gauss-Newton, Motion Prior
comments: true
header-img: "img/post-bg-beach-1.jpg"
tags:
  - Robotics
  - SLAM
---

## Introduction

Given a 2D occupancy map and a lidar scan, we want to find the robot pose that best aligns the lidar endpoints with the map. This is the offline "best fit" (`mumblebot/analysis-tools/scan_map_fit.py`), used as the reference trajectory when scoring Mumble's odometry and global localizer. It is slow on purpose, and shares no code with the nodes under test. This post follows branch `MUMB-5/analysis-tool-scan-match-improvement` (`187da08`).

The pipeline consists of three stages:

1. Construct a truncated signed distance field (TSDF) from the map.
2. Perform a discrete global search around the initial pose.
3. Refine the best candidate using Gauss-Newton optimization.
4. From the third scan on, both stages also include a motion prior that pulls the fit toward the predicted pose.

## 1. Truncated Signed Distance Field (TSDF)

For each location in the map, we calculate its signed distance to the nearest obstacle boundary. Previously, a map pixel only told us whether a location was occupied. A distance field tells us how far a location is from the nearest obstacle surface, so we don't need a nearest-neighbor search for every lidar point in every iteration.

$$
\begin{gather*}
D_s(\mathbf{p}) =
\begin{cases}
+d(\mathbf{p}, \partial \mathcal{O}), & \text{outside obstacle} \\
0, & \text{on boundary} \\
-d(\mathbf{p}, \partial \mathcal{O}), & \text{inside obstacle}
\end{cases}
\end{gather*}
$$

Why signed: an unsigned field (distance to the nearest occupied cell) is zero anywhere inside an obstacle, so a scan point can sink into a wall at no cost. Walls in the apt_433 map are bands a median 4 cells thick, and with the unsigned field the points settled a median 3.5 cm inside them. The signed field is zero only on the surface, and pushes points inside an obstacle back out to it.

We also truncate the distance to limit the influence of distant outliers, e.g. furniture or people that aren't in the map:

$$
\begin{gather*}
D(\mathbf{p}) = \text{clip}(D_s(\mathbf{p}), -d_{max}, d_{max}), \quad d_{max} = 0.5 \text{ m}
\end{gather*}
$$

We construct the field using two OpenCV distance transforms:

```python
free = (~occupied).astype(np.uint8)
to_occupied = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
to_free = cv2.distanceTransform(occupied.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
# The surface lies half a cell from the cell centers on either side of it.
dist = np.where(occupied, 0.5 - to_free, to_occupied - 0.5)
# Image row 0 is the top of the map (max y); flip so row index grows with y.
tsdf = np.clip(dist[::-1] * resolution, -truncate_m, truncate_m)
```

- `cv2.distanceTransform()` calculates the distance from every nonzero cell to its nearest zero cell, center to center, in cells. In a grid map, occupied is 1 and free is 0.
    - So `distanceTransform(free)` gives each free cell its distance to the nearest occupied cell, and `distanceTransform(occupied)` gives each occupied cell its distance to the nearest free cell.
- The `0.5` shift: both transforms measure to a cell center, but the surface lies on the cell edge, half a cell away. Without it, there would be no zero crossing: the last free cell reads +1 cell and the first occupied cell reads -1 cell.
- This gives a discrete approximation of the signed boundary distance.
- `--unsigned-field` still builds the old unsigned field, for comparison.

We also precompute the spatial gradients of the distance field:

$$
\begin{gather*}
D_x = \frac{\partial D}{\partial X}, \quad D_y = \frac{\partial D}{\partial Y}
\end{gather*}
$$

Using central finite differences (`np.gradient`, one-sided at the map edges) with map resolution `h`:

$$
\begin{gather*}
D_x(X, Y) \approx \frac{D(X+h, Y) - D(X-h, Y)}{2h} \\
D_y(X, Y) \approx \frac{D(X, Y+h) - D(X, Y-h)}{2h}
\end{gather*}
$$

During optimization, we use bilinear interpolation to obtain the distance and gradients at continuous map coordinates. A point outside the map reads as `+d_max`, with zero gradient.

## 2. Global Search

The robot pose is represented by:

$$
\begin{gather*}
\boldsymbol{\xi} = \begin{bmatrix} x & y & \theta \end{bmatrix}^T
\end{gather*}
$$

Each valid lidar beam (finite, and within the range limits) with range `r_i` and beam angle `φ_i` becomes a point in the lidar frame. The lidar mounting transformation, from the first-seen TF chain in the bag, moves it into `base_link`. Its endpoint in the map frame is then:

$$
\begin{gather*}
\mathbf{p}_i^M = \begin{bmatrix} x + r_i \cos(\theta + \phi_i) \\ y + r_i \sin(\theta + \phi_i) \end{bmatrix}
\end{gather*}
$$

Here, `r_i` and `φ_i` are expressed relative to `base_link`, with the lidar mounting transformation already incorporated. (The code keeps the points as Cartesian `(p_x, p_y)` in `base_link` and rotates them by `θ`; this is the same thing.)

Given an initial pose `ξ_0`, we generate candidate poses by discretizing the search space:

$$
\begin{gather*}
\boldsymbol{\xi}_{ijk} = \begin{bmatrix} x_0 + i \Delta x \\ y_0 + j \Delta y \\ \theta_0 + k \Delta \theta \end{bmatrix}
\end{gather*}
$$

| Scan | XY window | XY step | Yaw window | Yaw step |
| --- | --- | --- | --- | --- |
| First | ±30 cm | 5 cm | ±15° | 0.02 rad |
| Later | ±15 cm | 3 cm | ±0.12 rad (≈7°) | 0.015 rad |

- The first scan gets a wider window because `ξ_0` is typed in by hand (`--initial`). Later scans start from a motion prediction, so a smaller window is enough.
- The first-scan grid is 13 × 13 × 27 ≈ 4,600 candidates.

For each candidate pose:

- Transform the sampled lidar endpoints into the map frame. The search uses every second point, to halve the cost.
- Look up their distances.
- Calculate the mean squared distance.

$$
\begin{gather*}
C(\boldsymbol{\xi}) = \frac{1}{N} \sum_{i=1}^{N} D(\mathbf{p}_i^M)^2
\end{gather*}
$$

Select the candidate with the lowest cost:

$$
\begin{gather*}
\boldsymbol{\xi}_{best} = \arg\min_{\boldsymbol{\xi} \in \mathcal{G}} C(\boldsymbol{\xi})
\end{gather*}
$$

The search is bounded around the initial pose rather than covering the entire map. For subsequent scans, we use a constant relative-motion assumption to seed the search:

- First scan: `T_seed,0 = T_initial`.
- Second scan: the first scan's fitted pose (there is no motion to extrapolate yet).
- From the third scan on:

$$
\begin{gather*}
\Delta T_{k-1} = T_{k-2}^{-1} T_{k-1} \\
T_{seed,k} = T_{k-1} \Delta T_{k-1}
\end{gather*}
$$

## 3. Gauss-Newton Refinement

Starting from the best grid-search candidate, we perform continuous optimization to find a more precise robot pose. It uses all points, not every second one.

### 3.1 Residual

Each lidar endpoint contributes one residual:

$$
\begin{gather*}
e_i(\boldsymbol{\xi}) = D(\mathbf{p}_i^M)
\end{gather*}
$$

Our objective is to minimize:

$$
\begin{gather*}
E(\boldsymbol{\xi}) = \frac{1}{2} \sum_{i=1}^{N} e_i(\boldsymbol{\xi})^2
\end{gather*}
$$

### 3.2 Jacobian

Define:

$$
\begin{gather*}
\gamma_i = \theta + \phi_i
\end{gather*}
$$

The transformed lidar endpoint is:

$$
\begin{gather*}
\mathbf{p}_i^M = \begin{bmatrix} x + r_i \cos \gamma_i \\ y + r_i \sin \gamma_i \end{bmatrix}
\end{gather*}
$$

Since `r_i` and `φ_i` are fixed measurements, differentiating with respect to the robot pose gives:

$$
\begin{gather*}
\frac{\partial \mathbf{p}_i^M}{\partial \boldsymbol{\xi}} = \begin{bmatrix} 1 & 0 & -r_i \sin \gamma_i \\ 0 & 1 & r_i \cos \gamma_i \end{bmatrix}
\end{gather*}
$$

Using the chain rule:

$$
\begin{gather*}
J_i = \frac{\partial D}{\partial \mathbf{p}_i^M} \frac{\partial \mathbf{p}_i^M}{\partial \boldsymbol{\xi}} = \begin{bmatrix} D_x & D_y \end{bmatrix} \begin{bmatrix} 1 & 0 & -r_i \sin \gamma_i \\ 0 & 1 & r_i \cos \gamma_i \end{bmatrix}
\end{gather*}
$$

Therefore:

$$
\begin{gather*}
\boxed{J_i = \begin{bmatrix} D_x & D_y & r_i (D_y \cos \gamma_i - D_x \sin \gamma_i) \end{bmatrix}}
\end{gather*}
$$

The rotation term describes how the lidar endpoint moves tangentially when the robot rotates, projected onto the distance-field gradient.

### 3.3 Linearization

Using a first-order Taylor expansion:

$$
\begin{gather*}
e_i(\boldsymbol{\xi} + \Delta \boldsymbol{\xi}) \approx e_i(\boldsymbol{\xi}) + J_i \Delta \boldsymbol{\xi}
\end{gather*}
$$

Stacking all lidar residuals and Jacobians:

$$
\begin{gather*}
\mathbf{e} = \begin{bmatrix} e_1 \\ e_2 \\ \vdots \\ e_N \end{bmatrix}, \quad J = \begin{bmatrix} J_1 \\ J_2 \\ \vdots \\ J_N \end{bmatrix}
\end{gather*}
$$

We obtain a linear least-squares problem:

$$
\begin{gather*}
\min_{\Delta \boldsymbol{\xi}} \| \mathbf{e} + J \Delta \boldsymbol{\xi} \|^2
\end{gather*}
$$

Setting the derivative to zero:

$$
\begin{gather*}
J^T J \Delta \boldsymbol{\xi} = -J^T \mathbf{e}
\end{gather*}
$$

Therefore:

$$
\begin{gather*}
\boxed{\Delta \boldsymbol{\xi} = -(J^T J)^{-1} J^T \mathbf{e}}
\end{gather*}
$$

### 3.4 Robust Weighting and Regularization

Points at either truncation limit are excluded first (`|d| < 0.999 * 0.5 m`), because the saturated distance field provides no useful gradient. If fewer than 10 points are left, the refinement stops.

We use Huber weights to reduce the influence of large residuals, e.g. furniture that is missing from the map:

$$
\begin{gather*}
w_i = \frac{\delta}{\max(|e_i|, \delta)}
\end{gather*}
$$

where `δ = 0.05` m. Residuals under 5 cm get full weight; a residual of 20 cm gets a quarter.

Define the weight matrix:

$$
\begin{gather*}
W = \text{diag}(w_1, \ldots, w_N)
\end{gather*}
$$

We also add a small diagonal regularization term to improve numerical stability:

$$
\begin{gather*}
H = J^T W J + \lambda I, \quad \lambda = 10^{-6}
\end{gather*}
$$

The final pose correction is:

$$
\begin{gather*}
\boxed{\Delta \boldsymbol{\xi} = -(J^T W J + \lambda I)^{-1} J^T W \mathbf{e}}
\end{gather*}
$$

Regularization improves numerical stability but does not resolve geometric degeneracy, e.g. a long featureless corridor still leaves the along-corridor direction unconstrained.

### 3.5 Iterative Optimization

Update the robot pose (and wrap `θ` to [-π, π]):

$$
\begin{gather*}
\boldsymbol{\xi}_{k+1} = \boldsymbol{\xi}_k + \Delta \boldsymbol{\xi}_k
\end{gather*}
$$

At each iteration:

1. Transform lidar endpoints using the current pose.
2. Look up distances and spatial gradients.
3. Drop truncated points, then recalculate residuals, Jacobians and Huber weights.
4. Solve the weighted least-squares problem.
5. Update the pose.

Repeat until the step is below 0.1 mm and 1e-4 rad, or for at most 15 iterations.

## 4. Motion Prior Filtering

A measurement first: every wall band has two faces. So a signed-field fit has near-equal minima about one band thickness apart (a median 4 cells), and the fit can flip between them from scan to scan. The same happens in geometrically degenerate places, such as a corridor where the scan doesn't pin one direction.

Therefore, we introduce a motion prior that penalizes large deviations from the predicted pose. Instead of minimizing only the point-to-surface residuals, we augment the objective with a regularization term:

$$
\begin{gather*}
\boldsymbol{\xi}^* = \arg\min_{\boldsymbol{\xi}} \left[ \sum_{i=1}^{N} \frac{e_i(\boldsymbol{\xi})^2}{\sigma_p^2} + \Delta \boldsymbol{\xi}^T W \Delta \boldsymbol{\xi} \right]
\end{gather*}
$$

where `Δξ = ξ - ξ_seed` is the deviation from the predicted pose (the constant-motion seed from section 2, with the yaw difference wrapped), and

$$
\begin{gather*}
W = \begin{bmatrix} 1/\sigma_x^2 & 0 & 0 \\ 0 & 1/\sigma_y^2 & 0 \\ 0 & 0 & 1/\sigma_\theta^2 \end{bmatrix}
\end{gather*}
$$

1. Although `W` is constant, the penalty increases quadratically with the pose deviation. During optimization, the motion prior contributes an additional gradient of `2WΔξ` and a Hessian of `2W`, pulling the solution toward the predicted pose.
2. We use `σ_x = σ_y = 2` cm, `σ_θ = 1°`, and `σ_p = 5` cm.
    - Why 2 cm: it breaks ties between wall faces without overruling the scan. At 1 cm, the prior starts to overrule it.
    - Scale: one sigma of pose offset costs as much as one point 5 cm off its surface. A scan has hundreds of points, so the prior only decides when the scan can't.
3. In the code, the objective is multiplied through by `σ_p²` (same minimum), so the prior's information is `(σ_p / σ)²` per axis, in point-residual units:
    - Gauss-Newton: `H += diag(info)` and `g += info * Δξ`, next to the Huber-weighted point terms. The Huber weights apply only to the points, not to the prior.
    - Grid search: each candidate's cost becomes `mean(D²) + Σ info Δξ² / N`, with `N` the full point count. Dividing by the full count, not the halved one, keeps the prior's weight the same as in the refinement.
4. When it applies: only from the third scan on, when two previous fits give a motion to extrapolate. The first scan (hand-typed initial pose) and the second (seeded with the first fit) have no prior.

## The Whole Pipeline

1. Occupancy map → truncated distance field → spatial gradients. Done once.
2. For every scan:
    1. Lidar scan → valid points → `base_link` points, via the mount transform.
    2. Seed: initial pose, previous pose, or constant-motion prediction. The prediction is also the motion prior's center.
    3. Global grid search around the seed, on every second point → best candidate pose.
    4. Gauss-Newton refinement on all points → refined robot pose.
3. Refined poses → reference trajectory.

Both grid search and Gauss-Newton refinement are performed for every scan in the offline reference trajectory.

## What the Output Is Used For

- Each reference pose gets two quality metrics: the RMS of `D` over all endpoints, and the inlier fraction (endpoints with `|D| < 10` cm, i.e. within 10 cm of a surface).
- Poorly fitted poses are excluded from the comparisons, but they stay in the trajectory and still seed the next scan.
- The reference trajectory is used to score odometry and the global localizer. The tool never uses RF2O, EKF, IMU, or the localizer's poses, so it is an independent reference.
