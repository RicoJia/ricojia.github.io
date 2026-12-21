---
layout: post
title: "[Mumble Robot] 2D Lidar Scan-to-Map Matching: Global Search and Gauss-Newton Refinement"
date: 2026-09-13 13:19
subtitle: Offline Tool Review, Truncated Signed Distance Field, Grid Search, Huber-Weighted Gauss-Newton, Motion Prior, Likelihood Field Score, Global Localizer Timeline, Backend-Free Map Builder
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
  - mumble-robot
---

## Introduction

Given a 2D occupancy map and a lidar scan, we want to find the robot pose that best aligns the lidar endpoints with the map. This is the offline "best fit" (`mumblebot/analysis-tools/scan_map_fit.py`), used as the reference trajectory when scoring Mumble's odometry and global localizer. It is slow on purpose, and shares no code with the nodes under test. 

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

## 5. The Global Localizer's Likelihood Score

The global localizer scores a pose differently: with a likelihood field. In a likelihood-field localizer, likelihood measures how well the lidar scan agrees with the map, given a candidate robot pose. It is calculated using the distance between each transformed lidar endpoint and the nearest occupied map cell, rather than the ratio of measured range to expected range (as in a beam model, which ray-casts each beam).

### 5.1 Calculate the Endpoint-to-Map Distance

Given a lidar measurement with range `r_i` and beam angle `α_i`:

$$
\begin{gather*}
\mathbf{p}_i^L = \begin{bmatrix} r_i \cos \alpha_i \\ r_i \sin \alpha_i \end{bmatrix}
\end{gather*}
$$

Transform the point into the map frame using the candidate lidar pose `(R, t)`:

$$
\begin{gather*}
\mathbf{p}_i^M = R \mathbf{p}_i^L + \mathbf{t}
\end{gather*}
$$

Look up the distance field:

$$
\begin{gather*}
\boxed{d_i = D(\mathbf{p}_i^M)}
\end{gather*}
$$

- The localizer searches over the lidar's pose in the map, then converts the winner to `base_link` with the mount transform: `map_to_base = map_to_laser * base_to_laser⁻¹`.
- Its `D` is the unsigned field: one `cv::distanceTransform`, distance to the nearest occupied cell, not truncated. The lookup is the nearest cell, not bilinear.
- Beams that are NaN, infinite, or outside `[range_min, range_max]` are skipped.

### 5.2 Convert Distance Into Likelihood

Assume the measurement-to-map error follows a Gaussian distribution with standard deviation `σ`. The Gaussian probability density is:

$$
\begin{gather*}
p(d_i) = \frac{1}{\sqrt{2\pi} \sigma} \exp\left(-\frac{d_i^2}{2\sigma^2}\right)
\end{gather*}
$$

For intuition, ignore the normalization constant and use the Gaussian-shaped score:

$$
\begin{gather*}
L_i = \exp\left(-\frac{d_i^2}{2\sigma^2}\right)
\end{gather*}
$$

The closer a point is to the wall, the higher its likelihood score.

The code adds one more piece: a uniform floor for random returns (people, furniture missing from the map), weighted by `z_rand`:

$$
\begin{gather*}
\boxed{L_i = z_{hit} \exp\left(-\frac{d_i^2}{2\sigma^2}\right) + \frac{z_{rand}}{r_{max}}}
\end{gather*}
$$

- Defaults (`LikelihoodFieldParams`): `σ = 0.2` m, `z_hit = 0.95`, `z_rand = 0.05`, `r_max = 12` m. These aren't read from the YAML.
- So the floor is `0.05 / 12 ≈ 0.0042`. A beam that lands nowhere near a wall costs at most `log(0.0042) ≈ -5.5`, instead of growing with `d²` forever. One stray beam can't sink a good pose.
- A beam right on a wall scores `log(0.95 + 0.0042) ≈ -0.05`. A point outside the map gets the floor.
- `L_i` is precomputed for every cell when the map arrives, so scoring a beam is one lookup.

### 5.3 Calculate the Likelihood of the Entire Scan

Assuming independent lidar measurements, the joint likelihood is the product of the individual likelihoods:

$$
\begin{gather*}
L_{scan} = \prod_{i=1}^{N} L_i
\end{gather*}
$$

However, multiplying hundreds of numbers smaller than 1 underflows: 500 beams at 0.01 each is `1e-1000`, below the smallest double (about `1e-308`). Therefore, we take the logarithm:

$$
\begin{gather*}
\ell_{scan} = \log\left(\prod_{i=1}^{N} L_i\right) = \sum_{i=1}^{N} \log L_i
\end{gather*}
$$

Using the simplified Gaussian score (no floor):

$$
\begin{gather*}
\ell_{scan} = \sum_{i=1}^{N} \log\left(e^{-\frac{d_i^2}{2\sigma^2}}\right) = -\frac{1}{2\sigma^2} \sum_{i=1}^{N} d_i^2
\end{gather*}
$$

Finally, divide by the number of valid beams:

$$
\begin{gather*}
\boxed{\bar{\ell} = -\frac{1}{2N\sigma^2} \sum_{i=1}^{N} d_i^2}
\end{gather*}
$$

This is the mean log-likelihood.

- Without the floor, this has the same form as the offline grid-search cost: `ℓ̄ = -C(ξ) / 2σ²`. Maximizing one is minimizing the other. They still differ in the field (unsigned and untruncated here, signed and truncated offline) and in the floor, which is what keeps stray beams from dominating the localizer.
- The code sums `log(L_i + 1e-300)`, the `1e-300` only guarding against `log(0)`, and divides by the valid beam count.
- Why divide by `N`: the total depends on how many beams are valid, which changes scan to scan. The mean (nats per beam) can be compared with a fixed threshold.
    - The localizer rejects a pose when `ℓ̄ < -3.5` (`min_mean_log_likelihood_threshold`). The config comment says good alignments score roughly -3.0 to -1.5 (unverified).

`σ` represents how far a lidar endpoint is expected to be from the nearest occupied map cell, assuming the robot pose is correct. It is normally a given estimate, covering lidar noise, map resolution and small map errors. A larger `σ` makes the field smoother, so a coarse search still sees a slope toward the right pose, but it also tells poses apart less sharply.

## 6. The Global Localizer, Scan by Scan

This is the overall time structure of `mumble_global_localizer`, the online localizer that the offline tool grades. Verified against branch `MUMB-4/2-code-orgs` (`2f6cf73`).

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/ground-robot/global-localizer-flow.svg" height="500" alt="Global localizer flow: RF2O odometry, lidar scan and map feed the predicted lidar pose, then likelihood-field search, ICP, and a map-to-odom update"/>
    </figure>
</p>
</div>

The odometry here is the EKF's `odom → base_link`, which is driven by RF2O (lidar odometry) and the IMU. The localizer only publishes the correction `map → odom` on top of it.

1. A scan comes in on `/scan/raw`. Scans are ignored until the map has arrived.
    1. Retrieve the lidar mounting transform `T^B_L` (`base_link → laser`) from TF.
        - It is not cached: it is looked up again (latest value) on every scan, because `joint_state_publisher` publishes it on `/tf`, not `/tf_static`.
2. Synchronize odometry with the scan.
    - Look up `odom → base_link` at the scan timestamp.
    - Wait up to 100 ms (`tf_timeout_sec`) for that odometry TF to become available, because odometry lags the scan slightly.
    - If unavailable, skip the scan. This does not count as a localization failure: the bad-score counter is untouched.
3. Odometry is in time, so do scan matching. Which kind depends on the mode:
    - Tracking (the normal case): a local search around the predicted pose, steps 3.1–3.4.
    - Global search: at startup with no initial pose, or after 3 failed scans. See 3.5.
    - A pose from `/initialpose` (RViz) is taken as-is for the next scan, and tracking starts from it.

    1. Predict the robot pose, using the stored `map → odom` correction and the current odometry:

        $$
        \begin{gather*}
        T^M_{B,pred} = T^M_O \, T^O_B
        \end{gather*}
        $$

    2. Convert the predicted robot pose to the lidar pose, because the search is done over lidar poses:

        $$
        \begin{gather*}
        T^M_{L,pred} = T^M_{B,pred} \, T^B_L
        \end{gather*}
        $$

    3. Likelihood-field search around the predicted lidar pose.
        - Window: ±20 cm in x and y with 5 cm steps, and a yaw window of ±0.15 rad with 0.06 rad steps.
            - The yaw grid only reaches `floor(0.15 / 0.06) = 2` steps, so it is really ±0.12 rad. That's 9 × 9 × 5 = 405 candidates, plus the seed itself.
        - For each candidate, transform every valid lidar endpoint into the map frame, `p_i^M = R p_i^L + t`, look up its distance to the nearest occupied cell `d_i = D(p_i^M)`, and convert it into a likelihood (section 5):

            $$
            \begin{gather*}
            P_i = z_{hit} \exp\left(-\frac{d_i^2}{2\sigma^2}\right) + \frac{z_{rand}}{r_{max}}
            \end{gather*}
            $$

            - This is the exact formula in `likelihood_field.cpp`, with `σ = 0.2` m, `z_hit = 0.95`, `z_rand = 0.05`, `r_max = 12` m.
        - Select the pose with the highest score. Candidates are ranked by the total log-likelihood `Σ log P_i`, not the mean, so a pose that keeps more beams on the map wins.
        - Then the yaw is refined below the 0.06 rad grid: with x and y fixed at the winner, every yaw in the window is weighted by `exp(ℓ - ℓ_best)` and averaged on the circle. This removes the jitter of snapping to the yaw grid.
    4. Multi-pass point-to-point ICP.
        - Use the likelihood-field search result as the initial guess.
        - Map points are the occupied cells (every second cell, `map_obstacle_stride_cells`). Each scan point is paired with its nearest map point `q_i` within the correspondence distance, and ICP minimizes the point-to-point residual:

            $$
            \begin{gather*}
            E(R, t) = \sum_i \lVert R p_i + t - q_i \rVert^2
            \end{gather*}
            $$

            - Each iteration solves it in closed form (an SVD of the 2 × 2 cross-covariance), until the step is under 3 mm and 0.003 rad.
        - Perform two passes with progressively smaller maximum correspondence distances, so the first pass can pull in from farther away and the second can't be biased by points 10 cm off:

            | Parameter | Pass 1 | Pass 2 |
            |---|---:|---:|
            | Max correspondence distance | 10 cm | 5 cm |
            | Max iterations | 25 | 25 |
            | Min correspondences | 40 | 40 |
            | Scan subsampling stride | 3 | 3 |

        - The output pose of the first pass becomes the initial guess for the second pass.
        - If ICP refinement fails, fall back to the likelihood-field search result. It fails when either pass doesn't converge, or when the result moved more than 1.2 m or 1.0 rad from its seed (the sanity gate).
        - The ICP result is re-scored with the likelihood field. It is not compared with the search's score: ICP's geometric fit is trusted over the coarser grid.
    5. Accept or reject the scan.
        1. If the mean log-likelihood is below -3.5, reject:

            $$
            \begin{gather*}
            \bar{\ell} = \frac{1}{N} \sum_{i=1}^{N} \log P_i
            \end{gather*}
            $$

            - How the mean likelihood is calculated (your TODO): not from a measured / map distance ratio. Each beam's `P_i` comes only from the distance between its endpoint and the nearest wall, `d_i`. `N` counts only the valid beams. See section 5.3.
            - A rejected scan leaves `map → odom` alone, so the next scan is again predicted through odometry.
        2. Otherwise, convert the lidar pose to the `base_link` pose, `T^M_B = T^M_L (T^B_L)⁻¹`, and store the new correction, `T^M_O = T^M_B (T^O_B)⁻¹`. It is published right away.
    6. If scan matching failed 3 times in a row (`bad_score_limit`), switch to global search. It runs on the next scan, and every scan after that until it succeeds:
        1. Evaluate the entire map using every fourth beam: a grid with 25 cm steps over the map's extent, and 15° (0.26 rad) steps over the full circle of yaw.
            - Every fourth beam is only a speed knob, because the survivors are re-scored next.
        2. Select up to 10 spatially distinct candidates using non-maximum suppression (NMS). Two candidates are the same hypothesis if they are within 2 steps of each other (50 cm and 30°), so the top 10 aren't one basin sampled 10 times.
        3. Re-score those candidates using every valid beam.
        4. Perform multi-pass ICP on each candidate, with wider passes than tracking: 30, 15, then 8 cm. The global grid is 25 cm coarse, so the first pass has to reach that far.
        5. Select the best successful ICP result, primarily based on the lowest RMSE. The likelihood only breaks ties when no RMSE is available. If every ICP fails, the best re-scored candidate is used.
        6. Check its mean log-likelihood against -3.5. If it passes, store `map → odom` and go back to tracking. If not, try again on the next scan.
4. In the meantime, no matter what happens, a timer keeps publishing the latest `map → odom` at 20 Hz (`map_to_odom_publish_rate_hz`), once the first correction exists.
    - Why: consumers look up `map → base_link` between scans and while scans are skipped or rejected. A stale TF would make those lookups fail, and the robot keeps moving through odometry anyway.

The localizer does NOT estimate velocity or smooth poses over time: each accepted scan replaces the correction outright. It also doesn't build or update the map.

## The Offline Tool's Whole Pipeline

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

## Building A Map Without A Backend: `scan_line_map.py`

This second offline tool shows how clean a map the lidar scans alone can give, with only a front end: no loop closure, no pose graph. So whatever stays blurry in its map is drift. Verified against branch `MUMB-6/fix3-offline-2D-slam` (`d730ae0`).

Arch:

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/ground-robot/scan-line-map-flow.svg" height="260" alt="scan_line_map flow: /scan/corrected and the predicted lidar pose from /odom feed point-to-line ICP against the map so far; the scan is inserted into 2 cm cells, whose means become the next match target; the output is a map PNG, mp4 and poses"/>
    </figure>
</p>
</div>

```
python3 analysis-tools/scan_line_map.py --input-bag bags/static_bag-N --out /tmp/maps --video
```

1. Retrieve the scan and odometry.
    1. `load_scans_and_odometry` just reads the scan topic (`/scan/corrected`), the odom topic (`/odom`) and the first-seen `/tf`, `/tf_static` transform of each frame.
    2. No mid-turn time `t_mid = t_start + T/2` here: `scan_corrector` already stamps `/scan/corrected` at mid-turn, so we take the odom row nearest that stamp (no interpolation).
2. Get the lidar mount pose: `mount_pose` chains the first-seen TFs from `base_link` to the scan frame. If the chain is missing, it warns and uses identity.
3. Build the map (`build_map`, per scan).
    1. Ranges → lidar-frame points, keeping finite returns between 0.15 and 12 m.
    2. The first scan is not matched: it is placed at the origin, so the map frame is the first scan's lidar pose.
    3. Predict the lidar pose from the odometry's motion since the last scan:

        $$
        \begin{gather*}
        T_{k} = T_{k,odom} \, T_{mount}, \quad \Delta T = T_{k-1}^{-1} T_{k}, \quad pose_k = pose_{k-1} \, \Delta T
        \end{gather*}
        $$

        - `T_k` is the lidar pose in the odom frame. Only the odometry's relative motion is used, applied to our previous matched pose, so each ICP correction carries forward instead of being overwritten by the odometry's own drift.
    4. `MatchTarget`: what the scan is matched to.
        - Default: the map's cell means within 8 m of the predicted pose. The target is rebuilt every 5 scans, so in between, the 8 m crop is still around the pose from the last rebuild.
        - With `--match-recent-scans`: the raw points of the last 20 scans, rebuilt every scan.
        - Use a k-d tree (OpenCV FLANN) to find the 7 nearest neighbors of each target point (including itself). Then find the eigenvectors of their covariance: the smallest one is the line normal `n`, the direction across the local wall.
    5. `match_point_to_line`: find the nearest target points, get the line Jacobian, weights and Hessian, then step. Up to 20 iterations:
        1. Drop matches at 30 cm or more, or at or above `max(5 cm, 80th percentile)` of this iteration's match distances. So while the scan is still off (80th percentile above 5 cm), the worst 20% are dropped; once it fits, everything under 5 cm is kept. Stop if fewer than 20 are left.
        2. Residual, Jacobian and Cauchy weights at 2 cm, with `q` the scan point moved by the current pose and `p` its nearest target point:

            $$
            \begin{gather*}
            r = n \cdot (q - p), \quad J = \begin{bmatrix} n_x & n_y & n_y q_x - n_x q_y \end{bmatrix}, \quad w = \frac{1}{1 + (r / 0.02)^2}
            \end{gather*}
            $$

            - The third Jacobian entry: a small yaw `δθ` applied on the left moves `q` by `δθ (-q_y, q_x)`, and its component along `n` is `n_y q_x - n_x q_y`.
            - Point-to-line, not point-to-point: a point may slide along the wall at no cost, so the sparse scan doesn't get pulled toward wherever the map happens to have points.
        3. Solve and step:

            $$
            \begin{gather*}
            H = J^T W J + 10^{-6} I, \quad step = -H^{-1} J^T W r, \quad pose = step \cdot pose
            \end{gather*}
            $$

            - The step is applied on the left, i.e. in the map frame, matching the Jacobian. Stop when the step's largest entry (meters or radians) is under `1e-4`.
    6. Add the points: `CellMap` keeps the sum and count of the points in each 2 cm cell. The cell means are the match target, not what's drawn.
4. Save the map: `<bag>_<map|recent>.png`, `.poses.npy` (the lidar poses), and an mp4 with `--video`.
    1. Map sharpness, printed in the title: the occupied 2 cm cell count (fewer for the same points: sharper), and the median wall thickness.
        1. Randomly draw 20000 world points (all scans' raw points, not cell means; seed 0).
        2. For each, retrieve its 30 nearest neighbors (including itself).
            - So this is local: with thousands of scans, these 30 sit in a patch a few mm across, so a doubled wall 10 cm apart can still look thin. The cell count catches that better. (Unverified, reasoned from point density.)
        3. Get the centroid of these 30 points.
        4. Calculate their covariance matrix (divided by 30).
        5. `σ_wall = sqrt(λ_min)`: the RMS spread across the wall. It is a standard deviation, not the full thickness.
        6. Return the median over the 20000 points.
    2. `draw_map` returns a **lidar hit-density map**.
        1. It simply renders the hits per 2 cm cell, plus the lidar path in orange. White = no hits, darker = more hits. The extent is the 0.5–99.5 percentile of the points plus 30 cm, so far strays are cut off.
        2. The intensity is

            $$
            \begin{gather*}
            255 \cdot \left(1 - \text{clip}\left(\frac{\log(1 + hits)}{s}, 0, 1\right)\right), \quad s = \log(1 + p_{97})
            \end{gather*}
            $$

            - `p_97` is the 97th percentile of the nonzero hit counts, so the busiest 3% of cells are fully black, and the log keeps a wall seen once from vanishing next to one seen a thousand times.
        3. With `--video`, the scans are added to a video: one frame every 4 scans, 24 fps, the current scan as blue dots, and the final map held for 2 s. `s` is recomputed every frame, so the gray scale shifts while the map grows.
    3. White cells could be free or unknown. There is no ray tracing, free-space clearing, or occupancy probability update: this is not an occupancy grid.

What it does NOT do: loop closure or any backend. Matching against the map, rather than only the last 20 scans, lines a revisit up with the first visit only while the drift is smaller than the wall spacing.
