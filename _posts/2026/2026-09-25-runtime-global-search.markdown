---
layout: post
title: "[Mumble Robot] Runtime Global Search"
date: 2026-09-25 13:19
subtitle: Wall-Fit Tracking, Widened Search Windows, Motion Prior, Bilinear Gradient, Huber Gauss-Newton, Map-Wide Grid Search, Pose NMS, Inlier-Fraction Selection
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
  - mumble-robot
---

## Introduction

Like the [offline tool](/2026/09/16/offline-reference-trajectory-wall-centerlines/), the localizer fits scans to the map's wall centerlines at run time. First it thins the map into centerlines and outlines, once per map. Then, for every scan, it searches a small window around the odometry prediction and refines the best pose with Gauss-Newton on the distance field. The timing to run this search is important: **a global search over the whole map only runs when tracking is lost.**

This is the new architecture on `MUMB-10/remove-likelihood-field` (`b3a6c7e`), which removes the likelihood field and ICP from the localizer, so the global search fits scans to the same wall distance field as tracking. Checked against `wall_distance_field.cpp`, `mumble_global_localizer.cpp` and `mumble_global_localizer.yaml` on that branch.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/runtime-localizer-flow.svg" height="780" alt="Runtime localizer flow: map preparation builds wall centerlines and a distance field; in global search mode a map-wide grid search keeps 10 distinct candidates, refines each, picks the highest inlier fraction and accepts it at 50%; in tracking mode odometry predicts the pose, a grid search with a motion prior and Huber Gauss-Newton refine it, and 30% inliers accepts it; a rejected tracking fit keeps the previous correction, and after 10 s without an accepted fit the localizer enters global search"/>
       </figure>
    </p>
</div>

---

## Step 1 - Map preparation

Only cells at 100 (fully occupied) count as walls.

1. Morphological opening (7-cell ellipse, 0.35 m) to find thick occupied regions (blobs), like furniture.
2. [Zhang–Suen thinning](/2026/09/22/zhang-suen-thinning/) to skeletonize the entire map.
3. Removal of skeleton pixels inside the blobs.
4. Outline extraction from the blobs: blob minus its 3×3 erosion.
5. Combination of centerlines and outlines.
6. Unsigned distance transform, truncated at 0.5 m.
    1. This is

        $$
        \begin{gather*}
        D(p)=\min_{q\in S}\|p-q\|
        \end{gather*}
        $$

        as in the offline tool. So the localization goal is to find the pose `T` that minimizes

        $$
        \begin{gather*}
        \sum_i D(T p_i)^2
        \end{gather*}
        $$

    2. Why unsigned? Yes, we could make it signed, but because we are using a thinned, centerlined map, a signed distance field really doesn't buy us much. A centerline is seen from both rooms, so there's no inside or outside to give a sign to. Also, the cost squares `D`, so the sign drops out anyway.

---

## Step 2 - Tracking

**7.** Predict the lidar pose using odometry:

$$
\begin{gather*}
T_{map,lidar} = T_{map,odom}\, T_{odom,base}\, T_{base,lidar}
\end{gather*}
$$

`T_map,odom` is the last correction, and odometry carries it forward to this scan's time.

**8.** Grid search around the prediction:

| Parameter          |              Value |
| ------------------ | -----------------: |
| Translation window |             ±15 cm |
| Translation step   |               3 cm |
| Rotation window    |             ±6.88° |
| Rotation step      |              0.86° |
| Scan points        | Every second point |

**9.** So the window in tracking mode has 11 × 11 × 17 = 2057 poses. If we have 1100 valid returns, we will do

$$
\begin{gather*}
2057\times550=1{,}131{,}350
\end{gather*}
$$

distance field lookups. TODO: this might be slow!! On the desktop replays, the whole fit (grid search plus refinement) takes a median 10 ms, p95 12 ms. It's not timed on the Pi yet.

**10.** When the prediction may be far off, we first search a wider window. This happens after a new initial pose, after a global search, or when no scan reached tracking for over 0.5 s (odometry stalled). Rejected scans don't widen it, because odometry kept running through them. For a gap of `Δt` seconds:

$$
\begin{gather*}
W_{xy}=\min(2.5,\;0.30+0.5\Delta t) \\
W_\theta=\min(\pi,\;0.26+1.0\Delta t)
\end{gather*}
$$

That is the robot's top speed (0.5 m/s) and turn rate (1 rad/s).

|               Gap | Translation window | Rotation window |
| ----------------: | -----------------: | --------------: |
| Initial, zero gap |             ±30 cm |          ±14.9° |
|               1 s |             ±80 cm |          ±72.2° |
|               2 s |            ±1.30 m |         ±129.5° |
|               3 s |            ±1.80 m |           ±180° |
|               5 s |            ±2.50 m |           ±180° |

The wide search uses coarser steps (5 cm and 1.1°, or 10 cm and 2° once the window is over 0.5 m) and a loose prior. Then the normal ±15 cm search runs around its result without a prior.

---

## Step 3 - Motion prior

We predefine

$$
\begin{gather*}
\sigma_x=\sigma_y=3\text{ cm},\quad \sigma_\theta=1.49^\circ
\end{gather*}
$$

and every point gets `σ_p = 5 cm`. The cost is:

$$
\begin{gather*}
J=\sum_i\frac{D(T p_i)^2}{\sigma_p^2}+\frac{\Delta x^2}{\sigma_x^2}+\frac{\Delta y^2}{\sigma_y^2}+\frac{\Delta\theta^2}{\sigma_\theta^2}
\end{gather*}
$$

where `Δx`, `Δy`, `Δθ` are the offsets from the odometry prediction, with `Δθ` wrapped. The grid search ranks poses by this cost divided by the number of points.

One scenario where the odometry terms help is a featureless hallway. Sliding along it barely changes the distance terms, so these terms favor the pose closest to the prediction.

---

## Step 4 - Gauss–Newton refinement

### Step 4 - 1 Bilinear interpolation and its exact gradient

During Gauss-Newton optimization, we need the gradient of `D`. The distance field is discrete. However, a transformed LiDAR point can land anywhere between four cell centers. Suppose we have four neighboring distance values:

|        | Left     | Right    |
| ------ | -------: | -------: |
| Top    | `d_01`   | `d_11`   |
| Bottom | `d_00`   | `d_10`   |

The query point lies at a fractional position `(u, v)` within these four cells.

$$
\begin{gather*}
0\leq u,v\leq1
\end{gather*}
$$

First interpolate horizontally along the bottom:

$$
\begin{gather*}
d_{\text{bottom}}=(1-u)d_{00}+ud_{10}
\end{gather*}
$$

Then along the top:

$$
\begin{gather*}
d_{\text{top}}=(1-u)d_{01}+ud_{11}
\end{gather*}
$$

Finally, interpolate vertically:

$$
\begin{gather*}
D(u,v)=(1-v)d_{\text{bottom}}+vd_{\text{top}}
\end{gather*}
$$

Expanding:

$$
\begin{gather*}
\boxed{ \begin{aligned} D(u,v)={}&(1-u)(1-v)d_{00}\\ &+u(1-v)d_{10}\\ &+(1-u)vd_{01}\\ &+uvd_{11} \end{aligned} }
\end{gather*}
$$

This provides a continuous distance estimate between grid cells. Its gradient comes from differentiating this formula, with cell size `h`:

$$
\begin{gather*}
g_x=\frac{(1-v)(d_{10}-d_{00})+v(d_{11}-d_{01})}{h},\quad g_y=\frac{(1-u)(d_{01}-d_{00})+u(d_{11}-d_{10})}{h}
\end{gather*}
$$

### When the Bilinear Gradient Comes in Handy

Suppose there is a wall at `x = 0`.

The unsigned distance field is simply

$$
\begin{gather*}
D(x)=|x|
\end{gather*}
$$

Our map resolution is `h = 5 cm`.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/bilinear-gradient-wall.png" height="500" alt="One wall, two ways to calculate the slope: the interpolated distance at 0.5 cm is 0.5 cm; the bilinear slope is 1, while interpolated central differences give 0.1"/>
       </figure>
    </p>
</div>

Suppose a LiDAR point lands at `x = 0.5 cm`.

Using a nearest-cell lookup on the raw rasterized distance field, we would get 0 cm, since the closest grid cell is at `x = 0`. Whereas if we bilinear interpolate,

$$
\begin{gather*}
u=\frac{0.5-0}{5-0}=0.1
\end{gather*}
$$

Therefore,

$$
\begin{gather*}
D(0.5)=(1-0.1)\times0+0.1\times5 \\
\boxed{D(0.5)=0.5\text{ cm}}
\end{gather*}
$$

Correct. The gradient is where it really matters. The bilinear gradient is (5 − 0) / 5 = 1, so Gauss-Newton pulls the point back onto the wall. A central difference at the wall cell would read (5 − 5) / 10 = 0, because the distance rises on both sides of a one-cell-wide wall, so the point would feel no pull at all.

### Step 4 - 2 Transform a LiDAR point

Given a laser point:

$$
\begin{gather*}
p_i= \begin{bmatrix} p_x\\p_y \end{bmatrix}
\end{gather*}
$$

And a candidate pose:

$$
\begin{gather*}
\xi= \begin{bmatrix} x\\y\\\theta \end{bmatrix}
\end{gather*}
$$

The transformed point is:

$$
\begin{gather*}
q_i= \begin{bmatrix} x+\cos\theta\,p_x-\sin\theta\,p_y\\ y+\sin\theta\,p_x+\cos\theta\,p_y \end{bmatrix}
\end{gather*}
$$

Calculate the residual:

$$
\begin{gather*}
r_i=D(q_i)
\end{gather*}
$$

Points at the 0.5 m truncation have no gradient, so they are skipped as outliers.

### Step 4 - 3 Jacobian

$$
\begin{gather*}
J_i=\frac{\partial D}{\partial q_i}\frac{\partial q_i}{\partial\xi}
\end{gather*}
$$

The first part, `[g_x g_y]`, is the bilinear gradient. The point transformation Jacobian is:

$$
\begin{gather*}
\frac{\partial q_i}{\partial\xi} = \begin{bmatrix} 1&0&-sp_x-cp_y\\ 0&1&cp_x-sp_y \end{bmatrix}
\end{gather*}
$$

Where `s = sin θ` and `c = cos θ`.

Multiplying:

$$
\begin{gather*}
\boxed{ J_i= \begin{bmatrix} g_x& g_y& g_x(-sp_x-cp_y)+g_y(cp_x-sp_y) \end{bmatrix} }
\end{gather*}
$$

### Step 4 - 4 Apply Huber weights

$$
\begin{gather*}
w_i=\begin{cases}1 & |r_i|\le\delta\\ \delta/|r_i| & \text{otherwise}\end{cases},\quad \delta=5\text{ cm}
\end{gather*}
$$

So furniture that's missing from the map can't dominate the fit.

### Step 4 - 5 Solve for the pose correction

$$
\begin{gather*}
H=\sum_iw_iJ_i^TJ_i+\Lambda \\
g=\sum_iw_iJ_i^Tr_i+\Lambda(\xi-\xi_{\text{seed}})
\end{gather*}
$$

`Λ` is the scaled information matrix, `Λ = diag((σ_p/σ_x)², (σ_p/σ_y)², (σ_p/σ_θ)²)`, and the angular difference in `ξ − ξ_seed` is wrapped. After a wide search there's no prior, so `Λ = 0`.

Solve:

$$
\begin{gather*}
\boxed{\delta\xi=-H^{-1}g}
\end{gather*}
$$

Then update:

$$
\begin{gather*}
\xi\leftarrow\xi+\delta\xi
\end{gather*}
$$

We repeat this up to 15 times, and stop early once the step is under 0.1 mm and 0.006°, or fewer than 10 points are usable.

---

## Step 5 - Accept or reject

Finally, we count the inliers, the points within 10 cm of a wall. If at least 30% of the points are inliers, we accept the pose and update `T_map,odom`. Otherwise we keep the old correction and odometry carries the pose. Only after 10 s without an accepted fit do we start a [global search](#step-6---global-search), because in a poorly mapped room a few scans in a row can fall short.

---

## Step 6 - Global search

Global search runs at startup, before there's any pose, and after tracking is lost. It's `WallScanFitter::global_search()`.

### Step 6 - 1 Downsample the scan

First, we keep every 4th point of the scan, so about 1100 valid points become about 275:

```cpp
const std::vector<Point2> coarse =
    every_nth_point(pts, options.point_stride);
```

### Step 6 - 2 Search the entire map

Every 25 cm, and every 15° of rotation, we do scan matching over the whole map:

```cpp
for (double yaw = -M_PI; yaw < M_PI; yaw += yaw_step) {
    auto rotated = rotate_points(coarse, yaw);

    for (double x = x_min; x <= x_max; x += xy_step) {
        for (double y = y_min; y <= y_max; y += xy_step) {
            evaluate_pose(rotated, x, y);
        }
    }
}
```

Notice that the points are rotated once per heading, outside the translation loops. This avoids repeatedly calculating sine and cosine for every candidate translation.

#### How many poses are we evaluating?

The `apt_433` map is 327 × 247 cells at 5 cm, so 16.35 m × 12.35 m. Therefore:

$$
\begin{gather*}
N_x=\left\lfloor\frac{16.35}{0.25}\right\rfloor+1=66,\qquad N_y=\left\lfloor\frac{12.35}{0.25}\right\rfloor+1=50 \\
N_\theta=25
\end{gather*}
$$

The yaw loop runs 25 times, not 24, because −π + 24 × 0.261799 lands just below π, so the last heading is −π again.

$$
\begin{gather*}
N_{\text{poses}}=66\times50\times25=\boxed{82{,}500}
\end{gather*}
$$

With 275 points per pose:

$$
\begin{gather*}
82{,}500\times275=\boxed{22{,}687{,}500}
\end{gather*}
$$

That's about 23 million distance field lookups. TODO: we haven't timed the global search yet, on the desktop or on the Pi.

### Step 6 - 3 Score every candidate pose

For a candidate pose of the LiDAR:

$$
\begin{gather*}
T=\begin{bmatrix} x\\y\\\theta \end{bmatrix}
\end{gather*}
$$

Transform each scan point into the map frame:

$$
\begin{gather*}
q_i=R(\theta)p_i+t
\end{gather*}
$$

Look up its distance to the nearest wall centerline or blob outline:

$$
\begin{gather*}
d_i=D(q_i)
\end{gather*}
$$

Points that land outside the map read the truncation distance, 0.5 m. Then calculate the mean squared distance:

$$
\begin{gather*}
\boxed{J(T)=\frac{1}{N}\sum_{i=1}^{N}D(Tp_i)^2}
\end{gather*}
$$

The smaller the cost, the better.

---

## Step 7 - Select the top 10 distinct candidates

Now we sort all 82,500 poses by their cost:

| Rank |    x |    y |  Yaw |  Cost |
| ---: | ---: | ---: | ---: | ----: |
|    1 | 2.00 | 3.00 |   0° | 0.011 |
|    2 | 2.25 | 3.00 |   0° | 0.012 |
|    3 | 2.00 | 3.25 |   0° | 0.013 |
|    4 | 2.00 | 3.00 |  15° | 0.014 |
|    5 | 7.00 | 5.00 |  90° | 0.015 |
|    6 | 7.25 | 5.00 |  90° | 0.016 |
|    7 | 9.00 | 8.00 | 180° | 0.017 |

If we simply keep the top four candidates, we end up exploring essentially the same location four times, because the neighbors of a good pose score well too.

What if the correct location is actually candidate 5, but the coarse grid didn't align it properly?

We want to preserve multiple hypotheses.

### Step 7 - 1 Non-maximum suppression (NMS)

So we do a form of NMS over pose space:

```cpp
const double xy_apart_m =
    2.0 * options.step_xy_m;

const double yaw_apart_rad =
    2.0 * options.step_yaw_rad;
```

Therefore:

$$
\begin{gather*}
d_{\min}=2\times0.25=0.5\text{ m},\qquad \theta_{\min}=2\times15^\circ=30^\circ
\end{gather*}
$$

We walk down the sorted list. For every pose, calculate its distance to each candidate we already kept:

$$
\begin{gather*}
d=\sqrt{(x_i-x_j)^2+(y_i-y_j)^2},\qquad \Delta\theta=|\operatorname{wrap}(\theta_i-\theta_j)|
\end{gather*}
$$

Skip the pose if it's close to a kept candidate in both:

$$
\begin{gather*}
\boxed{d\leq0.5\text{ m}\quad\land\quad\Delta\theta\leq30^\circ}
\end{gather*}
$$

Applying this to our previous example:

| Rank | Location           | Decision    |
| ---: | ------------------ | ----------- |
|    1 | (2.00, 3.00, 0°)   | ✅ Keep      |
|    2 | (2.25, 3.00, 0°)   | ❌ Too close |
|    3 | (2.00, 3.25, 0°)   | ❌ Too close |
|    4 | (2.00, 3.00, 15°)  | ❌ Too close |
|    5 | (7.00, 5.00, 90°)  | ✅ Keep      |
|    6 | (7.25, 5.00, 90°)  | ❌ Too close |
|    7 | (9.00, 8.00, 180°) | ✅ Keep      |

We stop once we have ten candidates.

This is conceptually similar to NMS in object detection, except here we suppress similar robot poses instead of overlapping bounding boxes.

---

## Step 8 - Refine each global candidate

Now we have ten promising locations throughout the apartment. For each candidate:

```cpp
Pose2D pose = grid_search(
    candidate,
    pts,
    0.5 * options.step_xy_m,
    0.05,
    0.5 * options.step_yaw_rad,
    0.02,
    std::nullopt,
    2
);

pose = refine(pose, pts, std::nullopt);
```

### Step 8 - 1 Perform a finer grid search

| Parameter          | Global coarse search | Candidate fine search |
| ------------------ | -------------------: | --------------------: |
| Translation window |           Entire map |       ±10 cm (5 steps) |
| Translation step   |                25 cm |                  5 cm |
| Rotation window    |        Entire circle |      ±6.9° (13 steps) |
| Rotation step      |                  15° |                 1.15° |
| Point stride       |                    4 |                     2 |
| Motion prior       |                   No |                    No |

The windows we pass are ±12.5 cm and ±7.5°, but `grid_search` rounds the step count down: ⌊12.5 / 5⌋ = 2 steps each way, so ±10 cm, and ⌊0.13 / 0.02⌋ = 6 steps each way, so 6 × 1.15° = 6.9°.

That's 5 × 5 × 13 = 325 poses × about 550 points per candidate, so about 1.8 million lookups for all ten.

#### Why half the coarse grid spacing?

Imagine two neighboring grid poses at:

$$
\begin{gather*}
x_1=2.00\text{ m},\qquad x_2=2.25\text{ m}
\end{gather*}
$$

Any true position between them is at most this far from its nearest grid pose:

$$
\begin{gather*}
\frac{2.25-2.00}{2}=0.125\text{ m}
\end{gather*}
$$

So searching ±12.5 cm covers the quantization error in each translation axis. The same logic applies to yaw: 15° / 2 = 7.5°.

Since the grid actually reaches only ±10 cm and ±6.9°, the last 2.5 cm and 0.6° are left to Gauss–Newton in Step 8 - 2, which easily pulls in that far.

This doesn't guarantee that the correct candidate survived NMS, but it gives the kept candidates a chance to recover from the coarse grid.

### Step 8 - 2 Perform Gauss–Newton refinement

Once we find the best finer-grid pose, we refine it using all points, skipping the ones at the truncation distance (no wall within 0.5 m, so no gradient).

The residual remains:

$$
\begin{gather*}
r_i=D(Tp_i)
\end{gather*}
$$

The Jacobian remains:

$$
\begin{gather*}
J_i=\begin{bmatrix} g_x & g_y & g_x(-sp_x-cp_y)+g_y(cp_x-sp_y) \end{bmatrix}
\end{gather*}
$$

Where:

- `g_x`, `g_y` are the exact bilinear interpolation gradients.
- `s = sin θ`.
- `c = cos θ`.

Apply Huber weighting, with `δ = 5 cm`:

$$
\begin{gather*}
w_i=\begin{cases} 1 & |r_i|\leq\delta\\ \dfrac{\delta}{|r_i|} & |r_i|>\delta \end{cases}
\end{gather*}
$$

Then solve the weighted Gauss–Newton system:

$$
\begin{gather*}
H=\sum_iw_iJ_i^TJ_i+10^{-6}I,\qquad g=\sum_iw_iJ_i^Tr_i,\qquad \boxed{\Delta\xi=-H^{-1}g}
\end{gather*}
$$

We run up to 15 iterations, and stop early once a step is under 0.1 mm and 0.006°, or when fewer than 10 points are left.

#### Why no motion prior?

Because this is global relocalization. **We don't trust our previous map pose.**

**Imagine someone physically picked up Mumble and moved it 5 m away**. Adding a strong prior toward the previous location would discourage the optimizer from discovering the new location.

That's why the code passes `std::nullopt` as the prior to both `grid_search` and `refine`.

---

## Step 9 - Select the best refined candidate

Interestingly, we use different metrics for ranking and final selection.

#### During grid search

Minimize mean squared distance:

$$
\begin{gather*}
J(T)=\frac{1}{N}\sum_iD(Tp_i)^2
\end{gather*}
$$

#### During final selection

Maximize inlier fraction, over all valid scan points:

$$
\begin{gather*}
\boxed{f(T)=\frac{1}{N}\sum_i\mathbf{1}\left(D(Tp_i)<0.10\right)}
\end{gather*}
$$

The implementation:

```cpp
const FitQuality q = quality(pose, pts);

if (q.inlier_fraction > best.second.inlier_fraction) {
    best = {pose, q};
}
```

Suppose the refined candidates produce these results:

| Candidate |   RMS | Inlier fraction |
| --------- | ----: | --------------: |
| A         |  8 cm |             76% |
| B         | 12 cm |         **89%** |
| C         | 15 cm |             65% |
| D         | 19 cm |             42% |

Candidate B wins, even though candidate A has a lower RMS.

#### Why might this be desirable?

Suppose B correctly aligns most of the apartment but has a few large residuals from furniture missing from the map. **These large residuals increase RMS considerably,** even though most points are right. Inlier fraction instead measures how much of the scan supports the pose.

We don't use RMS as a tie-breaker. Because the comparison is a strict `>`, a tie keeps the candidate that came first, i.e. the one with the lower grid cost.

---

## Step 10 - Accept or reject the global localization result

```yaml
global_min_inlier_fraction: 0.5
```

The best candidate must have at least 50% of its valid points within 10 cm of a wall.

```cpp
if (q.inlier_fraction < global_min_inlier_fraction_) {
    return;
}
```

If rejected, we stay in global search mode and try again on the next scan.

If accepted:

1. Convert the LiDAR pose into a robot base pose.
2. Update `map → odom`.
3. Clear the last accepted wall-fit timestamp, so the first tracking scan uses the wide window.
4. Switch to tracking mode.

$$
\begin{gather*}
T^M_B=T^M_L(T^B_L)^{-1},\qquad \boxed{T^M_O=T^M_B(T^O_B)^{-1}}
\end{gather*}
$$

---

## Global Search vs. Local Tracking

Local tracking (Steps 2–5) is the same as on `main`, merged from `MUMB-10/localizer-wall-fit-tracking`. The main difference from global search is that we now have a reasonably trusted odometry prediction:

$$
\begin{gather*}
T^M_L=T^M_OT^O_BT^B_L
\end{gather*}
$$

We do a local grid search with a motion prior, followed by Huber Gauss–Newton refinement.

| Parameter                | Global search | Normal local tracking |
| ------------------------ | ------------: | --------------------: |
| Position prediction      |          None |              Odometry |
| Translation window       |    Entire map |                ±15 cm |
| Rotation window          |         ±180° |                ±6.88° |
| Initial translation step |         25 cm |                  3 cm |
| Initial rotation step    |           15° |                 0.86° |
| Initial point stride     |             4 |                     2 |
| Candidate count          |     Up to 10  |   1 winning grid pose |
| Translation prior        |          None |                  3 cm |
| Rotation prior           |          None |                 1.49° |
| Refinement               |      Huber GN |              Huber GN |
| Minimum inlier fraction  |           50% |                   30% |

When there's no accepted fit yet (after an initial pose or a global search), or no scan reached tracking for over 0.5 s, tracking first widens the window with time and uses a loose prior (see Step 2, item 10).

#### Why is global search stricter?

During tracking, we already have some evidence about the robot's previous location.

During global search, we are evaluating 82,500 hypotheses. The chances of finding an accidentally good match are considerably higher.

Therefore, requiring more supporting points for global localization makes sense.
