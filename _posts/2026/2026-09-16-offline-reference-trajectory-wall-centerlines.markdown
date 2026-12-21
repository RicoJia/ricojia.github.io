---
layout: post
title: "[Mumble Robot] Offline Reference Trajectory: Wall Centerlines And A Gyro-Seeded Fit"
date: 2026-09-16 13:19
subtitle: Morphological Opening, Thinning, Blob Outlines, Unsigned Distance Field, Gyro Turn Prediction, Motion Prior, Reference Quality Gates
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
  - mumble-robot
---

## Introduction

Say Mumble drives down the hallway, turns left and tells us it's at `(x, y, θ)`. How do we know how far off it is? We could replay the bag and fit each LiDAR scan against the map offline. We can afford to try a couple thousand poses per scan here. The tricky part is deciding **where a LiDAR point should land on the map**.

This is a follow-up to [the offline scan-to-map tool](/2026/09/13/offline-scan-to-map-reference-trajectory/), which covers the distance field, the grid search and Gauss-Newton in detail. Here, the map is reshaped so each wall has one surface, and the gyro seeds each fit. Checked against `analysis-tools/scan_map_fit.py` and `score_localization.py` on branch `MUMB-9/reference-fit-to-wall-centerlines` (`430e886`).

---

## Part 1 - Prepare the Occupancy Map (`wall_centerlines()`)

In our `apt_433` map, the median wall is four cells thick. The resolution is 5 cm per cell (`resolution: 0.05`). That gives us a `4 × 5 = 20` cm wide band of occupied cells.

Now suppose that band runs from `x = 1.90` m to `x = 2.10` m. Our LiDAR keeps seeing the wall around `x = 2.00` m. If we score against either face of the band, a point right in the middle is 10 cm off. Slide it 10 cm either way and suddenly the error is zero. So the fit has two equally good answers, 20 cm apart, and can flip between them from scan to scan.

So why don't we just thin every wall down to a single line?

Well, what happens to the sofa? We'd get a line running right through the middle of it. The LiDAR sees the outside of the sofa. So walls should become their centerline, and furniture should become its outline.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/wall-centerlines-two-lines.png" height="700" alt="Nine steps from occupied cells to wall centerlines plus furniture outlines, and how a thick partition ends up with two edges"/>
       </figure>
    </p>
</div>

### 1. Remove most thin walls from a copy of the map

We use **morphological opening**, which is erosion followed by dilation.

```python
size = max(3, int(round(blob_m / resolution)) | 1)
disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
blobs = cv2.morphologyEx(mask, cv2.MORPH_OPEN, disc)
```

The default `blob_m` is 0.35 m. At 5 cm per cell, the kernel is `0.35 / 0.05 = 7` cells across. The `| 1` makes sure the size is odd, so the disc has a center cell.

Imagine sliding a disc across the map. At each cell, ask "Can I center the disc here without any part of it sticking out?"

- **Erosion** keeps the cells where the disc fits. A 7-cell disc can't fit inside a 4-cell-wide wall. It can fit inside the sofa.
- **Dilation** puts a copy of the disc at every surviving center. This grows the sofa back to roughly its original size. The thin wall has no surviving centers, so it stays gone.

Why are we removing the walls when we're trying to find them? We're building a mask of the **thick regions**. We still have the original map.

### 2. Thin the entire original map

```python
lines = cv2.ximgproc.thinning(mask * 255) > 0
```

Yes, we thin everything, including the sofa. Look at step 4 in the figure. The horizontal line inside the sofa and the vertical line inside the 50 cm wall both came from the same operation.

Now overlay `blobs` from step 3 of the figure. Any skeleton pixel inside that mask turns purple in step 5. We discard those pixels and keep the blue ones.

```python
wall_lines = lines & (blobs == 0)
```

### 3. Get the outline of each thick region

This is where we use erosion **again**. The first erosion (inside the opening) asked whether a 7 × 7 disc fits, to remove thin walls but keep thick objects. This time we only want to peel off one layer of cells. Take the filled orange shape in the bottom row of the figure below. For each occupied cell, check its eight neighbors using a `3 × 3` square:

$$
\begin{gather*}
K = \begin{bmatrix} 1&1&1\\ 1&1&1\\ 1&1&1 \end{bmatrix}
\end{gather*}
$$

Basically, an occupied cell stays in the interior only if all its neighbors are occupied. Otherwise, it drops out.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/wall-centerlines-two-erosions.png" height="500" alt="Top: a 7x7 disc fits in a 10-cell wall but not a 4-cell wall. Bottom: 144 filled cells minus 96 interior cells leaves a 48-cell outline"/>
       </figure>
    </p>
</div>

```python
interior = cv2.erode(blobs, np.ones((3, 3), np.uint8))
outline = blobs & ~interior & 1
```

Basically, take the orange shape and subtract the green interior. In the figure, we're left with `144 - 96 = 48` boundary cells. The `& 1` is there because `~` on a `uint8` flips all 8 bits (`~0 = 255`, `~1 = 254`), so we mask back down to 0 or 1.

A zero in the interior mask just means the cell failed this test. We haven't established that the robot can drive through it.

### 4. Combine the two

```python
return (lines & (blobs == 0)) | (outline > 0)
```

So can we actually tell a wall from a piece of furniture? **No.** We only know where the disc fits.

Look at the 50 cm partition in step 9 of the first figure. It survived opening, so we removed its centerline and put back both edges. If that's a real partition observed from both rooms, both edges may be useful. If it's one surface smeared across the map by pose error, we've just brought back the ambiguity we were trying to remove.

### 5. Build an unsigned distance field

```python
if centerline:
    self.occupied = wall_centerlines(self.occupied, float(meta["resolution"]))
    signed = False
```

Previously, we used a signed distance field by default. Now `score_localization.py` uses the centerlines by default (`--band-faces` goes back to the old fit). A centerline has no meaningful occupied interior. If a LiDAR endpoint lands 2 cm to the left or 2 cm to the right of the line, we want the same 2 cm error.

Let `S` be the set of retained surface cell centers. For each map cell center `p`, we store the distance to the closest `q` in `S`, capped at 0.5 m by default:

$$
\begin{gather*}
D(p) = \min\left(0.5\ \mathrm{m},\ \min_{q \in S} \lVert p - q \rVert_2\right)
\end{gather*}
$$

Between cell centers, the field is read with bilinear interpolation.

There's a subtle point here. We square the distance when scoring a pose, so changing the sign alone wouldn't change that score. **What matters is where we put the zeros.** In the hallway example, we moved them from the two faces of the band to its middle.

---

## Part 2 - Build the Reference Trajectory

Now that we have the distance field, we can slide a scan around, rotate it a little and see which pose gives us the smallest error. But where do we start searching?

### 1. Load the corrected scans and IMU measurements

```python
for topic, msg in read_bag(input_bag, [scan_topic, "/tf", "/tf_static", "/imu/data"]):
```

By default, `scan_topic` is `/scan/corrected`. On the robot, `scan_corrector` already deskewed the scan and snapped returns onto straight lines. The timestamp is already at mid-sweep, so we don't add half a scan period again. Ranges beyond 12 m are dropped.

We use TF (the first transform seen for each frame) to express the LiDAR points and IMU angular velocities in `base_link`.

Notice what's missing here. We're going to grade `/odom` later. If we use it to predict our reference poses, we risk carrying some of the same errors into the answer we're grading against.

### 2. Integrate the gyro in the robot frame

We rotate the IMU's angular velocity into the robot frame and take the component about the robot's z-axis, `ω_z`. Integrating it gives us the change in heading since the first sample at `t_0`:

$$
\begin{gather*}
\theta(t) = \int_{t_0}^{t} \omega_z(\tau)\, d\tau
\end{gather*}
$$

For two consecutive IMU measurements, take the average yaw rate and multiply it by the elapsed time. That's trapezoidal integration:

$$
\begin{gather*}
\theta_{k+1} = \theta_k + \frac{\omega_k + \omega_{k+1}}{2} (t_{k+1} - t_k)
\end{gather*}
$$

```python
self.angle = np.r_[0.0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(self.t))]
```

We do this once for the whole bag. If the bag has no `/imu/data`, or no TF chain from the IMU to `base_link`, the tool warns and runs without the gyro.

### 3. Get the rotation between two scans

The LiDAR and IMU sample at different rates, so their timestamps generally don't line up. We linearly interpolate the accumulated angle at both scan timestamps and subtract.

```python
def turn(self, t0, t1):
    return float(np.interp(t1, self.t, self.angle) - np.interp(t0, self.t, self.angle))
```

The gyro shows up twice in this pipeline. Deskewing asks how much the robot turned **during one scan**. Here we're asking how much it turned **from the middle of one scan to the middle of the next**.

### 4. Predict the next reference pose

For the first scan, we start at the supplied initial pose (`--initial x y yaw_deg`). For the second, we can already use the gyro, but we don't have two fitted poses yet, so the translation guess is zero.

From the third scan onward, we estimate translation from the previous two fitted poses. Let `T_k` be the pose of `base_link` in the map at scan `k`:

$$
\begin{gather*}
\Delta T_{k-1} = T_{k-2}^{-1} T_{k-1}
\end{gather*}
$$

Take the translation `(Δx, Δy)` from that relative pose and divide by the previous scan interval:

$$
\begin{gather*}
v_x = \frac{\Delta x}{t_{k-1} - t_{k-2}}, \qquad v_y = \frac{\Delta y}{t_{k-1} - t_{k-2}}
\end{gather*}
$$

Why don't we do the same thing for rotation?

Say Mumble was driving straight and just started turning. The previous two poses still tell us the yaw rate was close to zero. If the robot turns at 2 rad/s for 0.14 s, it's already turned

$$
\begin{gather*}
2 \times 0.14 = 0.28\ \mathrm{rad} \approx 16^\circ
\end{gather*}
$$

Our tracking search only covers `±6.88°`. We could miss the turn before we even start refining the pose.

So we take the turn from the gyro when it's available. Otherwise, we fall back to the previous fitted yaw rate.

```python
turn = gyro_yaw.turn(times[i - 1], t) if gyro_yaw is not None else yaw_rate * dt
seed = compose(poses[-1], np.r_[velocity * dt, turn])
```

With `Δt = t_k - t_{k-1}` and gyro data available, the prediction is

$$
\begin{gather*}
T_k^{\mathrm{seed}} = T_{k-1} \oplus \begin{bmatrix} v_x \Delta t \\ v_y \Delta t \\ \displaystyle\int_{t_{k-1}}^{t_k} \omega_z(t)\, dt \end{bmatrix}
\end{gather*}
$$

Here `⊕` means we apply the relative motion in the previous robot frame. We're extrapolating the last displacement to get a starting guess. We don't integrate an exact turning arc in this step.

### 5. Search around the prediction and refine the pose

**Grid search.** We take every other scan point and try a grid of poses around the seed. Even for the first scan, the search stays close to the supplied initial pose.

| Search parameter | First scan | Tracking |
|---|--:|--:|
| Translation window per axis | ±30 cm | ±15 cm |
| Translation step | 5 cm | 3 cm |
| Rotation window | ±15° | ±6.88° |
| Rotation step | 1.15° | 0.86° |

For tracking, we try 11 positions along x, 11 along y and 17 headings. That gives us `11 × 11 × 17 = 2,057` candidate poses per scan.

**Motion prior.** Say two candidates line up equally well with the hallway walls. Which one do we pick? Starting with the third scan, we give the pose closer to our prediction a lower cost.

Let `p_i` be a scan endpoint in the robot frame. A candidate pose `T` puts it at `T p_i` in the map. Let `(δx, δy, δθ)` be the candidate's offset from the seed, with the angle wrapped to the shortest turn. (The code takes `δx, δy` along the map axes, not the robot's; with `σ_x = σ_y` that gives the same cost.)

The full-scan squared-error cost is easiest to read as

$$
\begin{gather*}
C(T) = \underbrace{\sum_{i=1}^{N} \frac{D(T p_i)^2}{\sigma_p^2}}_{\text{Scan-to-map error}}
+ \underbrace{\frac{\delta x^2}{\sigma_x^2} + \frac{\delta y^2}{\sigma_y^2} + \frac{\delta\theta^2}{\sigma_\theta^2}}_{\text{Motion prior}}
\end{gather*}
$$

We use `σ_p = 5` cm, `σ_x = σ_y = 2` cm and `σ_θ = 1°`. During the coarse search, the code uses the mean squared distance of the sampled points and scales the prior using the full point count `N`.

What does that mean in practice? Moving 2 cm away from the seed along x costs as much as having one endpoint 5 cm away from its surface:

$$
\begin{gather*}
\left(\frac{2}{2}\right)^2 = \left(\frac{5}{5}\right)^2 = 1
\end{gather*}
$$

That's enough to break a tie. If moving those 2 cm improves the fit of a whole wall, the scan can easily win. (Per the code comment, 1 cm starts to overrule the scan.)

**Gauss–Newton refinement.** We take the best grid candidate and go back to the full scan. We skip points at the distance cap, since the field there is flat and has no gradient. We use Huber weights (5 cm) to reduce the influence of large residuals. Say someone moved the sofa after we built the map. We don't want those returns pulling the entire scan toward the old sofa location.

At each iteration we solve for a small correction `δξ` in x, y and yaw:

$$
\begin{gather*}
H\, \delta\boldsymbol{\xi} = -g
\end{gather*}
$$

The point residuals and their Jacobians tell us how the cost changes as we move the scan. When the prior is active, it contributes to both `H` and `g`. We apply the correction and repeat until the step is small (under 0.1 mm and 1e-4 rad), fewer than 10 usable points remain, or we reach 15 iterations.

The refined pose becomes this scan's reference pose. We use it to predict the next one.

### 6. Score each reference pose

How do we know whether the fit was any good? We check two things over all `N` valid scan points.

**RMS error.** How far did the endpoints land from the nearest matching surfaces, using the capped distance field?

$$
\begin{gather*}
\mathrm{RMS} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} D(T p_i)^2}
\end{gather*}
$$

**Inlier fraction.** What fraction landed less than 10 cm from a surface?

$$
\begin{gather*}
f_{\mathrm{inlier}} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\left(|D(T p_i)| < 0.10\ \mathrm{m}\right)
\end{gather*}
$$

A reference pose has to pass both checks before we use it to grade the replay: RMS at most 20 cm, and at least 50% inliers. The RMS gate is looser than the old band-face fit's 15 cm, because against a centerline a point sits about 2 cm (median) farther from its surface, and clutter missing from the map counts fully. Scans that fail are left out of the comparison and counted in the summary.
