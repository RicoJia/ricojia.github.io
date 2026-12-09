---
layout: post
title: Robotics - [3D SLAM Lab Records - 6] Pose Graph Backend
date: '2025-3-12 13:19'
subtitle: Keyframe Ingestion, Loop Candidate Detection, Loop Evaluation, Pose Graph Optimization, map → odom
header-img: "img/post-bg-unix-linux.jpg"
tags:
    - Robotics
    - SLAM
comments: true
---

This post walks through the pose graph backend that sits behind our LIO frontend. The frontend publishes keyframes. The backend detects loop closures, verifies them with point cloud registration, and optimizes a pose graph to correct the drift.

## Overall Architecture

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/YqZfWvB6/download-7.png" height="400" alt="Pose graph backend architecture"/>
    </figure>
</p>
</div>

The backend is a keyframe callback plus three worker threads, connected by queues:

1. `keyframe_callback()` ingests keyframes from the frontend.
2. **Thread 1**, `loop_candidate_detector_thread()`, cheaply proposes loop candidates.
3. **Thread 2**, `loop_evaluator_thread()`, verifies candidates with ICP.
4. **Thread 3**, `graph_optimizer_thread()`, optimizes the pose graph.

## Step 1 - Ingestion: `keyframe_callback()`

The backend subscribes to `/lio/keyframes`. Each message contains a timestamp, an IMU pose, and a point cloud in the IMU body frame. The backend assigns a sequential id and stores two poses per keyframe:

| Field            | Contents                   | Description                            |
| ---------------- | -------------------------- | -------------------------------------- |
| `id`             | Sequential index           |                                        |
| `timestamp`      | Measurement time           |                                        |
| `cloud`          | Body-frame XYZ + intensity |                                        |
| `odom_pose`      | Never modified             | Original pose measured by LIO.         |
| `corrected_pose` | Updated by the backend     | Estimated pose after loop corrections. |

A new keyframe's corrected pose has to be consistent with the corrections the backend has already made. Let:

- $$O_i$$: the original odometry pose of keyframe $$i$$.
- $$X_i$$: the corrected pose of keyframe $$i$$.
- $$Z_{i-1,i} = O_{i-1}^{-1} O_i$$: the relative motion measured by LIO.

We trust LIO's relative motion, so we chain it onto the **previous** keyframe's corrected pose:

$$
\boxed{X_i = X_{i-1}\,Z_{i-1,i} = X_{i-1}\,O_{i-1}^{-1}\,O_i}
$$

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/bJcBH6XL/kf-correction.png" height="300" alt="Keyframe pose correction"/>
    </figure>
</p>
</div>

Then the callback hands the work to two threads:

- It stores the keyframe in `keyframes_` and wakes up the loop detector (Thread 1).
- It creates an `OdomEdge` with the relative motion $$Z_{i-1,i}$$ and pushes it into `odom_edge_queue_` for the optimizer (Thread 3). The optimizer can then add edges incrementally, instead of rebuilding them from the keyframe list.

## Step 2 - Thread 1: Loop Candidate Detection, `loop_candidate_detector_thread()`

This thread answers a relatively cheap question: **have we been somewhere near here before?**

First, it waits for future keyframes. We deliberately delay loop detection by half the query submap window:

```cpp
next_keyframe_to_check + options_.query_submap_keyframes / 2 < keyframes_.size()
```

With `query_submap_keyframes = 80`, KF1000 is not checked until KF1040 arrives. That way, the query submap around KF1000 can span keyframes on both sides of it, KF960 to KF1040, instead of only the ones before it.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/V6QVB7yK/query-submap.png" height="300" alt="Query submap centered on the keyframe being checked"/>
    </figure>
</p>
</div>

Finally, the detector pushes the selected pair into `loop_candidate_queue_`. At this point it is only a hypothesis, not a verified loop closure.

```cpp
LoopCandidate {
    kf1_ptr;           // New keyframe
    kf2_ptr;           // Historical keyframe
    spatial_distance;
};
```

### Trick - Use A Voxel Store To Search For Nearby Keyframes

We keep a voxel store with a 1 m voxel size. It indexes **keyframe positions only**, not LiDAR points, so it stays small.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/DyHdXS3G/download.png" height="300" alt="Voxel search for nearby keyframes"/>
    </figure>
</p>
</div>

In this illustration, each grid cell is 1 m × 1 m. We collect the keyframes in nearby voxels, then filter out keyframes that are too recent (they are just the trajectory we came from) and keyframes that were already used in a recent loop (a cooldown).

**The config depends on the environment.** In a large environment the robot needs much longer to come back to the same place, so the gaps are larger:

| Candidate condition   | Hallway | Apartment |
| --------------------- | ------- | --------- |
| Skip recent keyframes | 600     | 150       |
| Old keyframe cooldown | 100     | 30        |

#### Subtle point - optimization moves keyframes between voxels

Graph optimization moves keyframes. A keyframe that was originally in voxel A might now belong to voxel B. We handle this with two counters:

```cpp
pose_correction_count_
voxel_store_update_count_
```

Whenever the optimizer writes back corrected poses, it increments `pose_correction_count_`. Before searching, the detector compares the two counters. If they differ, it rebuilds its spatial index from the corrected poses and sets `voxel_store_update_count_` to match.

## Step 3 - Thread 2: Loop Evaluation, `loop_evaluator_thread()`

This is the computationally expensive part of the pipeline. It answers: **do the two locations really show the same physical environment, and what transformation aligns them?**

We align them with [coarse-to-fine point-to-plane ICP](https://ricojia.github.io/2025/03/01/3d-slam-scan-matching/#coarse-to-fine-point-plane-icp) on three submaps:

| Submap      | Purpose                                    |
| ----------- | ------------------------------------------ |
| Candidate   | Reference environment, around `kf2`        |
| Wide query  | Coarse estimate of position and orientation |
| Local query | Refine orientation near `kf1`              |

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/DzQJjZJz/Screenshot-from-2026-12-05-14-33-55.png" height="300" alt="Candidate, wide query, and local query submaps"/>
    </figure>
</p>
</div>

To build each submap, the evaluator selects consecutive keyframes, drops keyframes whose corrected positions are more than 20 m from the center, and merges their clouds using their corrected poses.

Next, we **transform everything into the historical keyframe's frame**. The submaps are built in the map frame, and we move them into `kf2`'s corrected body frame. The rotational Jacobian of point-to-plane ICP contains $$\mathbf p \times \mathbf n$$, so points far from the origin make the Hessian much closer to singular than body-frame points do. [See this post for the details](https://ricojia.github.io/2025/03/11/hands-on-lab-records-hessian-numerical-stability/).

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/BQkcKjfH/download-4.png" height="300" alt="Submaps transformed into kf2's body frame"/>
    </figure>
</p>
</div>

**Optional NDT pre-alignment.** If `loop_use_ndt` is on (the code default), NDT first nudges the wide query submap onto the candidate submap. The loop is rejected if NDT doesn't converge, or if its fitness score is above `loop_fitness_ndt_threshold` (0.5). NDT returns a float matrix, so its rotation is re-orthonormalized with an SVD before ICP uses it. Both of our configs turn NDT off: the candidates are at most a few meters apart, so identity is usually good enough, and NDT can only make it worse by sliding along a corridor.

**Coarse alignment.** We reuse our common `PointToPlaneICP` implementation, with the candidate submap as the target and the wide query submap as the source. The initial guess is identity (or the NDT result), because both submaps were already placed using their corrected poses. The aligner builds a KD-tree and estimates a normal for every target point once, as the smallest PCA axis of its 20 nearest neighbors (`loop_normal_knn`). Then it runs coarse-to-fine ICP:

- **Matching.** Each query point is moved by the current transform, and its nearest target point `q` is found. The pair is kept if this **point-to-point** distance is below the current scale. The gate is not the point-to-plane distance.
- **Scales.** `loop_icp_scales = [1.0, 0.5, 0.2, 0.1]` m. Each scale runs Gauss-Newton until the step is below `1e-4`, or for at most `icp_max_iterations` (50) iterations. The wide 1 m scale lets a door frame or alcove that's a meter off still pull the fit along a corridor. The tight 0.1 m scale keeps the walls of a different pass from biasing the final result.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/sXQ97gvR/Screenshot-from-2026-11-11-15-55-48.png" height="300" alt="Coarse-to-fine correspondence scales"/>
    </figure>
</p>
</div>

**Residual and Jacobian.** Each pair contributes its distance to the target plane, with rotation first and translation second (left perturbation):

$$
\begin{gather*}
e = \mathbf n^T (T\mathbf p - \mathbf q), \qquad J = \begin{bmatrix} (\mathbf p - \mathbf c) \times \mathbf n \\ \mathbf n \end{bmatrix}
\end{gather*}
$$

Here `p` is the moved point and `c` is the rotation pivot. The pivot is the origin, which is `kf2`, except in the refinement below.

**Solve.** Summed over all kept pairs:

$$
\begin{gather*}
H = \sum J J^T, \qquad b = -\sum J e, \qquad (H + 10^{-9} I)\,\delta\mathbf x = b
\end{gather*}
$$

The `1e-9 I` only keeps the solve from blowing up. It isn't a Levenberg-Marquardt damping term, and it isn't adapted.

`H` splits into rotation and translation blocks:

$$
\begin{gather*}
H = \begin{bmatrix} H_{rr} & H_{rt} \\ H_{tr} & H_{tt} \end{bmatrix}, \qquad H_{tt} = \sum \mathbf n \mathbf n^T
\end{gather*}
$$

The two blocks have different units: `H_rr` carries m² (from the lever arm `p - c`), while `H_tt` has no units. So the eigenvalues of the full `H` can't be compared with each other, and the degeneracy gate below uses only `H_tt`.

**Rotation-only refinement.** The wide query submap spans many keyframes. If there is rotational drift across those keyframes (a few degrees through a turn), the wide submap itself is distorted. A rigid registration of a distorted submap gives a compromise orientation for the whole window, which may not be the best orientation for `kf1` specifically. The wide submap still fixes *where* `kf1` is, which a short submap can't do in a corridor. So we run ICP again on the local query submap, with `loop_refine_icp_scales = [0.3, 0.1]` m, estimating **rotation only, about `kf1`**: the pivot `c` is `kf1`'s position, and only the top-left 3×3 block of `H` is solved, so `kf1` stays where the wide registration put it.

### Acceptance Gates

All metrics are measured once more at the finest scale, after the last iteration. With the refinement, the RMSE and inlier ratio take the **worse** of the two runs (the max RMSE and the min inlier ratio). The translation eigenvalue comes from the wide run only. Here is the config for a hallway map and an apartment map, next to the code defaults:

| Gate                               | Hallway  | Apartment | Code default |
| ---------------------------------- | -------- | --------- | ------------ |
| Maximum point-to-plane RMSE        | 0.06 m   | 0.06 m    | 0.3 m        |
| Minimum inlier ratio               | 40%      | 40%       | 0 (off)      |
| Minimum translation eigenvalue     | 0.03     | 0.03      | 0 (off)      |
| **Maximum translation correction** | 4 m      | 1.5 m     | unbounded    |
| Maximum rotation correction        | 180°     | 180°      | 180°         |

- **RMSE** is the point-to-plane RMSE of the inliers, `sqrt(Σ e² / N_in)`.
- **Inlier ratio** is the number of inliers over the number of query points.
- **Correction limits** are checked afterwards, on the size of the ICP correction. A large jump means the registration slid. It matters because a small angle error grows with distance: 1° of yaw swings a corridor 20 m away by 0.35 m, which shows up as a double wall.

#### Subtle point - the translation degeneracy gate

In a straight corridor, the RMSE can be low even though the alignment is wrong: the submap can slide along the corridor and still fit the walls equally well (see the [corridor example](https://ricojia.github.io/2025/03/01/3d-slam-scan-matching/#2d-example-corridor)). So the wide registration step also runs a [Hessian degeneracy test](https://ricojia.github.io/2026/05/14/Hessian-Degeneracy-Test/) on the translation block. For point-to-plane ICP, the Jacobian of each residual with respect to translation is $$\mathbf n_i^T$$, so the normalized translation Hessian is:

$$
H_{tt}^{\text{normalized}} = \frac{1}{N}\sum_{i=1}^{N} \mathbf n_i \mathbf n_i^T
$$

We require

$$
\lambda_{\min}\left(H_{tt}^{\text{normalized}}\right) \geq 0.03
$$

The normals are unit length, so the trace of this matrix is 1 and its smallest eigenvalue lies in [0, 1/3]; 1/3 means the normals are spread evenly over all three directions. In a corridor, no normal points along the corridor axis, so the smallest eigenvalue is close to 0 and the candidate is rejected.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/Y9KsfXcb/Screenshot-from-2026-12-05-14-45-33.png" height="300" alt="Translation degeneracy test"/>
    </figure>
</p>
</div>

### Creating The Loop Edge

Once a loop closure is accepted, we create the loop edge. The submaps live in `kf2`'s frame, where `kf1` initially sits at $$X_{kf2}^{-1} X_{kf1}$$. ICP says `kf1` should be moved by $$T_{\text{refined}}$$, so the measured pose of `kf1` relative to `kf2` is:

$$
\boxed{Z_{kf2,kf1}^{loop} = T_{\text{refined}}\, X_{kf2}^{-1} X_{kf1}}
$$

```cpp
LoopEdge {
    from_id;        // kf2
    to_id;          // kf1
    relative_pose;
    fitness_score;  // ICP RMSE
};
```

The ICP RMSE is kept on the edge as `fitness_score` for logging. It no longer scales the information matrix: the loop information comes only from the fixed standard deviations in [4.1](#41-constructing-the-graph).

The edge is pushed into `loop_edge_queue_`. Importantly, the evaluator never modifies the graph or the keyframe poses directly. Only the optimizer does.

## Step 4 - Thread 3: Pose Graph Optimization, `graph_optimizer_thread()`

The optimizer receives two kinds of measurements:

- Odometry edges from the keyframe callback.
- Loop closure edges from the evaluator.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/XJSzc2ML/optimizer-inputs.png" height="300" alt="Optimizer inputs: odometry and loop edges"/>
    </figure>
</p>
</div>

From here on, this is classical pose graph optimization.

### 4.1 Constructing The Graph

Each keyframe becomes an SE(3) `PoseVertex` with state $$X_i$$. Consecutive vertices are connected by odometry edges, and loop edges connect `kf2` to `kf1`. Each edge carries a measured relative pose $$Z_{ij}$$.

The error of one edge compares the measurement with the relative pose predicted by the current states:

$$
e_{ij} = \log\left(Z_{ij}^{-1}\, X_i^{-1} X_j\right)^\vee \in \mathbb R^6
$$

The optimization goal is:

$$
\min_{\{X_i\}} \sum_{(i,j)} \rho_{\text{Huber}}\left(e_{ij}^T \Omega_{ij}\, e_{ij}\right)
$$

The residual is ordered `[translation, rotation]`, because Sophus `log()` puts translation first, and the information matrix below follows the same order.

We solve it with Levenberg-Marquardt. All Jacobians and state updates use the right perturbation, $$X_i \leftarrow X_i \exp(\delta\boldsymbol\xi_i^\wedge)$$.

#### Subtle point - weighting translation and rotation

Translation is in meters and rotation is in radians, so the two parts of $$e_{ij}$$ can't be weighted equally. We set a block-diagonal information matrix from standard deviations:

$$
\Omega = \operatorname{diag}\left(\frac{1}{\sigma_p^2} I_3,\ \frac{1}{\sigma_r^2} I_3\right)
$$

| Standard deviation       | Odometry | Loop closure |
| ------------------------ | -------- | ------------ |
| Position $$\sigma_p$$    | 0.1 m    | 0.1 m        |
| Rotation $$\sigma_r$$    | 0.05 rad | 0.1 rad      |

#### Subtle point - robust optimization and outlier rejection

A wrong loop edge that passed the gates can still bend the whole map, so we defend against it in two ways.

First, the Huber kernel down-weights edges with large errors, so a bad edge grows linearly in the cost instead of quadratically. Second, we explicitly remove outliers. For each loop edge, compute

$$
\chi^2 = e^T \Omega e
$$

If

$$
\chi^2 > 12.592
$$

the edge is deactivated: g2o moves it to level 1, and later optimizations only use level-0 edges. 12.592 is the 95% quantile of the $$\chi^2$$ distribution with 6 degrees of freedom, the dimension of $$e$$. So a correct edge only exceeds it 5% of the time.

With `g2o_iterations = 30`, the optimizer runs in rounds of up to 10 iterations:

1. Optimize for up to 10 iterations.
2. Optimize for up to 10 more iterations, then remove outlier loop edges.
3. Optimize for up to 10 more iterations, then remove outlier loop edges.
4. Final optimization of the remaining active edges, for up to 10 iterations.

## Step 5 - Publishing Results

### 5.1 `map → odom` TF

The frontend keeps publishing its own uninterrupted odometry, `odom → base`. The backend supplies the global correction separately, using the newest keyframe. Since $$X = T_{\text{map}\leftarrow\text{odom}}\, O$$:

$$
\boxed{T_{\text{map}\leftarrow\text{odom}} = X_{\text{last}}\, O_{\text{last}}^{-1}}
$$

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/4Nqb9YRp/download-5.png" height="300" alt="map to odom transform"/>
    </figure>
</p>
</div>

### 5.2 Corrected Path

Topic: `/pose_graph_backend/path`

This contains all corrected keyframe poses. If there are subscribers, it's published both when a keyframe arrives and after each optimization.

### 5.3 Corrected Point Cloud Map

Topic: `/pose_graph_backend/map_cloud`

In the supplied configurations, the map timer runs at 1 Hz. It rebuilds the map by transforming all the stored original clouds with their corrected poses and merging them. The merged map is then voxel-filtered at 0.2 m by default. The timer only rebuilds the map if there are subscribers and either the number of keyframes or the pose correction counter has changed.

## Design Corner Cases

**What if the optimizer runs while the loop evaluator needs consistent poses?** The evaluator copies the two keyframe poses and records the current `pose_correction_count_`. It then builds the three submaps and checks whether the counter changed in the meantime. If it did, the submaps may mix poses from two different optimization results, so it rebuilds them. Once the evaluator has a consistent set of submaps, registration runs on those copies while the optimizer keeps working.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/7YdM25rg/download-6.png" height="300" alt="Evaluator snapshot consistency check"/>
    </figure>
</p>
</div>

**Is 6 point pairs enough for ICP?** Each ICP iteration stops if fewer than 6 pairs survive the distance gate (`if (count < 6) break;`). That only guarantees enough equations to count, not enough geometry: six pairs on one flat wall still leave `H` rank-deficient. A better check is full rank, e.g. `λ_min(H) / λ_max(H) > 1e-4` (the inverse of the condition number). Because of the mixed units above, though, that ratio depends on the scene's size. So either check `H_tt` and `H_rr` separately, or scale the rotation columns by a typical lever arm first. This is an open issue.
