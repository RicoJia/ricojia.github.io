---
layout: post
title: "[Point Cloud Compression] - Sampling"
date: 2026-01-07 13:19
subtitle: FPS (Furthest Point Sampling)
comments: true
header-img: "img/post-bg-penguins-1.jpg"
tags:
  - CUDA
---
---

## Furthest Point Sampling

Idea: given a set of points

```
P = {P1, P2, ...}
```

Select

```
S = {s1, s2 ...}
```

such that S is maximally spread out. How?

> Add an intial point in P to S. Then iteratively add the point in P whose minimum distance to points in S is maximal

$$
S_{k+1} = arg \space max_{p \in P} \space min_{s \in S} \space |p-s|
$$

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/L4Y8jdyW/Screenshot-from-2026-12-09-11-36-04.png" height="400" alt=""/>
    </figure>
</p>
</div>

### Example 1

```
P={0,2,3,7,10}
```

We want `M=3` points.

Step 1 - Start with

$$
S_1 = 0
$$

Step 2 - All other points to 0 are

```
D = [0, 4, 9, 49, 100]
```

Pick the farthest `10`

Step 3 - Now `S = [0, 10]`. All other points to these points are

| Point | dist to 0 | dist to 10 | min |
| ----- | --------- | ---------- | --- |
| 0     | 0         | 100        | 0   |
| 2     | 4         | 64         | 4   |
| 3     | 9         | 49         | 9   |
| 7     | 49        | 9          | 9   |
| 10    | 100       | 0          | 0   |
So:

```
D=[0,4,9,9,0]
```

Pick farthest → 3 (or 7)

So the final output is `[0, 3, 10]`

### Example 2

Suppose we have already selected `S = {0, 10}`, and the candidates are the integers `1` to `9`:

| Candidate point | Distance to 0 | Distance to 10 | Minimum distance |
| --------------- | ------------- | -------------- | ---------------- |
| 1               | 1             | 9              | 1                |
| 2               | 2             | 8              | 2                |
| 3               | 3             | 7              | 3                |
| 4               | 4             | 6              | 4                |
| **5**           | **5**         | **5**          | **5**            |
| 6               | 6             | 4              | 4                |
| 7               | 7             | 3              | 3                |
| 8               | 8             | 2              | 2                |
| 9               | 9             | 1              | 1                |

Point `5` has the largest minimum distance, so it's selected next. FPS fills the biggest gap between already-selected points.

### Usage

FPS is used in  PointNet++ also.  It produces uniform coverage. It reduces redundancy. It keeps geometric structure. It's deterministic unlike random sampling. It's **used in downsampling before neighborhood group**. In ML, it's similar to max-pooling.

FPS's computational complexity is `O(NM)`, where N is the point cloud size, M is the number of points to extract.
