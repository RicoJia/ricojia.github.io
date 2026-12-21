---
layout: post
title: "[Mumble Robot] Zhang-Suen Thinning"
date: 2026-09-22 13:19
subtitle: Neighbor Count, 0-to-1 Transitions, Directional Sub-Iterations, Mark Then Remove
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
  - mumble-robot
---

## Introduction

The **Zhang-Suen thinning algorithm** is a classic 1984 image-processing method that reduces binary shapes (like letters, strokes, or vessels) down to a roughly 1-pixel-wide "skeleton" while preserving connectivity and overall topology.

We use it to turn the map's thick wall bands into one-cell centerlines (see [the wall-centerline reference trajectory](/2026/09/16/offline-reference-trajectory-wall-centerlines/)). The offline Python tool calls `cv2.ximgproc.thinning`, whose default is Zhang-Suen. The global localizer implements it by hand in `wall_distance_field.cpp` (`thinning_pass()` and `thin_to_centerlines()`, branch `MUMB-10/remove-likelihood-field`). The code below is from there.

Imagine you drew a thick letter T on graph paper. You want to remove pixels until you have a thin T, while preserving its branches and connectivity.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/ground-robot/zhang-suen-thinning.png" height="300" alt="Zhang-Suen thinning of a thick T: pass 1 and pass 2 mark orange cells for removal; the final skeleton keeps the T-junction connected"/>
       </figure>
    </p>
</div>

The orange pixels are marked for removal during each pass. The fundamental question is:

> Can I remove this pixel without breaking the structure?

Imagine we have a 3x3 grid:

| | | |
|:-:|:-:|:-:|
|`P9`|`P2`|`P3`|
|`P8`|**`P1`**|`P4`|
|`P7`|`P6`|`P5`|

`P1` is the occupied pixel under consideration. `P2` is the pixel above it (the row before, `up[j]`), and the rest go clockwise. Before removing `P1`, we check 4 conditions. **All 4 must hold** for `P1` to be removed:

```cpp
if (transitions == 1 && neighbors >= 2 && neighbors <= 6 && m1 == 0 && m2 == 0) {
    mark[j] = 1;
}
```

Pixels on the image border are never checked (the loops run from 1 to `rows - 2` and `cols - 2`), so they're never removed.

---

## Condition 1: Count Occupied Neighbors

We need `2 <= sum(neighbors) <= 6`. Why?

- 0: it's an isolated pixel.
- 1: it's an end point.
- 2–6: it's a potential boundary pixel.
- 7–8: it's nearly or completely surrounded, so it's inside the shape.

So we are not removing endpoints (that would shorten every line by one pixel per pass until it vanished), or fully surrounded interior pixels (that would punch holes).

---

## Condition 2: Count Transitions

If we walk clockwise around the neighbors:

$$
\begin{gather*}
P_2 \rightarrow P_3 \rightarrow \cdots \rightarrow P_9 \rightarrow P_2
\end{gather*}
$$

count how many times you see a transition from 0 to 1:

$$
\begin{gather*}
A(P_1) = \sum_{i=2}^{9} (1 - P_i) P_{i+1}, \qquad P_{10} = P_2
\end{gather*}
$$

We need `A(P1) = 1`.

```cpp
const int transitions = (!p2 && p3) + (!p3 && p4) + (!p4 && p5) + (!p5 && p6) +
                        (!p6 && p7) + (!p7 && p8) + (!p8 && p9) + (!p9 && p2);
```

### Example A: An edge pixel

| | | |
|:-:|:-:|:-:|
|0|0|0|
|1|**1**|1|
|1|1|1|

Walking clockwise starting from the top (`P2`):

$$
\begin{gather*}
0, 0, 1, 1, 1, 1, 1, 0, 0
\end{gather*}
$$

There is one transition from 0 to 1, so `A = 1`.

All occupied neighbors form one continuous group around the center. Removing the center is a candidate operation.

### Example B: A bridge between two line segments

| | | |
|:-:|:-:|:-:|
|0|0|0|
|1|**1**|1|
|0|0|0|

Walking clockwise:

$$
\begin{gather*}
0, 0, 1, 0, 0, 0, 1, 0, 0
\end{gather*}
$$

There are two transitions, so `A = 2`.

Removing the center would disconnect the line. Therefore, keep it. Note that condition 1 alone would have allowed it (2 neighbors), so this is the check that saves the line.

**This transition-counting trick is the most important intuition behind Zhang-Suen thinning.**

---

## Conditions 3 and 4: Directional Removal

```cpp
const int m1 = pass == 0 ? (p2 * p4 * p6) : (p2 * p4 * p8);
const int m2 = pass == 0 ? (p4 * p6 * p8) : (p2 * p6 * p8);
```

Since these are binary values, multiplication is equivalent to a logical AND.

### First pass

$$
\begin{gather*}
P_2 P_4 P_6 = 0, \qquad P_4 P_6 P_8 = 0
\end{gather*}
$$

Both hold when `P4 = 0` or `P6 = 0` (the right or bottom neighbor is empty), or when `P2 = P8 = 0` (top and left both empty). So the first pass peels the south-east boundary and north-west corners.

### Second pass

$$
\begin{gather*}
P_2 P_4 P_8 = 0, \qquad P_2 P_6 P_8 = 0
\end{gather*}
$$

By the same reasoning, this holds when `P2 = 0` or `P8 = 0`, or `P4 = P6 = 0`: the north-west boundary and south-east corners.

These directional conditions coordinate which sides are peeled during each pass. Without them, a 2-pixel-thick line could lose both sides in the same pass and vanish. You can see it in the figure: pass 1 takes the right and bottom edges, pass 2 the top and left.

---

## Why Mark Pixels Before Removing Them?

```cpp
mark[j] = 1;
```

Then, after examining the entire image:

```cpp
img &= ~marker;
```

All decisions within a pass must be evaluated against the same image. Otherwise, removing one pixel would immediately affect the decision for its neighbor, making the result dependent on traversal order.

(`img` and `marker` are 0/1. `~marker` is 254 where marked and 255 elsewhere, so the AND clears exactly the marked pixels.)

Repeat both passes until neither removes any pixels:

```cpp
while (true) {
    const bool a = thinning_pass(img, 0);
    const bool b = thinning_pass(img, 1);
    if (!a && !b) {
        break;
    }
}
```

That's your skeleton.
