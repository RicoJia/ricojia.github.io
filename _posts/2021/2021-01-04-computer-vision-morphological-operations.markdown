---
layout: post
title: Computer Vision - Morphological Operations
date: '2021-01-04 13:19'
subtitle: Erosion, Top-Hat
comments: true
header-img: "home/bg-o.jpg"
tags:
    - Computer Vision
---

## Erosion

Slide a 3x3 kernel over every pixel of a binary image. If **all 9 pixels under the kernel are 1**, the center pixel stays 1. Otherwise, it becomes 0.

In the example below, the 3x3 blob shrinks to its single center pixel, because that's the only pixel whose whole 3x3 neighborhood is 1. The isolated pixel in the bottom-right corner disappears entirely. That's why erosion is useful for removing small noise and separating objects that barely touch.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/DzmZBQjH/download.jpg" height="200" alt=""/>
        <img src="https://i.postimg.cc/Df1zjw6y/download-(1).jpg" height="200" alt=""/>
        <figcaption>Up: before erosion, Down: after erosion</figcaption>
    </figure>
</p>
</div>

## Top-Hat

A **top-hat filter** highlights small, bright objects while removing the slowly varying background. It's commonly used to detect small features, such as bumps, bright spots, or objects protruding from a surface.

The key idea is:

$$
\text{Top-hat} = \text{Original image} - \text{Background estimate}
$$

**Step 1, erosion:** take the local minimum.

$$
E = I \ominus B
$$

**Step 2, dilation:** take the local maximum of the eroded image.

$$
O = E \oplus B
$$

Together, these two steps form a **morphological opening**, which serves as the background estimate:

$$
I \circ B = (I \ominus B) \oplus B
$$

So the top-hat is:

$$
T = I - (I \circ B)
$$

### Example: finding a blob on the seabed

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="https://i.postimg.cc/4d54cjnH/top-hat1.jpg" height="300" alt="Seabed height image and its erosion"/>
        <img src="https://i.postimg.cc/d1BQCgDC/top-hat1-dilation.jpg" height="300" alt="Dilation of the eroded image"/>
        <img src="https://i.postimg.cc/k4cMSLDb/top-hat2.jpg" height="300" alt="Top-hat result"/>
        <figcaption>Top-hat on a seabed height image: erosion, opening, and the final top-hat</figcaption>
    </figure>
</p>
</div>

1. **Surface:** start from the cleaned, median-filtered height image (spikes and strays removed, then a 40 cm median).
2. **Erosion:** set each pixel to the lowest height within 0.6 m. Anything narrower than a 1.2 m disk gets "eaten" down to the seabed around it. Here the blob drops from 0.42 m to about −0.08 m.
3. **Opening:** take the highest value of the step 2 image within 0.6 m. This rebuilds a "floor" that follows any surface wider than 1.2 m, such as slopes, ridges and sand waves, but can't fit up into narrower bumps.
4. **Top-hat = surface − floor:** only things narrower than 1.2 m that stand above their surroundings remain. Here that's the blob, at 0.44 m. The seabed stays within a few centimeters of zero.
