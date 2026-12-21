---
layout: post
title: "[Robotics] Pillar-Based Detectors For Sonar Point Clouds"
date: 2026-12-14 13:19
subtitle: PointPillars Successors, Receptive Field, ASPP, Heatmap and Box Heads, PVTransformer, Information Collision
comments: true
header-img: "img/post-bg-birds-1.jpg"
tags:
  - robotics
---

## Introduction

Our sonar boat detector follows the [PointPillars](https://arxiv.org/abs/1812.05784) idea: flatten the point cloud into a bird's-eye-view (BEV) grid of vertical columns ("pillars"), then run a 2D CNN on it. Instead of a learned pillar encoder, each cell gets 8 hand-designed channels:

```text
log count
p90 height
mean height
height std
mean intensity
max intensity
local relief
shadow density
```

The BEV is 128 × 128 cells at 0.25 m, the backbone is a U-Net, and the heads predict a center heatmap and box parameters (CenterPoint style).

These notes go through which PointPillars successors could fit this setup, then the network design questions that came up along the way.

## Part 1: PointPillars Successors

### 1.1 PillarNeXt: Best Direct Successor

[PillarNeXt](https://openaccess.thecvf.com/content/CVPR2023/html/Li_PillarNeXt_Rethinking_Network_Designs_for_3D_Object_Detection_in_LiDAR_CVPR_2023_paper.html) (CVPR 2023) found that pillar models can remain competitive when their 2D backbone is modernized, especially by increasing the receptive field and improving the network and training design. It achieved strong accuracy-latency results without abandoning the efficient BEV representation.

This suits our data because:

- The seabed is quasi-2.5D.
- The boat is represented mainly by relief, shape and shadow in the `x`-`y` plane.
- Our 128 × 128 BEV is small, so dense 2D convolutions are cheap on the GPU (an A4000).
- A larger receptive field may help distinguish a complete boat-shaped structure from isolated rocks and noise.

We don't need to copy the complete PillarNeXt implementation. A practical adaptation:

```text
current 8-channel BEV
    ↓
larger-kernel or dilated residual blocks
    ↓
multi-scale feature fusion
    ↓
existing center heatmap and regression heads
```

For example, replace some 3 × 3 blocks with 5 × 5, 7 × 7, or dilated convolutions, so the detector sees more of the boat and its shadow at once (see 2.3).

Verdict: a reasonable backbone ablation, but unlikely to solve the main sim-to-real problem by itself. The current model already has enough capacity to fit the synthetic validation set.

### 1.2 PillarNet: Learned Point Features

[PillarNet](https://arxiv.org/abs/2205.07403) (ECCV 2022) improves the pillar encoder, the feature-fusion neck and the losses, while keeping the computation primarily in 2D. It was designed to close the accuracy gap between efficient pillar models and heavier voxel-based detectors.

PointPillars and PillarNet start from the individual points inside each cell, and learn how to aggregate them:

$$
\begin{gather*}
\{(x_i, y_i, z_i, I_i)\}_{i=1}^{N} \rightarrow \mathbf{f}_{pillar}
\end{gather*}
$$

A learned pillar encoder could consume per-point features such as `[x, y, z, I, range, height above plane, beam angle]` instead of our 8 fixed statistics.

However, I would not completely replace the handcrafted channels. Our experiments showed that p90 relief and no-return shadow are important sonar-specific signals. Standard pillar encoders were designed for lidar and don't represent no-return beams at all, because a pillar is built only from returns. A better hybrid:

```text
learned raw-point pillar features
                +
handcrafted relief/shadow features
                ↓
             BEV CNN
```

That tests whether learned fine geometry adds anything, without discarding the sonar physics we already found.

### 1.3 Temporal Pillars: Best Match for Our Mission

[TransPillars](https://openaccess.thecvf.com/content/WACV2023/html/Luo_TransPillars_Coarse-To-Fine_Aggregation_for_Multi-Frame_3D_Object_Detection_WACV_2023_paper.html) (WACV 2023) aggregates features from consecutive point-cloud frames using coarse-to-fine temporal feature matching. Its motivation: a single sparse or occluded frame may not contain enough object evidence, whereas multiple viewpoints reveal more complete geometry.

This directly matches our problem:

```text
frame 1: bow only
frame 2: boat side appears
frame 3: more shadow and relief
frame 4: most of the footprint becomes visible
```

Because we have an INS, first transform every frame's sonar points into one local map frame `M`, through the vehicle body `B_t` at time `t` and the sonar mount `S`:

$$
\begin{gather*}
{}^{M}\mathbf{p}_t = {}^{M}\mathbf{T}_{B_t} \, {}^{B}\mathbf{T}_{S} \, {}^{S}\mathbf{p}_t
\end{gather*}
$$

TODO: the options after this (accumulate points into one BEV, vs. stack per-frame BEVs as channels, vs. align features like TransPillars) are still to be written up.

### 1.4 PVTransformer: A Learned Point-to-Pillar Encoder

[PVTransformer](https://arxiv.org/abs/2405.02811) (2024) replaces the point-to-pillar max-pooling of PointPillars with attention. It contains two attention operations:

1. Optional self-attention among the points inside a pillar.
2. Cross-attention from one query to the point tokens, producing one pillar feature.

Let the point features in one pillar be `h_1, …, h_N`. Map each point to a key and a value:

$$
\begin{gather*}
\mathbf{k}_i = W_K \mathbf{h}_i, \qquad \mathbf{v}_i = W_V \mathbf{h}_i
\end{gather*}
$$

There is one query for the pillar, not one per point. It is a learned latent query plus the elementwise max of the point features:

$$
\begin{gather*}
\mathbf{q} = \mathbf{q}_{latent} + \max_i \mathbf{h}_i
\end{gather*}
$$

- According to the paper, the max-pooled feature is added as a residual prior because a latent query alone trained less stably. (I haven't verified this against the paper's code.)

Calculate one scalar score per point, normalize across the points in that pillar, and aggregate:

$$
\begin{gather*}
s_i = \frac{\mathbf{q}^T \mathbf{k}_i}{\sqrt{d}}, \qquad \alpha_i = \frac{e^{s_i}}{\sum_{j=1}^{N} e^{s_j}}, \qquad \mathbf{g} = \sum_{i=1}^{N} \alpha_i \mathbf{v}_i
\end{gather*}
$$

`g` is one learned pillar feature. So it replaces this:

```text
raw points → point MLP → elementwise max over points → pillar feature
```

with:

```text
raw points → point projection → optional within-pillar self-attention
           → query-to-points cross-attention → pillar feature
```

It learns how to represent the distribution and relationships of the points inside each pillar, instead of keeping only the elementwise maxima. It does not replace the BEV backbone, so the two combine:

```text
raw sonar points
        ↓
PVTransformer-lite point-to-pillar encoder
        ↓
pillar feature map, perhaps 16–32 channels
        ↓
PillarNeXt-style large-receptive-field BEV backbone
        ├── heatmap head
        └── box head
```

## Part 2: Network Design Questions

### 2.1 How Does a Pixel on the Second Layer See Five Input Pixels?

In 1D, with 3-wide kernels, the first layer produces:

```text
output -1 depends on input [-2, -1, 0]
output  0 depends on input [-1,  0, 1]
output +1 depends on input [ 0,  1, 2]
```

The second-layer center reads those three outputs. Their combined input range is `[-2, 2]`, which is five input locations. A third layer expands this to `[-3, 3]`, seven locations. In general, `L` stacked 3-wide layers see `2L + 1` inputs: the theoretical receptive field.

### 2.2 The Center of the Receptive Field Has Bigger Influence

The effective receptive field measures actual sensitivity:

$$
\begin{gather*}
G[i, j] = \left| \frac{\partial y[u, v]}{\partial x[i, j]} \right|
\end{gather*}
$$

- `y[u, v]` is one output, such as the predicted boat-center score.
- `x[i, j]` is one BEV input location.
- `G[i, j]` measures how strongly changing that input affects the output.

Take a 1D kernel `[1, 1, 1]`. After two layers, the equivalent kernel is the convolution of the two:

$$
\begin{gather*}
[1, 1, 1] * [1, 1, 1] = [1, 2, 3, 2, 1]
\end{gather*}
$$

The center input has three computational paths to the output; the edge inputs have only one. After three layers:

$$
\begin{gather*}
[1, 2, 3, 2, 1] * [1, 1, 1] = [1, 3, 6, 7, 6, 3, 1]
\end{gather*}
$$

The theoretical receptive field is seven positions, but the center coefficient is 7 times the edge coefficient. Therefore, central inputs influence the output much more strongly.

As depth increases, the count of paths tends toward a Gaussian concentrated at the center (repeated convolution is the central limit theorem at work). [Luo et al. (NeurIPS 2016)](https://papers.nips.cc/paper/6203-understanding-the-effective) formalized and measured this: effective receptive fields often occupy only part of the theoretical one, and are concentrated near the center.

#### Skip Connections Change This in a U-Net

Skip connections create short paths from high-resolution features to the output. The network can therefore combine:

- local features, through the short skip paths;
- broad context, through the deep encoder paths.

During training, it may rely disproportionately on the easier local paths, so the effective receptive field can be even smaller than the depth suggests.

To measure our effective receptive field, pick a predicted center score and backpropagate to the BEV input:

```python
bev.requires_grad_(True)

outputs = model(bev)
score = outputs["heatmap"][0, 0, center_y, center_x]

gradient = torch.autograd.grad(score, bev)[0]
importance = gradient.abs().sum(dim=1)[0]  # sum over the 8 channels
importance = importance / (importance.sum() + 1e-8)
```

Then calculate:

- the area containing 50% of the gradient energy, and the area containing 90%;
- their physical radius in meters;
- the differences between true positives and false positives.

This is stronger evidence than computing only the theoretical receptive field.

### 2.3 What Is ASPP?

ASPP means Atrous Spatial Pyramid Pooling. "Atrous convolution" is another name for dilated convolution:

$$
\begin{gather*}
y_r[\mathbf{p}] = \sum_{\mathbf{q}} w[\mathbf{q}] \, x[\mathbf{p} + r\mathbf{q}]
\end{gather*}
$$

where `r` is the dilation rate. For `r = 1`, this is ordinary convolution. For `r = 2`, the kernel skips one feature location between samples.

#### Effective Kernel Size

For kernel size `k` and dilation `r`:

$$
\begin{gather*}
k_{effective} = 1 + (k - 1) r
\end{gather*}
$$

For a 3 × 3 kernel:

| Dilation | Effective kernel |
| -------: | ---------------: |
| 1 | 3 × 3 |
| 2 | 5 × 5 |
| 4 | 9 × 9 |
| 8 | 17 × 17 |

A dilated 3 × 3 convolution still has nine learned weights; it just samples them over a larger area.

[DeepLabv3's](https://arxiv.org/abs/1706.05587) ASPP applies several dilated convolutions in parallel, alongside a 1 × 1 branch and a global-pooling branch. Their outputs are concatenated and fused:

```text
                    ┌─ 1×1 convolution ───────────┐
                    ├─ 3×3 dilation 1 ────────────┤
input feature map ──├─ 3×3 dilation 2 ────────────┼─ concatenate ─ 1×1 fuse
                    ├─ 3×3 dilation 4 ────────────┤
                    └─ global pooling ────────────┘
```

$$
\begin{gather*}
F_{ASPP} = \mathrm{Conv}_{1 \times 1}\left[F_{1 \times 1}, F_{r=1}, F_{r=2}, F_{r=4}, F_{global}\right]
\end{gather*}
$$

#### Physical Example

Suppose ASPP is inserted at a bottleneck with output stride 4. The BEV pitch is 0.25 m, so one bottleneck cell represents `4 × 0.25 = 1` m. Each 3 × 3 branch then spans:

| Dilation | Span |
| -------: | ---: |
| 1 | 3 m |
| 2 | 5 m |
| 4 | 9 m |

These are the branch sampling spans. The complete receptive field also includes all the preceding encoder layers.

#### Do We Need ASPP?

Not initially. The U-Net already contains multiple scales through downsampling and skip connections. Adding ASPP right away would mix two hypotheses:

1. a larger receptive field helps;
2. explicit parallel multi-scale processing helps.

Recommended ablation order:

```text
A0: current U-Net
A1: large-kernel U-Net
A2: dilated residual blocks
A3: large-kernel U-Net + lightweight ASPP
```

Use ASPP when we need to keep enlarging the receptive field, e.g.:

- the boat's apparent size varies strongly with range;
- acoustic shadows have substantially different lengths;
- the measured effective receptive field (2.2) is too small;
- one dilation works for near boats but another works for far boats.

Caveat: a very large dilation on a small feature map mostly samples padding, and degenerates toward a 1 × 1 operation. DeepLabv3 discusses this limitation explicitly; it's why their ASPP has the global-pooling branch. Our bottleneck is only 32 × 32 cells at stride 4, so dilation 8 or more would already hit this.

### 2.4 Why Have a Heatmap Head and a Box Head?

The shared BEV backbone produces a feature map `F ∈ R^(C × H × W)`, which is used for two different tasks.

**Heatmap head: does an object center exist here?**

$$
\begin{gather*}
\hat{H} = f_{heat}(F), \qquad \hat{H} \in [0, 1]^{1 \times H \times W}
\end{gather*}
$$

For every BEV cell, it predicts a boat-center probability.

**Box head: what is the box geometry?**

$$
\begin{gather*}
\hat{B} = f_{box}(F), \qquad \hat{B} \in \mathbb{R}^{8 \times H \times W}
\end{gather*}
$$

The 8 channels are:

$$
\begin{gather*}
[\Delta x, \Delta y, z, \log l, \log w, \log h, \sin 2\theta, \cos 2\theta]
\end{gather*}
$$

- `Δx`, `Δy` are the sub-cell offset of the center.
- Sizes are regressed as logs, so they stay positive and errors are relative.
- The angle is encoded as `2θ`, because a boat's box looks the same rotated by 180°.

The box loss is evaluated only at ground-truth centers `C_GT`, while the heatmap's focal loss is evaluated over the whole map:

$$
\begin{gather*}
\mathcal{L}_{box} = \sum_{\mathbf{p} \in \mathcal{C}_{GT}} \left\lVert \hat{B}[\mathbf{p}] - B^*[\mathbf{p}] \right\rVert_1 \\
\mathcal{L} = \lambda_{heat} \mathcal{L}_{focal} + \lambda_{box} \mathcal{L}_{box}
\end{gather*}
$$

[CenterPoint](https://openaccess.thecvf.com/content/CVPR2021/html/Yin_Center-Based_3D_Object_Detection_and_Tracking_CVPR_2021_paper.html) uses this same separation: detect object centers with a keypoint heatmap, then regress dimensions, orientation and other attributes at those centers.

Why separation helps: the two tasks have very different targets.

| Heatmap | Box regression |
| --- | --- |
| Classification | Continuous regression |
| Supervised at almost every cell | Supervised only at centers |
| Extremely imbalanced | Few positive samples |
| Needs contextual evidence | Needs precise local geometry |
| Output bounded to `[0, 1]` | Outputs unbounded |

A shared decoder is useful, but the final layers can specialize.

Can we use one head? Yes, technically: one convolution can output 9 channels, `Y = Conv(F) ∈ R^(9 × H × W)`, then split them into `[Ĥ, B̂]`. Separate heads (each usually a small conv stack) just give each task its own last layers.

### 2.5 Is the Boat Still Distinguishable After the 8-Channel Conversion?

This is the most important question.

Let the raw points in a BEV patch be `P`. The handcrafted aggregation is a mapping `φ(P) = Z`, where `Z` is the 8-channel BEV patch, and the detector computes `ŷ = f(φ(P))`.

Suppose a boat point set and a background point set satisfy:

$$
\begin{gather*}
\phi(P_{boat}) = \phi(P_{background})
\end{gather*}
$$

Then every downstream model receives exactly the same input, so:

$$
\begin{gather*}
f(\phi(P_{boat})) = f(\phi(P_{background}))
\end{gather*}
$$

No larger backbone, transformer or head can separate them. That is an information collision, and it's the case where a learned pillar encoder (1.2, 1.4) would actually help.

#### How to Test Whether the 8 Channels Are Sufficient

For every positive patch, find the most similar negative patch under the current representation:

$$
\begin{gather*}
n^*(i) = \arg\min_{n \in \mathcal{N}} \left\lVert z_i^+ - z_n^- \right\rVert_2
\end{gather*}
$$

- `z_i^+` is a positive patch's representation, `z_n^-` a negative's.
- Normalize the channels before computing distances, since they have different units (counts, meters, intensity).

Build an error gallery:

```text
positive 8-channel patch
nearest negative 8-channel patch
positive raw points
negative raw points
```

Look for cases where:

- the 8-channel maps look almost identical,
- but the raw point distributions differ visibly,
- or the intensity-height relationships differ,
- or the false positive has isolated spikes rather than a coherent surface.

Those are direct examples of information discarded by the 8-channel aggregation.

Nearest-neighbor distance is only a diagnostic, not the final decision, because Euclidean distance can be misleading in high-dimensional feature spaces.

### 2.6 When Can Attention Help?

Imagine two parts of a boat are eight BEV cells apart. A 3 × 3 convolution propagates information by one cell per layer in each direction, so several layers are needed before the two parts' features interact (and per 2.2, the far edge of the receptive field barely counts).

Within an attention window, the two tokens can interact in one layer. This can help when:

- the target is fragmented;
- the shadow and the highlight are spatially separated;
- long-range contextual relationships are important.
