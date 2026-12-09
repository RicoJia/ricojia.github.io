---
layout: post
title: Math - FFT-Accelerated Pearson Correlation For Point-Cloud Patches
date: '2017-03-20 13:20'
subtitle: "Part 2 of 2: From Six Moving Sums To A Translation Search Over 128 × 128 × 2 Data"
comments: true
header-img: "img/post-bg-infinity.jpg"
tags:
    - Math
---

Suppose two spatially organized point-cloud patches each have shape `(128, 128, 2)`. The last dimension might store height and acoustic intensity, or two other meaningful features. We want to find the 2D translation that best aligns their patterns.

A raw cross-correlation can favor high-valued regions rather than genuinely similar patterns. **Pearson correlation** addresses this by removing local means and normalizing by local variation. The challenge is that the overlapping region, and therefore those statistics, changes for every translation.

Fortunately, the FFT correlation theorem from [Part 1](/2026/11/22/going-back-to-the-classics-dft-fft-cross-correlation/) lets us calculate all of them as spatial maps.

## 1. Pearson Correlation At A Single Translation

For `N` paired scalar observations `a_i, b_i`, the Pearson coefficient is:

$$
\begin{gather*}
r=\frac{\sum_i(a_i-\bar a)(b_i-\bar b)} {\sqrt{\sum_i(a_i-\bar a)^2}\sqrt{\sum_i(b_i-\bar b)^2}}
\end{gather*}
$$

The bars are sample means. Expanding the terms yields a formula involving only six statistics:

$$
\begin{gather*}
\boxed{r=\frac{N S_{ab}-S_aS_b} {\sqrt{(N S_{a^2}-S_a^2)(N S_{b^2}-S_b^2)}}}
\end{gather*}
$$

where:

$$
\begin{gather*}
N=\text{number of valid paired observations} \\
S_a=\sum_i a_i, \quad S_b=\sum_i b_i \\
S_{a^2}=\sum_i a_i^2, \quad S_{b^2}=\sum_i b_i^2 \\
S_{ab}=\sum_i a_ib_i
\end{gather*}
$$

To see why this is Pearson, note that `ā = S_a / N`, so:

$$
\begin{gather*}
\sum_i(a_i-\bar a)(b_i-\bar b) =S_{ab}-\frac{S_aS_b}{N}
\end{gather*}
$$

Similarly, `Σ_i (a_i - ā)² = S_{a²} - S_a² / N`. Multiplying numerator and denominator by `N` gives the boxed formula. It is undefined if there are too few samples or either local variance is zero.

**Numerical check.** Take `a = [1, 2, 3]` and `b = [2, 4, 6]`. Then:

$$
\begin{gather*}
(N,S_a,S_b,S_{a^2},S_{b^2},S_{ab})=(3,6,12,14,56,28)
\end{gather*}
$$

Thus:

$$
\begin{gather*}
r=\frac{3(28)-6(12)}{\sqrt{[3(14)-36][3(56)-144]}} =\frac{12}{12}=1
\end{gather*}
$$

The relationship is perfectly linear, even though `b` has twice the amplitude of `a`.

## 2. Turn A Moving Sum Into A Cross-Correlation

Let `A[x, y]` and `B[x, y]` be single-channel 2D feature maps. Define binary masks `M_A[x, y]` and `M_B[x, y]`, equal to 1 for valid pixels and 0 otherwise. Set invalid entries in `A` and `B` to zero.

Use the correlation convention:

$$
\begin{gather*}
(A\star B)[\Delta]=\sum_{x,y} A[x,y]B[x+\Delta_x,y+\Delta_y]
\end{gather*}
$$

The mask is the trick. Multiplying by 1 keeps a value; multiplying by 0 removes it. Therefore:

$$
\begin{gather*}
S_a[\Delta]=(A\star M_B)[\Delta]
\end{gather*}
$$

In words: slide the validity mask of `B` across `A`. Each correlation value is the **sum of valid `A` values in the overlap at that shift**.

For squared values, square `A` *before* taking the FFT:

$$
\begin{gather*}
S_{a^2}[\Delta]=(A^2\star M_B)[\Delta] =\sum_{x,y}A[x,y]^2M_B[x+\Delta_x,y+\Delta_y]
\end{gather*}
$$

For example, with `A = [1, 2, 3]` and `M_B = [1, 1, 1]`, the squared map is `A² = [1, 4, 9]`. The correlation values at offsets -2, -1, 0, +1, +2 are:

$$
\begin{gather*}
\boxed{S_{a^2}=[9,13,14,5,1]}
\end{gather*}
$$

At offset +1, the mask overlaps only `A[0]` and `A[1]`, so the result is `1² + 2² = 5`. **The inverse FFT has already performed that sum.** There is no extra summation and no kernel size to set: `Δ` labels translations, not kernel dimensions.

## 3. All Six Moving Statistics

The same construction gives everything Pearson needs:

| Statistic | Spatial cross-correlation | Meaning |
|---|---|---|
| `N` | `M_A ⋆ M_B` | Number of valid pixel pairs |
| `S_a` | `A ⋆ M_B` | Sum of `A` over the overlap |
| `S_b` | `M_A ⋆ B` | Sum of `B` over the overlap |
| `S_{a²}` | `A² ⋆ M_B` | Sum of squared `A` values |
| `S_{b²}` | `M_A ⋆ B²` | Sum of squared `B` values |
| `S_ab` | `A ⋆ B` | Sum of paired products |

Using the FFT correlation theorem:

$$
\begin{gather*}
A\star B=\mathcal F^{-1}\!\left(\overline{\mathcal F(A)}\,\mathcal F(B)\right)
\end{gather*}
$$

Each row becomes a frequency-domain multiplication and an inverse FFT. The resulting six 255 × 255 maps enter the Pearson formula **elementwise**, yielding a Pearson score at each 2D offset.

A computation can reuse forward transforms of `A`, `B`, their squares, and their masks across the six products. "Six FFT correlations" means six correlation maps, not necessarily exactly six total FFT calls.

## 4. Implementation For One Feature Channel

The following returns the Pearson score at every *linear* offset. The transform is zero-padded to prevent periodic wraparound.

```python
import numpy as np

def fft_corr(a, b):
    """Linear 2D correlation with C(delta)=sum_x a[x]*b[x+delta]."""
    h, w = a.shape
    shape = (2*h - 1, 2*w - 1)  # Equal-size inputs
    fa = np.fft.fft2(a, s=shape)
    fb = np.fft.fft2(b, s=shape)
    return np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)

def pearson_map(a, b, min_overlap=100):
    """Two same-size 2D feature maps, possibly containing NaNs."""
    ma = np.isfinite(a).astype(float)
    mb = np.isfinite(b).astype(float)
    a = np.where(ma > 0, a, 0).astype(float)
    b = np.where(mb > 0, b, 0).astype(float)

    n   = fft_corr(ma, mb)
    sa  = fft_corr(a, mb)
    sb  = fft_corr(ma, b)
    sa2 = fft_corr(a*a, mb)
    sb2 = fft_corr(ma, b*b)
    sab = fft_corr(a, b)

    numerator = n*sab - sa*sb
    va = np.maximum(n*sa2 - sa*sa, 0)
    vb = np.maximum(n*sb2 - sb*sb, 0)
    denom = np.sqrt(va*vb)

    scores = np.full_like(n, np.nan)
    good = (n >= min_overlap) & (denom > 1e-9)
    scores[good] = np.clip(numerator[good] / denom[good], -1, 1)
    return scores, n

# r, overlap = pearson_map(patch_a[:, :, 0], patch_b[:, :, 0])
# iy, ix = np.unravel_index(np.nanargmax(r), r.shape)
# delta_y, delta_x = iy - 127, ix - 127
# To align B to A under our correlation convention, translate B
# by (-delta_x, -delta_y) pixels.
```

The score is only meaningful where overlap is sufficient and both local variances are nonzero. A constant-valued region has no defined Pearson correlation, even if the raw cross-correlation is large.

## 5. What Changes For A 128 × 128 × 2 Patch?

The two channels are **features**, not additional spatial dimensions. Run the 2D FFT along height and width.

There are two ways to combine channels:

1. **Per-channel Pearson:** Compute `r_0(Δ)` and `r_1(Δ)` independently, then combine valid scores, for example `R(Δ) = w_0 r_0(Δ) + w_1 r_1(Δ)` with `w_0 + w_1 = 1`. This is easier to interpret when channels have different units (such as height and intensity). Each channel needs its own six statistics; missing scores must be handled explicitly.
2. **Pooled Pearson:** Flatten all valid channel values into one sample collection. If both channels share a validity mask, `N = 2 (M_A ⋆ M_B)`, and sums over the two channels can be combined before correlation; the product sum requires a separate correlation for each channel. This amounts to **seven channel-aware correlation products**. However, pooling meters with intensity units without prior normalization is often not meaningful.

For point clouds with raw `(x, y)` coordinates, directly correlating coordinate channels can be misleading: regular coordinate ramps can match strongly even when the underlying shape does not. A Cartesian occupancy, height, reflectivity, or other spatial-feature raster is usually a better target for this test.

## 6. What The Peak Means For Registration And Loop Closure

For two 128 × 128 grids, each score map has 255 × 255 entries. Its center, index `(127, 127)`, represents zero shift. Suppose the maximum occurs at `(Δ_y, Δ_x) = (0, +3)`. Under our correlation definition, `B` is sampled three columns to the right to match `A`; **the translation applied to `B` is three columns left**. Multiply pixel shifts by the grid resolution to obtain metric shifts.

This is a translation-only estimate. It cannot directly recover yaw, roll, pitch, or height translation. For planar registration, one extension is to rotate one grid through candidate yaw angles and compute a correlation map for each angle. Repeated hallway patterns, tiny overlaps, and featureless surfaces can produce ambiguous or falsely high peaks; compare several candidates and verify them geometrically.

In a SLAM system, use FFT Pearson as a **coarse alignment or candidate-scoring tool**, then refine and validate with point-to-plane ICP, GICP, or NDT before accepting a loop-closure edge. A high Pearson score by itself is not proof of a loop closure.

## 7. When Is The FFT Actually Worthwhile?

For a full spatial search, direct correlation computes many overlapping dot products. FFT changes that into frequency-domain multiplications and inverse transforms, with cost of approximately O(P log P) for each transform over `P` padded pixels. Reusing forward FFTs further reduces repeated work.

But if the candidate translation window is only a few pixels, the cost of multiple FFTs may be larger than simply computing spatial dot products at those offsets. For a fixed rectangular template, local sums and sums of squares can also come from integral images; the cross-product map may be the only correlation that truly needs FFT.

**Takeaway:** FFT does not directly compute Pearson correlation. It efficiently evaluates the six *moving sums* Pearson needs. Squaring inputs, applying validity masks, and combining the resulting maps are what turn ordinary FFT cross-correlation into normalized, overlap-aware matching for rasterized point-cloud features.
