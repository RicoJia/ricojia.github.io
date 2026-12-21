---
layout: post
title: "[Mumble Robot] Distance Field vs. Likelihood Field ICP"
date: 2026-09-19 13:19
subtitle: Gaussian Likelihood As Least Squares, Random-Measurement Floor, Bounded Outlier Cost, IRLS Weights, Huber Comparison
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - SLAM
  - mumble-robot
---

What's the difference between a distance field and a likelihood field, besides the exponential term?

Well, under certain assumptions, they are mathematically equivalent for pose optimization.

Let's see why.

---

## 1. Mathematical equivalence

### Distance field approach

For every cell in the map, we precompute its Euclidean distance to the nearest obstacle surface.

$$
\begin{gather*}
D(p)=\min_{q\in S}\|p-q\|_2
\end{gather*}
$$

Where `S` is the set of obstacle surface points.

Given a LiDAR scan, we want to find a transformation `T` that minimizes the sum of squared distances between the transformed scan endpoints and their nearest map surfaces.

$$
\begin{gather*}
T^*=\arg\min_T\sum_i D(Tp_i)^2
\end{gather*}
$$

### Likelihood field approach

Instead of directly minimizing distances, we ask ourselves, given a robot pose `T`, how likely are we to observe the current LiDAR measurements?

Assuming Gaussian measurement noise, the likelihood of a single measurement is proportional to

$$
\begin{gather*}
P(p_i\mid T)\propto \exp\left(-\frac{D(Tp_i)^2}{2\sigma^2}\right)
\end{gather*}
$$

Assuming independent measurements, we maximize the joint likelihood.

$$
\begin{gather*}
T^*=\arg\max_T\prod_i \exp\left(-\frac{D(Tp_i)^2}{2\sigma^2}\right)
\end{gather*}
$$

Taking the negative logarithm,

$$
\begin{gather*}
T^*=\arg\min_T\sum_i \frac{D(Tp_i)^2}{2\sigma^2}
\end{gather*}
$$

Since `σ` is constant across measurements and candidate poses, we can drop the constant scaling factor.

$$
\begin{gather*}
\boxed{ T^*=\arg\min_T\sum_iD(Tp_i)^2 }
\end{gather*}
$$

Wait a second. Isn't this exactly what we were minimizing in the distance field approach?

**Yes. Maximizing a pure Gaussian joint likelihood is equivalent to minimizing the sum of squared distances.**

This assumes the same underlying map geometry, measurement set and no additional unscaled cost terms.

---

## 2. Where they actually become different

Say someone moved a sofa after we built the occupancy map.

Even if the robot is perfectly localized, some LiDAR measurements could be a meter away from the nearest mapped surface.

Do we really want to move the entire robot pose just to accommodate these measurements?

A more realistic likelihood model accounts for the possibility of random measurements.

$$
\begin{gather*}
P(d)= z_{\text{hit}}\exp\left(-\frac{d^2}{2\sigma^2}\right) +z_{\text{rand}}
\end{gather*}
$$

Where:

- `d = D(T p_i)` is the endpoint-to-surface distance.
- `z_hit` controls the contribution of expected measurements.
- `z_rand` provides a constant likelihood floor for unexpected measurements.
- `σ` controls how quickly the likelihood decays with distance.

Here, `z_rand` is shorthand for a constant random-measurement contribution. In a normalized beam sensor model, this is commonly expressed as `w_rand / r_max`, where `r_max` is the maximum measurement range.

Our global localizer's likelihood field (`likelihood_field.hpp` on `main`) uses exactly this normalized form: `σ = 0.2` m, `z_hit = 0.95`, and a floor of `z_rand / range_max = 0.05 / 12 m`. The tables below use the plain `z_rand = 0.05` floor to keep the numbers readable.

### Why do we need `z_rand`?

Suppose:

$$
\begin{gather*}
z_{\text{hit}}=0.95,\quad z_{\text{rand}}=0.05,\quad \sigma=0.2\text{ m}
\end{gather*}
$$

|Distance error|Pure Gaussian|Gaussian + random component|
|--:|--:|--:|
|0 cm|1.0000|1.0000|
|10 cm|0.8825|0.8884|
|20 cm|0.6065|0.6262|
|40 cm|0.1353|0.1786|
|60 cm|0.0111|0.0606|
|80 cm|0.0003|0.0503|
|100 cm|0.000004|0.0500|

Basically, we're saying that even if a measurement is completely unexpected, there's still some possibility that it's caused by something missing from the map, a dynamic obstacle, or sensor noise.

---

## 3. Wait, isn't this essentially a robust loss function?

Taking the negative logarithm again,

$$
\begin{gather*}
\boxed{ \rho(d)= -\log\left( z_{\text{hit}}e^{-d^2/(2\sigma^2)} +z_{\text{rand}} \right) }
\end{gather*}
$$

This time, we can't cancel the exponential because

$$
\begin{gather*}
\log(a+b)\neq\log(a)+\log(b)
\end{gather*}
$$

Now let's see what happens as the distance error approaches infinity.

$$
\begin{gather*}
\lim_{d\to\infty} z_{\text{hit}}e^{-d^2/(2\sigma^2)}=0
\end{gather*}
$$

Therefore,

$$
\begin{gather*}
\lim_{d\to\infty}\rho(d) =-\log(z_{\text{rand}})
\end{gather*}
$$

With `z_rand = 0.05`,

$$
\begin{gather*}
\rho_{\max}=-\log(0.05)\approx2.996
\end{gather*}
$$

**The cost of an outlier is bounded.**

|Distance error|Pure Gaussian NLL|Gaussian mixture NLL|
|--:|--:|--:|
|0 cm|0.000|0.000|
|10 cm|0.125|0.118|
|20 cm|0.500|0.468|
|40 cm|2.000|1.723|
|60 cm|4.500|2.804|
|80 cm|8.000|2.989|
|100 cm|12.500|2.996|

NLL stands for negative log-likelihood.

A measurement that's 1 m away and another that's 10 m away contribute almost the same cost under this mixture model.

---

## 4. How does this affect Gauss–Newton optimization?

Let's take the derivative of the loss function with respect to `d`.

$$
\begin{gather*}
\frac{\partial\rho}{\partial d} = \frac{ z_{\text{hit}}e^{-d^2/(2\sigma^2)} }{ z_{\text{hit}}e^{-d^2/(2\sigma^2)} +z_{\text{rand}} } \frac{d}{\sigma^2}
\end{gather*}
$$

Let

$$
\begin{gather*}
w(d)= \frac{ z_{\text{hit}}e^{-d^2/(2\sigma^2)} }{ z_{\text{hit}}e^{-d^2/(2\sigma^2)} +z_{\text{rand}} }
\end{gather*}
$$

Then

$$
\begin{gather*}
\boxed{ \frac{\partial\rho}{\partial d} =w(d)\frac{d}{\sigma^2} }
\end{gather*}
$$

Doesn't this look familiar?

This is essentially the weighting mechanism used in iteratively reweighted least squares (IRLS).

|Distance error|Weight `w(d)`|
|--:|--:|
|0 cm|0.950|
|10 cm|0.944|
|20 cm|0.920|
|40 cm|0.720|
|60 cm|0.174|
|80 cm|0.006|
|100 cm|0.00007|

As the residual increases, the optimizer gradually stops trusting the measurement.

Interestingly, this weight also has a probabilistic interpretation. Under the mixture model, it represents the posterior probability that the measurement came from the hit component.

With our localizer's smaller floor (`0.05 / 12`), the cost caps at `-log(0.05/12) ≈ 5.48` instead of 3.0, and the cutoff moves out: the weight is still 0.72 at 60 cm, and drops to 0.07 at 80 cm and 0.0008 at 1 m. So a smaller floor trusts mid-range residuals longer, then gives up just as hard.

---

## 5. How is this different from Huber loss?

In our current distance-field-based implementation (the localizer's `wall_fit` tracking, `wall_distance_field.cpp` on `MUMB-10/remove-likelihood-field`), we explicitly apply Huber weights during Gauss–Newton refinement, with `δ = huber_m = 5` cm.

```cpp
const double w =
    huber_m_ / std::max(std::abs(d), huber_m_);
```

Mathematically,

$$
\begin{gather*}
w_{\text{Huber}}(d)= \begin{cases} 1 & |d|\leq\delta\\ \frac{\delta}{|d|} & |d|>\delta \end{cases}
\end{gather*}
$$

Compare the three approaches.

|Property|Least squares|Huber|Gaussian + random|
|---|---|---|---|
|Small residual cost|Quadratic|Quadratic|Approximately quadratic|
|Large residual cost|Quadratic|Linear|Saturates|
|Outlier influence|Unbounded|Bounded|Approaches zero|
|Robustness mechanism|None|Explicit robust kernel|Measurement mixture model|

Huber continues pulling large residuals toward the solution with a bounded force. **The Gaussian mixture eventually gives up on them entirely.**

This also explains **a potential disadvantage of the likelihood mixture approach**. **If our initial pose is sufficiently far away, most measurements could receive nearly zero weight, leaving very little gradient for the optimizer to follow.**

**That's one reason why a coarse grid search before local refinement is useful.**