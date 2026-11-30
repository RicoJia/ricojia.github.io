---
layout: post
title: Math - Determinant
date: '2017-02-27 13:19'
subtitle: Signed Volume Scaling Factor, Why det(AB) = det(A) det(B), Orthogonal Matrices
comments: true
header-img: "img/post-bg-2015.jpg"
tags:
    - Math
---

## 1. Determinant As A Signed Volume Scaling Factor

Define the signed volume formed by three vectors `u`, `v`, `w` as the [scalar triple product](https://ricojia.github.io/2017/03/12/math-bac-cab-angular-momentum/):

$$
\begin{gather*}
V(\mathbf u,\mathbf v,\mathbf w)=\mathbf u^T(\mathbf v\times\mathbf w)
\end{gather*}
$$

Two properties of `V` do all the work below:

- **Repeated vectors give zero.** If two of the vectors are identical, the parallelepiped is flat, e.g. `a_1ᵀ(a_1 × a_2) = 0`.
- **Swapping two vectors flips the sign**, e.g. `a_1ᵀ(a_2 × a_3) = −a_1ᵀ(a_3 × a_2)`.

Also, `V(u, v, w)` equals the determinant of the matrix with columns `u`, `v`, `w` (expand the determinant along its first column to see this):

$$
\begin{gather*}
\mathbf u^T(\mathbf v\times\mathbf w)
=\begin{bmatrix}u_1&u_2&u_3\end{bmatrix}
\begin{bmatrix}
v_2w_3-v_3w_2\\
v_3w_1-v_1w_3\\
v_1w_2-v_2w_1
\end{bmatrix}
=\det\begin{bmatrix}\mathbf u&\mathbf v&\mathbf w\end{bmatrix}
\end{gather*}
$$

We want to prove that applying a linear transformation `A` scales any signed volume by `det(A)`:

$$
\begin{gather*}
\boxed{(A\mathbf u)^T\big((A\mathbf v)\times(A\mathbf w)\big)=\det(A)\,\mathbf u^T(\mathbf v\times\mathbf w)}
\end{gather*}
$$

### 1.1 Expand In The Standard Basis

Write the three vectors in the standard basis `e_1`, `e_2`, `e_3`:

$$
\begin{gather*}
\mathbf u=u_1\mathbf e_1+u_2\mathbf e_2+u_3\mathbf e_3 \\
\mathbf v=v_1\mathbf e_1+v_2\mathbf e_2+v_3\mathbf e_3 \\
\mathbf w=w_1\mathbf e_1+w_2\mathbf e_2+w_3\mathbf e_3
\end{gather*}
$$

Apply `A` to each one. For simplicity, define `a_i = A e_i`, which are just the three columns of `A`:

$$
\begin{gather*}
A\mathbf u=u_1\mathbf a_1+u_2\mathbf a_2+u_3\mathbf a_3 \\
A\mathbf v=v_1\mathbf a_1+v_2\mathbf a_2+v_3\mathbf a_3 \\
A\mathbf w=w_1\mathbf a_1+w_2\mathbf a_2+w_3\mathbf a_3
\end{gather*}
$$

Now the transformed signed volume is

$$
\begin{gather*}
V(A\mathbf u,A\mathbf v,A\mathbf w)
=(u_1\mathbf a_1+u_2\mathbf a_2+u_3\mathbf a_3)^T
\big[(v_1\mathbf a_1+v_2\mathbf a_2+v_3\mathbf a_3)\times(w_1\mathbf a_1+w_2\mathbf a_2+w_3\mathbf a_3)\big]
\end{gather*}
$$

Since the dot and cross products are both linear in each argument, expanding gives `3³ = 27` terms:

$$
\begin{gather*}
V(A\mathbf u,A\mathbf v,A\mathbf w)=\sum_{i,j,k=1}^{3}u_iv_jw_k\,\mathbf a_i^T(\mathbf a_j\times\mathbf a_k)
\end{gather*}
$$

### 1.2 Only 6 Terms Survive

Every term with a repeated index (`i = j`, `j = k`, or `i = k`) is zero. That leaves the `3! = 6` terms where `(i, j, k)` is a permutation of `(1, 2, 3)`. Each of those can be swapped back into the order `(a_1, a_2, a_3)`, picking up a minus sign per swap:

$$
\begin{gather*}
V(A\mathbf u,A\mathbf v,A\mathbf w)
=\big(u_1v_2w_3-u_1v_3w_2-u_2v_1w_3+u_2v_3w_1+u_3v_1w_2-u_3v_2w_1\big)\,V(\mathbf a_1,\mathbf a_2,\mathbf a_3)
\end{gather*}
$$

Every surviving term contains the same `V(a_1, a_2, a_3)`, which is why it factors out.

### 1.3 Identify The Two Factors

The first factor is exactly the original signed volume. Compare it with the expansion of `uᵀ(v × w)` above:

$$
\begin{gather*}
u_1(v_2w_3-v_3w_2)+u_2(v_3w_1-v_1w_3)+u_3(v_1w_2-v_2w_1)=\mathbf u^T(\mathbf v\times\mathbf w)
\end{gather*}
$$

The second factor is the signed volume of the columns of `A`, which is `det(A)`:

$$
\begin{gather*}
\mathbf a_1^T(\mathbf a_2\times\mathbf a_3)
=(A\mathbf e_1)^T\big((A\mathbf e_2)\times(A\mathbf e_3)\big)
=\det\begin{bmatrix}\mathbf a_1&\mathbf a_2&\mathbf a_3\end{bmatrix}
=\det(A)
\end{gather*}
$$

Therefore,

$$
\begin{gather*}
\boxed{(A\mathbf u)^T\big((A\mathbf v)\times(A\mathbf w)\big)=\det(A)\,\mathbf u^T(\mathbf v\times\mathbf w)}
\end{gather*}
$$

So regardless of the original shape or volume formed by `u`, `v`, `w`, applying `A` scales its signed volume by exactly `det(A)`. In particular, `det(A)` is the signed volume of the unit cube after `A` is applied.

## 2. Why `det(AB) = det(A) det(B)`

Start with the unit cube formed by `e_1`, `e_2`, `e_3`, whose signed volume is 1.

First, apply `B` to each vector:

$$
\begin{gather*}
\mathbf u=B\mathbf e_1,\quad\mathbf v=B\mathbf e_2,\quad\mathbf w=B\mathbf e_3
\end{gather*}
$$

These are the columns of `B`, so the signed volume is now

$$
\begin{gather*}
V_1=\mathbf u^T(\mathbf v\times\mathbf w)=\det(B)
\end{gather*}
$$

Then apply `A` to the transformed vectors. Using the identity from Section 1:

$$
\begin{gather*}
V_2=(A\mathbf u)^T\big((A\mathbf v)\times(A\mathbf w)\big)
=\det(A)\,\mathbf u^T(\mathbf v\times\mathbf w)
=\det(A)\det(B)
\end{gather*}
$$

However, applying `B` first and then `A` is the same as applying `AB`, and `AB e_i` are the columns of `AB`:

$$
\begin{gather*}
V_2=(AB\mathbf e_1)^T\big((AB\mathbf e_2)\times(AB\mathbf e_3)\big)=\det(AB)
\end{gather*}
$$

Therefore,

$$
\begin{gather*}
\boxed{\det(AB)=\det(A)\det(B)}
\end{gather*}
$$

Although this proof uses the 3D scalar triple product, the same argument extends to any `N×N` matrix. The only properties used were that the volume function is linear in each argument (multilinear) and flips sign when two arguments swap (alternating), and the determinant has both properties in any dimension.

## 3. Determinant Of An Orthogonal Matrix

For an orthogonal matrix `Q` (i.e., `QᵀQ = I`), `det(Q) = ±1`. Using `det(AB) = det(A) det(B)` and `det(Qᵀ) = det(Q)`:

$$
\begin{gather*}
Q^\top Q=I \\
\Rightarrow\det(Q^\top Q)=\det(I)=1 \\
\Rightarrow\det(Q^\top)\det(Q)=1 \\
\Rightarrow(\det Q)^2=1 \\
\Rightarrow\det Q=\pm1
\end{gather*}
$$

In the signed volume picture, `Q` preserves lengths and angles, so the unit cube stays a unit cube. Only its orientation can flip. In particular, if `Q ∈ SO(n)` (special orthogonal group), then `det Q = 1`, and a reflection has `det Q = −1`.

## 4. Determinant And Eigenvalues

`det(A) = ∏ λ_i`, counting eigenvalues with multiplicity. The proof compares the constant terms of the characteristic polynomial, the same way as [trace equals the sum of eigenvalues](https://ricojia.github.io/2017/02/28/math-trace-frobenius-norm/#trace-equals-the-sum-of-eigenvalues). So `det(A) = 0` exactly when some eigenvalue is zero, i.e. when `A` [squashes some direction flat and can't be inverted](https://ricojia.github.io/2017/01/15/eigen-value-decomp/#zero-eigenvalues-invertibility-and-condition-number).
