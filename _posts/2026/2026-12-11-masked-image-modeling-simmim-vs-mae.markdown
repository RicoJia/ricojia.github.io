---
layout: post
title: "[ML] Masked Image Modeling: SimMIM vs MAE"
date: 2026-12-11 14:19
subtitle: Self-Supervised Pretraining, Mask Tokens, Visible-Only Encoder, Self-Attention Cost
comments: true
header-img: "img/post-bg-birds-1.jpg"
tags:
  - Machine-Learning
---

## Introduction

SimMIM and MAE are both masked image modeling methods: self-supervised pretraining where the network hides parts of an image and learns by reconstructing them. No labels are needed, and the pretrained encoder is then fine-tuned for classification, detection or segmentation.

Both came out in November 2021:

- [SimMIM](https://arxiv.org/abs/2111.09886): Microsoft Research Asia (MSRA).
- [MAE](https://arxiv.org/abs/2111.06377) (Masked Autoencoders): Meta (Facebook) AI Research (FAIR).

The main difference is **where the masking happens and how much computation is spent on masked patches**.

## 1. Common Setup

Suppose you start with an image:

$$
\begin{gather*}
x \in \mathbb{R}^{H \times W \times 3}
\end{gather*}
$$

Split it into patches, for example `16 × 16` pixels each (as in [ViT](/2026/03/08/ViT/)):

```
image
↓
+----+----+----+----+
| p1 | p2 | p3 | p4 |
+----+----+----+----+
| p5 | p6 | p7 | p8 |
+----+----+----+----+
| p9 |p10 |p11 |p12 |
+----+----+----+----+
```

Randomly mask many of them:

```
+----+----+----+----+
| p1 | XX | XX | p4 |
+----+----+----+----+
| XX | p6 | XX | XX |
+----+----+----+----+
| p9 | XX | XX |p12 |
+----+----+----+----+
```

The network has to infer the missing image content. Neighboring patches are very similar, so the mask ratio has to be high (60–75%); otherwise the task is solved by copying neighbors, and the network learns little.

## 2. SimMIM

SimMIM stands for **Simple Framework for Masked Image Modeling**. Its philosophy is essentially:

> Don't overcomplicate masked-image prediction. Replace masked patches with a learned mask token, run everything through the encoder, then directly predict pixels.

The important thing is: **the encoder still processes every patch location**, including masked ones.

Conceptually:

```
image patches
      ↓
mask some patches
      ↓
visible patch embedding OR MASK TOKEN
      ↓
┌─────────────────────┐
│ Vision Transformer  │
│      Encoder        │
└─────────────────────┘
      ↓
small prediction head
      ↓
reconstruct pixels
```

For a masked location:

```
original patch
[ RGB pixels ]
      ↓ hide it
[MASK TOKEN]
      ↓
Transformer
      ↓
Linear layer
      ↓
predicted RGB pixels
```

In pseudocode:

```python
def simmim(image):
    # 1. Split image into patches: [p1, p2, p3, ..., pN]
    patches = patchify(image)

    # 2. Randomly choose masked locations
    mask = random_mask(num_patches=len(patches), mask_ratio=0.6)

    # 3. Convert patches into token embeddings
    tokens = patch_embed(patches)

    # 4. Replace masked patch embeddings with the learned MASK token
    for i in range(len(tokens)):
        if mask[i]:
            tokens[i] = mask_token

    # 5. Encoder processes ALL positions
    features = transformer_encoder(tokens)

    # 6. Predict original pixels
    predicted_patches = linear_head(features)

    # 7. Reconstruction loss only on masked patches
    loss = 0
    for i in range(len(patches)):
        if mask[i]:
            loss += L1(predicted_patches[i], patches[i])
    return loss
```

- The loss is only on masked patches, because predicting visible pixels is just copying.
- The paper's default masks 60% of the image, in 32 × 32 blocks rather than single 16 × 16 patches. Bigger blocks make it harder to fill a hole from its immediate neighbors.

**The decoder part is lightweight. In fact, calling it a "decoder" almost makes it sound more complicated than it is.** The SimMIM paper found that the prediction head can be as simple as a **linear layer**, with no loss in representation-learning performance compared with heavier heads.

The encoder doesn't need to be a plain ViT. Because every position stays in the input grid, any backbone that expects a full image grid works. The paper uses both ViT and Swin (a hierarchical transformer). A CNN should work the same way, but the paper doesn't test one.

## 3. MAE

Its key idea is:

> If a patch is masked, don't even send it through the expensive encoder.

Suppose you mask 75% of the image (MAE's default):

```
100 patches total

75 masked
25 visible
```

MAE sends only the 25 visible tokens through the large ViT encoder. Only afterward are mask tokens added back.

Conceptually:

```
image patches
     ↓
mask 75%
     ↓
ONLY visible patches
     ↓
┌──────────────────────┐
│   Large ViT Encoder  │
│  only visible tokens │
└──────────────────────┘
     ↓
encoded visible patches
     ↓
insert MASK tokens back
     ↓
[visible, MASK, MASK, visible, MASK...]
     ↓
┌──────────────────────┐
│ Small MAE Decoder    │
└──────────────────────┘
     ↓
reconstruct pixels
```

This makes MAE computationally efficient during pretraining.

```python
def mae(image):
    # 1. Split image into patches
    patches = patchify(image)

    # 2. Random mask
    mask = random_mask(num_patches=len(patches), mask_ratio=0.75)

    # 3. Keep ONLY visible patches
    visible_patches = []
    visible_indices = []
    for i in range(len(patches)):
        if not mask[i]:
            visible_patches.append(patches[i])
            visible_indices.append(i)

    # 4. Embed visible patches (with their positional embeddings)
    visible_tokens = patch_embed(visible_patches)

    # 5. LARGE encoder only sees visible patches
    encoded_visible = transformer_encoder(visible_tokens)

    # 6. Restore the original sequence; the decoder adds positional
    #    embeddings again, so each MASK token knows where it is
    decoder_tokens = []
    for i in range(len(patches)):
        if mask[i]:
            decoder_tokens.append(mask_token)
        else:
            decoder_tokens.append(encoded_visible[visible_indices.index(i)])

    # 7. SMALL decoder sees the complete sequence
    decoded = transformer_decoder(decoder_tokens)

    # 8. Predict pixels
    predicted_patches = linear_head(decoded)

    # 9. Loss only on masked patches
    loss = 0
    for i in range(len(patches)):
        if mask[i]:
            loss += MSE(predicted_patches[i], patches[i])
    return loss
```

- The MSE target works better when each patch's pixels are normalized by that patch's own mean and std, according to the paper.

### MAE's Decoder Is Lightweight Too, but It's a Real Transformer

This distinction is worth remembering:

- SimMIM: a linear layer on the encoder's output.
- MAE: a small stack of transformer blocks (the default is 8 blocks, 512 wide), because the mask tokens never went through the encoder. Something has to let them attend to the visible tokens before predicting pixels.

The MAE decoder exists only for pretraining:

```
            DELETE THIS
                ↓
Encoder → MAE Decoder → pixels
  ↑
  keep
```

After pretraining, you keep the encoder and use it for classification, detection, segmentation, etc.

Does the ViT have to be large? No: the paper reports results for ViT-B, ViT-L and ViT-H. The gains over training from scratch grow with model size, because large ViTs overfit without pretraining.

## 4. Why Is MAE Much Cheaper?

Suppose your image becomes `N` patches:

```
p1 p2 p3 p4 ... pN
```

Self-attention computes three matrices from the token matrix `X` (`N × d`):

$$
\begin{gather*}
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
\end{gather*}
$$

The important operation is:

$$
\begin{gather*}
Q \in \mathbb{R}^{N \times d}, \quad K^T \in \mathbb{R}^{d \times N} \quad \Rightarrow \quad QK^T \in \mathbb{R}^{N \times N}
\end{gather*}
$$

That's `O(N² d)` operations, and multiplying the attention matrix by `V` costs the same again. So self-attention scales approximately as `O(N²)` in the number of tokens.

A 224 × 224 image with 16 × 16 patches has 196 patches. With a 75% mask:

$$
\begin{gather*}
N_{visible} = 0.25 \times 196 = 49
\end{gather*}
$$

- SimMIM's encoder attention operates on `196² = 38,416` pairwise token interactions.
- MAE's encoder attention operates on `49² = 2,401`.

So purely for the attention part, that's `38,416 / 2,401 ≈ 16×` fewer pairwise interactions.

It is not 16× faster overall:

- The `Q`, `K`, `V` projections and the MLP layers cost `O(N d²)`, which is linear in `N`. At ViT scale (`d = 768` to 1280, `N = 196`), `d > N`, so these dominate. They only get 4× cheaper.
- The decoder still sees all 196 tokens, though it is small.

The MAE paper reports about 3× or more faster pretraining. That's still why MAE can afford very high masking ratios.

## 5. SimMIM or MAE?

- So is MAE just faster than SimMIM, while SimMIM learns better?
    - No. SimMIM is simpler and works well with CNNs or hierarchical transformers (e.g. Swin). MAE is faster.
- Why can't MAE just use Swin?
    - Swin computes attention in local windows on a full grid and merges neighboring patches between stages. If 75% of the patches are missing, the windows and merges don't line up anymore. SimMIM keeps the full grid, so Swin works unchanged.
- So MAE requires an encoder that can operate on a variable set of visible tokens?
    - Yes. A plain ViT takes any number of tokens, each carrying its own position. So you could vary the visible fraction from 25% to 50%, etc., without changing the model.
    - A CNN expects a full `H × W × C` grid, whereas the token count in MAE doesn't matter.
