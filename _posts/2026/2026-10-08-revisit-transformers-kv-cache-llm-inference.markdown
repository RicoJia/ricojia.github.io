---
layout: post
title: "Deep Learning - Transformer Series 7 - Revisit: KV Cache and LLM Inference"
date: 2026-10-08 13:19
subtitle: Attention As Retrieval, Causal KV Cache, Prefill vs. Decoding, KV Cache Memory, Inference-Time Scaling
comments: true
header-img: "img/post-bg-penguins-2.jpg"
tags:
  - Deep Learning
  - Machine-Learning
---

A second pass over [Series 6](/2026/10/07/kv-cache/), this time with small numbers worked by hand, and with the questions that came up afterwards: why the cache stays valid, why prefill is fast and decoding is slow, and why long contexts and long answers are expensive.

---

## 1. Attention Is A Learned Information Retrieval Mechanism

Queries match relevant keys, and values carry the information. It's similar to looking things up in a technical dictionary:

- **Query:** What information am I looking for?
- **Key:** A searchable description of the information I can provide.
- **Value:** The actual information I can provide.
- **Attention score:** How relevant is this piece of information to me?
- **Attention output:** The relevant information, aggregated, given what I'm looking for and everything available to me.

Given input embeddings `X`, we have three independently learned projection matrices:

$$
\begin{gather*}
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
\end{gather*}
$$

The attention operation is:

$$
\begin{gather*}
\boxed{\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V}
\end{gather*}
$$

where `M` is the attention mask.

---

## 2. Causal Self-Attention, Worked By Hand

In a causal transformer, each token can attend to itself and all previous tokens:

| Query ↓ / Key → | I   | love | robots |
| --------------- | --- | ---- | ------ |
| I               | ✅  | ❌   | ❌     |
| love            | ✅  | ✅   | ❌     |
| robots          | ✅  | ✅   | ✅     |

### Step 1 - Calculate Q, K and V

Suppose we have one attention head with `d_k = d_v = 2`, and the input is "I love":

| Token | Query `q` | Key `k` | Value `v` |
| ----- | --------- | ------- | --------- |
| I     | [1, 0]    | [1, 0]  | [2, 0]    |
| love  | [1, 1]    | [0, 1]  | [0, 4]    |

### Step 2 - Calculate attention for the last token

For `love`:

$$
\begin{gather*}
q_{\text{love}}K^T=[1,1]\begin{bmatrix}1&0\\0&1\end{bmatrix}=[1,1]
\end{gather*}
$$

Apply the scaled softmax. Both scores are equal, so the weights are equal:

$$
\begin{gather*}
a=\operatorname{softmax}\left(\frac{[1,1]}{\sqrt{2}}\right)=[0.5,0.5]
\end{gather*}
$$

Weighted sum of the values:

$$
\begin{gather*}
aV=0.5[2,0]+0.5[0,4]=[1,2]
\end{gather*}
$$

After the remaining transformer operations and the output projection, suppose we predict `robots`.

### Step 3 - Process the newly generated token

The sequence is now "I love robots":

| Token      | Query      | Key        | Value      |
| ---------- | ---------- | ---------- | ---------- |
| I          | [1, 0]     | [1, 0]     | [2, 0]     |
| love       | [1, 1]     | [0, 1]     | [0, 4]     |
| **robots** | **[2, 0]** | **[1, 1]** | **[6, 2]** |

Attention for `robots`:

$$
\begin{gather*}
q_{\text{robots}}K^T=[2,0]\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix}=[2,0,2]
\\[6pt]
a=\operatorname{softmax}\left(\frac{[2,0,2]}{\sqrt{2}}\right)\approx[0.446,0.108,0.446]
\\[6pt]
aV\approx0.446[2,0]+0.108[0,4]+0.446[6,2]\approx[3.57,1.32]
\end{gather*}
$$

Now we can predict the next token, say `very`, and repeat. This is **autoregressive decoding**: each newly generated output becomes the newest input.

---

## 3. That's The Point Of The KV Cache!

When processing `robots`, we reused the K and V of `I` and `love`, and never used their queries again. So why recalculate them?

| Token  | Query          | Key            | Value          |
| ------ | -------------- | -------------- | -------------- |
| I      | Discarded      | Cached         | Cached         |
| love   | Discarded      | Cached         | Cached         |
| robots | Newly computed | Newly computed | Newly computed |

Simply append the newly computed K and V to the cache:

$$
\begin{gather*}
K=\begin{bmatrix}1&0\\0&1\\\color{green}{1}&\color{green}{1}\end{bmatrix}
\qquad
V=\begin{bmatrix}2&0\\0&4\\\color{green}{6}&\color{green}{2}\end{bmatrix}
\end{gather*}
$$

More generally, at timestep `t` and `t+1`:

$$
\begin{gather*}
o_t=\operatorname{softmax}\left(\frac{q_tK_{1:t}^T}{\sqrt{d_k}}\right)V_{1:t}
\\[6pt]
o_{t+1}=\operatorname{softmax}\left(\frac{q_{t+1}K_{1:t+1}^T}{\sqrt{d_k}}\right)V_{1:t+1}
\end{gather*}
$$

`q_t` never appears in the second calculation.

**Every decoding step, we compute one new query, append one new key and value per head, and attend over the KV cache.** Each transformer layer keeps its own KV cache.

### Why is the cache still valid?

Because of causal attention, earlier tokens can't attend to newly appended tokens. Therefore, layer by layer:

1. Earlier tokens' layer 1 outputs don't change.
2. So their layer 2 inputs don't change.
3. So their layer 2 K and V don't change.
4. The same holds for every later layer.

### What about bidirectional self-attention?

Take "I went to the bank", then append "to withdraw money". The meaning of `bank` becomes clearer with the later context. In a bidirectional transformer like a BERT encoder, `bank` can attend to `withdraw money`:

1. Layer 1 outputs of earlier tokens may change: their queries can now attend to extra keys and values, which changes their softmax weights and weighted sums.
2. Layer 2 keys and values may then change, because they're computed from layer 1 outputs:

$$
\begin{gather*}
k_i^{(2)}=h_i^{(1)}W_K^{(2)},\qquad v_i^{(2)}=h_i^{(1)}W_V^{(2)}
\end{gather*}
$$

Therefore, cached keys and values in deeper layers may become invalid, and the cache doesn't work.

---

## 4. Prefill vs. Decoding

LLM inference generally has two phases:

|                                    | Prefill       | Decoding              |
| ---------------------------------- | ------------- | --------------------- |
| Input                              | Entire prompt | Newly generated token |
| Q, K, V computation                | All positions | New position only     |
| KV cache                           | Initialize    | Append                |
| Parallelism across token positions | High          | Sequential            |
| Typical bottleneck                 | Computation   | Memory bandwidth      |

### Why can prefill be parallelized?

Suppose the whole prompt is "I love robots". All input tokens are already known, so we calculate their projections at once:

$$
\begin{gather*}
Q=\begin{bmatrix}q_1\\q_2\\q_3\end{bmatrix}
\qquad
K=\begin{bmatrix}k_1\\k_2\\k_3\end{bmatrix}
\qquad
V=\begin{bmatrix}v_1\\v_2\\v_3\end{bmatrix}
\\[6pt]
QK^T=\begin{bmatrix}q_1k_1^T&q_1k_2^T&q_1k_3^T\\q_2k_1^T&q_2k_2^T&q_2k_3^T\\q_3k_1^T&q_3k_2^T&q_3k_3^T\end{bmatrix}
\end{gather*}
$$

Apply the scaling and the causal mask, where `s_ij` is `q_i k_j^T / sqrt(d_k)`:

$$
\begin{gather*}
\frac{QK^T}{\sqrt{d_k}}+M=\begin{bmatrix}s_{11}&-\infty&-\infty\\s_{21}&s_{22}&-\infty\\s_{31}&s_{32}&s_{33}\end{bmatrix}
\end{gather*}
$$

Every row can be computed in parallel. Within a layer, the output for token 3 depends on the **inputs** of tokens 1, 2 and 3. It doesn't wait for that same layer's **outputs** for tokens 1 and 2. So the whole prefill parallelizes: attention, feed-forward networks and the other layer operations.

### Why is decoding sequential?

The next input token doesn't exist yet:

> I love robots → predict `very` → predict `much`

We need to generate `very` before we can embed it and predict `much`.

Each decoding step does little math (one query) but reads the whole KV cache and all the weights. That's why decoding is limited by memory bandwidth, not computation.

### How does this look in code?

```python
def predict(model, prompt, max_tokens):
    tokens = tokenize(prompt)
    cache = None
    generated = []

    for _ in range(max_tokens):
        logits, cache = model(tokens, cache)
        next_token = sample(logits[-1])

        if next_token == EOS:
            break

        generated.append(next_token)
        tokens = [next_token]

    return generated
```

1. **First iteration:** prefill the entire prompt and predict the first output token.
2. **Later iterations:** process only the newly generated token, reusing the KV cache.

---

## 5. Two Mathematical Details About Attention

### 5 - 1 Self-similarity doesn't need to be 1

Even for the same token, the query and key come from independently learned matrices:

$$
\begin{gather*}
q_i=x_iW_Q,\qquad k_i=x_iW_K
\end{gather*}
$$

Also, dot-product attention doesn't normalize the vectors like cosine similarity does. So a token's score with itself can be anything, and isn't necessarily its largest.

You can exclude attention to the current position with a strictly lower triangular mask:

| Query ↓ / Key → | I   | love | robots |
| --------------- | --- | ---- | ------ |
| I               | ❌  | ❌   | ❌     |
| love            | ✅  | ❌   | ❌     |
| robots          | ✅  | ✅   | ❌     |

The model must be trained this way, and the first token needs special handling: it has nothing to attend to, so its softmax would be over all `-inf`.

### 5 - 2 Why divide by the square root of `d_k`?

To keep the variance of the dot product at 1. Assume each element of `q` and `k` is independent, with zero mean and unit variance:

$$
\begin{gather*}
E[q_i]=E[k_i]=0,\qquad \operatorname{Var}(q_i)=\operatorname{Var}(k_i)=1
\end{gather*}
$$

Then each product has variance 1, and the dot product sums `d_k` of them:

$$
\begin{gather*}
\operatorname{Var}(q_ik_i)=E[q_i^2]E[k_i^2]=1
\\[6pt]
\operatorname{Var}(qk^T)=\operatorname{Var}\left(\sum_{i=1}^{d_k}q_ik_i\right)=d_k
\\[6pt]
\operatorname{Var}\left(\frac{qk^T}{\sqrt{d_k}}\right)=\frac{d_k}{d_k}=1
\end{gather*}
$$

This matters because softmax is sensitive to large differences between its inputs:

$$
\begin{gather*}
\operatorname{softmax}([1,2,3])\approx[0.090,0.245,0.665]
\\[6pt]
\operatorname{softmax}([10,20,30])\approx[0,0.000045,0.999955]
\end{gather*}
$$

Large differences saturate the softmax, which gives very small gradients during training.

---

## 6. Why AI Inference Infrastructure Is Expensive

### 6 - 1 KV cache memory

Suppose we have:

- 10,000 tokens (`N`)
- 32 layers (`L`)
- 8 KV heads (`H_kv`)
- 128 dimensions per head (`d_k`)
- FP16, so 2 bytes per number (`B`)

$$
\begin{gather*}
M=2\times N\times L\times H_{kv}\times d_k\times B
\end{gather*}
$$

The leading 2 is because we store both a key and a value. So that's 20,000 keys and values per head per layer, times 128 dimensions, times 2 bytes, times 32 layers × 8 heads:

$$
\begin{gather*}
M=20{,}000\times128\times2\times32\times8=\boxed{1.31\text{ GB}\approx1.22\text{ GiB}}
\end{gather*}
$$

It grows linearly with the context:

| Context length | KV cache per conversation |
| -------------: | ------------------------: |
|          1,000 |                    131 MB |
|         10,000 |                   1.31 GB |
|        100,000 |                   13.1 GB |
|      1,000,000 |                    131 GB |

A 1M-token context would take **131 GB of KV cache alone** for this architecture, assuming full attention and an uncompressed FP16 cache. That's per conversation, on top of the model weights.

### 6 - 2 Inference latency

Which takes longer?

- 50,000 input tokens and 100 output tokens.
- 100 input tokens and 50,000 output tokens.

The second, generally. The first is mostly prefill, which runs in parallel. The second is mostly decoding, one token after another, and each step also reads a growing KV cache.

---

## 7. The Strawberry Problem

Why might an LLM struggle to count the R's in `strawberry`?

1. **The tokenizer hides the letters.** A subword tokenizer might keep `str` as one token, so there's no token that simply means "R" to count.
2. **Even with characters, counting has to be learned.** Character-level tokenization makes each letter visible, but counting reliably is a separate problem.

Here's one way attention could do it. Suppose the model learned a perfect value projection:

$$
\begin{gather*}
v_i=\begin{cases}1&\text{if the character is R}\\0&\text{otherwise}\end{cases}
\\[6pt]
V=[0,0,1,0,0,0,0,1,1,0]^T
\end{gather*}
$$

With uniform attention over the 10 characters:

$$
\begin{gather*}
aV=\frac{1}{10}\sum_i v_i=0.3
\end{gather*}
$$

Because softmax normalizes the attention weights to sum to 1, we get the **proportion of R's**, not the count. If the model also knows the sequence length, a later FFN could learn to approximate:

$$
\begin{gather*}
f(p,n)=p\times n=0.3\times10=3
\end{gather*}
$$

This is one possible learned solution, not necessarily what a real model does. Counting can be learned through pretraining, supervised fine-tuning or reinforcement learning.

---

## 8. Inference-Time Scaling

Two models have identical architectures and trained weights:

- Model A immediately generates an answer.
- Model B generates 1,000 intermediate reasoning tokens before answering.

### How can Model B generate reasoning tokens in the first place?

The inference settings, instructions and token history can differ. The same model can be conditioned to reason step by step before giving its final answer.

### Why might Model B do better?

Every new token needs another forward pass through the whole transformer. Suppose the model has 100 layers:

|                                          | Model A | Model B |
| ---------------------------------------- | ------: | ------: |
| Transformer layers                       |     100 |     100 |
| Intermediate reasoning tokens            |       0 |   1,000 |
| Additional sequential layer evaluations  |       0 | 100,000 |
| Trained weights                          |    Same |    Same |

Each intermediate token gives the model:

- Another forward pass through the entire transformer.
- More working memory, which later tokens can read through the KV cache.
- A chance to do an intermediate calculation and check it.

Raising `max_tokens` alone doesn't guarantee better reasoning. The model must have learned to use the extra computation productively.

**Autoregression gives a fixed-depth neural network a way to do a variable amount of sequential computation, without changing its trained weights.**
