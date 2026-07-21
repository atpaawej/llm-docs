---
title: Speculative Decoding
description: Using a small draft model to accelerate large model inference without quality loss.
---

> *"The slowest part of LLM inference is not the compute — it is waiting for the next token, one at a time."*

Autoregressive decoding is the standard way to generate text from a language model. It is also painfully slow. For every single token, the model must read all $H$ billion parameters from GPU memory, perform a forward pass, and produce exactly one new token. This fundamental one-token-at-a-time constraint is the single largest bottleneck in LLM inference — and **speculative decoding** is one of the most elegant solutions to it.

The core insight is surprising in its simplicity: use a small, fast draft model to propose a batch of $K$ candidate tokens, then have the large target model verify all $K$ tokens in a single forward pass. If the draft model guesses well, you get $K$ tokens for roughly the cost of one. The output distribution is guaranteed to match the target model exactly — zero quality loss.

---

## The Speed Problem

To understand why speculative decoding works, we first need to understand why autoregressive generation is so slow.

### The Memory-Bound Bottleneck

Modern LLMs are overwhelmingly **memory-bandwidth-bound** during decoding. Consider a 70B-parameter model loaded in FP16. Its parameters occupy roughly $70 \times 2 = 140$ GB of GPU memory. An NVIDIA H100 SXM delivers approximately 3.35 TB/s of memory bandwidth. To read every parameter once — as a forward pass requires — takes at least:

$$
\frac{140 \text{ GB}}{3.35 \text{ TB/s}} \approx 42 \text{ ms}
$$

That is about 24 tokens per second for a single sequence. Even with FlashAttention, GPU kernel fusion, and aggressive operator optimization, the wall time per token is fundamentally bounded by how fast we can move 140 GB of data into the compute units. The actual computation — the matrix multiplications — finishes long before the data arrives. The GPU is **compute-starved only during training**; during decoding, it is **bandwidth-starved**.

| Metric | Value |
|:---|:---|
| Parameters (FP16) | 140 GB |
| H100 memory bandwidth | 3.35 TB/s |
| Minimum time per forward pass | ~42 ms |
| Max tokens/s (single sequence) | ~24 |
| With batch size 32 | ~48 tokens/s per sequence |

Batching helps amortize the cost: with a batch size of $B$, the same 140 GB read serves $B$ sequences at once, so throughput per sequence improves. But latency — the time from submitting a prompt to receiving the first token — remains bottlenecked by that same memory read. And at sufficiently large batch sizes, compute eventually becomes the bottleneck again, creating a complex Pareto frontier that inference engines constantly navigate.

The key observation for speculative decoding is this: **reading a smaller model's parameters from memory is proportionally faster**. A 1B-parameter model has 2 GB of FP16 weights, and the same H100 can read them in about $2 / 3350 \approx 0.6$ ms — roughly 70× faster than the 70B model. That imbalance is what speculative decoding exploits.

---

## The Speculative Decoding Idea

The fundamental insight is that not every token requires the full reasoning capacity of a 70B model. Many tokens are predictable — articles, prepositions, common bigrams, syntactic glue. A small model can guess these cheaply, and the large model only needs to confirm or reject the guesses.

### The Algorithm

Let $\mathcal{M}_{\text{draft}}$ be a small, fast model and $\mathcal{M}_{\text{target}}$ the large model we actually want to sample from. The algorithm proceeds as follows:

1. **Draft**: Use $\mathcal{M}_{\text{draft}}$ to generate $K$ candidate tokens autoregressively: $x_1, x_2, \dots, x_K$, each conditioned on the prompt and all previous draft tokens. This costs $K$ fast forward passes.

2. **Verify**: Feed the entire sequence of $K$ draft tokens — appended to the original prompt — into $\mathcal{M}_{\text{target}}$ as a single forward pass. In one shot, obtain the target model's probability distributions $P_{\text{target}}( \cdot \mid \text{prompt} \oplus x_{1:i-1})$ for each position $i = 1 \dots K$.

3. **Accept or Reject**: Compare $P_{\text{target}}$ with $P_{\text{draft}}$ at each position $i$. Accept the draft token $x_i$ with some probability (described below). At the first rejection, stop and resample from a corrected distribution.

4. **Repeat**: Append all accepted tokens to the output, and restart the drafting process from the new position.

The critical guarantee: **the final output distribution is exactly the same as if $\mathcal{M}_{\text{target}}$ had generated every token autoregressively.** There is no approximation, no distillation loss, no quality degradation.

### Why This Is Not Approximate

At first glance, speculative decoding sounds like a heuristic or a distillation technique. It is neither. The rejection sampling step enforces an **exact match** to the target distribution. If a token is too unlikely under the target model (relative to the draft model), it is rejected and resampled from the correct distribution. This means the method is **lossless** — the user cannot distinguish speculative-decoded output from standard autoregressive output, even on statistical tests.

---

## Rejection Sampling

The rejection sampling mechanism is the heart of speculative decoding. It is both the reason the method is losslessly correct and the primary place where efficiency can be lost if the draft model is poorly calibrated.

### The Acceptance Rule

Let $P_{\text{target}}(x \mid \text{prefix})$ and $P_{\text{draft}}(x \mid \text{prefix})$ denote the probability assigned to token $x$ by each model, given the same prefix. For each draft token $x_i$, we compute:

$$
r = \min\left(1, \frac{P_{\text{target}}(x_i \mid \text{prefix})}{P_{\text{draft}}(x_i \mid \text{prefix})}\right)
$$

And accept $x_i$ with probability $r$. If accepted, we move to the next position $i+1$. If rejected at position $i$, we return all previously accepted tokens $x_1 \dots x_{i-1}$, then sample a new token $x_i'$ from the **corrected distribution**:

$$
P_{\text{corrected}}(x) \propto \max\left(0, P_{\text{target}}(x \mid \text{prefix}) - P_{\text{draft}}(x \mid \text{prefix})\right)
$$

This corrected distribution is the residual probability mass that the draft model overestimated relative to the target model. By resampling from it, we ensure that every token in the final output — whether accepted or resampled — follows the exact target distribution.

### Why It Is Correct

The proof follows from standard rejection sampling theory. The acceptance probability $r$ ensures that the overall probability of outputting any sequence under the speculative procedure equals the probability under the target model's autoregressive procedure. Intuitively:

- When $P_{\text{draft}}(x_i) \leq P_{\text{target}}(x_i)$, the draft token is **always** accepted — the draft model was not overly confident.
- When $P_{\text{draft}}(x_i) > P_{\text{target}}(x_i)$, the draft token is accepted with probability proportional to how much the target model agrees. The "excess" probability mass is redistributed via the corrected distribution.

This guarantees that the marginal distribution of each generated token — conditioned on any prefix — is exactly $P_{\text{target}}$. There is no approximation error, no drift, and no systematic bias.

### The Acceptance Rate $\alpha$

The average acceptance probability $\alpha = \mathbb{E}[r]$ measures how well the draft model aligns with the target at the token level. When $\alpha = 1$, every draft token is accepted — the draft model perfectly predicts the target. When $\alpha = 0$, no draft tokens are accepted and speculative decoding degenerates to standard autoregressive generation (plus wasted draft computation).

| Acceptance Rate | Effective Speedup ($K=5$) |
|:---|:---|
| 0.3 | 1.2× |
| 0.5 | 1.8× |
| 0.7 | 2.5× |
| 0.8 | 3.0× |
| 0.9 | 3.7× |
| 0.95 | 4.2× |

In practice, well-matched draft models achieve $\alpha$ between 0.7 and 0.9, yielding consistent 2–3× speedups.

---

## Why It Works: A Speedup Analysis

The speedup of speculative decoding depends on three variables: the draft length $K$, the acceptance rate $\alpha$, and the relative cost of running the draft model.

### Expected Tokens Per Verification

With draft length $K$, the expected number of accepted tokens per verification step is:

$$
\mathbb{E}[\text{accepted}] = \frac{1 - \alpha^{K}}{1 - \alpha}
$$

When $\alpha$ is close to 1, this approaches $K$ — nearly all draft tokens are accepted. When $\alpha$ is low, the expected count drops sharply.

### Total Cost Per Step

Each step consists of:

- **Draft phase**: $K$ forward passes of $\mathcal{M}_{\text{draft}}$, costing $K \cdot t_{\text{draft}}$
- **Verification phase**: one forward pass of $\mathcal{M}_{\text{target}}$, costing $t_{\text{target}}$
- **Overhead**: token sampling, resampling, and scheduling (negligible)

The speedup ratio is:

$$
\text{Speedup} = \frac{\text{tokens per unit time with speculation}}{\text{tokens per unit time without}} = \frac{\frac{1 - \alpha^{K}}{1 - \alpha}}{K \cdot \frac{t_{\text{draft}}}{t_{\text{target}}} + 1}
$$

### A Concrete Example

Suppose $\mathcal{M}_{\text{draft}}$ is a 1B-parameter model taking $t_{\text{draft}} = 0.6$ ms per forward pass, and $\mathcal{M}_{\text{target}}$ is a 70B model taking $t_{\text{target}} = 42$ ms. Then $t_{\text{draft}} / t_{\text{target}} \approx 0.014$ — the draft model is about 70× faster.

With $K = 5$ and $\alpha = 0.8$:

$$
\text{Speedup} = \frac{\frac{1 - 0.8^{5}}{1 - 0.8}}{5 \cdot 0.014 + 1} = \frac{2.5}{1.07} \approx 2.3\times
$$

The speedup is substantial but less than the naive $\alpha K = 4\times$ because the draft phase itself consumes time. As the draft model becomes faster relative to the target (i.e., $t_{\text{draft}} / t_{\text{target}} \to 0$), the speedup approaches the ideal acceptance-limited bound.

### Optimal Draft Length $K$

There is a trade-off in choosing $K$:

- Too small: you underutilize the target model's verification capacity — each forward pass verifies too few tokens.
- Too large: the draft model begins to hallucinate unlikely continuations, lowering $\alpha$ at later positions. Furthermore, the probability of accepting all $K$ tokens decays as $\alpha^{K}$.

The optimal $K$ typically falls in the range 3–8, depending on the draft-target pair. In practice, many implementations set $K = 5$ as a robust default and tune from there.

---

## Practical Considerations

### Draft Model Size and Speed

The draft model should be **10–50× faster** than the target model. This typically means a parameter count of roughly **1–7B** against a **70B+ target**. A model smaller than 1B may be fast enough but too inaccurate to achieve a useful acceptance rate. A model larger than 7B may have good acceptance but insufficient speed advantage to amortize its own cost.

| Target Model | Good Draft Candidates | Size Ratio |
|:---|:---|:---|
| Llama 3 70B | Llama 3.2 1B, 3B | 23–70× |
| GPT-4 class (est. 1.8T MoE) | GPT-4o-mini or similar | ~100× |
| DeepSeek V3 (671B MoE) | DeepSeek-Coder 1.3B | ~500× |

### Acceptance Rate Depends on Task

Not all tokens are equally easy to predict. The acceptance rate $\alpha$ varies with:

- **Domain**: Code completion tends to have higher $\alpha$ than creative writing because code is more structured and predictable.
- **Temperature**: Higher sampling temperatures flatten the probability distribution, making it harder for the draft model to guess the target model's next token.
- **Position**: Early tokens in a draft window are easier to predict than later ones, since errors compound.

A well-chosen draft model yields $\alpha \geq 0.7$ on most domains and $\alpha \geq 0.8$ on structured generation (code, math, JSON).

### Fine-Tuning the Draft Model

The highest acceptance rates come from **fine-tuning the draft model on the target model's outputs**. This is the approach taken by:

- **Medusa**: Add multiple "heads" to the target model itself that predict $K$ future tokens in parallel, effectively making the target its own draft model.
- **Eagle**: Use a lightweight autoregressive head trained on the target model's hidden states to predict future tokens.
- **Self-speculation**: Use early layers of the target model as the draft model — the first few layers of a 70B model are far cheaper than the full model and often predict tokens reasonably well.

Without fine-tuning, an off-the-shelf small model can still serve as a draft, but $\alpha$ may be 0.4–0.6 rather than 0.7–0.9.

### Blockwise Parallel Decoding

An extension of speculative decoding, **blockwise parallel decoding** generates and verifies multiple draft sequences simultaneously. Instead of one draft trajectory of length $K$, the draft model produces a tree of candidates — different tokens at each position — and the target model scores the entire tree in a single pass. This increases the chance that at least one sequence aligns well with the target, raising effective acceptance rates at the cost of more complex verification logic.

---

## Draft Model Selection

### Off-the-Shelf Small Models

The simplest approach: take any small language model and use it as a draft for a larger model in the same family. For example, Llama 3.2 1B serves as a natural draft for Llama 3 70B because they share a tokenizer, similar training data, and similar behavior on common tokens. No additional training is needed.

**Advantages**: Zero training cost, easy to swap, works immediately.
**Disadvantages**: The draft model was not optimized for this role; acceptance rates may be moderate.

### Self-Speculation

Self-speculation uses a **subnetwork of the target model** as the draft model. The most common variant takes the first $L$ layers of the target model — say, the first 4 layers of a 70B model with 80 total layers — and uses them to generate draft tokens. These layers are cheap (4/80 = 5% of parameters) and their hidden representations align well with the full model's distribution.

**Advantages**: No extra model to load, perfect tokenizer alignment, natural calibration.
**Disadvantages**: The subnetwork may not be a good generative model on its own; first layers encode syntax but lack high-level reasoning.

### Multi-Draft Speculation

Why run one draft model when you can run several? Multi-draft speculation dispatches multiple draft models (each producing a candidate sequence) in parallel, then the target model scores all candidates in one batched forward pass. This increases the probability that at least one draft sequence is acceptable at every position.

**Advantages**: Higher effective acceptance rate, robustness across domains.
**Disadvantages**: Increased engineering complexity, draft-phase cost scales with the number of draft models.

---

## Sampling Constraints

### Greedy Decoding

Speculative decoding is simplest and most effective with greedy (deterministic) decoding, where both models always output the token with the highest probability. The acceptance rule simplifies: accept $x_i$ if:

$$
\arg\max P_{\text{target}}(x) = \arg\max P_{\text{draft}}(x) = x_i
$$

With greedy decoding and a good draft model, acceptance rates can reach 0.9 or higher because the most-likely token under both models often coincides.

### Temperature Sampling

With temperature $\tau > 0$, the probability distribution is softened:

$$
P_{\tau}(x) \propto P(x)^{1/\tau}
$$

This increases entropy, widening the gap between draft and target distributions. The acceptance probability decreases because the draft model's confident guesses are less likely to be confirmed by the softened target distribution.

**The temperature scaling trick**: When computing the acceptance probability, divide the logits by the sampling temperature before comparing:

$$
r = \min\left(1, \frac{P_{\text{target}}(x_i)^{1/\tau}}{P_{\text{draft}}(x_i)^{1/\tau}}\right)
$$

This ensures that the acceptance rule operates on the temperature-adjusted distributions that actually govern generation, keeping $\alpha$ stable across temperature values.

### Top-$k$ and Top-$p$ Sampling

With top-$k$ or top-$p$ (nucleus) sampling, the effective distribution is truncated to a subset of tokens. The acceptance rule must account for this: only tokens surviving the truncation are valid candidates. The corrected distribution is computed over the truncated support. In practice, this reduces $\alpha$ relative to greedy decoding but preserves the exact-match guarantee.

---

## Real-World Impact

Speculative decoding moved from a research curiosity to a production necessity in roughly two years. Every major LLM inference engine — vLLM, TensorRT-LLM, llama.cpp, TGI — now supports it.

### DeepSeek: Multi-Token Prediction

DeepSeek's training objective includes **multi-token prediction** (MTP): the model is trained to predict not just the next token, but the next *two* tokens simultaneously. At inference time, this naturally enables a form of self-speculation where the model's own MTP heads propose the second token while the main body verifies it. DeepSeek reports that MTP contributes significantly to their inference throughput advantage.

### Medusa: Parallel Speculation Heads

Medusa (2023) introduced a clean approach: add $K$ lightweight prediction heads on top of the target model's last hidden state, each trained to predict the token at offset $i$ (one head per future position). The target model computes its last hidden state once; the Medusa heads propose $K$ candidate tokens; a tree attention mechanism scores all paths in one forward pass. This eliminates the need for a separate draft model entirely.

### Apple: On-Device Speculation

Apple uses speculative decoding extensively for on-device LLMs (Apple Intelligence, on-device Siri). The draft model is a tiny 200M–600M parameter model that runs entirely on the Neural Engine, while the target model (3B–7B) runs on a combination of Neural Engine and GPU. By speculating 3–5 tokens, Apple achieves 2–2.5× speedup on iPhone and iPad, making generative features feel responsive without a server round-trip.

### Typical Speedups in Practice

| Configuration | Speedup | Notes |
|:---|:---|:---|
| 1B draft → 70B target, $\alpha=0.8$, $K=5$ | 2.5–3.0× | Common open-weight setup |
| Medusa heads on 7B target, $K=4$ | 2.0–2.5× | No separate draft model |
| Eagle on Llama 2 13B, $K=5$ | 2.8× | Fine-tuned draft head |
| Apple on-device, 600M → 3B, $K=4$ | 2.2× | Hardware-optimized |
| Self-speculation (early layers), 70B, $K=3$ | 1.5–2.0× | No additional parameters |

### When Not to Use Speculative Decoding

Speculative decoding is not a universal win:

- **Shared-prompt batching**: When many queries share the same prefix (common in chat applications), the target model's KV cache reuse already provides a large speedup, reducing the relative benefit of speculation.
- **Very short generations**: For outputs of 1–2 tokens, the overhead of running the draft model exceeds the benefit.
- **Already compute-bound**: When batch sizes are very large and the GPU is compute-bound rather than bandwidth-bound, the draft model adds latency without improving throughput.
- **Poor draft-model alignment**: If no suitable draft model exists for a given target, the acceptance rate may be so low that speculation slows generation rather than speeding it up.

---

## Summary

Speculative decoding is one of the most practical techniques in the LLM inference toolbox. It exploits a simple asymmetry — small models are much faster than large models per token — to generate $K$ tokens at the cost of approximately one target-model forward pass. The rejection sampling step guarantees that the output distribution is **exactly** the target model's distribution, making this a lossless acceleration technique.

The key takeaways:

- **Draft model selection** is the most important design decision: 1–7B parameters, 10–50× faster than the target.
- **Acceptance rate** $\alpha$ determines speedup; values above 0.7 produce meaningful acceleration.
- **Fine-tuning** the draft model on the target's outputs (Medusa, Eagle) significantly improves $\alpha$.
- **Optimal draft length** $K$ is typically 3–8; beyond 10, the marginal benefit diminishes.
- **Real-world speedups** of 2–3× are consistently achievable without any quality loss.

As LLMs continue to grow in size, speculative decoding — and its descendants like multi-token prediction — will become increasingly important. When a single forward pass of the target model costs hundreds of milliseconds, saving even a few tokens per verification step translates directly into a dramatically better user experience.
