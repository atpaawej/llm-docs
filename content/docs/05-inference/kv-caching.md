---
title: KV Caching
description: How modern LLMs reuse computed key-value pairs for efficient autoregressive generation.
---

> *"The most expensive token in an LLM is the first one — the rest are practically free."* — Common wisdom among inference engineers

Every time you send a message to an LLM and watch it stream back a reply token by token, the model is executing a pattern called **autoregressive generation**. It produces one token at a time, and at each step the input grows by exactly one token. This deceptively simple loop is the source of both the magic and the cost of modern inference.

If implemented naively, autoregressive generation would be catastrophically expensive — $O(n^2)$ in total compute for an $n$-token output. For a 4,096-token generation, that's roughly 16 million token-pair computations per layer. For a 128K-token context, it would be 16 *billion*. No production system can afford that kind of waste.

**KV caching** is the algorithmic trick that eliminates almost all of this redundancy. It is the single most important optimization in LLM inference, and understanding it is essential to understanding how modern serving infrastructure works.

This chapter explains what KV caching is, why it works, how big it gets, and what the industry is doing to manage its explosive memory requirements.

---

## Autoregressive Generation

LLMs generate text by repeatedly predicting the next token. At step $t$, the model has already produced $t-1$ tokens, and it needs to compute the probability distribution for the $t$-th token:

$$
P(x_t \mid x_1, x_2, \ldots, x_{t-1}) = \text{softmax}(W_{\text{lm}} \cdot h_t^{(L)})
$$

where $h_t^{(L)}$ is the hidden state at the last layer for position $t$, computed by a forward pass through all $L$ layers of the transformer.

The naive approach — what we call **no caching** — processes the *entire* sequence $[x_1, \ldots, x_{t-1}]$ at every step:

```
Step 1: input = [token_1]              → compute forward pass → output token_2
Step 2: input = [token_1, token_2]     → compute forward pass → output token_3
Step 3: input = [token_1, token_2, token_3] → compute forward pass → output token_4
...
```

At step $t$, the model recomputes every hidden state for every token from scratch. The first step costs $O(1)$, the second costs $O(2)$, the $t$-th step costs $O(t)$. The total cost to generate $n$ tokens is:

$$
\sum_{t=1}^{n} O(t) = O\left(\frac{n(n+1)}{2}\right) = O(n^2)
$$

For a 1,000-token response, that means roughly 500,000 token-position computations instead of 1,000. Over 99.8% of the work is redundant.

Why would anyone do this? They wouldn't — but the insight was not obvious until people thought carefully about what self-attention actually computes at each step.

## The KV Cache Insight

The key observation is that **self-attention is additive over the sequence dimension**. At each layer, for each head, the attention output for position $i$ is a weighted sum of the value vectors at all positions $j \leq i$ (due to the causal mask):

$$
\text{Attn}(Q_i, K_{1:i}, V_{1:i}) = \sum_{j=1}^{i} \alpha_{ij} V_j
$$

where $\alpha_{ij}$ are the attention weights. The key and value vectors at position $j$ — computed as $K_j = W_K h_j$ and $V_j = W_V h_j$ — depend only on the hidden state at position $j$. They do not depend on any *other* position.

When we move from step $t-1$ to step $t$, we add a single new token. The causal mask means that:
- **The keys and values of tokens $1$ through $t-1$ do not change.** They were computed using hidden states that are fixed — the model has no reason to revisit them.
- **Only the new token at position $t$ produces new keys and values.**
- **The attention scores for existing positions are unaffected** because the query at position $t$ does not change the attention weights at earlier positions (causal masking prevents backward attention).

This means the $K$ and $V$ matrices for layers $1, \ldots, L$ can be **cached** — stored in GPU memory and appended to at each step, rather than recomputed.

The first forward pass (processing the prompt) is special. It computes the initial KV cache for all prompt tokens in one shot. Every subsequent forward pass only needs to:

1. **Compute the hidden state for the latest token** — run it through the embedding layer, the transformer layers, and the LM head.
2. **At each attention layer**, compute the new query $q_t = W_Q h_t$, the new key $k_t = W_K h_t$, and the new value $v_t = W_V h_t$.
3. **Append $k_t$ and $v_t$** to the cached $K_{1:t-1}$ and $V_{1:t-1}$ matrices.
4. **Compute attention for position $t$ only**: $\text{softmax}\left(\frac{q_t K_{1:t}^T}{\sqrt{d_k}}\right) V_{1:t}$.

The result is that each decoding step costs $O(1)$ per layer instead of $O(t)$. The total cost to generate $n$ tokens drops from $O(n^2)$ to $O(n)$ — a linear rather than quadratic scaling.

## How It Works in Practice

Let's trace through the concrete operations for a single decoding step in a transformer layer.

### Without KV Cache (naive, do not do this)

Given input $X \in \mathbb{R}^{t \times d}$ (all $t$ tokens):

$$
Q = X W_Q, \quad K = X W_K, \quad V = X W_V
$$

$$
\text{output} = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
$$

This recomputes $K$ and $V$ for all $t$ positions. The $Q K^T$ product is $t \times t$, growing quadratically with each step.

### With KV Cache (production)

Before step $t$, we have cached $K_{1:t-1} \in \mathbb{R}^{(t-1) \times d_k}$ and $V_{1:t-1} \in \mathbb{R}^{(t-1) \times d_v}$.

At step $t$, we process only the single new token $x_t$:

1. Compute its hidden state $h_t$ through the embedding and previous layers.
2. At the attention layer: compute $q_t = h_t W_Q \in \mathbb{R}^{1 \times d_k}$, $k_t = h_t W_K \in \mathbb{R}^{1 \times d_k}$, $v_t = h_t W_V \in \mathbb{R}^{1 \times d_v}$.
3. Update cache: $K_{1:t} = \text{cat}(K_{1:t-1}, k_t)$, $V_{1:t} = \text{cat}(V_{1:t-1}, v_t)$.
4. Compute attention for the single query:

$$
\text{score}_t = \frac{q_t K_{1:t}^T}{\sqrt{d_k}} \in \mathbb{R}^{1 \times t}
$$

$$
\alpha_t = \text{softmax}(\text{score}_t) \in \mathbb{R}^{1 \times t}
$$

$$
\text{output}_t = \alpha_t V_{1:t} \in \mathbb{R}^{1 \times d_v}
$$

The $Q K^T$ operation is now $1 \times t$ instead of $t \times t$ — a savings of a factor of $t$ on this single operation. More importantly, we avoided $t-1$ full transformer forward passes.

### What is actually stored

For each layer $l$ and each attention head $h$, the KV cache stores two tensors:

| Tensor | Shape | Description |
|--------|-------|-------------|
| Keys | $[1, H_k, T, D_h]$ | Head-dim keys for all $T$ tokens |
| Values | $[1, H_k, T, D_h]$ | Same for values |

where $H_k$ is the number of key/value heads (may differ from query heads under GQA/MQA, discussed below), $T$ is the sequence length so far, and $D_h$ is the dimension per head.

In a typical PyTorch-like implementation, the KV cache is pre-allocated to the maximum sequence length at the start of generation:

```python
# Pre-allocate for max_seq_len = 8192
self.k_cache = torch.zeros(
    max_batch, n_kv_heads, max_seq_len, head_dim,
    dtype=dtype, device=device
)
self.v_cache = torch.zeros_like(self.k_cache)
```

At each step, the new key and value are written into the cache at position `seq_len_so_far`, and the position index is incremented. This avoids repeated memory allocation.

## Memory Requirements

The KV cache is not free. In fact, for large models and long sequences, it can dwarf the model weights themselves.

### The formula

For a single sequence being generated, the total KV cache memory is:

$$
\text{KV cache size} = 2 \times L \times H_{kv} \times D_h \times T \times \text{bytes\_per\_param}
$$

where:
- $L$ = number of transformer layers
- $H_{kv}$ = number of key/value heads (per layer)
- $D_h$ = dimension per head ($D_h = D_{\text{model}} / H_q$, where $H_q$ is the number of query heads)
- $T$ = current sequence length (prompt + generated tokens)
- The factor of 2 accounts for storing both keys and values

### Putting it together

Let's work through a few concrete examples:

| Model | $L$ | $H_{kv}$ | $D_h$ | $D_{\text{model}}$ | KV/token (FP16) | KV @ 4K | KV @ 32K | KV @ 128K |
|-------|-----|----------|-------|------|-----------------|---------|----------|-----------|
| Llama 3 8B | 32 | 8 | 128 | 4096 | 128 KB | 500 MB | 4 GB | 16 GB |
| Llama 3 70B | 80 | 8 | 128 | 8192 | 320 KB | 1.25 GB | 10 GB | 40 GB |
| Llama 3 405B | 126 | 8 | 128 | 16384 | 1 MB | 4 GB | 32 GB | 128 GB |

Wait — Llama 3 70B with 128K context has a KV cache of **40 GB per request**. That's larger than the model weights themselves (70B parameters at FP16 ≈ 140 GB — but the KV cache for a single sequence uses 40 GB of *additional* memory that is *per-request* and cannot be shared).

Let's be precise about the 8B model calculation:

$$
\text{KV per token} = 2 \times 32 \times 8 \times 128 \times 2 \text{ bytes} = 131,072 \text{ bytes} = 128 \text{ KB}
$$

At 128K tokens: $128 \text{ KB} \times 131,072 = 16 \text{ GB}$

That's 16 GB of HBM consumed by the KV cache for a *single* 8B-parameter model running one request. If you have 80 GB of HBM (an A100), the KV cache alone consumes **20%** of your total memory budget for one sequence.

Now consider a serving scenario: you want to run 8 concurrent requests on a single GPU, each with 32K context. For Llama 3 8B, that's $8 \times 4 \text{ GB} = 32 \text{ GB}$ of KV cache. Add 16 GB for the model weights (FP16), and you've used 48 of your 80 GB before any activations or overhead. This is the memory wall that drives most KV cache optimization.

### Why Llama 3 uses GQA

Notice that Llama 3 70B has 64 query heads but only 8 key/value heads ($H_{kv} = 8$). This is **Grouped-Query Attention (GQA)**. If it used full multi-head attention with $H_{kv} = H_q = 64$, the KV cache would be $8\times$ larger: 320 GB per request at 128K. That would be completely untenable.

GQA is not an optional optimization — it is a hard requirement for long-context models. The relationship between the number of KV heads and the KV cache size is linear, so every factor of reduction in $H_{kv}$ directly translates to a proportional reduction in memory.

## Prefilling vs Decoding

The KV cache is built in two distinct phases, and they have very different computational profiles.

### Phase 1: Prefill

When a user sends a prompt, the model must process all prompt tokens to create the initial KV cache. This is called the **prefill** (or **encoding**) phase.

During prefill, the entire prompt $[x_1, \ldots, x_P]$ is processed in a single forward pass. The transformer computes all hidden states in parallel, exploiting the fact that matrix operations are fully parallelizable over the sequence dimension:

$$
Q = X W_Q, \quad K = X W_K, \quad V = X W_V \quad (\text{all } P \text{ tokens at once})
$$

$$
\text{output} = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} \odot M\right) V
$$

where $M$ is the causal mask. The result is the full initial KV cache: $K \in \mathbb{R}^{P \times d_k}$ and $V \in \mathbb{R}^{P \times d_v}$ for each layer.

The prefill phase is **compute-bound**. The dominant cost is the $P \times P$ attention matrix multiplication. For a 128K-token prompt, this is a $128K \times 128K$ matrix per layer — roughly 16 billion entries. FlashAttention and other IO-aware algorithms are essential to making prefill efficient.

**Key performance metric**: **time-to-first-token (TTFT)**. This is the latency between submitting a prompt and receiving the first generated token. It is dominated by the prefill. Hardware utilization during prefill is excellent — typically 50–70% of peak FLOPS — because the operations are large matmuls that saturate tensor cores.

### Phase 2: Decoding

Once the KV cache is populated, the model enters the **decoding** phase: generating one token at a time.

At each decoding step:
1. Embed the single new token.
2. For each layer: compute $q_t, k_t, v_t$, append to cache, compute attention for position $t$ only.
3. Run the LM head to produce the next-token distribution.
4. Sample or greedily select the next token.

Decoding steps are **memory-bound**. Each step does very little compute — just one query projection, one key projection, one value projection, one attention calculation, and one FFN pass. On modern GPUs, the bottleneck is moving the model weights and KV cache from HBM to SRAM. The attention operation reads the entire KV cache for the current layer ($2 \times T \times D_h$ elements) but only produces a single output vector.

**Key performance metric**: **tokens per second**, or equivalently **time-per-output-token (TPOT)**. Modern inference engines achieve 50–150 tokens/second on a single A100 for Llama 3 8B, but this varies dramatically with batch size, sequence length, and quantization settings.

### Why the distinction matters

The two phases have opposite bottlenecks, and the optimal system design differs for each:

| Property | Prefill | Decoding |
|----------|---------|----------|
| Compute vs memory bound | Compute-bound | Memory-bound |
| Parallelism | Over sequence | Over batch (must batch requests) |
| Bottleneck | Attention matmul | Weight & KV cache bandwidth |
| GPU utilization | High (tensor cores active) | Low (memory stalls dominate) |
| Latency metric | TTFT (first token) | TPOT (per-token) |

This asymmetry has driven a wave of inference engine innovations. **Splitwise** (separating prefill and decoding onto different GPUs) and **chunked prefill** (processing prompts in fixed-size chunks to improve scheduling) are both active research directions.

## KV Cache Optimization

Given how large the KV cache grows — and how severely it constrains batch size and context length — the industry has developed several families of optimizations.

### 1. Grouped-Query Attention (GQA) and Multi-Query Attention (MQA)

The most architecturally fundamental optimization is to reduce the number of key/value heads.

**Multi-Head Attention (MHA)** — the original Transformer design — uses $H_q = H_k = H_v$. Every query head has its own key and value heads. The KV cache size is proportional to $H_q$.

**Multi-Query Attention (MQA)** — proposed by Shazeer (2019) — uses a single key/value head shared across all query heads: $H_k = H_v = 1$. The KV cache is $1/H_q$ the size of MHA. In Llama 3 70B ($H_q = 64$), MQA would shrink the KV cache by $64\times$ — from 320 GB to 5 GB at 128K. The trade-off is that the single shared head may not have enough representational capacity to attend to different features for different query heads. Empirically, MQA causes a small but measurable quality degradation on complex tasks.

**Grouped-Query Attention (GQA)** — proposed by Ainslie et al. (2023) — is the middle ground. It divides the $H_q$ query heads into $G$ groups, each with its own key/value head: $H_k = H_v = G$. This gives a $H_q / G$ reduction in KV cache. Llama 3 uses $G = 8$ (8 KV heads for 64 query heads), achieving an $8\times$ reduction. Llama 2 used MHA and had no such reduction — one reason Llama 3 supports much longer contexts.

GQA is now the default choice for new LLMs. It offers 80–90% of MQA's memory savings with minimal quality impact. DeepSeek-V2/V3 pushed this further with **Multi-Head Latent Attention (MLA)**, which compresses keys and values into a low-dimensional latent space, achieving an even more aggressive compression ratio.

### 2. KV Cache Quantization

The KV cache is typically stored in FP16 (2 bytes per element). Since the cache is an intermediate activation rather than a weight, it can be quantized aggressively without permanent quality loss — the quantization error only affects the current generation.

**INT8 quantization**: Store each KV element in 8 bits (1 byte). Halves the cache size. Most inference engines (vLLM, TensorRT-LLM) support this. Quality degradation is typically below measurable thresholds for most tasks.

**FP8 quantization**: Modern hardware (H100) supports native FP8 storage and computation. Storing the KV cache in FP8 halves memory use while maintaining higher precision than INT8 for outliers. Supported natively by Hopper-generation GPUs.

**INT4 quantization**: Stores 4 bits per element (0.5 bytes). Achieves a $4\times$ reduction over FP16. Quality loss becomes noticeable for long sequences and complex tasks, but is acceptable for many production use cases. AWQ (Activation-Aware Weight Quantization) and similar techniques can calibrate the quantization ranges to minimize error.

**NF4 (NormalFloat4)**: Used by QLoRA, this 4-bit format allocates more quantization levels near zero, matching the typical distribution of KV cache values. Works better than uniform INT4 for most models.

The quantized KV cache still needs to be dequantized during the attention computation. This adds a small compute overhead, but because decoding is memory-bound, the savings in memory bandwidth typically outweigh the extra compute. Most production deployments run the KV cache at INT8 or FP8.

| Format | Bytes/element | KV cache (70B @ 32K) | Quality impact |
|--------|:------------:|:--------------------:|:--------------:|
| FP16 | 2 | 10 GB | Baseline |
| FP8 | 1 | 5 GB | Minimal |
| INT8 | 1 | 5 GB | Minimal |
| INT4 | 0.5 | 2.5 GB | Noticeable |
| NF4 | 0.5 | 2.5 GB | Slight |

### 3. PagedAttention

The KV cache is a dynamic data structure — it grows one row at a time during decoding. In a naive implementation, the cache for each sequence is allocated as a contiguous block of memory at the maximum sequence length. This causes severe **memory fragmentation**: if you allocate 128K slots for every request but most requests only use 4K, you waste 97% of the allocated space.

**PagedAttention**, introduced by Kwon et al. (2023) in the vLLM system, solves this by managing the KV cache in fixed-size **pages** (typically 16 or 32 tokens per page). The attention computation is modified to work with non-contiguous memory:

$$
\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{Q \cdot [K_{\text{page}_1}, K_{\text{page}_2}, \ldots]^T}{\sqrt{d_k}}\right) \cdot [V_{\text{page}_1}, V_{\text{page}_2}, \ldots]
$$

Each sequence's KV cache is a list of page pointers rather than a contiguous array. Pages are allocated on demand and can be shared across sequences through copy-on-write. When one sequence forks (e.g., beam search or speculative decoding branches), the pages are shared until one branch modifies them.

The benefits are dramatic:
- **Near-zero fragmentation**: memory utilization approaches 95%+ in practice.
- **Efficient sharing**: batch sampling and speculative decoding reuse KV cache pages.
- **Flexible scheduling**: pages can be evicted, swapped, or compressed independently.

PagedAttention is now a standard feature in virtually every production inference engine: vLLM, TensorRT-LLM, SGLang, and Hugging Face TGI all implement variants of it.

### 4. KV Cache Eviction and Compression

When the sequence exceeds the available memory, the system must decide which KV cache entries to keep. This is an active research area with several approaches:

**Local windowing**: Retain only the last $W$ tokens of keys and values, discarding earlier tokens. Effective because recent context is usually the most important. StreamingLLM (Xiao et al., 2023) showed that even with a 4K-token window, models maintain reasonable coherence.

**Heavy-hitter eviction (H2O)**: Track which KV positions consistently receive high attention scores. Evict the "light hitters" (positions with low cumulative attention). The intuition is that a small fraction of tokens (the heavy hitters) account for most of the attention mass.

**SnapKV**: At prefill time, identify the most important KV pairs by their attention statistics and compress them into a compact representation. Achieves 3–5× compression with minimal quality loss.

**Cache blending**: Retain a compressed or downsampled representation of early tokens while keeping full precision for recent tokens. This is what Kimi and Gemini do for their million-token contexts — they apply different compression rates to different regions of the context.

### 5. Offloading to CPU

For very long contexts (1M+ tokens), the KV cache does not fit on a single GPU, even with quantization and compression. The remaining option is to **offload** the cache to CPU DRAM or even NVMe storage.

**InfiniGen** (2024) uses a predictor to identify which KV entries are likely to be accessed soon, prefetching them to GPU memory while keeping the rest on CPU. The attention computation becomes a hybrid: the GPU computes attention over the resident cache, while a CPU-side process handles the offloaded entries.

This works because attention follows the **locality of reference** pattern — adjacent tokens tend to attend to similar positions. If the model is generating the 50,001st token, it is far more likely to attend to positions 49,900–50,000 than to positions 1,000–2,000.

Offloading adds latency proportional to the PCIe bandwidth (typically 32–64 GB/s on PCIe 4.0). For a 1M-token KV cache at 4-bit quantization (~1 GB), a full offload cycle takes roughly 15–30 ms per layer — noticeable but acceptable for interactive use.

## KV Cache Sharing

One of the most important practical observations is that many requests share the same prefix. Every user query to a chat application starts with the system prompt, conversation history, and the same initial instructions.

### Prefix Caching

If two requests share a common prefix, their KV cache entries for that prefix are identical. Instead of recomputing the prefix for each request, the inference engine can **reuse** the cached prefix KV entries.

The implementation challenge is matching prefixes efficiently. **Hash-based prefix caching** computes a rolling hash of token sequences and stores the KV cache indexed by hash. When a new request arrives, its prefix hash is looked up; if found, the KV cache is loaded from the stored pages, and only the suffix needs to be computed.

This is most effective when:
- **System prompts are long and shared** (e.g., "You are Claude, an AI assistant...").
- **Few-shot examples are reused** across requests.
- **Multi-turn conversations** reuse the entire history as the prefix.

Prefix caching can reduce TTFT by 50–90% for heavily shared prefixes. Google's **Context Caching** (Gemini API) and Kimi's **Prompt Caching** commercialize this feature, charging a lower price for cached tokens.

### Speculative Decoding

Speculative decoding increases the *effective* KV cache size by generating multiple candidate tokens in a single forward pass. The draft model's KV cache is extended with the draft tokens, and the target model verifies all of them in parallel. This means the target model's KV cache grows by $K$ tokens in one step (where $K$ is the speculation window), even though only one token is ultimately committed.

Speculative decoding doesn't *reduce* the KV cache size — it actually increases it temporarily (the draft tokens' cache is stored but may be discarded on rejection). However, it *improves* the compute-to-memory ratio by batching multiple candidate positions, making better use of GPU memory bandwidth.

## The Bottleneck: Why Long-Context Inference is Expensive

Let's put everything together to understand why 100K+ token inference is fundamentally expensive.

For a Llama 3 70B model generating a 32K-token response with a 96K-token prompt (128K total):

1. **Prefill**: Compute $96K \times 96K$ attention matrices across 80 layers. This is roughly $80 \times 96K^2 \approx 737$ billion attention score computations. With flash attention, this takes about 5–10 seconds on an A100.

2. **Decoding**: Generate 32K tokens one at a time. Each step reads the full 40 GB KV cache (at FP16) from HBM. The memory bandwidth of an A100 is 2 TB/s, so each layer read of the KV cache takes roughly $40\text{ GB} / 2\text{ TB/s} = 20$ ms. Over 32K steps, that's $32K \times 20\text{ ms} = 640$ seconds of pure memory-borne latency.

3. **The cost**: 10 minutes per request. For a single user. At $2–3 per GPU-hour on cloud providers, one request costs roughly $0.50–1.00 in GPU time — before batching or overhead.

This is the fundamental constraint. The KV cache is so large that it saturates memory bandwidth long before the compute units are busy. Every optimization we discussed — GQA, quantization, paged attention, prefix caching — chips away at this wall, but the wall remains.

The active research frontier includes:
- **Cache-aware scheduling**: Group requests with similar lengths to minimize fragmentation.
- **Learned eviction policies**: Train a small model to predict which KV entries will be needed.
- **Attention-free architectures**: SSMs (Mamba), linear attention (RWKV), and hybrid models that avoid the KV cache entirely.
- **Hardware**: Next-generation HBM (HBM3e, HBM4) will increase bandwidth by 2–4×, directly improving decoding throughput.

## Summary

KV caching transforms LLM inference from a $O(n^2)$ impossibility into a $O(n)$ practical reality. The core insight is deceptively simple: the keys and values of previous tokens don't change when a new token arrives, so store them and reuse them.

| Concept | Key takeaway |
|---------|-------------|
| What is cached | Key ($K$) and Value ($V$) matrices per layer per head |
| Savings | $O(n^2) \to O(n)$ decoding cost |
| Cost | $2 \times L \times H_{kv} \times D_h \times T$ bytes per sequence |
| Prefill | First pass, creates initial cache, compute-bound |
| Decoding | Per-token extension, memory-bound |
| GQA/MQA | Reduce KV heads by $4$–$64\times$, minimal quality loss |
| Quantization | Store cache in FP8/INT8/INT4, $2$–$4\times$ savings |
| PagedAttention | Eliminate fragmentation, enable sharing |
| Prefix caching | Reuse cache across requests with shared prefixes |
| Eviction | Drop or compress low-importance cache entries |

The KV cache is the silent bottleneck of modern LLM inference. Every LLM application — from chatbots to code assistants to document analysis — depends on it. Understanding its mechanics, its costs, and the techniques used to manage it is essential for anyone deploying or optimizing LLM systems at scale.
