---
title: State Space Models
description: Mamba, RWKV, and alternatives to the Transformer that promise linear-time inference.
---

> *"Attention is all you need — but maybe you don't need attention."*

Every LLM in widespread deployment today is a Transformer. The architecture has dominated since 2017, and for good reason: self-attention is extraordinarily effective at routing information across arbitrary distances. But it has a fundamental flaw. The $O(T^2)$ cost of attention means that as sequences grow — from 4K tokens to 100K to 1M — the quadratic wall becomes insurmountable.

**State space models (SSMs)** are the leading family of architectures designed to replace attention with a linear-time alternative. Mamba (2023) and RWKV (2023) have demonstrated that it is possible to match Transformer-quality language modeling while scaling as $O(T)$ rather than $O(T^2)$. Whether they can fully replace the Transformer remains an open question, but they have already reshaped the conversation about what an LLM architecture can look like.

This chapter explores the theory, practice, and trade-offs of SSM-based architectures from first principles.

---

## The Quadratic Wall

To understand why SSMs matter, we must first appreciate the problem they solve. Self-attention computes a $T \times T$ matrix of pairwise attention scores:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

The $QK^T$ multiplication is $O(T^2)$ in both computation and memory. For a sequence of length 4,096, this means roughly 16 million pairwise comparisons per layer. For a 70B-parameter model with 80 layers, the total is well over a billion attention-score computations per forward pass. This is manageable — modern hardware and FlashAttention handle it efficiently.

But consider longer sequences:

| Sequence Length | $T^2$ entries per layer | Memory (FP16) |
|:---|:---|:---|
| 4,096 | $1.7 \times 10^7$ | 32 MB |
| 32,768 | $1.1 \times 10^9$ | 2 GB |
| 131,072 | $1.7 \times 10^{10}$ | 34 GB |
| 1,048,576 | $1.1 \times 10^{12}$ | 2.2 TB |

At 128K tokens — the context window of Llama 3 — a single attention layer's raw score matrix consumes 34 GB. With 80 layers, even the most aggressive memory sharing cannot make this practical. The quadratic wall is not a theoretical curiosity; it is the binding constraint on how far Transformer-based models can scale in sequence length.

What makes this particularly painful is that real-world applications increasingly demand long contexts. Processing an entire book (100K+ tokens), analyzing a full codebase (million-token range), or reasoning over hours of video transcript all require the model to attend to very long sequences. If every token must pay attention to every other token, the cost grows with the square of the input — and at some point, the math simply does not work.

Researchers have explored many routes around this wall: **sparse attention** (attend only to local windows plus selected global tokens), **FlashAttention** (tile the computation to reduce HBM reads/writes without changing the asymptotics), **linear attention** (reformulate softmax to permit associativity), and **approximate attention** (kernel methods, random features). Each improves constant factors or provides modest asymptotic gains under specific conditions. None eliminates the quadratic bottleneck for dense attention.

State space models take a different approach: **replace attention entirely** with a recurrent computation that costs $O(T)$ by design.

---

## State Space Models: The Core Idea

A state space model views a sequence as the output of a continuous-time linear dynamical system. In continuous time, the system is described by:

$$
h'(t) = A h(t) + B x(t)
$$

$$
y(t) = C h(t)
$$

Where $x(t) \in \mathbb{R}$ is the input signal (a scalar at time $t$), $h(t) \in \mathbb{R}^N$ is the **state vector** (a hidden representation of dimension $N$), $y(t) \in \mathbb{R}$ is the output, and $A \in \mathbb{R}^{N \times N}$, $B \in \mathbb{R}^{N \times 1}$, $C \in \mathbb{R}^{1 \times N}$ are learned parameters.

The state $h(t)$ evolves according to linear dynamics driven by the input $x(t)$. The output $y(t)$ is a linear readout of the state. This is the simplest possible continuous-time system that can model sequential dependencies — a linear ordinary differential equation (ODE) with constant coefficients.

### Discretization

To apply this to discrete sequences (tokens at positions $t = 1, 2, \dots, T$), we must discretize the continuous system. The standard approach is the **zero-order hold** (ZOH) discretization: assume the input $x(t)$ is constant over each time step $\Delta$, then solve the ODE exactly over that interval.

The solution of $h'(t) = A h(t) + B x(t)$ over a time step $\Delta$ is:

$$
h(t + \Delta) = \exp(A \Delta) h(t) + \int_0^\Delta \exp(A (\Delta - \tau)) B x(t + \tau) d\tau
$$

With the ZOH assumption ($x(t + \tau) = x_t$ constant over the interval), this becomes:

$$
h_{t} = \underbrace{\exp(A \Delta)}_{\bar{A}} h_{t-1} + \underbrace{(\Delta A)^{-1}(\exp(A \Delta) - I) \Delta B}_{\bar{B}} x_t
$$

$$
y_t = \underbrace{C}_{\bar{C}} h_t
$$

Defining the discretized parameters $\bar{A}$, $\bar{B}$, $\bar{C}$, we get the discrete recurrence:

$$
h_t = \bar{A} h_{t-1} + \bar{B} x_t
$$

$$
y_t = \bar{C} h_t
$$

This is now a linear recurrence: the next state is a linear combination of the previous state and the current input. Critically, this recurrence is **$O(1)$ per time step** — the state $h_t$ has a fixed dimension $N$ that does not grow with sequence length. The entire sequence can be processed in $O(T)$ time and $O(N)$ memory.

### What the State Carries

The state $h_t$ is a fixed-size vector that must compress the entire history of the sequence up to time $t$. In a Transformer, each token's representation is a direct function of all previous tokens through the attention matrix — nothing is compressed into a single bottleneck. In an SSM, all information about the past must fit into $N$ dimensions.

This compression is both the strength and the weakness of SSMs. It is a strength because it guarantees linear-time inference and constant-memory generation (no KV cache). It is a weakness because a finite-dimensional linear system may not be able to represent the complex, long-range dependencies that a Transformer can capture with its unconstrained attention matrix.

The fundamental question is: **can an $N$-dimensional linear dynamical system model language as effectively as a $T \times T$ attention matrix?** The answer, as we shall see, depends critically on how $A$ is parameterized.

---

## Structured State Space (S4)

The naive SSM described above fails on real language tasks. The problem is that the $A$ matrix is a single $N \times N$ matrix that must capture the dynamics of all timescales simultaneously. In practice, a fixed $A$ cannot simultaneously remember information from 10,000 tokens ago (requiring very slow decay) and update quickly for the most recent token (requiring very fast decay).

The **Structured State Space (S4)** model, introduced by Gu et al. (2021), solved this problem with a crucial insight: **parameterize $A$ so that it can represent all timescales simultaneously**.

### The HiPPO Matrix

S4's key innovation is to initialize $A$ as the **HiPPO matrix** (High-Order Polynomial Projection Operator). The HiPPO theory shows that a certain class of matrices allows the state $h_t$ to approximate the entire history of the input signal $x$ projected onto a basis of Legendre polynomials.

The HiPPO matrix (for the "LegS" variant) has the form:

$$
A_{nk} = 
\begin{cases}
-(2n + 1)^{1/2} (2k + 1)^{1/2} & \text{if } n > k \\
-(n + 1) & \text{if } n = k \\
0 & \text{if } n < k
\end{cases}
$$

This is a lower-triangular matrix with a very specific structure. The HiPPO theory proves that a state evolving under this $A$ matrix, when driven by the input $x(t)$, maintains a compressed representation of the entire input history weighted by Legendre polynomials. In intuitive terms: the state $h_t$ contains coefficients that let it reconstruct the full input sequence up to time $t$, with higher-order coefficients capturing longer-range structure.

The crucial property is that HiPPO matrices produce **normalized** dynamics — the state does not explode or vanish, regardless of sequence length. The eigenvalues of the HiPPO matrix are all negative and well-separated, so different state dimensions naturally capture different timescales.

### Convolutional Mode for Training

One of S4's most elegant contributions is the observation that the recurrent SSM can be unrolled into a **convolution** for parallel training. For a linear time-invariant system (constant $\bar{A}$, $\bar{B}$, $\bar{C}$), the output $y_t$ is a convolution of the input $x$ with a structured kernel $K$:

$$
y = x * K
$$

Where the kernel $K \in \mathbb{R}^{T}$ is:

$$
K_t = \bar{C} \bar{A}^t \bar{B}
$$

This means the entire sequence can be computed in $O(L \log L)$ time using FFT-based convolution during training, while the recurrent mode ($O(L)$) is used during inference. S4 exploits this duality to get the best of both worlds: parallel training like a Transformer, efficient inference like an RNN.

### The Diagonalization Challenge

The full S4 model requires computing $\bar{A}^t$ efficiently for the convolution kernel. For general $A$, this is $O(N^3)$ — prohibitive for large state sizes. The S4 paper shows that the HiPPO matrix can be **diagonalized plus low-rank** (the "normal plus low-rank" or NPLR structure), enabling $O(N)$ computation of the kernel via a clever recurrence.

This mathematical machinery — HiPPO initialization, NPLR structure, convolutional training — made S4 the first SSM to approach Transformer quality on long-range reasoning benchmarks like the Long Range Arena (LRA). On Pathfinder (a task requiring pixel-level long-range spatial reasoning), S4 achieved 86-96% accuracy compared to 66-78% for Transformers, demonstrating that SSMs can excel at tasks requiring extreme long-range dependency tracking.

### Limitations of S4

S4 has two significant limitations:

1. **Content-independence**: The parameters $\bar{A}$, $\bar{B}$, $\bar{C}$ are fixed after training. The model cannot choose to remember or forget based on the input content. Every token is processed with the same dynamics. This is in stark contrast to attention, which dynamically routes information based on query-key similarity.

2. **Limited expressivity**: A linear time-invariant system has fundamental limits on what functions it can compute. Language is inherently content-addressable — the model needs to recall a specific piece of information (like a function definition from earlier in the code) based on a current query (a call to that function). A fixed linear system cannot perform this kind of content-based retrieval.

These limitations motivated the next generation of SSMs.

---

## Mamba (S6): Selective State Spaces

Mamba, introduced by Gu and Dao in December 2023, addresses S4's fundamental limitation by making the SSM parameters **input-dependent**. The core idea is simple and powerful: let $\Delta$, $B$, and $C$ be functions of the current input $x_t$.

### Selective SSMs

In the S4 formulation, $\bar{A}$, $\bar{B}$, $\bar{C}$ are learned parameters that are identical for every input token. In Mamba, the discretization step parameter $\Delta$, the input matrix $B$, and the output matrix $C$ become functions of the input token $x_t$:

$$
\Delta_t = \text{softplus}(W_\Delta x_t + b_\Delta)
$$

$$
B_t = W_B x_t
$$

$$
C_t = W_C x_t
$$

Where $W_\Delta \in \mathbb{R}^{1 \times d}$, $W_B \in \mathbb{R}^{N \times d}$, $W_C \in \mathbb{R}^{N \times d}$ are learned projections, and $d$ is the input dimension. The discretized recurrence becomes:

$$
h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t
$$

$$
y_t = \bar{C}_t h_t
$$

Where $\bar{A}_t = \exp(\Delta_t A)$ and $\bar{B}_t = (\Delta_t A)^{-1}(\exp(\Delta_t A) - I) \Delta_t B_t$ (or more practically, a first-order approximation: $\bar{B}_t \approx \Delta_t B_t$).

This seemingly small change — making the parameters depend on the input — transforms the model's behavior fundamentally.

### What Selectivity Enables

When $\Delta$ is input-dependent, the model can learn to **selectively** compress or ignore information. Consider a large $\Delta_t$: the discretized system evolves further in "continuous time," effectively taking a larger step and potentially forgetting past state more quickly. A small $\Delta_t$ means the system stays close to its current state, preserving information.

Concretely, the model can learn to:

- **Remember** important tokens: when $\Delta_t$ is small, the new input barely changes the state, so prior information persists.
- **Reset** at boundaries: when transitioning between sentences, paragraphs, or documents, a large $\Delta_t$ can flush the state, allowing the model to handle multiple independent contexts within the same sequence.
- **Focus attention**: the $B$ and $C$ projections learn which features of the input are worth encoding into the state and how to extract them at the output.

This selectivity is Mamba's answer to attention's content-addressing. In a Transformer, a token attends strongly to past tokens when their key vectors are similar to the current query vector. In Mamba, a token strongly influences the future state when its projected $B$ and $C$ vectors align with the current dynamics. The mechanisms are different, but the effect is similar: the model dynamically gates information flow based on content.

### The Parallel Scan Trick

Here is the difficulty: because $\bar{A}_t$, $\bar{B}_t$, and $\bar{C}_t$ now vary per time step, the convolutional dual ($y = x * K$) no longer holds — the system is time-varying. This means we cannot use FFT-based convolution for training. We must resort to sequential recurrence, which would be $O(T)$ but sequential (no parallelization across the sequence dimension).

Mamba's key engineering contribution is a **hardware-aware parallel scan algorithm**. The scan (prefix sum) operation computes the recurrence:

$$
h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t
$$

in parallel using an associative scan. Because the recurrence is **linear**, the state update is an associative operation:

$$
h_{b} = \text{combine}(h_a, \text{seq}_{a+1:b})
$$

where $\text{combine}(h, s) = \bar{A}_{s} h + \bar{B}_{s} x_s$. This associativity allows a binary tree reduction: compute chunks independently on separate GPU threads, then combine results. The scan runs in $O(\log T)$ steps using $O(T)$ total work.

But a naive implementation reads and writes to global GPU memory (HBM) at every step of the scan, which is memory-bandwidth-bound. Mamba's innovation is to fuse the scan kernel: the entire selective SSM operation runs in a single CUDA kernel that loads inputs from HBM, performs the scan in SRAM (fast on-chip memory), and writes outputs back to HBM. This avoids intermediate memory round-trips and achieves near-peak arithmetic intensity.

The result is a model that trains efficiently at $O(T)$ total work — no quadratic attention matrix, no FFT convolution, just a fast fused scan.

### Mamba Block Architecture

A Mamba layer (often called a "Mamba block") replaces both the attention and FFN sublayers of a Transformer with a single unified computation:

$$
x' = \text{MambaBlock}(x) = \text{SiLU}(x W_{\text{in}}) \odot \text{SSM}(\text{SiLU}(x W_{\text{gate}}))
$$

The input is projected through a gated linear unit (similar to SwiGLU), then passed through the selective SSM, with a residual connection around the whole block. There is no separate attention mechanism — the SSM handles all sequence mixing.

In the Mamba-2 architecture (2024), the SSM is further simplified to a **state space dual** of attention, showing that selective SSMs can be understood as a form of linear attention with a particular structured kernel. Mamba-2 introduces the SSD (State Space Dual) formulation, which unifies SSMs and attention in a single framework and enables even more efficient training through matrix-multiplication-based implementations.

---

## RWKV: Attention-Free Recurrence

RWKV (Receptance Weighted Key Value), introduced by Peng et al. in 2023, takes a different approach to linear-time sequence modeling. Rather than deriving from continuous dynamical systems, RWKV is designed as a **discrete recurrent architecture** that approximates attention through a clever linearization.

### Time-Mix and Channel-Mix

RWKV's architecture replaces the standard Transformer block with two specialized blocks:

**Time-mix block** — handles sequence-level interactions:

$$
r_t = \text{SiLU}(W_r \cdot (\mu_r \odot x_t + (1 - \mu_r) \odot x_{t-1}))
$$

$$
k_t = \text{SiLU}(W_k \cdot (\mu_k \odot x_t + (1 - \mu_k) \odot x_{t-1}))
$$

$$
v_t = \text{SiLU}(W_v \cdot (\mu_v \odot x_t + (1 - \mu_v) \odot x_{t-1}))
$$

$$
w_t = \text{sigmoid}(W_w \cdot (\mu_w \odot x_t + (1 - \mu_w) \odot x_{t-1}))
$$

$$
\text{TimeMix}(x)_t = \frac{\sum_{i=1}^{t} \exp(w_i + k_i) \odot v_i}{\sum_{i=1}^{t} \exp(w_i + k_i)}
$$

Where $r_t$ is a "receptance" gate, $k_t$ and $v_t$ are analogous to keys and values, and $w_t$ is a learned decay per channel. The $\mu$ parameters are learned position-dependent mixing coefficients that blend the current and previous tokens.

The key insight is the **linear attention formulation**: the denominator is a cumulative sum of exponentials, and the numerator is a cumulative sum of weighted values. This is a pure recurrence that costs $O(1)$ per step, just like an SSM.

**Channel-mix block** — handles feature-level interactions (analogous to the FFN in a Transformer):

$$
r_t = \text{SiLU}(W_r \cdot (\mu_r' \odot x_t + (1 - \mu_r') \odot x_{t-1}))
$$

$$
k_t = \text{SiLU}(W_k \cdot (\mu_k' \odot x_t + (1 - \mu_k') \odot x_{t-1}))
$$

$$
\text{ChannelMix}(x)_t = \sigma(r_t) \odot (W_v \cdot k_t)
$$

### Training with Custom CUDA Kernels

RWKV's training is $O(T^2)$ in a naive implementation because the cumulative sum operation does not batch efficiently across sequence positions. However, Peng et al. developed custom CUDA kernels that compute the RWKV recurrence in a fused manner, achieving practical $O(T)$ training speed up to moderate sequence lengths (4K-8K tokens). For longer sequences, the recurrent formulation is fundamentally faster than attention.

RWKV models have been trained up to 14 billion parameters (RWKV-6) and demonstrate competitive performance with Transformers of similar size on standard language modeling benchmarks. For inference, RWKV is dramatically more efficient: the KV-cache-free recurrence means that generating a token costs $O(1)$ in both time and memory, regardless of sequence length.

---

## Comparing SSM Architectures

With multiple architectures on the table, how do they compare in practice?

### Training Efficiency

| Architecture | Training Complexity | Inference Complexity | KV Cache Required |
|:---|:---|:---|:---|
| Transformer | $O(T^2)$ | $O(T^2)$ per step | Yes |
| S4 | $O(T \log T)$ | $O(T)$ | No |
| Mamba | $O(T)$ | $O(T)$ | No |
| RWKV | $O(T)$ (with CUDA kernels) | $O(T)$ | No |

Mamba and RWKV are the clear winners on inference complexity: they are recurrent at generation time, requiring no KV cache and achieving constant-time per-token generation. This is a decisive advantage for deployment scenarios with long contexts.

### Quality Benchmarks

The critical question is whether the efficiency gains come at the cost of quality. The evidence so far is nuanced:

- **Mamba-2 2.7B** matches or exceeds Transformer++ (a well-optimized Transformer baseline) of similar size on standard language modeling perplexity (Pile, WikiText-103).
- **Mamba-2 outperforms Transformers on long-context tasks** (up to 256K tokens in evaluation), maintaining perplexity that degrades only slightly with sequence length, while Transformer perplexity climbs steadily beyond 32K tokens.
- **RWKV-6 14B** achieves competitive results on the Pile and MMLU, though slightly below equivalent-sized Transformers.

On standard benchmarks (MMLU, HellaSwag, ARC), Mamba-2 models at the 2.7B-7B scale are within 1-3% of Transformer baselines — remarkably close for an architecture with no attention mechanism whatsoever.

### The Long-Context Advantage

Where SSMs truly shine is long-context processing. The Mamba-2 paper reports:

> On the Path-X task (256K tokens), Mamba-2 achieves 94% accuracy compared to 67% for Transformer++ with FlashAttention.

On the NICEv2 long-range dependency benchmark, Mamba-2 maintains consistent performance up to 128K tokens, while Transformer++ shows a clear degradation curve. This makes intuitive sense: the Transformer's attention matrix becomes increasingly dilute as sequence length grows (the attention distribution over $T$ positions has to spread thinner), while the SSM's state compression can selectively preserve the most relevant information.

### Hybrid Architectures

The emerging consensus — supported by papers from multiple research groups — is that **hybrid architectures combining SSM and attention layers** outperform pure versions of either.

Jamba (AI21 Labs, 2024) interleaves Mamba layers with Transformer attention layers in a 1:3 or 1:7 ratio, achieving the efficiency of SSMs with the retrieval quality of attention. With 52B total parameters (12B active in a MoE configuration), Jamba matches the quality of Mixtral 8x7B while supporting a 256K-token context window at much lower inference cost.

Zamba (Zyphra, 2024) and Samba (Microsoft, 2024) follow similar patterns: a small number of attention layers (typically 2-4 in a 20+ layer model) mixed with Mamba layers. The attention layers handle content-based retrieval (the "look up this piece of information"), while the SSM layers handle sequential processing (the "maintain the conversational state").

Sparse attention + SSM hybrids have also emerged. **Mamba-2-Hybrid** (from the Mamba-2 paper) replaces the first and last few layers with standard attention, sandwiching SSM layers in the middle. This simple change closes the remaining quality gap with Transformers on knowledge-intensive tasks like MMLU while preserving the long-context advantage.

---

## Why Transformers Still Win

Despite the impressive progress of SSMs, Transformers remain the dominant architecture in production LLMs. The reasons are a mix of fundamental advantages and ecosystem inertia.

### In-Context Learning

Transformers exhibit a remarkable ability to learn from examples in the context (few-shot prompting), a capability that seems intrinsically tied to attention. When a model sees three examples of a new task followed by a query, attention can dynamically route information from the example tokens to the query token in a task-dependent way. SSMs, with their fixed-size state compression, struggle to match this: compressing three distinct examples into a single state vector inevitably loses information that might be needed for the specific query.

Empirical evidence supports this: on few-shot reasoning tasks (e.g., MMLU with 5-shot prompting), Mamba underperforms equivalently sized Transformers by 3-5%, while performing similarly on zero-shot tasks. This gap persists across model scales. It may be inherent to the compression bottleneck: attention has $O(T)$ memory for the context (all $T$ tokens are directly accessible), while an SSM has $O(N)$ memory ($N$ dimensional state), and $N$ is typically much smaller than $T$.

### Hardware Optimization

The Transformer ecosystem has benefited from years of hardware-software co-design. FlashAttention, FlashAttention-2, and the upcoming FlashAttention-3 are tightly optimized for NVIDIA GPU architectures, achieving near-peak theoretical FLOP utilization. The entire inference stack — vLLM, TensorRT-LLM, llama.cpp — is built around the Transformer's KV cache.

Mamba's parallel scan, while elegant, is a new fused kernel that must be optimized for each GPU generation. The cuMamba library from NVIDIA addresses this for H100-class hardware, but the ecosystem is years behind the Transformer's. For practitioners, a Transformer with FlashAttention is often faster in wall-clock time than Mamba on the same hardware for moderate sequence lengths, despite the asymptotically worse $O(T^2)$ complexity.

### The Quadratic Wall Might Be Solvable

There is a real possibility that the $O(T^2)$ bottleneck of attention can be substantially mitigated rather than replaced. **FlashAttention** already reduces the practical cost by 2-4× through tiling. **Sparse attention** methods (e.g., Longformer, BigBird, SparseGPT) can reduce effective complexity to $O(T \sqrt{T})$ or $O(T \log T)$ with minimal quality loss. And techniques like **Ring Attention** and **Distributed Attention** can scale to millions of tokens by distributing the attention computation across devices.

If sparse + distributed attention can reach $O(T)$ practical scaling for 1M+ token sequences, the primary advantage of SSMs disappears, and the ecosystem question (who wants to run a non-Transformer model?) becomes decisive.

### Ecosystem Lock-In

The practical reality is that every major LLM framework, deployment platform, and hardware accelerator is optimized for Transformers. Switching to SSMs requires:

- New training infrastructure (Mamba's custom kernel replaces the attention module)
- New inference engines (no KV cache, but different memory access patterns)
- New optimization research (what learning rates, schedules, and regularizations work best?)
- New hardware optimizations (Mamba's compute pattern is memory-bandwidth-bound in a different way than attention)

This is a massive coordination problem. Even if SSMs were provably superior in every dimension, the migration cost would take years.

---

## The Road Ahead

The SSM vs. Transformer debate is still being resolved, and the most likely outcome is **synthesis rather than replacement**. The evidence suggests:

1. **Pure SSMs are not ready to replace Transformers** for general-purpose language modeling due to the in-context learning gap.

2. **Hybrid models (SSM + attention) are the immediate practical winners**, matching Transformer quality at lower inference cost, especially for long contexts.

3. **Very long contexts (1M+ tokens) are likely SSM territory**, where the quadratic wall makes pure attention impractical.

4. **Hardware evolution matters**: if GPUs develop hardware units for fast prefix-sum scans (analogous to the tensor cores that accelerated attention), SSMs' practical advantage grows enormously.

Several active research directions could tilt the balance:

- **Mamba-3 and beyond** — can larger state dimensions or non-linear state transitions close the in-context learning gap?
- **Gated SSMs** — combining SSMs with learned gating mechanisms (like the GRU vs. LSTM distinction for RNNs).
- **Differentiable memory** — augmenting SSMs with an external memory module that provides the retrieval capabilities of attention without the quadratic cost.
- **Multi-modal SSMs** — video and audio processing, where extremely long sequences are the norm, may be the killer application that drives SSM deployment.

For now, the practical recommendation for building an LLM is clear: use a Transformer as the backbone, but consider adding SSM layers for long-context efficiency — the hybrid formula is proven to work. If your application demands context windows beyond 128K tokens, a Mamba-dominant architecture may already be the better choice.

The quadratic wall is real, but it is not destiny. Whether SSMs, sparse attention, or some yet-unimagined architecture eventually replaces the Transformer, the lesson of this era of AI research is clear: the architecture that won in 2017 is not necessarily the architecture that will win in 2030.
