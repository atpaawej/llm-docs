---
title: The Transformer Architecture
description: Self-attention, multi-head, positional encodings, layer norm — the architecture behind every modern LLM.
---

> *"Attention is All You Need."* — Vaswani et al., 2017

Every large language model powering today's AI revolution — GPT-4, Claude, Llama, Gemini, DeepSeek, Mistral — shares a common architectural foundation: the **Transformer**. Introduced in June 2017 by Vaswani et al. at Google, the Transformer was originally designed for machine translation, but its elegant design proved so powerful that it rapidly displaced every competing architecture across NLP, computer vision, speech, and beyond.

This chapter builds the Transformer from first principles, layer by layer, as if we were constructing one from scratch.

## Why a New Architecture?

To appreciate what the Transformer achieved, we have to understand what it replaced.

Before 2017, the dominant approach to sequence modeling was the **recurrent neural network (RNN)** and its gated variants (LSTMs, GRUs). An RNN processes a sequence one token at a time, maintaining a hidden state that is supposed to carry information forward:

$$
h_t = f(h_{t-1}, x_t)
$$

This sequential processing has a fundamental drawback: **you cannot compute $h_5$ until you have computed $h_4$, and you cannot compute $h_4$ until you have computed $h_3$**. The recurrence creates a sequential dependency that prevents parallelization across the sequence dimension. On a GPU that can perform thousands of matrix operations simultaneously, an RNN is forced to do them one at a time — a catastrophic waste of hardware capability.

Worse, information must travel through every intermediate hidden state to get from one position to another. For two tokens 100 positions apart, the gradient must flow through 99 applications of the recurrence function. Each step multiplies by the recurrent weight matrix, causing gradients to vanish (or explode) exponentially with distance:

$$
\frac{\partial L}{\partial h_1} = \frac{\partial L}{\partial h_T} \cdot \prod_{t=2}^{T} \frac{\partial h_t}{\partial h_{t-1}}
$$

If the eigenvalues of $\frac{\partial h_t}{\partial h_{t-1}}$ are less than 1, this product decays to zero; if greater than 1, it explodes. In practice, RNNs cannot reliably use information more than about 10–20 steps away, even with LSTM gating.

**Attention** offered a radical alternative: instead of forcing information through a narrow sequential bottleneck, let every token directly *look at* every other token. The attention operation connects any pair of positions with a single differentiable computation — no chain, no decay, no sequential dependency. This means:

- **Parallel computation**: the entire $QK^T$ matrix multiply, softmax, and weighted sum can be computed as batched matrix operations.
- **Direct gradient flow**: the gradient from position 10,000 to position 1 passes through exactly one matrix product, unfiltered.
- **Constant path length**: any two tokens, regardless of distance, are connected by a single $O(1)$ operation.

The key insight of the Transformer paper was this: **you can build an entire architecture using nothing but attention, feed-forward networks, and layer normalization — no recurrence at all.** And it works better.

## The Big Picture

The original Transformer proposed an **encoder-decoder** architecture. The encoder reads the entire input sequence using self-attention, producing a rich sequence of representations. The decoder generates the output sequence one token at a time, attending both to the encoder's representations (cross-attention) and to its own previously generated tokens (masked self-attention).

```
Input tokens → Token Embeddings → Positional Encoding
    ↓
┌──────────────────────────────────────────────────┐
│  Encoder Block (×N)                              │
│    ┌──────────┐     ┌─────────────────────┐     │
│    │ Multi-Head │ ──→│ Add & LayerNorm    │     │
│    │ Self-Attn  │     │ (Residual + Norm)  │     │
│    └──────────┘     └─────────────────────┘     │
│         ↓                                        │
│    ┌──────────┐     ┌─────────────────────┐     │
│    │  FFN     │ ──→│ Add & LayerNorm    │     │
│    │ (GELU)   │     │ (Residual + Norm)  │     │
│    └──────────┘     └─────────────────────┘     │
└──────────────────────────────────────────────────┘
    ↓
Encoder output representations
    ↓
┌──────────────────────────────────────────────────┐
│  Decoder Block (×N)                              │
│    ┌──────────────────┐                          │
│    │ Masked Self-Attn  │ (causal, can't look    │
│    └──────────────────┘   ahead)                 │
│         ↓                                        │
│    ┌──────────────────┐                          │
│    │ Cross-Attention   │ (attends to encoder    │
│    │ (Q from decoder,  │   output)              │
│    │  K,V from encoder)│                        │
│    └──────────────────┘                          │
│         ↓                                        │
│    ┌──────────┐  ┌─────────────────────┐        │
│    │  FFN     │→│ Add & LayerNorm    │        │
│    └──────────┘  └─────────────────────┘        │
└──────────────────────────────────────────────────┘
    ↓
Output Layer (LM Head) → Softmax → Probabilities
```

**Modern LLMs (GPT, Llama, Mistral) use only the decoder stack** — there is no encoder. These are **decoder-only** transformers. They take a sequence of tokens and predict the next one, with causal masking ensuring that each token can only attend to itself and past tokens. This is the architecture behind every autoregressive language model you have interacted with.

In Llama 3 8B, for example, the stack has the following dimensions:

| Component | Value |
|-----------|-------|
| $d_{\text{model}}$ (hidden dimension) | 4096 |
| Number of layers $N$ | 32 |
| Number of attention heads $h$ | 32 |
| Head dimension $d_k = d_v$ | 128 |
| FFN hidden dimension | 14336 (≈3.5×) |
| Vocabulary size $V$ | 128,256 |
| Total parameters | ~8B |

Let us now walk through each component, starting from the input and moving upward through the stack.

## Token Embeddings

The first thing that happens to our input text is that it gets split into tokens: words, subwords, or characters, depending on the tokenizer. For Llama 3, the tokenizer is a BPE (Byte-Pair Encoding) tokenizer with a vocabulary of 128,256 tokens. Each token is mapped to a dense vector through a learned embedding matrix.

Let $V$ be the vocabulary size and $d$ be the model's hidden dimension (also called $d_{\text{model}}$). The embedding matrix is:

$$
E \in \mathbb{R}^{V \times d}
$$

For a token with vocabulary index $i$, its embedding is simply the $i$-th row of $E$:

$$
x_i = E[i] \in \mathbb{R}^{d}
$$

For Llama 3 8B, $d = 4096$ and $V = 128{,}256$, so the embedding matrix alone contains $128{,}256 \times 4096 \approx 525$ million parameters — over 6% of the total model.

What does an embedding vector represent? It is a point in a learned high-dimensional semantic space. Tokens with similar meanings end up near each other in this space. The classic example: $\text{Embedding}(\text{king}) - \text{Embedding}(\text{man}) + \text{Embedding}(\text{woman}) \approx \text{Embedding}(\text{queen})$. The embedding layer is trained end-to-end with the rest of the model, so these semantic relationships emerge automatically from the language modeling objective.

## Positional Encoding

Here we encounter the first serious design challenge of the Transformer. Self-attention is **permutation invariant** — it treats the input as a set, not a sequence. If you swap the positions of two tokens, the attention output is identical (since the dot products between all pairs are the same). Consider the two sentences:

> "The dog bit the man."
> "The man bit the dog."

The tokens are the same, but the order completely changes the meaning. The Transformer must know which token is at which position.

The original solution was **sinusoidal positional encoding**, which adds a position-dependent signal directly to the token embeddings:

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

Here $pos$ is the position in the sequence (0, 1, 2, ...) and $i$ is the dimension index (0, 1, ..., $d/2 - 1$). Different dimensions oscillate at different frequencies — dimension 0 has wavelength $2\pi$, dimension $d/2$ has wavelength $2\pi \cdot 10000$. This creates a unique encoding for every position while ensuring that nearby positions have similar encodings.

Why sinusoids? Two elegant properties:

1. **Extrapolation**: the model can handle sequences longer than any seen during training, because the encoding function is defined for any position.
2. **Relative position**: for any fixed offset $k$, $PE_{pos+k}$ can be expressed as a linear function of $PE_{pos}$. This makes it easy for the model to learn relative position relationships.

### Rotary Positional Embedding (RoPE)

Modern LLMs (Llama 2/3, GPT-4, Mistral, DeepSeek) have largely replaced sinusoids with **Rotary Positional Embeddings (RoPE)**, introduced by Su et al. (2021). The core idea is elegant: instead of adding positional information to the token embeddings, **rotate the query and key vectors** by an angle that depends on position.

For a query or key vector $x$ at position $p$, RoPE applies a rotation:

$$
f(x, p) = R_{\Theta, p} \cdot x
$$

where $R_{\Theta, p}$ is a block-diagonal rotation matrix. In 2D blocks:

$$
R_{\Theta, p} = \begin{bmatrix}
\cos(p\theta_0) & -\sin(p\theta_0) & 0 & 0 & \dots \\
\sin(p\theta_0) & \cos(p\theta_0) & 0 & 0 & \dots \\
0 & 0 & \cos(p\theta_1) & -\sin(p\theta_1) & \dots \\
0 & 0 & \sin(p\theta_1) & \cos(p\theta_1) & \dots \\
\vdots & \vdots & \vdots & \vdots & \ddots
\end{bmatrix}
$$

with $\theta_i = 10000^{-2i/d}$.

The dot product between a query at position $m$ and a key at position $n$ then becomes:

$$
q_m \cdot k_n = (R_{\Theta, m} \cdot q)^T (R_{\Theta, n} \cdot k) = q^T R_{\Theta, m-n} \cdot k
$$

Because $R_{\Theta, m}^T R_{\Theta, n} = R_{\Theta, n-m}$, the attention score depends only on the **relative** position $m - n$, not the absolute positions. This is exactly what we want: the model should care about how far apart tokens are, not whether they happen to be at positions 5 and 7 versus positions 105 and 107.

RoPE has been extended with techniques like **YaRN** (Yet another RoPE extensioN) and **NTK-aware scaling** to extend context windows beyond the original training length — Llama 3 supports up to 128K tokens using these methods.

## Multi-Head Self-Attention

This is the heart of the Transformer. The idea is simple: instead of computing a single attention function, compute **$h$ different attention functions in parallel** (one per "head"), each with its own learned projections, and then concatenate the results.

### Scaled Dot-Product Attention (One Head)

Each attention head computes:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

where $Q \in \mathbb{R}^{T \times d_k}$, $K \in \mathbb{R}^{T \times d_k}$, $V \in \mathbb{R}^{T \times d_v}$ are the query, key, and value matrices, and $T$ is the sequence length.

Let us trace through each step:

**Step 1: Project.** For each input token $x_i$, we compute three vectors via learned projection matrices:

$$
q_i = W_Q x_i, \quad k_i = W_K x_i, \quad v_i = W_V x_i
$$

where $W_Q, W_K \in \mathbb{R}^{d_k \times d_{\text{model}}}$ and $W_V \in \mathbb{R}^{d_v \times d_{\text{model}}}$.

**Step 2: Score.** The $T \times T$ matrix $QK^T$ contains the dot product similarity between every pair of positions. Entry $(i,j)$ measures how much token $i$ (as query) should attend to token $j$ (as key).

**Step 3: Scale.** Divide by $\sqrt{d_k}$. Without this, the dot products would grow large in magnitude for high-dimensional $d_k$, pushing softmax into saturated regions where gradients vanish. Scaling brings the variance back to approximately 1.

**Step 4: Softmax.** Apply softmax row-wise. Row $i$ is now a probability distribution: the attention weights $\alpha_{i,1}, \dots, \alpha_{i,T}$ for how much token $i$ attends to each other token.

**Step 5: Weighted sum.** The output for token $i$ is:

$$
\text{output}_i = \sum_{j=1}^{T} \alpha_{ij} v_j
$$

Every output token is a convex combination of all value vectors, where the weights are determined by query-key similarity.

### Multiple Heads

Instead of one set of projections, we use $h$ sets. For head $r$:

$$
\text{head}_r = \text{Attention}(QW_r^Q, KW_r^K, VW_r^V)
$$

Each $W_r^Q, W_r^K \in \mathbb{R}^{d_k \times d_{\text{model}}}$, $W_r^V \in \mathbb{R}^{d_v \times d_{\text{model}}}$.

Typically $d_k = d_v = d_{\text{model}} / h$, so each head processes a lower-dimensional slice. The outputs are concatenated and projected back:

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O
$$

where $W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$.

For Llama 3 8B: $d_{\text{model}} = 4096$, $h = 32$, so $d_k = d_v = 128$. Each head works in a 128-dimensional subspace, and the 32 heads together cover the full 4096 dimensions.

### Why Multiple Heads?

If a single attention function is like having one person read a book, multi-head attention is like having 32 people read the same book simultaneously, each focusing on a different aspect — one tracking character names, another following plot threads, a third noting locations, a fourth tracking emotional arcs. They then combine their findings into a richer understanding.

Empirically, different heads learn distinct roles:

- Some heads track **syntactic dependencies** — for example, subject-verb agreement. In "The keys to the cabinet **are** on the table," a head might learn to connect "keys" (the true subject) to "are" (the verb), ignoring the intervening "to the cabinet."
- Some heads perform **coreference resolution** — connecting pronouns to their referents. For "She poured water from the pitcher until it was empty," a head learns that "it" refers to "pitcher" (not "water"), while for "She poured water from the pitcher until it was full," a different pattern connects "it" to... well, actually neither works perfectly here; the point is that attention weights depend on learned content-based queries and keys, so the model can disambiguate.
- Some heads track **positional relationships** — like "the token two positions before the current one" or "the first token in the sentence."
- Some heads perform **attention sinks** — they learn to attend to the first token (or a special BOS token) to absorb excess attention mass, a phenomenon observed in nearly all trained transformers.

By having many heads, the model can simultaneously represent multiple independent relationship patterns without interference. Each head's limited dimensionality ($d_k = 128$) forces it to specialize, while the concatenation and projection recombine specialized information.

### A Concrete Walkthrough

Let us make this concrete with a small example. Suppose we process the sentence "The cat sat" with $d_{\text{model}} = 4$, $h = 2$ heads ($d_k = 2$), using a single self-attention layer.

After token embedding and positional encoding, we have 3 vectors (one per token), each of dimension 4. The input matrix $X \in \mathbb{R}^{3 \times 4}$.

For head 1, we project into query, key, and value spaces of dimension 2:

$$
Q_1 = X W_1^Q, \quad K_1 = X W_1^K, \quad V_1 = X W_1^V
$$

Computing $Q_1 K_1^T$ gives a $3 \times 3$ score matrix. Suppose head 1 has learned to focus on subject-verb relationships. After softmax, the row for "cat" might give high weight to "sat" (because cats sit) and low weight to "The". The weighted sum for "cat" under head 1 thus carries information about "sat."

Head 2, meanwhile, might focus on article-noun relationships. Its output for "cat" gives high weight to "The" — carrying the information that "the" modifies "cat."

The two heads' outputs are concatenated (back to 4 dimensions) and projected through $W^O$:

$$
\text{MultiHead}(X) = [\text{head}_1; \text{head}_2] W^O
$$

The resulting representations are richer than any single head could produce: the token "cat" now simultaneously knows about its determiner ("The") and its verb ("sat") through different subspaces of its representation.

### The Quadratic Cost

Self-attention's $QK^T$ multiplication is $O(T^2)$ in both compute and memory for a sequence of length $T$. For a short sequence (e.g., 4,096 tokens), this is manageable: $4096^2 \approx 16.7$ million entries per layer, times 32 layers, times batch size. For a long sequence (e.g., 128K tokens), it becomes $128{,}000^2 \approx 16.4$ billion entries per layer — prohibitively expensive.

This quadratic cost is the central engineering challenge of large transformers. It has motivated a zoo of efficient attention variants: **Flash Attention** (tiling the computation to avoid materializing the full attention matrix in HBM, achieving 2–4× speedup), **sparse attention** (only computing attention for local windows + selected global tokens), **linear attention** (reformulating the softmax operation to linearize it), and **Mamba-style state space models** (which replace attention entirely with a recurrent scan that has $O(T)$ cost).

## Residual Connections

After every sublayer — both multi-head attention and the feed-forward network — the Transformer adds a **residual (skip) connection**:

$$
x_{\text{out}} = x_{\text{in}} + \text{Sublayer}(x_{\text{in}})
$$

This simple addition has profound implications.

In a deep network without residual connections, the gradient must flow through every layer sequentially. Each layer is a composition of nonlinear functions, and the gradient at layer $l$ is a product of Jacobians from every deeper layer:

$$
\frac{\partial L}{\partial x_l} = \frac{\partial L}{\partial x_L} \cdot \prod_{k=l+1}^{L} \frac{\partial \text{Sublayer}_k(x_{k-1})}{\partial x_{k-1}}
$$

If any of these Jacobians has singular values less than 1, the gradient shrinks. When you stack 60+ layers (as GPT-4 and DeepSeek V3 do), this product can vanish for even moderate spectral radii.

With residual connections, the forward pass becomes:

$$
x_{\text{out}} = x_{\text{in}} + F(x_{\text{in}})
$$

where $F$ is the sublayer function. The gradient through the residual branch is exactly 1 (the identity), so the gradient flows through the **sum** of two paths:

$$
\frac{\partial L}{\partial x_{\text{in}}} = \frac{\partial L}{\partial x_{\text{out}}} \cdot \left( I + \frac{\partial F}{\partial x_{\text{in}}} \right)
$$

The identity path $I$ ensures that gradients never vanish — at worst, they flow through the identity unchanged. The $F$ path provides the learned transformation. This is why we can train transformers with 100+ layers: the identity path is always open, and gradients can skip any sublayer whose transformation is unhelpful.

Residual connections also solve a practical problem called **representation collapse**. Without them, each layer's output must retain all the information from earlier layers (since there is no other way to propagate it forward), forcing every layer to be a near-identity function. With residuals, a layer can focus on learning just the **delta** — the residual update — while the original representation passes through unchanged.

## Layer Normalization

Training deep neural networks is notoriously sensitive to the scale of activations. Small changes in early layers can produce large shifts in later layers (a phenomenon called **internal covariate shift**), forcing us to use low learning rates that slow training to a crawl.

**Layer normalization** stabilizes training by normalizing the activations across the feature dimension for each token independently:

$$
\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

where $\mu$ and $\sigma^2$ are the mean and variance computed along the feature dimension:

$$
\mu = \frac{1}{d} \sum_{i=1}^{d} x_i, \quad
\sigma^2 = \frac{1}{d} \sum_{i=1}^{d} (x_i - \mu)^2
$$

and $\gamma, \beta \in \mathbb{R}^d$ are learned parameters (gain and bias) that let the model undo the normalization if useful.

Unlike batch normalization (which normalizes across the batch dimension for each feature), layer normalization treats each token independently. This is crucial for sequences of variable length — it works the same way whether a sequence has 10 tokens or 10,000, and it behaves identically at training and inference time.

### Pre-Norm vs. Post-Norm

The original Transformer paper placed layer normalization **after** the residual addition (post-norm):

$$
x_{\text{out}} = \text{LayerNorm}(x_{\text{in}} + \text{Sublayer}(x_{\text{in}}))
$$

Modern LLMs uniformly use **pre-norm**: the normalization is applied **before** the sublayer:

$$
x_{\text{out}} = x_{\text{in}} + \text{Sublayer}(\text{LayerNorm}(x_{\text{in}}))
$$

Why the switch? Pre-norm ensures that the input to every sublayer has stable statistics (zero mean, unit variance), which allows higher learning rates and more reliable training dynamics. Post-norm can cause the residual stream's statistics to drift as layers accumulate, making very deep stacks unstable. With pre-norm, the residual stream can grow in magnitude without bound (which it does — activations tend to increase with depth), but each sublayer sees a well-conditioned input.

DeepSeek V3 and Llama 3 use a further refinement called **RMS Norm** (Root Mean Square Layer Normalization), which drops the mean-centering step:

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \cdot \gamma
$$

This is cheaper (no mean computation, no learned bias $\beta$) and empirically works as well as full layer normalization. The intuition: in a deep transformer, the mean of activations tends to be near zero anyway, so mean-centering is redundant.

## Feed-Forward Network (FFN)

Between attention layers, each token passes through a **position-wise feed-forward network** — a two-layer MLP applied independently to each position:

$$
\text{FFN}(x) = W_2 \cdot \sigma(W_1 x + b_1) + b_2
$$

where $\sigma$ is a non-linear activation function. In the original Transformer, $\sigma = \text{ReLU}$. Modern LLMs use **GELU** (Gaussian Error Linear Unit):

$$
\text{GELU}(x) = x \cdot \Phi(x)
$$

where $\Phi(x)$ is the CDF of the standard normal distribution. A close approximation used in practice:

$$
\text{GELU}(x) \approx 0.5x \left(1 + \tanh\left(\sqrt{2/\pi}(x + 0.044715x^3)\right)\right)
$$

Why GELU over ReLU? GELU is a smooth approximation of ReLU that allows **small negative values** to pass through (instead of being clamped to zero). This subtle difference matters: some information is carried by the "unactivated" neurons, and GELU preserves a gradient for those pathways. Empirically, GELU matches or outperforms ReLU on almost every language modeling benchmark.

The FFN typically expands the dimension by a factor of $r$ (the **FFN ratio**), then projects back. For Llama 3 8B:

- Input dimension $d_{\text{model}} = 4096$
- Hidden dimension $d_{\text{ff}} = 14{,}336$ (≈3.5× expansion)
- Output dimension $d_{\text{model}} = 4096$ (projection back)

The parameter count of a single FFN layer is:

$$
2 \cdot d_{\text{model}} \cdot d_{\text{ff}} = 2 \cdot 4096 \cdot 14336 \approx 117.4 \text{ million}
$$

Across 32 layers, that is $32 \times 117.4M \approx 3.76$ billion parameters — nearly **half** of the entire 8B model.

### What Does the FFN Do?

If attention is the **routing** mechanism (deciding which information to move where), the FFN is the **storage and computation** mechanism (transforming the routed information into a richer representation).

Each FFN can be thought of as a **key-value memory** (a concept from the "Memory in Transformers" literature). The first layer $W_1$ projects the input into a high-dimensional space ($d_{\text{ff}} \gg d_{\text{model}}$), effectively writing to a large associative memory. The GELU activation selects which memory entries are relevant. The second layer $W_2$ reads from this memory back to the model dimension.

Evidence from mechanistic interpretability research (e.g., the work of nostalgebraist, Elhage et al., and Gurnee et al.) suggests that individual FFN neurons can learn highly specific features:

- Some neurons activate for **specific tokens** ("Python", "JavaScript", "Rust").
- Others activate for **concepts** (mathematical reasoning, emotional tone, entities).
- Others detect **syntactic structures** (past tense verbs, plural nouns, relative clauses).

The FFN is where the model's **knowledge** lives, while attention is where the model's **reasoning** (information routing) happens.

### Gated Variants (SwiGLU, GeGLU)

Many modern LLMs (Llama 2/3, PaLM, DeepSeek) use a gated variant of the FFN, most commonly **SwiGLU** (Swish-Gated Linear Unit):

$$
\text{FFN}_{\text{SwiGLU}}(x) = (W_2 \cdot \text{SiLU}(W_1 x + b_1)) \odot (W_3 x + b_3)
$$

This introduces a **third weight matrix** $W_3$ that produces a "gate" — a vector that element-wise multiplies the activated output. The gate controls how much of each neuron's output is allowed through:

$$
\text{output} = \text{activation}(x W_1) \odot (x W_3) \cdot W_2
$$

If the gate value for a particular neuron is near zero, that neuron's contribution is suppressed, even if its activation is high. This gives the model finer control over which features participate in the output.

SwiGLU uses the **SiLU** activation (Sigmoid Linear Unit, also called Swish):

$$
\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

SiLU is a smooth, non-monotonic activation that allows small negative values (like GELU) but with a slightly different shape that empirically works better in gated architectures.

## Causal Masking

In a decoder-only LLM, the model generates text one token at a time, left to right. When predicting token $t$, it must not be allowed to look at tokens $t+1, t+2, \dots, T$ — that would be cheating. The model would learn to "predict" the next token by simply copying it from the input.

To enforce this, we apply a **causal (triangular) mask** to the attention scores before softmax:

$$
M_{ij} = \begin{cases}
0 & \text{if } j \leq i \\
-\infty & \text{if } j > i
\end{cases}
$$

The masked attention computation becomes:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V
$$

When $M_{ij} = -\infty$, $e^{-\infty} = 0$, so the softmax weight for that position is zero. This means token $i$ can only attend to tokens $j \leq i$.

The mask matrix is lower-triangular:

```
Token 0: [ ✓  -∞  -∞  -∞  -∞ ]
Token 1: [ ✓   ✓  -∞  -∞  -∞ ]
Token 2: [ ✓   ✓   ✓  -∞  -∞ ]
Token 3: [ ✓   ✓   ✓   ✓  -∞ ]
Token 4: [ ✓   ✓   ✓   ✓   ✓ ]
```

During training, the entire sequence can be passed through the model in parallel — the mask ensures the model never sees future tokens. During inference, the model processes one token at a time, caching the key and value vectors of previous tokens (this is called the **KV cache**) to avoid recomputing them for every new token.

### The KV Cache

Consider generating a 1000-token response. Without caching, generating token $t$ would require recomputing the full attention over all $t$ previous tokens from scratch — an $O(t^2)$ cost per token, $O(T^3)$ total. With a KV cache:

1. After generating token $t$, we store its key and value vectors for every layer.
2. To generate token $t+1$, we only compute $q_{t+1}$, then attend it against all stored $k_0 \dots k_t$ and $v_0 \dots v_t$.
3. Each generation step is $O(T)$ instead of $O(T^2)$.

The KV cache is typically the memory bottleneck during inference. For a 70B-parameter model with 80 layers, $d_k = 128$, $h = 64$, and a sequence length of 4096, the KV cache for a single request uses:

$$
2 \text{ (key + value)} \times 80 \times 64 \times 128 \times 4096 \times 2 \text{ bytes (FP16)} \approx 10.7 \text{ GB}
$$

This is more memory than the model weights themselves for a single sequence. With a batch size of 32, the cache demands over 340 GB — which is why inference engines use techniques like **multi-query attention (MQA)** and **grouped query attention (GQA)** to reduce KV-cache memory by sharing keys and values across heads.

### Grouped Query Attention (GQA)

Llama 2 70B and Llama 3 use GQA, which partitions heads into groups and shares keys and values within each group. For example, with 32 query heads and 8 key-value heads (GQA-8), each group of 4 query heads shares a single key and value projection. This reduces KV-cache memory by 4× while preserving most of the expressivity of full multi-head attention.

The original multi-head attention uses $h$ separate query, key, and value projections. GQA uses $h$ query projections but only $g$ key and value projections (where $g < h$, and typically $g$ divides $h$):

$$
\text{head}_i = \text{Attention}(QW_i^Q, KW_{\lfloor i \cdot g / h \rfloor}^K, VW_{\lfloor i \cdot g / h \rfloor}^V)
$$

## Output Layer (LM Head)

After passing through all $N$ transformer layers, the final hidden state $h_{\text{final}}$ for the last token position is a rich contextual representation. To convert this into a probability distribution over the next token, we apply:

$$
P(\text{next token}) = \text{softmax}(W_{\text{lm}} \cdot h_{\text{final}})
$$

where $W_{\text{lm}} \in \mathbb{R}^{V \times d_{\text{model}}}$ is the **language modeling head** (also called the unembedding matrix or the output projection).

Each entry of the logits vector $z = W_{\text{lm}} \cdot h_{\text{final}}$ (before softmax) is a score for each token in the vocabulary. In many modern LLMs, $W_{\text{lm}}$ is **tied** (shared) with the embedding matrix $E$, meaning the same matrix is used both for input embeddings and output projections. Weight tying reduces parameter count by $V \times d_{\text{model}}$ (e.g., 525M parameters for Llama 3 8B) and can improve training by enforcing consistency between input and output representations.

The softmax converts logits to probabilities:

$$
P(w_i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}
$$

The model then selects the next token — either greedily (highest probability), by sampling from the distribution (with temperature), or using more sophisticated decoding strategies like top-k or nucleus (top-p) sampling.

### Training Objective

The model is trained on the **next-token prediction** (autoregressive language modeling) objective. Given a sequence of tokens $(t_1, t_2, \dots, t_T)$, the loss is the negative log-likelihood of each token given all previous tokens:

$$
L = -\frac{1}{T} \sum_{i=1}^{T} \log P(t_i \mid t_1, t_2, \dots, t_{i-1})
$$

This is a **causal language modeling** objective — each token predicts only the next one, and gradients flow only from the future prediction to the past context. Yet from this deceptively simple objective, the model somehow learns syntax, semantics, reasoning, world knowledge, and even translation and coding abilities. The Transformer is the vessel that makes this possible.

## Why 96+ Layers Work

You might wonder: why stack 60, 80, or even 100+ layers? What does each layer add?

DeepSeek V3 has 671 billion parameters across 60+ layers. GPT-4 is rumored to have 120+ layers. These are not arbitrarily deep — each layer refines the representation in a hierarchical fashion, much like the layers of the human visual cortex or the successive transformations in a convolutional network:

### Early Layers (1–4): Surface Patterns

The first few layers primarily learn **local syntax and token-level patterns**. They process n-gram statistics, part-of-speech information, and basic morphology. Attention in early layers is often highly local — tokens attend mainly to their immediate neighbors. The FFNs in these layers learn features like "is this token a verb?", "does this word start with a capital letter?", "is this a common English word?"

### Middle Layers (5–20): Semantic Composition

As we go deeper, representations become more abstract and context-dependent. Middle layers learn **semantic roles and predicate-argument structure**. They track entities across the discourse, resolve coreferences, and build sentence-level meaning. Attention spreads out from local windows to longer ranges. Individual heads learn specialized functions: one might track subject-verb agreement across tens of tokens, another might follow a character through an entire paragraph.

Consider the sentence: "The scientist who won the Nobel Prize for her work on CRISPR, **Jennifer Doudna**, gave a lecture yesterday."

An early layer's representation of "her" might be a generic pronoun vector. By the middle layers, attention has connected "her" to "scientist" (which matches in gender and singular number), and by the deeper layers, "her" is fully resolved to "Jennifer Doudna" when that name appears. The representation of "her" at the output of layer 12 is vastly more informative than its input at layer 0.

### Deep Layers (21+): Long-Range Reasoning and Global Coherence

The deepest layers perform the most sophisticated computations: **cross-sentence reasoning, discourse structure, long-range dependencies, and high-level planning**. This is where the model integrates information from across the entire context window to make coherent predictions.

A deep layer might need to track the grammatical subject of a paragraph across multiple sentences, maintain the current topic of discussion, or remember a constraint introduced 10,000 tokens ago. These layers develop attention patterns that span the full context window, with some heads specializing in "retrieving" information from far-away positions.

### Why Depth Helps

The key insight is that each layer refines the representation through the **residual stream** — the sum of all previous layers' outputs. Layer $l$'s output is:

$$
h_l = h_0 + \sum_{k=1}^{l} \text{Sublayer}_k(h_{k-1})
$$

The final representation $h_L$ is the original embedding $h_0$ plus the sum of updates from every layer. Each layer adds a **correction** — transforming the representation from a coarse approximation to an increasingly precise one.

This is similar to how boosting works: each new learner corrects the errors of the ensemble so far. Or, in signal processing terms: the model refines the representation through successive approximations, with early layers capturing the low-frequency (coarse) structure and later layers adding high-frequency (fine-grained) detail.

### What About Saturation?

There is an upper limit to useful depth. Past some point, additional layers begin to have diminishing returns — the representations are already so good that further layers learn mainly to compensate for artifacts created by earlier layers. This is why different model families use different depths:

| Model | Parameters | Layers | $d_{\text{model}}$ |
|-------|-----------|--------|------------------|
| Llama 3 8B | 8B | 32 | 4096 |
| Llama 3 70B | 70B | 80 | 8192 |
| GPT-3 175B | 175B | 96 | 12288 |
| DeepSeek V3 | 671B | 61 (MoE) | 7168 |

Notice that as models scale, depth increases but not linearly with parameters — larger models prefer wider hidden dimensions and more heads rather than arbitrarily more layers. The optimal depth depends on the training data, compute budget, and architectural decisions.

## Summary

The Transformer architecture is a masterwork of design simplicity. Its components — token embeddings, positional encoding, multi-head self-attention, residual connections, layer normalization, feed-forward networks, and the causal language modeling head — each serve a precise purpose. The magic is in how they compose:

- **Embeddings** map discrete tokens into a continuous space where meaning is geometry.
- **Positional encoding** injects order into a permutation-invariant operation.
- **Multi-head attention** routes information between any pair of positions, with each head specializing in a different relationship.
- **Residual connections** keep gradients flowing through 100+ layers.
- **Layer normalization** stabilizes training dynamics.
- **Feed-forward networks** store and transform knowledge.
- **Causal masking** enables autoregressive generation.
- **The LM head** converts hidden states into token probabilities.

The architecture that started as a machine translation model in 2017 now powers systems that can write code, reason about mathematics, plan vacations, diagnose medical conditions, and converse across hundreds of thousands of tokens. Every capability of a modern LLM is ultimately a consequence of this architecture — learned through the simple next-token prediction objective, but made possible by the Transformer's ability to route, transform, and compose information at a scale and depth that was impossible before.
