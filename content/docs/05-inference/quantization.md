---
title: Quantization
description: Reducing model precision from FP32 to INT4 — how LLMs run on consumer hardware.
---

> *"If memory is the wall that keeps LLMs from running on consumer GPUs, quantization is the battering ram — trading a few bits of precision for an order-of-magnitude reduction in footprint."*

A Llama 3 70B model stored in FP16 needs roughly 140 GB of VRAM just to hold the weights. That requires two H100s (80 GB each) or four RTX 6000 Ada cards — hardware that costs tens of thousands of dollars and draws kilowatts of power. The same model in INT4 needs about 35 GB. It fits on a single RTX 4090 (24 GB system memory + 12 GB VRAM with CPU offloading, or comfortably on an A100 40 GB or two 4090s). The compute hardware drops from a server rack to a desktop gaming GPU.

This is not magic. It is quantization — the systematic reduction of numerical precision in model weights and activations. Every LLM deployed in production today uses some form of it. This chapter covers the how and why, from the number formats involved through the algorithms that make 4-bit inference practical.

## Why Quantize?

The primary motivation for quantization is **memory bandwidth**. Inference on modern LLMs is almost entirely bandwidth-bound — the GPU spends most of its time moving weights from VRAM to compute units, not actually computing. Cutting the precision of each weight in half roughly doubles the number of weights you can move per second, directly increasing token throughput.

Consider a 70B-parameter model running on an NVIDIA RTX 4090, which has a memory bandwidth of roughly 1 TB/s. In FP16, each weight is 2 bytes, so loading all 140 GB of weights takes about 140 milliseconds. At 8 tokens per generated token (typical memory-bound decode), you get roughly 8 tokens per second. In INT4, each weight is 0.5 bytes — 35 GB loads in 35 milliseconds. Throughput jumps to roughly 32 tokens per second. That is a 4× improvement from precision reduction alone.

The second motivation is **capacity**. Without quantization, the largest model that fits on a single consumer GPU is roughly 13B parameters (24 GB / 2 bytes per weight ≈ 12B, accounting for activations and KV cache overhead). With 4-bit quantization, a 70B model becomes feasible. The entire ecosystem of local LLM inference — Ollama, llama.cpp, LM Studio — exists because quantization makes consumer hardware viable.

The cost is **quality**. Reducing precision introduces noise — the quantized weights are approximations of the original values. In practice, the degradation at 4-bit is small: typically less than 1% on standard benchmarks like MMLU, and often imperceptible in qualitative use. At 3-bit and 2-bit, the tradeoff becomes steeper, and specialized techniques are needed to maintain coherence.

## Number Formats

To understand quantization, we need to understand what we are leaving behind.

### IEEE 754 Floating Point

The standard floating-point representation divides a fixed number of bits into three fields:

$$
\text{value} = (-1)^s \times 2^{e - \text{bias}} \times (1 + m)
$$

where $s$ is the sign bit (1 bit), $e$ is the exponent (biased), and $m$ is the mantissa (fractional part).

**FP32** (32-bit, 1-8-23): The standard single-precision float. 8 exponent bits give a dynamic range of roughly $10^{\pm 38}$. 23 mantissa bits give about 7 decimal digits of precision. Used in training as the master copy of weights.

**FP16** (16-bit, 1-5-10): Half-precision. 5 exponent bits cover roughly $10^{\pm 4}$. 10 mantissa bits give about 3 decimal digits. Used extensively in inference because it halves memory compared to FP32 with negligible quality loss for most models.

**BF16** (16-bit, 1-8-7): Brain Floating Point, developed by Google. Keeps the same 8 exponent bits as FP32, sacrificing mantissa bits (7 instead of 23). This preserves dynamic range at the cost of precision. Crucially, a BF16 number can represent the same range of magnitudes as FP32 — important for training stability — but with less precision between values. BF16 is the default training format for most modern LLMs.

### Integer Formats

**INT8** (8-bit): 256 discrete levels (signed: -128 to 127; unsigned: 0 to 255). Maps the range of the original floating-point tensor linearly into these 256 bins. At 8-bit, quality loss is often negligible — many models can be run at INT8 with no measurable degradation.

**INT4** (4-bit): 16 discrete levels (signed: -8 to 7; unsigned: 0 to 15). This is the current sweet spot for LLM inference. The compression ratio (4× vs FP32, 2× vs FP16) is large enough to enable consumer-hardware inference, while the quality loss remains acceptable for most applications.

**INT2 / ternary / binary** (1-2 bits): Experimental territory. At 2 bits, there are only 4 levels — essentially two bits of information per weight. Techniques like QuIP# and AQLM use sophisticated codebook methods to make this viable, but quality loss is significant and not yet production-ready for general-purpose models.

The key insight behind quantization is that **neural network weights do not need the full dynamic range of floating point**. A well-trained model's weights typically fall in a relatively narrow range (say, $[-2.0, 2.0]$), and small perturbations are often tolerable because the network has redundant capacity. We are not encoding scientific measurements requiring 7 decimal digits — we are encoding learned correlations that have substantial noise tolerance.

## Weight Quantization

The fundamental operation of quantization is a rounding-based map from a continuous range to a discrete set of levels.

### Uniform Affine Quantization

The standard formulation, called **uniform affine quantization** (or asymmetric quantization), is:

$$
w_q = \text{round}\left(\frac{w}{s}\right) + z
$$

where:

- $w$ is the original floating-point weight
- $w_q$ is the quantized integer (usually INT4 or INT8)
- $s$ is the **scale factor** — the size of each quantization bin
- $z$ is the **zero point** — the integer value corresponding to zero in the original range

The scale factor is computed from the range of the weights:

$$
s = \frac{\max(w) - \min(w)}{2^b - 1}
$$

where $b$ is the number of bits (e.g., $b = 4$ gives 16 levels). The zero point is:

$$
z = \text{round}\left(-\frac{\min(w)}{s}\right)
$$

For symmetric quantization (common in inference), we assume the range is symmetric around zero ($\max(w) = -\min(w)$) and $z = 0$, simplifying to:

$$
w_q = \text{round}\left(\frac{w}{s}\right), \quad s = \frac{\max(|w|)}{2^{b-1} - 1}
$$

### Dequantization

To use the quantized weights in computation, we approximate the original value:

$$
w_{\text{approx}} = s(w_q - z)
$$

The error introduced by quantization is:

$$
\epsilon = w - w_{\text{approx}} = w - s\left(\text{round}\left(\frac{w}{s}\right)\right)
$$

This is bounded by $\pm s/2$ — the rounding error. The key lever for controlling error is the scale factor $s$: a smaller $s$ (finer granularity) means less error. But a smaller $s$ also means more bits or a narrower range, which risks clipping outliers.

### Clipping

An alternative to min-max range is **clipping** — we choose a range $[\alpha, \beta]$ that excludes extreme outliers:

$$
s = \frac{\beta - \alpha}{2^b - 1}, \quad
w_{\text{clipped}} = \text{clip}(w, \alpha, \beta)
$$

Values outside $[\alpha, \beta]$ are clamped to the boundary. This introduces clipping error but potentially reduces rounding error for the bulk of weights. Finding optimal clipping thresholds is a core problem in PTQ (Post-Training Quantization). A common approach is to minimize the mean squared error:

$$
\argmin_{\alpha, \beta} \mathbb{E}\left[ (w - \text{deq}(\text{quant}(w, \alpha, \beta)))^2 \right]
$$

## Quantization Granularity

The granularity at which scale factors and zero points are computed directly determines the accuracy-efficiency tradeoff.

### Per-Tensor Quantization

One scale factor $s$ and one zero point $z$ for the entire weight matrix. This is the simplest and most efficient approach — minimal overhead, just two scalar values per layer. However, if different rows or columns of the matrix have very different ranges, the scale factor must be large enough to cover the extreme values, and precision is wasted on the narrower ranges.

### Per-Channel Quantization

One scale factor per output channel (i.e., per row of the weight matrix, since the weight matrix for a linear layer is $\mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$). This captures the fact that different output channels often have different weight distributions. It is the most common choice for GPU-optimized quantization (GPTQ, AWQ). Overhead: one scalar per output dimension (e.g., 4096 scales for a 4096-dimensional layer), which is negligible relative to the weight data.

### Per-Group Quantization (GGML)

One scale factor for every $g$ consecutive weights, where $g$ is typically 32, 64, or 128. This is the approach used by GGML/GGUF (the format underlying llama.cpp). Group quantization is finer than per-channel (which groups an entire channel together) but coarser than per-element. The overhead is $1/g$ extra scalars per weight.

For a group size of 32, the overhead is 1 scale per 32 weights. At 4-bit, the total becomes $4 + 16/g$ bits per weight on average (where 16-bit or 32-bit scale factors are used). This is why GGML formats report sizes like "4.5 bits per weight" — the scale overhead is included.

The optimal group size is a tradeoff. Smaller groups give better accuracy but increase memory overhead and reduce the efficiency of matrix multiplication kernels (because each group has its own scale, adding dequantization work).

### Comparison

| Granularity | Overhead | Accuracy | Compute Overhead | Used By |
|-------------|----------|----------|------------------|---------|
| Per-tensor | 2 scalars per layer | Lowest | Minimal | Simple baselines |
| Per-channel | $d_{\text{out}}$ scalars per layer | Good | Low | GPTQ, AWQ |
| Per-group (g=32) | 1 scale per 32 weights | Best | Medium | GGML/GGUF |

The rule of thumb: finer granularity always improves accuracy but increases the cost of dequantization. For matrix-multiply-bound operations (like prompt processing), per-channel is preferred because the dequantization overhead is amortized over large matrix operations. For memory-bound operations (like autoregressive decode), per-group can be beneficial because the smaller scale overhead means more weights fit in cache.

## Post-Training Quantization (PTQ)

PTQ applies quantization after the model is fully trained. No additional training is required — just a calibration step using a small dataset (typically 128–1024 samples from the training corpus).

### Round-to-Nearest (RTN)

The simplest PTQ method: quantize each weight to its nearest representable value using the formulas above. No optimization, no calibration. RTN works well at 8-bit but degrades significantly below 6-bit for most models. The problem is that rounding errors accumulate across layers — a small error in an early layer can be amplified through subsequent layers.

### GPTQ

GPTQ (Frantar et al., 2022) improves on RTN by using approximate second-order (Hessian) information to choose which weights to round in which direction. The core insight: not all weights contribute equally to the output, so rounding error should be minimized in a way that accounts for correlation between weights.

The optimization objective is:

$$
\argmin_{w_q} \mathbb{E}_{x \sim \mathcal{D}}\left[ \| Wx - \text{deq}(w_q)x \|^2 \right]
$$

where $W$ is the original weight matrix, $w_q$ is the quantized version, and $x$ is sampled from a calibration dataset. The expectation over $x$ captures the distribution of inputs the layer actually sees.

The algorithm proceeds column-by-column through the weight matrix, using the Hessian $H = 2XX^T$ (computed from the calibration data's activations) to select the optimal quantization for each column, then updating the remaining unquantized columns to compensate for the quantization error. This "optimal brain quantization" approach is related to Optimal Brain Damage (LeCun et al., 1990) and Optimal Brain Surgeon (Hassibi & Stork, 1993).

In practice, GPTQ achieves near-lossless 4-bit quantization for most LLMs with a calibration set of 128 sequences. It is the most widely used PTQ method and is supported by all major inference frameworks (AutoGPTQ, vLLM, TGI).

### AWQ

AWQ (Activation-Aware Weight Quantization, Lin et al., 2023) takes a different approach. Instead of optimizing the quantized weights directly, it identifies "salient" weights — weights whose corresponding activations have large magnitudes — and preserves them at higher precision.

The insight is that not all channels are equally important. Channels with large activation magnitudes carry more information and are more sensitive to quantization error. AWQ identifies these channels (typically about 1% of all weights) and keeps them at FP16, while quantizing the rest to INT4.

The key innovation is the **per-channel scaling** approach: instead of literally keeping some weights at high precision (which would break the efficient matrix multiply), AWQ multiplies the entire input by a per-channel scaling factor that effectively amplifies the important channels, then divides the output by the same factor. This makes the quantized representation focus its limited precision on the important values.

AWQ achieves slightly better accuracy than GPTQ for most models, especially at very low bit widths (3-bit and 4-bit). It also supports a faster quantization process since it does not require the iterative Hessian-based optimization of GPTQ.

## Quantization-Aware Training (QAT)

PTQ is fast and convenient, but it leaves accuracy on the table. Quantization-Aware Training (QAT) incorporates quantization into the training process itself, allowing the model to learn to be robust to quantization error.

### Fake Quantization

QAT works by inserting **fake quantization** operations into the forward pass during training:

$$
\hat{w} = \text{deq}(\text{quant}(w))
$$

The forward pass uses quantized-then-dequantized weights, which is mathematically equivalent to what inference will do. The backward pass, however, needs to compute gradients through this non-differentiable operation. This is handled by the **Straight-Through Estimator (STE)**.

### Straight-Through Estimator

The rounding operation $\text{round}(\cdot)$ has zero derivative almost everywhere (it is piecewise constant). STE approximates the gradient by treating the quantization operation as the identity function in the backward pass:

$$
\frac{\partial L}{\partial w} \approx \frac{\partial L}{\partial \hat{w}} \cdot \frac{\partial \hat{w}}{\partial w} \approx \frac{\partial L}{\partial \hat{w}} \cdot 1
$$

More formally: during backpropagation, the gradient passes through the quantize-dequantize operation unchanged, as if the operation was the identity:

$$
\frac{\partial L}{\partial w} \approx \frac{\partial L}{\partial \hat{w}} \quad \text{where} \quad \hat{w} = s\left(\text{round}\left(\frac{w}{s}\right) - z\right)
$$

This approximation works surprisingly well in practice because the quantized values are close to their continuous counterparts (error is at most $s/2$), so the true gradient would be close to the STE estimate.

### Training Scheme

QAT typically proceeds in two stages:

1. **Pre-training or fine-tuning in full precision** — train the model to convergence normally.
2. **QAT fine-tuning** — insert fake quantization, optionally freeze all weights except scale factors, and train for a small number of additional steps (typically 1-10% of the original training budget).

The scale factors $s$ and zero points $z$ can themselves be learned parameters, initialized from the min-max range of the weights and fine-tuned through gradient descent. This is sometimes called **learned step size quantization** (LSQ).

### QAT vs. PTQ

| Property | PTQ | QAT |
|----------|-----|-----|
| Training required | No | Yes (small amount) |
| Calibration data | 128-1024 samples | Full training data desirable |
| 4-bit accuracy | Good (≤ 1% perplexity increase) | Excellent (often < 0.5%) |
| 3-bit accuracy | Degraded (2-5% perplexity increase) | Viable (1-3% increase) |
| 2-bit accuracy | Poor | Possible with specialized methods |
| Time cost | Minutes | Hours to days |
| Adoption | Production standard | Research frontier |

For most practical deployments at 4-bit, PTQ is sufficient. For sub-4-bit quantization or models that are particularly sensitive to precision, QAT is worth the additional cost.

## KV Cache Quantization

So far we have discussed quantizing model **weights** — the parameters learned during training. But during inference, the transformer architecture also stores a **KV cache**: the keys and values from each attention layer for every token processed so far. This cache grows linearly with sequence length and is often the dominant memory cost for long-context inference.

A Llama 3 70B model with 80 layers and a batch size of 1 generates a KV cache of roughly:

$$
2 \times 80 \times 4096 \times d_{\text{head}} \times n_{\text{heads}} \times 2 \text{ bytes}
$$

For a 4096-token context, that is about 5-10 GB in FP16. At 128K tokens (the maximum for many modern models), the KV cache alone exceeds 150 GB — more than the weights. Quantizing the KV cache is essential for long-context inference on consumer hardware.

### KIVI

KIVI (Liu et al., 2023) is a leading method for 4-bit KV cache quantization. It applies different quantization strategies to keys and values:

**Keys** use per-channel quantization. The key matrix $K \in \mathbb{R}^{n_{\text{heads}} \times d_{\text{head}}}$ is quantized with one scale per channel (head dimension):

$$
s_k^{(i)} = \frac{\max(K_{:, i}) - \min(K_{:, i})}{2^{b-1} - 1}
$$

where $K_{:, i}$ is the $i$-th column of the key matrix (across all tokens). This is effective because the distribution of key values varies substantially across different attention heads and dimensions.

**Values** use per-token quantization. Each token's value vector is quantized independently:

$$
s_v^{(t)} = \frac{\max(v^{(t)}) - \min(v^{(t)})}{2^{b-1} - 1}
$$

This asymmetry is motivated by observation: key distributions are stable across tokens (making per-channel effective), while value distributions vary significantly by token (making per-token necessary for accuracy).

With KIVI, the KV cache overhead is reduced by roughly 4× (8-bit to 2-bit equivalent, accounting for the additional scale storage). For a 128K-token context, the KV cache drops from 150 GB to roughly 40 GB — still large, but feasible on an A100 80 GB or multiple consumer GPUs.

### Group Query Attention and KV Cache

Modern models like Llama 3 and Mistral use **Grouped Query Attention (GQA)** , where multiple query heads share the same key-value head. GQA naturally reduces the KV cache size by a factor equal to the number of query heads per KV head (typically 4-8×). Combined with quantization, the savings compound: GQA gives a 4× reduction in KV cache elements, and INT4 gives another 4× reduction in bits per element, for a 16× total reduction versus standard multi-head attention in FP16.

## Modern Formats

The practical deployment of quantization depends on file formats that encode both the quantized weights and the metadata (scale factors, group sizes, quantization schemes) needed to dequantize them at runtime.

### GGUF

GGUF (GPT-Generated Unified Format) is the format used by llama.cpp and its ecosystem (Ollama, LM Studio, text-generation-webui). It supports a rich variety of quantization types:

- **Q4_0**: 4-bit, symmetric, per-group (g=32), no zero point
- **Q4_K_M**: 4-bit, the "K-quant" variant with importance-based mixed precision — some rows get more bits than others based on their sensitivity
- **Q5_0**, **Q5_K_M**: 5-bit variants for higher quality
- **Q2_K**, **Q3_K**: Lower-bit variants for aggressive compression
- **IQ4_NL**, **IQ3_S**: Importance-aware quantizations using lookup tables

The K-quant family (Q4_K_M, Q5_K_M) is especially interesting: it uses a sensitivity metric to allocate bits unevenly across rows, giving more bits to rows that matter more. This achieves near-lossless quality at 4.5 bits per weight on average.

GGUF is the format of choice for local/consumer inference because of its broad hardware support and frequent updates.

### GPTQ

GPTQ is the most widely used GPU-optimized format. The quantized weights are stored in a format designed for efficient execution on NVIDIA GPUs using CUDA kernels. Key characteristics:

- **Groups**: Typically groups of 128 weights share a scale and zero point
- **Reorder**: Weights are reordered to optimize memory access patterns
- **Packing**: 4-bit weights are packed into 32-bit integers (8 weights per int32)

GPTQ models are loaded by AutoGPTQ, vLLM, TGI, and ExLlama. The format is less flexible than GGUF (you must choose quantization parameters at quantization time), but it offers better GPU performance for batch inference and serving.

### AWQ

AWQ models are structurally similar to GPTQ (group-wise 4-bit with 128-group size) but with the activation-aware scaling discussed above. The format includes additional scale factors that adjust channel magnitudes before quantization. AWQ achieves slightly better accuracy than GPTQ for the same bit width and is supported by vLLM, TGI, and AWQ-native kernels.

### Bitsandbytes

Bitsandbytes is the quantization library integrated into Hugging Face Transformers. It introduces two unique formats:

- **NF4** (Normal Float 4): A 4-bit format where the quantization levels are spaced non-uniformly, following a normal distribution. Since neural network weights are approximately normally distributed, NF4 allocates more levels near zero (where most weights cluster) and fewer at the tails. This improves signal-to-noise ratio for the bulk of weights.

- **FP4**: A standard 4-bit floating-point format with 1 sign bit, 2 exponent bits, and 1 mantissa bit. Dynamically similar to FP16 but with only 4 bits.

Bitsandbytes also pioneered **8-bit optimizers** (AdamW in 8-bit) and **QLoRA** — a method for fine-tuning quantized 4-bit models using low-rank adapters, which has become one of the most popular approaches for LLM fine-tuning on consumer GPUs.

### QuIP and QuIP#

QuIP (Chee et al., 2023) and QuIP# (Tseng et al., 2024) are recent methods focused on extreme compression (2-3 bits). They use:

- **Lattice codebooks**: Instead of uniform quantization bins, weights are quantized to the nearest point in a structured lattice (E8 in QuIP#). This allows more efficient packing of information per bit.
- **Incoherence processing**: A random orthogonal transformation is applied to the weights before quantization, making the distribution more uniform and less sensitive to individual weight errors.

QuIP# achieves 2-bit quantization with quality comparable to 4-bit uniform methods — a remarkable result, though the runtime overhead of the incoherence transform makes it slower than simpler formats for production use.

### Choosing a Format

| Format | Best Bit Width | Accuracy | GPU Speed | CPU Speed | Hardware |
|--------|---------------|----------|-----------|-----------|----------|
| GGUF (Q4_K_M) | 4-5 bit | Excellent | Good | Excellent | Any |
| GPTQ | 3-4 bit | Good | Excellent | Poor | NVIDIA GPU |
| AWQ | 4 bit | Excellent | Excellent | Poor | NVIDIA GPU |
| NF4 (bnb) | 4 bit | Good | Good | N/A | NVIDIA GPU |
| QuIP# | 2-3 bit | Very Good | Fair | N/A | NVIDIA GPU |

**Rule of thumb**: For local/desktop inference (single user, CPU or mixed offloading), use GGUF Q4_K_M. For server GPU inference (high throughput, batch serving), use AWQ or GPTQ at 4-bit. For the highest quality at the tightest memory budget, explore 3-bit methods like Q3_K_M or QuIP#.

## Real-World Impact

Quantization has reshaped the LLM hardware landscape. Here is what is practically achievable as of 2025:

### Consumer GPU Capabilities

| GPU | VRAM | Max Model (FP16) | Max Model (4-bit) | Typical INT4 Token Rate |
|-----|------|-------------------|-------------------|------------------------|
| RTX 4090 | 24 GB | 13B | 70B | 30-40 tok/s |
| RTX 4080 | 16 GB | 8B | 30B* | 20-30 tok/s |
| RTX 3090 | 24 GB | 13B | 70B | 20-30 tok/s |
| RTX 3060 | 12 GB | 6B | 20B* | 10-15 tok/s |
| Mac M2 Ultra | 192 GB (unified) | 96B | 405B* | 10-20 tok/s |

*\*With some CPU offloading for the KV cache at longer contexts.*

The ability to run a 70B model on a The ability to run a 70B model on a $1,600 consumer GPU is entirely a quantization story. Without it, that same hardware maxes out at 13B parameters.

### Quality Degradation

The critical question: how much quality do we lose?

Published benchmarks consistently show that **4-bit quantization degrades model performance by less than 1% on standard academic benchmarks** (MMLU, HellaSwag, ARC, GSM8K). The degradation for 8-bit is essentially zero. At 3-bit, degradation is 1-3%, and at 2-bit, 3-10%, depending on the method and model.

| Bit Width | Perplexity Increase (WikiText-2, 7B model) | MMLU Drop | Method |
|-----------|---------------------------------------------|-----------|--------|
| FP16 (baseline) | 0.00 | 0.0% | — |
| INT8 | +0.01 | &lt;0.1% | RTN |
| INT4 (GPTQ) | +0.10-0.30 | 0.3-0.8% | GPTQ |
| INT4 (AWQ) | +0.05-0.20 | 0.2-0.5% | AWQ |
| INT3 (GPTQ) | +0.50-2.00 | 1-3% | GPTQ |
| INT2 (QuIP#) | +1.00-4.00 | 3-10% | QuIP# |

The perplexity increase is small at 4-bit because LLMs are massively overparameterized — they have far more capacity than needed to fit the training data, and much of that capacity is redundant. Quantization prunes this redundancy without meaningfully affecting the signal.

### Practical Observations

**Qualitatively, 4-bit versus 16-bit is difficult to distinguish** in chat interactions, creative writing, or code generation. The model's behavior, personality, and knowledge are preserved. The difference becomes noticeable only in tasks requiring precise numerical reasoning, long-range coherence in very long contexts, or when the model is pushed to the edge of its capabilities.

**FP8 training** has become the industry standard for pre-training (using FP8 with transformer engine on H100 GPUs), and INT4 inference is the standard for deployment. The industry has largely converged on the principle that training can tolerate slightly more precision loss than inference — FP8 for training, INT4 for inference — and both are now considered mature technologies.

**The frontier is 2-bit and ternary quantization.** Methods like QuIP#, AQLM (Additive Quantization of Language Models), and BitNet (1.58-bit ternary) promise another 2× compression, which would enable 70B models on 12 GB GPUs and 405B models on consumer hardware. These methods are not yet production-ready but represent the next frontier in model compression.

## Summary

Quantization is the practical technology that makes LLMs accessible on consumer hardware. By reducing weights from 16 bits to 4 bits, we achieve 4× compression with less than 1% quality degradation. Key takeaways:

- **Memory is the bottleneck** for LLM inference, not compute — quantization directly addresses this.
- **INT4 with group-wise or channel-wise quantization** is the current standard, offering a compelling accuracy-speed tradeoff.
- **GPTQ and AWQ lead the PTQ space** for GPU inference, while **GGUF dominates** the local/ecosystem.
- **KV cache quantization** is essential for long-context inference, with methods like KIVI providing 4× compression.
- **QAT remains better than PTQ** at very low bit widths, but PTQ is sufficient for 4-bit deployment.
- **Sub-4-bit methods** (QuIP#, AQLM) are the research frontier, promising another 2× compression.

The bottom line: if you are running an LLM in production or on your desktop, you are almost certainly using quantization — even if you did not know it.
