---
title: Llama
description: Meta's open-weight LLM family that democratized AI research.
---

> *"Open-source AI ensures that a large number of people around the world have access to the benefits and opportunities that AI can provide."* — Meta AI

Llama is a family of large language models developed by **Meta AI** (formerly Facebook AI Research, FAIR). It began as an internal research project and grew into the most influential open-weight LLM family in existence — the undisputed foundation upon which thousands of fine-tuned models, LoRA adapters, and research projects have been built.

Where other frontier labs treat model weights like crown jewels, Meta has released Llama weights under permissive licenses, sparking a revolution in open-weight AI research. The Llama lineage — from Llama 1 in February 2023 to Llama 4 in 2025 — charts a trajectory of relentless architectural refinement, massive data scaling, and an expanding commitment to openness that has reshaped the entire AI landscape.

---

## Llama 1 & 2

### Llama 1 (February 2023)

Llama 1 was Meta's entry into the large language model race, and it immediately set a new standard for what open-weight models could achieve. Released in February 2023, Llama 1 was notable not for architectural novelty but for **training efficiency** — it was trained on significantly more tokens than typical for its parameter counts, demonstrating that smaller models trained on more data could match the performance of much larger models trained on less data.

Llama 1 came in four sizes:

| Model | Parameters | Layers | Heads | Hidden Dim | Training Tokens |
|-------|-----------|--------|-------|-----------|-----------------|
| Llama 1 7B | 6.7B | 32 | 32 | 4096 | 1.0T |
| Llama 1 13B | 13.0B | 40 | 40 | 5120 | 1.0T |
| Llama 1 30B | 32.5B | 60 | 52 | 6656 | 1.4T |
| Llama 1 65B | 65.2B | 80 | 64 | 8192 | 1.4T |

The key insight behind Llama 1 was **training beyond Chinchilla-optimal**. The Chinchilla scaling laws (Hoffmann et al., 2022) prescribe a ratio of approximately 20 training tokens per parameter for optimal compute efficiency:

$$
N_\\text{opt} \\approx \\frac{C}{6 \\cdot \\text{FLOPs/token}} \\quad\\text{or equivalently}\\quad D_\\text{opt} \\approx 20 \\cdot N
$$

According to this law, a 7B parameter model should be trained on roughly 140B tokens for optimal FLOP efficiency. Llama 1 trained its 7B model on **1.0T tokens** — over 7× the Chinchilla recommendation. This was a deliberate bet: spend more compute on training than the scaling laws suggest is "optimal," and get a model that punches far above its weight class at inference time.

The bet paid off. Llama 1 13B matched GPT-3 (175B) on many benchmarks. Llama 1 65B was competitive with Chinchilla (70B) and PaLM (540B). The release proved that **inference quality, not training FLOP efficiency, is what matters for users** — a lesson that every subsequent Llama release would double down on.

Llama 1 was released under a **non-commercial research license**, limiting its use to academic research. Despite this restriction, it became an instant phenomenon in the open-weight community, spawning thousands of fine-tuned variants.

### Llama 2 (July 2023)

Llama 2 arrived just five months later with significant upgrades:

- **Larger scale**: up to 70B parameters
- **More data**: 2 trillion tokens (40% more than Llama 1's largest model)
- **40% longer context**: 4096 tokens (up from 2048)
- **Safety fine-tuning**: RLHF-based harmlessness training
- **Chat-optimized variant**: Llama 2 Chat, fine-tuned for dialogue
- **Commercial license**: Meta shifted to a commercial-use license, vastly expanding adoption

The training data for Llama 2 consisted of publicly available sources, with an emphasis on quality filtering:

| Data Source | Proportion | Sampling Strategy |
|------------|-----------|------------------|
| CommonCrawl | 67% | Deduplicated, quality-filtered |
| C4 | 15% | Additional web text |
| Wikipedia | 4.5% | Multilingual, high-quality |
| Books | 4.5% | Fiction and non-fiction |
| Code (GitHub) | 4.5% | Permissively licensed |
| Academic (arXiv) | 2.5% | STEM papers |
| Other | 2.0% | StackExchange, other curated |

Llama 2 introduced **Grouped-Query Attention (GQA)** in the 70B model only, reducing the KV cache size without significant quality degradation. The 7B and 13B variants used standard multi-head attention. This design choice — reserving GQA for only the largest model — reflected both engineering pragmatism (the KV cache savings matter most at scale) and the fact that GQA was still being validated as a drop-in replacement.

The **Llama 2 Chat** models were fine-tuned using a multi-stage pipeline:

1. **Supervised fine-tuning (SFT)** on ~27,000 carefully curated dialogue examples
2. **Rejection sampling** — generating multiple responses and keeping the best (judged by a reward model)
3. **Proximal Policy Optimization (PPO)** — standard RLHF with a learned reward model

The reward model training used a safety-preference dataset of over 1 million binary comparisons, annotated by human raters. Meta published detailed safety evaluations alongside the model, including red-teaming results and refusal-rate analyses.

Llama 2 was a watershed moment. It was the first genuinely capable open-weight model that could be used commercially, and it quickly became the default base model for fine-tuning across the industry.

---

## Llama 3 & 3.1

Released in two waves — Llama 3 in April 2024 and Llama 3.1 in July 2024 — this generation represented a monumental leap. Where Llama 2 was competitive with GPT-3.5, Llama 3 was designed to challenge GPT-4.

### The Three Sizes

| Model | Parameters | Layers | Heads | KV Heads | Hidden Dim | Training Tokens |
|-------|-----------|--------|-------|----------|-----------|-----------------|
| Llama 3 8B | 8.0B | 32 | 32 | 8 | 4096 | 15T |
| Llama 3 70B | 70.6B | 80 | 64 | 8 | 8192 | 15T |
| Llama 3.1 405B | 405B | 126 | 128 | 16 | 16384 | 15.6T |

The headline number is the **15 trillion training tokens** — roughly 1000× the Chinchilla-optimal token count for a model of this size. This is the most extreme departure from the scaling laws ever published by a frontier lab, and it is the defining architectural philosophy of the Llama lineage.

### Why 15 Trillion Tokens?

The Chinchilla scaling law predicts optimal performance at roughly $D_\\text{opt} \\approx 20N$ tokens. For Llama 3 8B, that would be 160B tokens — yet Meta trained on **15.6T**, over **97× more**. For the 405B model, Chinchilla-optimal would be 8.1T tokens — and Meta stopped at 15.6T only because they ran out of data, not because the model was saturated.

The reasoning is subtle and crucial for understanding the Llama approach:

**The Chinchilla law optimizes for training FLOP efficiency** — it answers the question: "For a fixed compute budget, what model size and data ratio yields the lowest training loss?" But training loss is a proxy, not the goal. The real objective is **inference quality**: how good is the model at answering questions, writing code, and reasoning?

Meta's finding was that training far beyond the Chinchilla-optimal point yields models that are **substantially better at inference** — even though the training FLOPs are "wasteful" by the scaling-law metric. The model internalizes vastly more knowledge, patterns, and linguistic nuance when it sees 15 trillion tokens instead of 160 billion.

Formally, suppose the loss scales as a power law in both parameters $N$ and data $D$:

$$
L(N, D) = \\frac{A}{N^{\\alpha}} + \\frac{B}{D^{\\beta}} + L_\\infty
$$

Chinchilla minimizes $L(N, D)$ subject to a compute budget $C \\approx 6ND$. Llama 3 instead minimizes $L(N, D)$ subject to a fixed $N$ — keeping the model size fixed and spending whatever compute is needed to drive $B/D^{\\beta}$ to near-zero. The result is a model that has effectively exhausted its knowledge capacity — further data provides diminishing returns because the model has already absorbed nearly everything its architecture can hold.

### Architecture Details

**Grouped-Query Attention (GQA)** is used across all three sizes — a departure from Llama 2, where only the 70B model had it. The KV-head configurations are:

- **8B**: 32 query heads, 8 KV heads (4:1 ratio)
- **70B**: 64 query heads, 8 KV heads (8:1 ratio)
- **405B**: 128 query heads, 16 KV heads (8:1 ratio)

The KV cache size for a standard multi-head attention layer is:

$$
\\text{KV cache}_{\\text{MHA}} = 2 \\cdot n_\\text{layers} \\cdot n_\\text{heads} \\cdot d_\\text{head} \\cdot \\ell \\quad \\text{(per sequence)}
$$

With GQA at an 8:1 ratio, the KV cache is reduced by a factor of 8:

$$
\\text{KV cache}_{\\text{GQA}} = 2 \\cdot n_\\text{layers} \\cdot \\frac{n_\\text{heads}}{8} \\cdot d_\\text{head} \\cdot \\ell
$$

For the 405B model with a batch size of 16 and 128K context length, this saves **over 80 GB of memory** — the difference between fitting on a single node and requiring multi-node inference.

**Rotary Position Encoding (RoPE)** is used in all three sizes, with the base frequency scaled to handle the 128K context window. RoPE encodes position by rotating the query and key vectors by an angle proportional to the position:

$$
\\text{RoPE}(x_p) = R_\\Theta(p) \\cdot x_p
$$

Where $R_\\Theta(p)$ is a block-diagonal rotation matrix:

$$
R_\\Theta(p) = \\begin{pmatrix}
\\cos p\\theta_1 & -\\sin p\\theta_1 & 0 & \\cdots & 0 \\\\
\\sin p\\theta_1 & \\cos p\\theta_1 & 0 & \\cdots & 0 \\\\
0 & 0 & \\cos p\\theta_2 & \\cdots & -\\sin p\\theta_{d/2} \\\\
\\vdots & \\vdots & \\vdots & \\ddots & \\vdots \\\\
0 & 0 & 0 & \\cdots & \\cos p\\theta_{d/2}
\\end{pmatrix}
$$

The frequencies $\\theta_i$ are typically set to:

$$
\\theta_i = \\frac{1}{\\text{base}^{2i/d}}
$$

For Llama 3 with 128K context, the RoPE base frequency was increased to 500,000 (from the standard 10,000), allowing the model to distinguish positions over a much longer range without requiring full position interpolation.

**SwiGLU activation** replaces the standard ReLU or GELU in the feed-forward network:

$$
\\text{FFN}_{\\text{SwiGLU}}(x) = (\\text{Swish}_1(xW_1) \\odot xW_2) W_3
$$

Where $\\text{Swish}_1(x) = x \\cdot \\sigma(x)$ and $\\odot$ is element-wise multiplication. SwiGLU consistently outperforms GELU and ReLU at the same parameter count, though it requires three weight matrices ($W_1, W_2, W_3$) instead of two, increasing the FFN parameter count by 50%.

The full architectural comparison:

| Component | Llama 1/2 | Llama 3/3.1 |
|-----------|-----------|-------------|
| Position encoding | RoPE | RoPE (extended base) |
| Attention | MHA (7B, 13B); GQA (70B) | GQA (all sizes) |
| Activation | SiLU (Llama 1), SwiGLU (Llama 2) | SwiGLU |
| Context length | 2048 (Llama 1), 4096 (Llama 2) | 8192 (base), 128K (extended) |
| Normalization | RMSNorm (pre-attention) | RMSNorm (pre-attention) |
| Bias | No bias in any linear layer | No bias in any linear layer |
| Vocabulary | 32K tokens (SentencePiece) | 128K tokens (tiktoken-based) |

### The 405B Model

Llama 3.1 405B is the largest openly-available dense transformer model ever released. It was trained on **16,384 H100 GPUs** across Meta's data centers, consuming approximately 30.8 million GPU-hours. At 15.6T tokens, this is the most compute-intensive open training run ever documented.

The 405B model uses **FP8 mixed-precision training** throughout — a first for a model of this scale. Previous large models (GPT-4, PaLM) used BF16 or FP16 for the forward pass. FP8 halves the memory bandwidth requirement, enabling Meta to use 16K GPUs efficiently:

| Precision | Bits per param | Memory for 405B | Relative cost |
|-----------|---------------|-----------------|---------------|
| FP32 | 32 | 1.62 TB | 4× |
| BF16/FP16 | 16 | 810 GB | 2× |
| FP8 | 8 | 405 GB | 1× |

The training pipeline had three stages:

1. **Pre-training**: 15.6T tokens on web data, books, code, and academic sources. Standard autoregressive language modeling loss:

   $$
   \\mathcal{L}_\\text{PT} = -\\sum_{t=1}^T \\log p_\\theta(x_t \\mid x_{<t})
   $$

2. **Continue-pretraining (long context)**: An additional phase with sequences up to 128K tokens, using curated long-document sources (books, legal documents, code repositories). The learning rate was reduced by 10× relative to the pre-training phase.

3. **Post-training**: A multi-stage pipeline including supervised fine-tuning on ~10M examples, rejection sampling, and Direct Preference Optimization (DPO).

### Llama 3.1 Improvements

Llama 3.1 (July 2024) brought several enhancements over Llama 3 (April 2024):

- **128K context window** (up from 8K) — enabled by the long-context continue-pretraining phase
- **Multilingual improvements** — better performance on non-English languages
- **Tool use / function calling** — native support for structured tool invocations
- **Improved refusal accuracy** — fewer false refusals (refusing safe prompts) while maintaining safety
- **System prompt sensitivity** — better adherence to system-level instructions

The 405B model also received a **quantized version** (FP8) that runs on a single server node, and a **distilled version** (70B with 405B-level quality) for practitioners who need the capability in a smaller package.

---

## Grouped-Query Attention (GQA)

Grouped-Query Attention deserves a dedicated treatment because it is arguably the most impactful architectural innovation in the Llama lineage — and because understanding it requires understanding why the KV cache is the bottleneck it addresses.

### The KV Cache Problem

In autoregressive decoding, each new token attends to all previous tokens. With standard multi-head attention (MHA), every attention head has its own Key and Value projections, and the KV cache stores the keys and values for all tokens processed so far:

$$
\\text{KV cache size} = 2 \\cdot n_\\text{layers} \\cdot n_\\text{heads} \\cdot d_\\text{head} \\cdot \\ell
$$

For a model with 80 layers, 64 heads, $d_\\text{head}=128$, and sequence length $\\ell=128K$:

$$
\\text{KV cache} = 2 \\cdot 80 \\cdot 64 \\cdot 128 \\cdot 128000 \\approx 167 \\text{ GB per sequence}
$$

With a batch size of 16, that's **2.7 TB** — far exceeding the HBM capacity of any single GPU. This is the fundamental memory bottleneck in long-context inference.

### GQA Architecture

GQA divides the query heads into $g$ groups, where each group shares a single pair of Key and Value heads:

$$
n_\\text{kv} = \\frac{n_\\text{q}}{g}
$$

Where $n_\\text{q}$ is the number of query heads and $n_\\text{kv}$ is the number of KV heads. The attention computation becomes:

$$
\\text{Attention}(Q, K, V) = \\text{Softmax}\\left(\\frac{Q K^T}{\\sqrt{d_\\text{head}}}\\right) V
$$

With shapes:

- $Q \\in \\mathbb{R}^{n_\\text{q} \\times d_\\text{head}}$ — each query head gets its own representation
- $K \\in \\mathbb{R}^{n_\\text{kv} \\times d_\\text{head}}$ — KV heads are shared across groups
- $V \\in \\mathbb{R}^{n_\\text{kv} \\times d_\\text{head}}$ — same sharing pattern

The KV cache reduction factor is exactly $g$:

| Configuration | $n_\\text{q}$ | $n_\\text{kv}$ | $g$ | KV cache reduction |
|-------------|-------------|-------------|-----|-------------------|
| MHA (no GQA) | 64 | 64 | 1 | 1× (baseline) |
| GQA 2:1 | 64 | 32 | 2 | 2× |
| GQA 4:1 | 64 | 16 | 4 | 4× |
| GQA 8:1 (Llama 3 70B/405B) | 64/128 | 8/16 | 8 | 8× |

### Why GQA Works

The intuition behind GQA is that **query diversity matters more than key-value diversity**. Different query heads need to attend to different positions in the sequence (some looking backward, some forward, some at specific syntactic relations), but the positions themselves — encoded in K and V — are the same regardless of which query is doing the attending.

Empirically, GQA with an 8:1 ratio shows a quality degradation of less than 1% on standard benchmarks compared to MHA, while reducing the KV cache by 8×. This is why Llama 3 adopted GQA universally — it enables the 128K context window that would be computationally infeasible with full MHA.

### Multi-Query Attention (MQA)

A special case of GQA is **Multi-Query Attention (MQA)**, where $g = n_\\text{q}$ — all query heads share a single KV head pair. This was used in PaLM and earlier models. MQA offers the maximum KV cache compression ($n_\\text{q} \\times$) but at a measurable quality cost (2–5% degradation). GQA strikes the middle ground, offering most of the compression with minimal quality loss.

---

## Training Recipe

Llama 3's training recipe is the most thoroughly documented large-scale training pipeline in the open-weight ecosystem. Meta published extensive technical reports detailing every aspect of the process, making Llama 3 the gold standard for understanding how frontier models are built.

### Pre-Training Data

The 15.6T token training corpus was assembled from publicly available sources:

| Source | Proportion | Preprocessing |
|--------|-----------|--------------|
| Web pages (CommonCrawl) | ~50% | Deduplication (MinHash), quality filtering (FastText classifier), PII redaction |
| Code (GitHub, StackOverflow) | ~25% | License filtering (permissive only), deduplication |
| Books | ~12% | Deduplication, ISBN verification |
| Academic papers (arXiv, PubMed) | ~8% | Section extraction, citation normalization |
| Multilingual web | ~5% | 30+ language coverage, quality filtering |

Quality filtering was performed using a **two-stage pipeline**:

1. **Heuristic filters**: Length, perplexity, symbol-to-word ratio, toxic content detection
2. **Model-based filtering**: A smaller classifier (Llama 2 7B fine-tuned on quality judgments) scored each document; only the top 90% by quality score were retained

The final training corpus was tokenized using a **tiktoken-based BPE tokenizer** with a vocabulary of 128K tokens — a significant upgrade from the 32K SentencePiece tokenizer used in Llama 1 and 2. The larger vocabulary reduces the number of tokens per word by approximately 30%, improving both training and inference throughput.

### Optimization

The training used the AdamW optimizer with:

$$
\\begin{aligned}
\\beta_1 &= 0.9 \\\\
\\beta_2 &= 0.95 \\\\
\\epsilon &= 10^{-8} \\\\
\\text{weight\\_decay} &= 0.1
\\end{aligned}
$$

The learning rate schedule was a **cosine decay** with a linear warmup:

$$
\\eta_t = \\begin{cases}
\\eta_{\\max} \\cdot \\frac{t}{t_\\text{warmup}} & t < t_\\text{warmup} \\\\[4pt]
\\eta_{\\max} \\cdot \\frac{1}{2}\\left(1 + \\cos\\left(\\pi \\cdot \\frac{t - t_\\text{warmup}}{T - t_\\text{warmup}}\\right)\\right) & t \\geq t_\\text{warmup}
\\end{cases}
$$

Where $\eta_{\\max} = 8 \\times 10^{-5}$ for the 405B model, $t_\\text{warmup} = 8,000$ steps, and $T = 1,140,000$ total steps.

### Infrastructure

The 405B model was trained on **16,384 NVIDIA H100 GPUs** (128 nodes × 128 GPUs per node):

- **Interconnect**: NVIDIA NVLink (900 GB/s intra-node), InfiniBand NDR400 (400 Gb/s inter-node)
- **Parallelism strategy**: 4D parallelism — Fully Sharded Data Parallel (FSDP), tensor parallelism (TP=8), pipeline parallelism (PP=16), and expert parallelism (for MoE variants)
- **Batch size**: Approximately 16M tokens per step (global batch of 4M tokens × 4 gradient accumulation steps)
- **Training duration**: ~54 days for the full 15.6T token run
- **FLOPS utilization**: ~38% (measured as model FLOPs / peak HBM FLOPs) — a strong result at this scale

The training was exceptionally stable, with no loss spikes requiring intervention after the first week. Meta attributed this to careful initialization (using small parameter variance), gradient clipping at 1.0, and the use of FP8 precision with per-tensor scaling factors.

---

## Llama 4

Released in 2025, Llama 4 represents the next architectural leap for the family. Two variants were announced: **Scout** and **Maverick**.

### Architecture: Mixture of Experts

Llama 4 adopts a **Mixture-of-Experts (MoE)** architecture — the first Llama generation to do so. The total parameter counts and active parameters per token:

| Variant | Total Params | Active Params | Total Experts | Active Experts |
|---------|-------------|---------------|---------------|----------------|
| **Llama 4 Scout** | ~109B | ~17B | 16 | 2 |
| **Llama 4 Maverick** | ~400B | ~50B | 128 × 17 | 2 |

The MoE router uses a top-2 gating mechanism:

$$
G(x)_i = \\frac{\\exp(x \\cdot w_i)}{\\sum_{j=1}^E \\exp(x \\cdot w_j)}
$$

$$\\text{Top-2 selected with load balancing loss:} \\quad
\\mathcal{L}_\\text{balance} = \\alpha \\cdot E \\cdot \\sum_{i=1}^E f_i \\cdot P_i
$$

Where $f_i$ is the fraction of tokens routed to expert $i$, $P_i$ is the router's probability for expert $i$, and $\\alpha$ controls the strength of the balancing penalty.

### Key Features

1. **Multi-modal from the start**: Llama 4 is a **vision-language native model**, trained on interleaved image-text data. The vision encoder (a ViT-style transformer) processes images and projects their patch representations directly into the language model's embedding space. This is a fundamental architectural decision — earlier Llama generations added vision as an afterthought (via separate adapters), whereas Llama 4's vision and language components are co-trained.

2. **10M context window (Scout)**: Llama 4 Scout achieves a **10 million token context window** — an order of magnitude beyond any previous generation. This is made possible by:
   - **Sparse attention patterns** that attend to only a fraction of previous tokens per layer
   - **Hierarchical attention** — coarse-to-fine attention across the sequence
   - **Content-based retrieval** within the context window (the model learns to "search" its own context)
   - **Extensive long-context training** with synthetically generated very-long sequences

3. **MoE efficiency**: The MoE architecture activates only a fraction of total parameters per token (roughly 12.5% for Scout, 12.5% for Maverick), achieving the quality of a much larger dense model at a fraction of the inference cost.

---

## Impact

Llama's impact on the AI ecosystem is difficult to overstate. It is, by every measure, the most influential open-weight model family ever released.

### The Fine-Tuning Ecosystem

Llama models have become the default base for fine-tuning across the entire research community. A partial catalog of notable fine-tunes:

| Category | Examples |
|----------|----------|
| **Instruction tuning** | Alpaca, Vicuna, Guanaco, Tulu |
| **Code** | Code Llama, Magicoder, Code Booga |
| **Math** | Math Llama, WizardMath, MetaMath |
| **Medical** | BioMistral, Clinical Llama, Meditron |
| **Safety** | Llama Guard, ShieldGemma |
| **Multilingual** | Llama-3-swallow (Japanese), Sailor (Southeast Asia) |
| **Domain-specific** | FinLlama (finance), Lawma (legal) |
| **Preference tuning** | Llama 3 DPO, Zephyr, Neuron |

The reason for Llama's dominance as a base model is straightforward: **open weights under a permissive license**. Researchers can inspect, modify, fine-tune, and deploy Llama models without negotiating with Meta or paying API access fees. This has enabled a breadth of research that would be impossible with closed-weight models.

### Research Enabled by Llama

Llama's open weights have been instrumental in several critical research directions:

**Mechanistic interpretability**: Because Llama weights are fully inspectable, researchers can probe internal representations, identify circuits, and understand computation in ways that are impossible with API-only models. Llama has been the subject of hundreds of interpretability papers — more than any other model family by a wide margin.

**Alignment experiments**: RLHF, DPO, and other alignment techniques require access to model logits and internal states. Closed-weight models expose only the final output, making alignment research impossible. Llama has been the testbed for virtually every alignment technique developed since 2023.

**Low-resource fine-tuning**: Techniques like QLoRA (quantized low-rank adaptation) — which enables fine-tuning a 70B model on a single consumer GPU — were developed on Llama and validated at scale. The ability to fine-tune frontier-capability models with limited hardware has democratized AI research globally.

**Distillation and pruning**: Knowledge distillation (training smaller models to imitate larger ones) and model pruning (removing less important parameters) are active research areas that depend on open-weight teacher models.

### The Democratization Effect

Llama's impact extends beyond research into real-world deployment. Organizations that cannot use cloud APIs — due to data privacy regulations (HIPAA, GDPR), latency requirements, or cost constraints — can deploy Llama models on-premises. This has enabled AI adoption in:

- **Healthcare**: Patient-facing chatbots that never send data to external servers
- **Finance**: Document analysis on sensitive financial data
- **Government**: Classification and summarization of classified documents
- **Education**: Personalized tutoring systems deployed in low-connectivity regions
- **Defense**: On-device AI in air-gapped environments

### Competitive Effect

Llama's existence has also had a profound competitive effect on the AI industry. By releasing state-of-the-art models openly, Meta has forced other frontier labs to justify their closed-weight policies. The argument "you can't have open weights because of safety risks" is harder to make when the largest open-weight model is a 405B parameter model trained on 15.6T tokens.

This has led to a **multiplication effect**: every Llama release raises the ceiling for what the open-weight ecosystem can achieve, enabling the next generation of fine-tuned models, research, and applications.

---

## Summary

Llama represents a unique experiment in the frontier model landscape — one where openness and capability are not traded off but pursued together. Meta's thesis, validated across four generations of models, is that releasing state-of-the-art weights benefits both the research community and Meta itself (through ecosystem effects, talent attraction, and standardization).

The architectural evolution tells a clear story:

- **Llama 1**: Proved that training beyond Chinchilla-optimal yields better inference models
- **Llama 2**: Added safety fine-tuning and commercial licensing, making open-weight viable for production
- **Llama 3 / 3.1**: Scaled to 405B parameters, 128K context, and 15T tokens — the most ambitious open training run ever
- **Llama 4**: Introduced MoE, multi-modal training, and 10M context windows

The throughline is **inference quality over training efficiency**. Every Llama generation is trained on vastly more tokens than the scaling laws recommend, because Meta optimizes for what users experience — not what a loss curve says is optimal.

For practitioners, Llama is the default choice when you need:
- **Full model control**: inspect, modify, fine-tune, quantize, or deploy anywhere
- **On-premises deployment**: no API calls, no data leaving your infrastructure
- **Custom fine-tuning**: LoRA adapters, full fine-tunes, or continued pre-training
- **Research access**: logits, gradients, intermediate activations — everything

It is the foundation upon which the open-weight AI ecosystem has been built, and it remains the benchmark against which all other open-weight models are measured.

### Further Reading

- *Llama: Open and Efficient Foundation Language Models* — Touvron et al., 2023
- *Llama 2: Open Foundation and Fine-Tuned Chat Models* — Touvron et al., 2023
- *The Llama 3 Herd of Models* — Meta AI, 2024
- *The Llama 4 Technical Report* — Meta AI, 2025
- *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* — Ainslie et al., 2023
- *RoFormer: Enhanced Transformer with Rotary Position Embedding* — Su et al., 2021
- *GLU Variants Improve Transformer* — Shazeer, 2020
- *Training Compute-Optimal Large Language Models* — Hoffmann et al., 2022
