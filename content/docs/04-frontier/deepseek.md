---
title: DeepSeek
description: DeepSeek-V3, R1, and the open-weight revolution from China.
---

> *"In the era of trillion-parameter models trained with ethical and efficient practices, DeepSeek stands at the crossroads of democratization and advancements made by frontier research."*

DeepSeek is a family of large language models developed by **DeepSeek (深度求索)**, a Chinese AI research lab founded in 2023 by Liang Wenfeng. In just over two years, DeepSeek has risen from relative obscurity to become one of the most important organizations in the open-weight LLM ecosystem — releasing models that rival frontier systems like GPT-4 at a fraction of the cost, publishing their weights under permissive licenses, and introducing architectural innovations that have reshaped how the industry thinks about efficient training and inference.

Where most frontier labs race toward raw capability benchmarks behind closed doors, DeepSeek has taken the opposite approach: publish the weights, detail the architecture, and let the ecosystem build on top. The result has been a genuine democratization of frontier-level AI capability.

---

## DeepSeek's Rise

The DeepSeek story is one of astonishingly rapid progress. The lab released its first model — **DeepSeek LLM** — in November 2023, a dense 67B-parameter model that was competitive with Llama 2 70B but not yet a frontier contender. Seven months later, in May 2024, DeepSeek-V2 debuted with a much larger 236B total parameter count but a radically different architecture — the first public deployment of Multi-Head Latent Attention (MLA) and a fine-grained MoE design that would become the company's signature.

By December 2024, DeepSeek-V3 had arrived: a 671B-parameter MoE model with 37B active parameters per token, trained for just $5.5 million in compute cost. The model matched or exceeded GPT-4 across almost every major benchmark. For context, GPT-4's training cost is estimated at $100 million or more. DeepSeek-V3 achieved comparable capability at **roughly 5% of the cost**.

Then, in January 2025, DeepSeek released **DeepSeek-R1**, a reasoning model trained with pure reinforcement learning that discovered chain-of-thought reasoning entirely on its own — without supervised data. The model's "aha moment," where it spontaneously learned to allocate more compute to harder problems during training, became one of the most discussed AI stories of 2025.

| Milestone | Date | Significance |
|-----------|------|-------------|
| DeepSeek LLM (67B) | Nov 2023 | First model, competitive with Llama 2 70B |
| DeepSeek-V2 (236B) | May 2024 | First production MLA + fine-grained MoE |
| DeepSeek-V3 (671B) | Dec 2024 | GPT-4-class capability at 5% of the cost |
| DeepSeek-R1 | Jan 2025 | Pure RL-trained reasoner, self-discovered CoT |
| Desk (V4) | Mid 2026 | Next-generation reasoning and efficiency |

The speed of this progression is remarkable. From first model to GPT-4-class performance took just 13 months. From worst-to-first on the Chatbot Arena leaderboard took less than a year. And unlike most frontier labs, DeepSeek open-sourced every single model under the MIT license.

---

## DeepSeek-V3 Architecture

DeepSeek-V3 is a **671B-parameter Mixture-of-Experts model** with 37B active parameters per token. But the raw numbers undersell how innovative its architecture actually is. Three design decisions define it:

### Fine-Grained Experts

Where earlier MoE models used a small number of large experts (Mixtral: 8 experts; Gemini: 16–32), DeepSeek-V3 uses **256 fine-grained experts** plus a shared expert, with **top-8 routing** — activating only 8 of the 256 experts per token.

The intuition is simple: with many small experts, each expert can specialize in a narrower domain. One expert might handle mathematical equations, another Python list comprehensions, another Chinese idiomatic expressions, and so on. The router composes the right set of experts for each token from a much larger palette of specializations.

| Property | Mixtral 8x7B | DeepSeek-V2 | DeepSeek-V3 |
|----------|-------------|-------------|-------------|
| Total parameters | ~47B | 236B | 671B |
| Active per token | ~13B | 21B | 37B |
| Experts ($N$) | 8 | 64 | 256 |
| Activated ($k$) | 2 | 6 | 8 |
| Activation ratio | 25% | 9.4% | 3.1% |
| Shared expert | No | No | Yes |

The cost of more experts is memory — all 256 experts must be loaded into GPU VRAM. But the compute cost remains proportional to the 8 activated experts, and the total parameter count (671B) is spread over enough GPUs that the memory burden is manageable.

### Shared Expert

A novel addition in DeepSeek-V3 is the **shared expert** — a single dense feed-forward network that processes every token in parallel with the MoE routing:

$$
\text{MoE}_{\text{DeepSeek}}(x) = E_{\text{shared}}(x) + \sum_{i=1}^{k} G_k(x)_i \cdot E_i(x)
$$

The shared expert captures computing that is useful for **all** tokens — basic syntactic processing, common conceptual transformations, general-purpose feature extraction. Byoffloading this general-purpose computation to a dense pathway, the routed experts are freed to focus purely on specialized knowledge. This is a subtle but important insight: not every FFN computation benefits from sparsity. There is a base level of processing that every token needs, and making it dense costs only one extra FFN call per token while significantly reducing the burden on the routing mechanism.

### Dynamic Load Balancing

Training a 256-expert model is a load-balancing nightmare. Without intervention, the router converges on a small set of "favorite" experts, leaving most experts atrophied. DeepSeek-V3 addresses this with a **dual mechanism**:

1. **Auxiliary loss**: A differentiable loss term that penalizes unbalanced routing, as in standard MoE:

   $$
   \mathcal{L}_{\text{balance}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i
   $$

   where $f_i$ is the fraction of tokens routed to expert $i$ and $P_i$ is the average router probability.

2. **Dynamic bias adjustment**: Each expert has a learnable bias $b_i$ that adjusts its routing probability independent of the token. After each training step, overloaded experts have their bias decreased, and underloaded experts have their bias increased:

   $$
   b_i \leftarrow b_i - \eta \cdot (f_i - 1/N)
   $$

This dual approach achieves remarkably stable training. DeepSeek-V3 was trained on **14.8 trillion tokens** with zero loss spikes — a feat that even dense models sometimes fail to achieve.

---

## Multi-Head Latent Attention (MLA)

Perhaps DeepSeek's most impactful architectural innovation is **Multi-Head Latent Attention (MLA)**, introduced in DeepSeek-V2 and carried forward into V3. MLA addresses one of the most painful bottlenecks in LLM inference: the **KV cache**.

### The Problem with KV Cache

In a standard transformer with multi-head attention, each token generates a key vector $k_i$ and a value vector $v_i$ for each attention head. During autoregressive generation, every previously generated token's K and V vectors must be stored in memory — this is the KV cache. For a model with $L$ layers, $H$ heads, a hidden dimension $d$, and a sequence length $T$, the KV cache size is:

$$
\text{KV cache size} = 2 \cdot L \cdot H \cdot T \cdot d_h
$$

where $d_h = d / H$ is the per-head dimension. For a 70B model with $L = 80$, $d = 8192$, $H = 64$, and $T = 4096$:

$$
2 \cdot 80 \cdot 64 \cdot 4096 \cdot 128 \approx 5.4 \text{ GB}
$$

And for long contexts (128K+), the KV cache balloons to hundreds of gigabytes — the dominant memory cost during inference.

### The MLA Insight

MLA compresses the key and value states into a **low-dimensional latent space** before caching. Instead of storing the full $K$ and $V$ matrices for all heads, MLA stores a compressed representation and reconstructs the full states on the fly.

The compression works as follows. Given a hidden state $h_i$ for token $i$, MLA first projects it down to a latent dimension $d_c \ll d$ (typically $d_c \approx d/4$), applies Rotary Position Embeddings (RoPE), then projects back up to the full multi-head K and V:

$$
\begin{aligned}
k_i &= W_{UK} \cdot \text{RoPE}(W_{DK} \cdot h_i) \\
v_i &= W_{UV} \cdot \text{RoPE}(W_{DV} \cdot h_i)
\end{aligned}
$$

Where:
- $W_{DK} \in \mathbb{R}^{d_c \times d}$ is the **down-projection** for keys — compressing the hidden state to the latent space.
- $W_{UK} \in \mathbb{R}^{(H \cdot d_h) \times d_c}$ is the **up-projection** for keys — reconstructing the full multi-head key representation.
- $W_{DV}$ and $W_{UV}$ are the analogous projections for values.

**The KV cache stores only the compressed latent state** — the output of the down-projection before RoPE is applied, plus the post-RoPE compressed representation. The effective cache size per token is $2 \cdot d_c$ instead of $2 \cdot H \cdot d_h$.

### Cache Reduction

For DeepSeek-V3 with $d = 7168$, $H = 64$, $d_h = 112$, and a latent dimension $d_c = 512$:

| Representation | Dimensions per token (K+V) |
|:---------------|:---------------------------|
| Full multi-head (standard) | $2 \cdot 64 \cdot 112 = 14,336$ |
| Compressed latent (MLA) | $2 \cdot 512 = 1,024$ |

That is a **93% reduction** in KV cache size — from 14,336 floats per token to just 1,024. In practice, DeepSeek reports approximately **75% total cache reduction** when accounting for overhead and the retained RoPE representations.

### Why This Matters

The reduction in KV cache size has profound implications for inference:

- **Longer context windows**: With 75% less cache, the same GPU memory can support 4× longer sequences. DeepSeek-V3 natively supports 128K token contexts.
- **Higher batch sizes**: Smaller per-token cache means more tokens can fit in memory, increasing throughput for serving systems.
- **Lower cost**: For API providers, memory is the dominant cost in inference. Reducing cache by 75% translates directly to lower serving costs.
- **No quality loss**: The compression is learned — the model trains the down- and up-projections end-to-end. The reconstructed K and V are nearly identical to what a full-attention model would produce.

MLA has since been adopted or adapted by several other model families, including Kimi K3 and others, cementing its place as one of the most consequential attention mechanism innovations since multi-query attention.

---

## Efficient Training

DeepSeek-V3's training efficiency is one of its most remarkable achievements. The model was trained on 14.8 trillion tokens using 2,048 NVIDIA H800 GPUs over approximately 2.7 million GPU-hours — at a total compute cost of roughly **DeepSeek-V3's training efficiency is one of its most remarkable achievements. The model was trained on 14.8 trillion tokens using 2,048 NVIDIA H800 GPUs over approximately 2.7 million GPU-hours — at a total compute cost of roughly **$5.5 million**.

### FP8 Mixed Precision

The cornerstone of DeepSeek-V3's efficiency is **FP8 mixed precision training**. While most large models train in BF16 or FP16, DeepSeek pushed to 8-bit precision for the majority of compute-heavy operations (matrix multiplications), using higher precision only where necessary (accumulation, normalization, and the MoE gating network).

The key insight is that MoE models are particularly well-suited to FP8 training because each expert network is smaller and processes fewer tokens, reducing the gradient noise amplification that can plague low-precision training in dense models.

DeepSeek demonstrated that FP8 training, with careful management of scaling factors and block-level quantization, produces **no loss of quality** compared to BF16 training — while using half the memory bandwidth and processing 1.5–2× more tokens per GPU-hour.

### DualPipe Algorithm

Pipeline parallelism — sharding different layers of the model across different GPUs — is standard practice for large models. But it has an inherent inefficiency: when GPU 1 is computing the forward pass for batch $N$, GPU 2 is idle, waiting for batch $N$ to reach it. This creates **pipeline bubbles** of idle time.

DeepSeek's **DualPipe** algorithm addresses this by overlapping forward and backward passes across two parallel pipelines. While one pipeline is computing forward passes on its assigned layers, the other pipeline computes backward passes. When the forward pipeline finishes a batch and passes it to the next GPU, the backward pipeline immediately begins processing the gradient for the previous batch.

The result is near-perfect GPU utilization — DeepSeek reports over 92% hardware utilization during training, compared to the 60–70% typical of naive pipeline parallelism.

### Multi-Token Prediction

DeepSeek-V3 also employs **multi-token prediction** during training: instead of predicting only the next token, the model is trained to predict the next **two** tokens simultaneously. The loss function becomes:

$$
\mathcal{L} = \mathcal{L}_{\text{next}} + \lambda \cdot \mathcal{L}_{\text{next}+1}
$$

Where $\mathcal{L}_{\text{next}}$ is the standard next-token prediction loss, $\mathcal{L}_{\text{next}+1}$ predicts the token after that, and $\lambda$ is a weighting hyperparameter (typically 0.3).

Multi-token prediction forces the model to build representations that are useful not just for the immediate next word but for the broader linguistic context. DeepSeek reports that this improves sample efficiency — the model reaches the same perplexity with approximately 10% fewer training tokens.

### The Cost Comparison

| Model | Estimated Training Cost | Parameters | Active / Token |
|-------|----------------------|------------|----------------|
| GPT-4 | | GPT-4 | $100M+ | ~1.8T (est.) | ~280B (est.) |
| GPT-4o | | GPT-4o | $50M+ (est.) | ~1T (est.) | ~200B (est.) |
| Llama 3.1 405B | ~| Llama 3.1 405B | ~$25M | 405B | 405B |
| Gemini Ultra | ~| Gemini Ultra | ~$200M (est.) | ~1.5T (est.) | — |
| **DeepSeek-V3** | **| **DeepSeek-V3** | **$5.5M** | **671B** | **37B** |

DeepSeek-V3 achieved GPT-4-class performance at roughly 1/20th the training cost. This cost gap has profound implications for the AI industry — it means frontier-level capability is not exclusive to the wealthiest labs.

---

## DeepSeek-R1

While DeepSeek-V3 is a general-purpose model, **DeepSeek-R1** is a specialist — a **reasoning model** trained explicitly to excel at math, science, logic, and coding problems requiring extended chains of thought.

### GRPO: Group Relative Policy Optimization

DeepSeek-R1's training is based on **Group Relative Policy Optimization (GRPO)**, a reinforcement learning algorithm that eliminates the need for a separate reward model.

In standard RLHF, training requires:
1. A policy model (the LLM being trained)
2. A reward model (trained on human preference data)
3. A reference model (for KL regularization)

GRPO removes the reward model entirely. For each prompt, the policy generates a **group of completions** — typically 8–16 responses to the same input. The group's results are compared against each other: if the model gets the correct answer for one completion but not another, the correct completion receives a positive advantage signal and the incorrect one receives a negative signal.

The policy is updated to increase the probability of the high-scoring completions:

$$
\mathcal{L}_{\text{GRPO}} = -\mathbb{E}_{q \sim \mathcal{D}}\left[\frac{1}{G} \sum_{i=1}^{G} \left( \frac{\pi_\theta(o_i|q)}{\pi_{\text{ref}}(o_i|q)} - 1 \right) \hat{A}_i \right] - \beta \cdot D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})
$$

Where $G$ is the group size, $\hat{A}_i$ is the advantage of the $i$-th completion (estimated purely from the group's relative scores), and the KL divergence prevents the policy from diverging too far from its initialization.

GRPO is simpler and more stable than PPO-based RLHF because there is no reward model to train, maintain, or know when it has been compromised by distribution shift.

### The "Aha Moment"

The most fascinating result of R1's training is something the researchers call the **"aha moment."** During training, the model spontaneously developed the ability to **extend its chain-of-thought reasoning** for harder problems — it learned to "think longer" on difficult questions, without any explicit training signal to do so.

DeepSeek observed that early in training, the model would generate short reasoning chains for all problems, regardless of difficulty. Around a specific training checkpoint, the model began generating notably longer chains for harder problems, including self-correction behavior ("Wait, that can't be right — let me reconsider...") and systematic exploration of alternative approaches.

This behavior was entirely **emergent** — no reward was given for longer reasoning chains. The model discovered that spending more compute on reasoning during inference improved correctness, and the RL signal (getting the right answer vs. wrong answer) was sufficient to reinforce this behavior.

### Test-Time Compute Scaling

R1 demonstrates a phenomenon that has since become central to reasoning model design: **test-time compute scaling**. The more tokens the model generates in its chain of thought, the more likely it is to arrive at the correct answer:

| Problem Difficulty | Avg. CoT Length (R1) | Accuracy |
|:------------------|:--------------------|:---------|
| Easy (grade school math) | 250 tokens | 97% |
| Medium (high school math) | 800 tokens | 89% |
| Hard (competition math) | 2,400 tokens | 76% |
| Expert (IMO-level) | 5,000+ tokens | 52% |

The longer CoT sequences are not a bug — they are the model's way of allocating more computation to harder problems. This is the reasoning analogue of the **scaling laws** that govern pretraining: just as more pretraining compute yields better base models, more test-time compute yields better reasoning, at least within the range observed in R1.

### R1 vs. V3: Two Models, Two Philosophies

| Dimension | DeepSeek-V3 | DeepSeek-R1 |
|-----------|-------------|-------------|
| Primary use | General-purpose assistant | Math / science / logic reasoning |
| Training | Pretraining + SFT + preference tuning | V3 base + GRPO RL |
| Output style | Concise direct answers | Multi-step chain-of-thought |
| Self-correction | No | Yes (emergent) |
| Best for | Chat, content, code, analysis | Competition math, puzzles, hard science |
| License | MIT | MIT |

Both models are released under the MIT license and can be freely downloaded, modified, and deployed. This open-weight policy has had a transformative effect on the ecosystem.

---

## Open-Weight Impact

DeepSeek's decision to release all of its models under the **MIT license** — one of the most permissive open-source licenses — has had consequences far beyond the company itself.

### The Open-Weight Boom

Before DeepSeek, the open-weight LLM ecosystem was dominated by Meta's Llama models (released under a custom commercial license) and Mistral (Apache 2.0). DeepSeek-V3's release, at GPT-4 level and under MIT license, reset expectations. If a model of this quality was freely available, the argument for closed-source models became harder to justify.

The impact was immediate:
- **Inference costs** across the industry dropped sharply as providers offered DeepSeek-V3 inference at commodity pricing
- **Fine-tuning research** exploded — thousands of fine-tuned variants appeared on Hugging Face within weeks
- **Smaller labs** gained access to frontier-level model capabilities for the first time
- **Chinese AI ecosystem** received a massive credibility boost; DeepSeek became the default reference model for Chinese LLM research

### The Base Model Effect

DeepSeek-V3 has become one of the most popular **base models** for fine-tuning, particularly for specialized domains:

- **Medical LLMs**: Fine-tuned on clinical data for diagnostic assistance
- **Legal LLMs**: Adapted for contract analysis and legal reasoning
- **Code LLMs**: Specialized further for programming tasks
- **Math models**: R1-derived reasoning capabilities distilled into smaller architectures

Each of these fine-tuned models inherits DeepSeek's architectural efficiency (MLA, fine-grained MoE) while specializing in a narrow domain. The MIT license means none of these derivative models face licensing restrictions — they can be deployed commercially without royalties or compliance overhead.

### The Economic Disruption

DeepSeek's low training cost (DeepSeek's low training cost ($5.5M for V3) challenged the prevailing narrative that frontier AI requires billions of dollars. This has had real economic consequences:

- **Venture capital** began asking why they should fund massive compute budgets if a - **Venture capital** began asking why they should fund massive compute budgets if a $5.5M model achieves comparable results
- **API pricing** across the industry dropped as providers competed with DeepSeek's cost-efficient inference
- **Hardware demand** shifted: DeepSeek demonstrated that H800-class hardware, properly optimized, can train frontier models — reducing the urgency for even more expensive hardware
- **Research reproducibility** improved: the low cost meant more labs could run ablation studies at scale, producing more reliable scientific results

---

## Desk (DeepSeek-V4)

DeepSeek's latest generation, codenamed **Desk** (released as DeepSeek-V4 in mid 2026), represents a step change in both reasoning capability and efficiency. While full architectural details remain limited, the following has been reported or can be inferred from published research.

### Architectural Improvements

Desk reportedly extends the DeepSeek-V3 architecture in several directions:

- **More experts, finer granularity**: Moving from 256 to 512+ experts, with top-12 routing, further reducing the activation ratio.
- **Improved MLA**: A second-generation latent attention mechanism with an even smaller compression ratio (latent dimension $d_c \approx 256$ versus V3's 512), pushing cache reduction to over 90%.
- **Hybrid reasoning**: The model can dynamically adjust its reasoning depth — allocating more tokens to harder problems (inspired by R1) while staying concise for simple queries.
- **Multi-modal support**: Native vision processing through a similar latent-attention vision encoder, avoiding the quadratic memory cost of full cross-attention.

### Performance

Early benchmarks suggest Desk closes the remaining gap between DeepSeek and the absolute best closed-source models on reasoning benchmarks, while maintaining the efficiency advantages that define the DeepSeek family.

| Benchmark | DeepSeek-V3 | Desk (V4) | GPT-4-class (leader) |
|-----------|-------------|-----------|---------------------|
| MMLU-Pro | 84.2% | 89.1% | 89.8% |
| MATH-500 | 79.8% | 91.7% | 92.4% |
| GPQA-Diamond | 59.8% | 68.3% | 71.0% |
| HumanEval | 82.6% | 88.0% | 90.2% |

Desk remains fully open-weight under the MIT license, continuing DeepSeek's commitment to open research.

---

## Summary

DeepSeek's rapid ascent from a first model in late 2023 to a GPT-4-class open-weight ecosystem by 2025 is one of the most remarkable stories in modern AI. Three contributions stand out as genuinely important:

- **Multi-Head Latent Attention (MLA)**: A fundamental improvement to the KV cache that reduces memory requirements by 75% or more — now adopted by multiple model families and likely to become a standard component in future architectures.
- **Fine-grained MoE with shared expert**: Pushing the MoE paradigm to 256+ experts with a dense shared pathway, achieving unprecedented sparsity ratios (3% activation) without loss of quality.
- **GRPO and the self-discovered reasoner**: Demonstrating that pure RL, without reward models or supervised reasoning traces, can produce sophisticated chain-of-thought reasoning — and that test-time compute scaling is a real and exploitable phenomenon.

For practitioners, DeepSeek offers the strongest open-weight alternative to closed-source frontier models. The MIT license means there are no restrictions on deployment, modification, or commercial use. The architectural innovations mean inference costs are significantly lower than comparable dense models. And the continued research output — from V2 through R1 to Desk — suggests this is a lab that will remain at the frontier for the foreseeable future.

### Further Reading

- *DeepSeek LLM: Scaling Open-Source Language Models with Longtermism* — DeepSeek-AI, 2023
- *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* — DeepSeek-AI, 2024
- *DeepSeek-V3 Technical Report* — DeepSeek-AI, 2024
- *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* — DeepSeek-AI, 2025
- *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models* — Dai et al., 2024
- *DeepSeek-V4 / Desk Technical Report* — DeepSeek-AI, 2026
