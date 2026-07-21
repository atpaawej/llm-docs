---
title: Mixture of Experts
description: How models like Mixtral, DeepSeek-V3, and Gemini use sparse activation to scale to trillions of parameters.
---

> *"If a single model is a committee of neurons, MoE is a parliament of committees — each token convenes its own expert panel."*

Every parameter in a conventional transformer must process every token. A 70B model uses all 70 billion parameters for each and every generated token — whether the token is "the" or "thermonuclear." That is wildly inefficient.

Mixture of Experts (MoE) is an architectural pattern that breaks this one-size-fits-all paradigm. Instead of a single monolithic feed-forward network, MoE layers use a collection of specialized "expert" networks, each trained to handle a different kind of input, with a learned router that decides which expert to call for each token. The result: you can train a model with trillions of parameters while only activating a fraction of them per token, achieving dense-model quality at a fraction of the compute cost.

This chapter walks through the design of MoE from first principles — starting from the problem with dense models, through the core gating mechanism, and into the specific design decisions made by frontier models like Mixtral 8x7B, DeepSeek-V3, and Gemini 1.5 Pro.

## The Problem with Dense Models

Imagine you are designing a language model and you want to make it better. The scaling laws (Kaplan et al., 2020) tell you a clear story: performance improves predictably as you increase model parameters, data volume, and compute. If your 70B model performs at a certain level, a 200B model would likely perform significantly better — provided you can afford the compute.

Here is the catch. In a standard dense transformer, **every parameter is used for every token**. The compute cost per token is proportional to the total number of parameters:

$$
\text{FLOPs}_{\text{per token}} \propto N_{\text{params}}
$$

If you want to scale from 70B to 1T parameters — roughly a 14× increase — your compute cost per token also increases by approximately 14×. Training becomes vastly more expensive, and **inference** (which is what you pay for every time a user sends a prompt) scales linearly with model size.

We could accept this if compute were free, but LLM inference at scale is already a multi-billion-dollar industry. A dense 1T-parameter model running on modern hardware would be economically infeasible for most use cases — the GPU-hours per token are simply too high.

The fundamental issue is this: **dense models assume every parameter is equally relevant to every input**. But language is not like that. The reasoning needed to parse a question about quantum mechanics is different from the reasoning needed to understand a cooking recipe. A single monolithic neural network has to encode all possible reasoning capabilities in a single pathway, which means every token activates the entire network even when most of it is irrelevant.

## The MoE Idea

What if, instead of one feed-forward network, we had **many** FFNs, each specialized for a different type of processing, and a mechanism that routed each token to only the experts that were relevant?

This is the core idea of Mixture of Experts. An MoE layer replaces a single FFN with:

1. **A set of $N$ expert networks** — typically feed-forward networks, each an independent FFN with its own parameters.
2. **A router (gate) function** — a learned classifier that decides which expert(s) to use for each input token.
3. **A sparse activation scheme** — only $k$ out of $N$ experts are activated for any given token, where $k \ll N$.

The parameter count of the model grows with $N$, but the compute cost per token is determined by $k$, the number of activated experts:

$$
\text{Total params} \propto N \quad \text{(memory cost)}
$$
$$
\text{FLOPs per token} \propto k \ll N \quad \text{(compute cost)}
$$

This is the key decoupling that makes MoE so powerful: **memory and compute scale independently**. You can have a model with 1 trillion parameters but only use 20 billion per token — matching the compute cost of a 20B dense model while potentially achieving the quality of a much larger model.

## MoE Layer Architecture

Let us design the MoE layer. We start from a standard transformer FFN:

$$
\text{FFN}(x) = W_2 \cdot \sigma(W_1 x + b_1) + b_2
$$

We replace this with a mixture of $N$ expert networks. Each expert $E_i$ is its own FFN with parameters $W_1^{(i)}, W_2^{(i)}, b_1^{(i)}, b_2^{(i)}$.

The router (also called the gating function) is a learned linear layer $W_r \in \mathbb{R}^{N \times d_{\text{model}}}$ that projects the input $x$ to a score for each expert:

$$
G(x) = \text{softmax}(W_r x) \quad \in \mathbb{R}^N
$$

But we do not want to compute all $N$ experts — that would defeat the purpose. Instead, we keep only the $k$ experts with the highest scores. The **top-k gate** is:

$$
G_{k}(x) = \text{softmax}(\text{top-k}(W_r x, k))
$$

where $\text{top-k}(v, k)$ keeps the $k$ largest entries of $v$ and sets the rest to $-\infty$ (so they become zero after softmax).

The final output of the MoE layer is the weighted sum of the selected experts' outputs:

$$
\text{MoE}(x) = \sum_{i=1}^{N} G_k(x)_i \cdot E_i(x)
$$

Since $G_k(x)_i$ is non-zero for at most $k$ experts, the sum only involves $k$ expert computations.

### A Concrete Illustration

Suppose we have $N = 8$ experts and use top-2 routing ($k = 2$). For a given token:

1. The router computes a score for each of the 8 experts: $[0.1, 0.05, 0.4, 0.02, 0.3, 0.08, 0.03, 0.02]$.
2. Top-2 selects experts 2 (score 0.4) and 4 (score 0.3).
3. Softmax over the two selected scores: $[0.4, 0.3] \to [0.57, 0.43]$.
4. The token is processed by expert 2 and expert 4, each computing $E_i(x)$.
5. The final output is: $0.57 \cdot E_2(x) + 0.43 \cdot E_4(x)$.
6. Experts 1, 3, 5, 6, 7, 8 do nothing for this token — their parameters are idle.

This token uses only 2 out of 8 experts. The compute cost is roughly $k/N = 25\%$ of what a fully-dense layer with the same total parameter count would require (plus the small overhead of the router).

## The Router / Gating Function

The router is a surprisingly delicate component. It must learn to classify inputs into expert specializations without any explicit supervision — no one tells it "this token should go to expert 5." The specialization emerges entirely from the training dynamics.

### Softmax Gating

The simplest gating function is a learned linear projection followed by softmax:

$$
G(x) = \text{softmax}(W_r x)
$$

This is differentiable and simple. But it has a critical problem: **all experts are always activated** (softmax assigns every expert some probability, no matter how small). If we use all experts, we lose the compute savings. If we use top-k on top of this, the gradients to non-selected experts are zero — they never learn to improve their routing scores.

### Noisy Top-k Gating

Shazeer et al. (2017) introduced **noisy top-k gating**, which adds learnable noise during training to encourage exploration:

$$
G(x) = \text{softmax}(\text{top-k}(W_r x + \epsilon \cdot \text{softplus}(W_{\text{noise}} x), k))
$$

Here $W_{\text{noise}}$ is a learned noise matrix, and $\epsilon \sim \mathcal{N}(0, I)$ is standard normal noise. The softplus function $\text{softplus}(x) = \log(1 + e^x)$ ensures the noise magnitude is always positive. The noise is applied only during training — at inference, the noise is zero, and the gating becomes deterministic.

Why add noise? Without it, the router can get stuck in a rut: it discovers that expert 1 works reasonably well for a certain token type, so it routes all similar tokens to expert 1, never giving other experts a chance to compete. The noise creates random "experimentation" — sometimes a token gets routed to a different expert, and if that expert happens to do better, the router learns to prefer it. This is analogous to epsilon-greedy exploration in reinforcement learning.

### Top-k Gradients

The top-k operation is discrete — it selects exactly $k$ experts and drops the rest. How do we backpropagate through this?

The trick is that the router's output $G(x)$ is continuous (softmax probabilities), even though the expert selection is discrete. The gradient flows through the softmax and the linear layer, following the selected experts' contributions. Unselected experts receive no gradient from this token — which is exactly what we want (they are not used, so they should not update). However, this creates the problem that **unused experts never improve their routing scores**, which is why the noise is so important during training.

### Soft versus Hard Routing

There are two families of routing:

- **Soft routing (top-1)**: Only one expert per token. Simple, maximally efficient, but forces each token into a single specialization — harder to learn nuanced representations.
- **Hard routing (top-2 or top-k)**: Multiple experts contribute per token. More expressive (the token can blend complementary expert knowledge), but introduces complexity in load balancing and expert capacity.

In practice, almost all modern MoE architectures use top-2 routing as the default, with some (like DeepSeek-V3) pushing to top-8 out of 256 experts.

## Load Balancing

Now we encounter the central engineering challenge of MoE: **load balancing**.

Imagine training an MoE model with 64 experts and top-2 routing. If the router is left to its own devices, it often converges to a degenerate solution: it sends most tokens to a small subset of "favorite" experts. The remaining experts receive very few tokens and become **atrophied** — their parameters do not receive enough training signal to become useful, which reinforces the router's preference for the popular experts, creating a feedback loop that leaves most of the model's capacity unused.

This is known as the **token collapse** or **expert imbalance** problem, and it is the single most important issue that MoE practitioners must address.

### Auxiliary Load-Balancing Loss

The standard solution is to add an **auxiliary loss** that penalizes unbalanced routing. The most common formulation (used in the original Switch Transformer and most subsequent work) is:

$$
\mathcal{L}_{\text{balance}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i
$$

where:

- $N$ is the number of experts.
- $f_i$ is the fraction of tokens in the batch that are routed to expert $i$:

  $$
  f_i = \frac{1}{T} \sum_{j=1}^{T} \mathbb{1}\{\text{token } j \text{ routed to expert } i\}
  $$

- $P_i$ is the average router probability for expert $i$ across all tokens:

  $$
  P_i = \frac{1}{T} \sum_{j=1}^{T} G(x_j)_i
  $$

- $\alpha$ is a hyperparameter controlling the strength of the load-balancing penalty (typically $10^{-2}$ to $10^{-3}$).

The product $f_i \cdot P_i$ is minimized when both $f_i$ and $P_i$ are uniform across experts — that is, when $f_i \approx 1/N$ and $P_i \approx 1/N$ for all $i$. The scaling factor $N$ ensures the loss is approximately $O(1)$ regardless of the number of experts.

This loss is **differentiable** because $P_i$ depends on the router's softmax outputs, which are smooth functions of the router parameters. The discrete $f_i$ term acts as a weight that amplifies the gradient for experts that are overloaded.

### Expert Capacity and Token Dropping

Even with a perfect auxiliary loss, load balancing during training is approximate. In practice, some experts will occasionally receive more tokens than they can efficiently process.

Each expert has a **capacity** — the maximum number of tokens it can handle in a single training step. The capacity is typically set as:

$$
\text{capacity} = \text{round}\left(\frac{k \cdot T}{N} \cdot C\right)
$$

where $T$ is the sequence length, $k$ is the top-k count, $N$ is the number of experts, and $C$ is a **capacity factor** (typically 1.0–1.25).

The base term $(k \cdot T)/N$ is the average number of tokens per expert under perfect load balance. The capacity factor $C$ provides slack: with $C = 1.0$, there is no slack — any imbalance causes overflow. With $C = 1.25$, experts can handle 25% more than their fair share.

**What happens to overflow tokens?** There are two strategies:

1. **Token dropping (Switch Transformer)**: Tokens that exceed the expert's capacity are simply dropped — their MoE output is passed through as the residual identity (or zero). The gradient flows through the surviving tokens only. This is harsh but forces the router to balance load.

2. **Re-routing (GShard)**: Overflow tokens are re-routed to a secondary expert (or the next-best expert). This is gentler but adds complexity.

Token dropping sounds wasteful — and it is, for the dropped tokens. But empirically, dropping 1–5% of tokens has little effect on final model quality, and the pressure it places on the router to balance load actually improves overall training efficiency.

### Expert Underflow

The opposite problem — **expert underflow** — occurs when an expert receives far fewer tokens than its capacity. This is equally problematic: the expert does less work than its parameter count warrants, wasting memory and compute. The auxiliary loss addresses this symmetrically: it penalizes both over-utilized and under-utilized experts.

## DeepSeek-V3's Innovations

DeepSeek-V3 (2024) represents the current state of the art in MoE architecture. Its design pushes every knob of the MoE framework to extremes while introducing several novel innovations.

### Fine-Grained Experts

Previous MoE models used a moderate number of relatively large experts. Mixtral uses 8 experts. DeepSeek-V2/V3 uses **256 fine-grained experts**, each much smaller. This is a deliberate design choice.

With 256 experts and top-8 routing, DeepSeek-V3 activates 8 out of 256 experts per token — approximately 3% of total expert parameters. This is far more fine-grained than Mixtral's 2/8 (25%). The intuition: with many small experts, the model can develop more specialized knowledge representations. Each small expert focuses on a narrow sub-domain, and the router composes the right set of experts for each token.

The trade-off is that more experts means more memory (all 256 must be loaded) and a larger router, but the compute per token remains proportional to the 8 activated experts.

### Shared Expert

DeepSeek-V3 introduces a **shared expert** — a dense FFN that processes every token in addition to the MoE routing:

$$
\text{MoE}_{\text{DeepSeek}}(x) = E_{\text{shared}}(x) + \sum_{i=1}^{k} G_k(x)_i \cdot E_i(x)
$$

The shared expert captures the computation that is useful for **all** tokens — common patterns that do not benefit from specialization. This frees the routed experts to focus purely on specialized knowledge. The shared expert is effectively a "base FFN" that handles general-purpose processing, while the routed experts handle niche routing.

This is a clever insight: not everything in an FFN needs to be sparse. There is a core set of transformations that every token should undergo (basic syntactic processing, word sense disambiguation, etc.). Putting these in a shared expert reduces the burden on the router and improves overall representation quality.

### Expert-Specific and Token-Specific Routing

The routing in DeepSeek-V3 involves two components:

1. **Token-specific routing**: The router score depends on the token's hidden state, as in standard MoE.
2. **Expert-specific routing**: Each expert can learn a bias term that adjusts its own routing probability, independent of the token. This bias is adjusted dynamically during training to balance load.

The final routing score for expert $i$ on token $j$ is:

$$
s_{ij} = \text{sigmoid}(W_r x_j + b_i)
$$

where $b_i$ is the learned bias for expert $i$. The use of sigmoid (rather than softmax) means the scores are independent — an expert's probability does not depend on the scores of other experts, which gives the system more flexibility.

### Dynamic Load Balancing via Bias Adjustment

Instead of relying solely on an auxiliary loss, DeepSeek-V3 also adjusts the expert biases $b_i$ dynamically during training. After each training step, if an expert is overloaded (receives more than its fair share of tokens), its bias is slightly decreased, making it less likely to be selected in future steps. If it is underloaded, the bias is increased. This is a simple proportional controller:

$$
b_i \leftarrow b_i - \eta \cdot (f_i - 1/N)
$$

where $\eta$ is a small learning rate for the bias adjustment (separate from the main optimizer). This mechanism keeps load balanced at the token assignment level, while the auxiliary loss keeps the router probabilities balanced at the gradient level. Together, they achieve much more stable training than either alone.

The result is a model that trains with remarkable stability — DeepSeek-V3 was trained on 14.8 trillion tokens with **no training loss spikes**, a feat that few dense models, let alone sparse MoE models, can claim.

## Mixtral 8x7B

Mixtral 8x7B (Mistral AI, 2023) is perhaps the most well-known MoE model in the open-weight ecosystem. Its design is simpler and more conservative than DeepSeek-V3, but it achieved remarkable results for its time.

### Architecture

Mixtral replaces every FFN layer with an MoE layer containing $N = 8$ experts, using top-2 routing ($k = 2$). Each expert is a standard SwiGLU FFN with a hidden dimension roughly matching that of a 7B-parameter dense model — hence the "8x7B" name, though the actual parameter count is approximately 47B due to shared attention parameters and the router.

The key numbers:

| Component | Value |
|-----------|-------|
| Total parameters | ~47B |
| Active parameters per token | ~13B |
| Experts ($N$) | 8 |
| Activated experts ($k$) | 2 |
| Hidden dimension | 4096 |
| FFN hidden (per expert) | 14,336 |
| Layers with MoE | 32 (all) |
| Context length | 32K tokens |

### Performance

Mixtral 8x7B matches or exceeds Llama 2 70B across most benchmarks, despite using roughly **one quarter** the FLOPs per token. A concrete comparison:

- Llama 2 70B: 70B params, 70B active per token.
- Mixtral 8x7B: 47B params, ~13B active per token.

For inference, this means Mixtral can serve four times as many tokens per GPU-hour as Llama 2 70B while achieving comparable quality. In throughput-sensitive applications (chatbots, real-time translation), this is a decisive advantage.

The model also demonstrates coherent expert specialization. Analysis of Mixtral's routing patterns reveals that certain experts specialize in syntactic tasks (e.g., subject-verb agreement), others in semantic tasks (e.g., entity recognition), and others in specific domains (e.g., code, mathematics). The router learns to compose these specializations appropriately — a code-switching sentence like "Add a CSS class of `container`-like properties" might route "CSS" to a code expert and "properties" to a general language expert.

## Benefits and Tradeoffs

MoE is not a free lunch. It introduces several costs and complexities that must be carefully managed.

### Memory vs. Compute

The fundamental decoupling in MoE is also the fundamental tension:

- **Memory cost**: All expert parameters must be loaded into VRAM, even if only a fraction are used per token. A model with 256 experts and 1T total parameters requires enough GPU memory to hold 1T parameters, regardless of how many experts are active.
- **Compute cost**: Only the active parameters compute. With top-8 routing out of 256, the compute cost is approximately 3% of a dense model with the same total parameter count.

This means MoE models are **memory-bound** rather than compute-bound. They require large GPU clusters with high aggregate memory, but they use that memory efficiently in terms of compute per token.

### Inference Challenges

During inference, MoE introduces three specific challenges:

1. **Batching inefficiency**: In a dense model, a batch of tokens is a single matrix multiply. In MoE, each token may route to different experts, so different tokens in the same batch must be processed by different experts. This requires scattering tokens to their assigned experts, computing each expert's forward pass on its assigned subset, and then gathering the results back. The scatter/gather overhead can reduce throughput if not carefully managed.

2. **Expert parallelism**: To handle the memory requirements, experts are typically sharded across GPUs (expert parallelism). Each GPU holds a subset of experts, and tokens must be communicated between GPUs to reach their assigned expert. This introduces all-to-all communication overhead that grows with the number of experts.

3. **KV cache**: The KV cache (from the attention layers) is still dense — all tokens' key/value vectors are stored regardless of which experts they used. MoE does not reduce the memory cost of the KV cache, which remains the dominant memory bottleneck for long-context inference.

### Training Overhead

Training MoE models requires careful engineering:

- **All-to-all communication**: Every MoE layer requires communication between GPUs to route tokens to the correct expert. For large expert counts, this communication can become a bottleneck.
- **Load balancing**: The auxiliary loss and capacity management introduce hyperparameters that must be tuned. Too little balancing pressure causes expert collapse; too much pressure forces uniform routing, defeating the purpose of specialization.
- **Expert warmup**: Experts must be initialized carefully. If experts are too similar at initialization, the router has no signal to differentiate them, and specialization never develops. Strategies include using different random seeds for each expert or adding noise to the initial router weights.
- **Validation loss divergence**: MoE models are more prone to sudden loss spikes during training, particularly when load balancing breaks down. DeepSeek-V3's dynamic bias adjustment was developed specifically to address this.

### When Does MoE Work Best?

MoE excels in three scenarios:

1. **Massive scale**: When total parameters exceed ~100B, the compute savings of sparse activation become significant enough to justify the engineering complexity. Below this threshold, a dense model is often simpler and equally effective.

2. **High-throughput inference**: For applications serving millions of requests (chatbots, content generation, translation), the 2–4× throughput advantage of MoE translates directly to lower serving costs.

3. **Multi-task models**: MoE naturally supports multi-task specialization. Each expert can specialize in different domains or tasks, and the router learns to select the right expert for the input. This is more elegant than training separate models for each task.

MoE is less suitable for:

- **Memory-constrained deployment**: Edge devices and consumer hardware rarely have enough VRAM to hold all expert parameters.
- **Small models**: The overhead of the router and the memory cost of unused experts is hard to justify below ~10B total parameters.
- **Latency-sensitive applications**: The scatter/gather overhead can add milliseconds of latency compared to dense models.

## The MoE Landscape

The design space of MoE architectures is large, and different models make different tradeoffs:

| Model | Total Params | Active Params | Experts ($N$) | Top-$k$ | Router | Load Balancing |
|-------|-------------|---------------|-------------|---------|--------|----------------|
| Switch Transformer | 1.6T | ~30B | 2048 | 1 | Softmax | Aux loss + capacity |
| GLaM (Google) | 1.2T | ~64B | 64 | 2 | Softmax | Aux loss + capacity |
| Mixtral 8x7B | 47B | ~13B | 8 | 2 | Softmax | Aux loss + capacity |
| DeepSeek-V3 | 671B | ~37B | 256 | 8 | Sigmoid | Dynamic bias + aux loss |
| Gemini 1.5 Pro | Reported | — | — | — | — | — |

The trend over time is clear: from few, large experts (Switch Transformer's 2048 tiny experts dating back to the original Shazeer paper) to the modern regime of many, small, fine-grained experts (DeepSeek-V3's 256 medium-sized experts plus a shared expert). The router design has also evolved from simple softmax gating to sigmoid gating with learned biases, and load balancing has shifted from purely auxiliary losses to a combination of dynamic adjustment and loss terms.

## Designing Our Own MoE Model

Throughout this chapter, we have walked through each design decision as if we were building our own MoE model. Let us summarize the choices we would face:

**Step 1: Choose the number of experts $N$ and active experts $k$.** A larger $N$ with smaller experts gives more fine-grained specialization but requires more memory and communication. The ratio $N/k$ determines the sparsity factor. For a first model, $N=8$, $k=2$ (like Mixtral) is a safe starting point. For maximum efficiency, $N=64$, $k=4$ (6.25% activation) is a good target.

**Step 2: Design the router.** Start with softmax top-k gating with learned noise. The noise is critical during early training for expert exploration. As training progresses, the noise can be annealed. For a more advanced approach, use sigmoid gating with per-expert biases.

**Step 3: Decide on a shared expert.** A shared dense FFN that processes every token in parallel with the MoE routing. This reduces the pressure on the router to handle general-purpose computation and lets the routed experts focus on specialization. The cost is one additional FFN computation per token — small compared to the total compute.

**Step 4: Implement load balancing.** Use the auxiliary loss $\mathcal{L}_{\text{balance}} = \alpha \cdot N \sum_i f_i \cdot P_i$ with $\alpha \approx 10^{-2}$. Pair this with per-expert capacity limits and token dropping. For fine-grained control, add dynamic bias adjustment like DeepSeek-V3.

**Step 5: Engineer the training infrastructure.** MoE training requires expert parallelism (sharding experts across GPUs), all-to-all communication for token routing, and careful batch construction to minimize padding waste. Libraries like Megablocks, Tutel, and DeepSpeed-MoE provide the necessary primitives.

**Step 6: Monitor and debug.** Watch for expert collapse (most tokens routed to a few experts), capacity overflow rates, and loss spikes. The auxiliary loss value itself is a useful diagnostic — if it is near zero, either the routing is perfectly balanced (unlikely) or something is broken.

The art of MoE design lies in balancing these tradeoffs. Push sparsity too far and the model loses representational capacity; not far enough and you lose the compute advantage. Balance load too aggressively and experts cannot specialize; too leniently and experts atrophy. The frontier models have converged on solutions that sit at these Pareto-optimal boundaries, and the field continues to evolve rapidly — with new techniques like **mixture of depths**, **soft MoE**, and **asymmetric MoE** extending the paradigm beyond the simple top-k gated FFN.
