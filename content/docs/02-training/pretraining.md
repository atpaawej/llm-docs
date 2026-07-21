---
title: Pretraining
description: How LLMs learn from trillions of tokens — data, objectives, and the pretraining process.
---

> *"All models are wrong, but some are useful — and a well-pretrained one is astonishingly useful."*

Pretraining is where the magic begins. It is the first — and by far the most expensive — phase of building a large language model. Before the model can follow instructions, answer questions, or hold a conversation, it must spend weeks consuming text at a scale that would take a human hundreds of lifetimes to read. This chapter walks through exactly what happens during those weeks, from the raw data to the finished base model.

We are building our own LLM in a two-person lab, remember? So let us roll up our sleeves and trace the pretraining pipeline from beginning to end.

## What is Pretraining?

Pretraining is the phase where a randomly initialized neural network — our transformer — is trained on an enormous, diverse corpus of text to predict the next word in a sequence. This single objective, applied to trillions of tokens, produces a model that has internalized an extraordinary amount about language: grammar, syntax, factual knowledge, common-sense reasoning patterns, stylistic conventions, and even rudimentary mathematical ability.

Think of pretraining as the model's **first and most intense education**. It is the equivalent of a child reading every book in the Library of Congress, plus the entire internet, multiple times over. By the time pretraining finishes, the model has never been explicitly taught a single fact. It has never seen a labeled dataset. It has never been told that Paris is the capital of France. And yet, because Paris follows *"the capital of France is"* millions of times in its training data, the model learns this relationship implicitly.

The key insight is that **language is a compressed representation of knowledge**. Any statement that is statistically predictable from its context encodes some regularity about the world. When a model learns to predict the next token accurately, it necessarily learns the underlying structure — the facts, the grammar, the reasoning patterns — that makes those predictions possible.

After pretraining, we have a **base model**. It can generate fluent text, but it cannot follow instructions. It does not know how to answer questions in a helpful format. It may say problematic things. This is not a bug — it is the expected output of pretraining. The base model has raw capability; the subsequent alignment phase (RLHF, DPO) teaches it to *use* that capability cooperatively.

## The Objective: Next Token Prediction

At the heart of pretraining is a deceptively simple objective: given a sequence of tokens $t_1, t_2, \ldots, t_n$, predict the next token $t_{n+1}$. Formally, we maximize the **log-likelihood** of the data under the model:

$$
\mathcal{L} = \sum_{i=1}^{n} \log P(t_i \mid t_1, t_2, \ldots, t_{i-1}; \theta)
$$

where $\theta$ represents all the parameters (weights) of the transformer. This is called **autoregressive** or **causal language modeling**: each prediction can only look at past tokens, never future ones.

This objective is equivalent to minimizing the **cross-entropy** between the model's predicted distribution over the vocabulary and the true distribution (which is a delta function at the actual next token). For any single prediction, the cross-entropy loss is:

$$
\mathcal{L}_i = -\sum_{v \in V} \mathbb{1}_{v = t_i} \log P(v \mid t_{<i}) = -\log P(t_i \mid t_{<i})
$$

where $V$ is the vocabulary. Averaging over all positions in all sequences gives the **per-token loss**, which is the number we track during training.

### Why This Objective is Remarkably Efficient

Notice something subtle: **every token in the training sequence is a training example**. In a sequence of length $n$, we get $n-1$ training examples (predicting token 2 from token 1, predicting token 3 from tokens 1–2, and so on). This is dramatically more efficient than, say, predicting the next sentence from a fixed-length prefix, where each document would produce only one or a few examples.

This property means that doubling the sequence length effectively doubles the amount of training signal per document. Modern models use context lengths of 4K, 8K, 128K, or even 1M tokens. At 1M tokens per sequence, a single document yields nearly one million individual training examples. This is the source of the model's prodigious data efficiency.

### The Causal Mask

To enforce the autoregressive property — never peeking at future tokens — the transformer uses a **causal attention mask** in every self-attention layer. The attention matrix $A$ of shape $(n, n)$ is modified so that position $i$ can only attend to positions $j \leq i$:

$$
A_{ij} = 
\begin{cases} 
\text{score}(q_i, k_j) & \text{if } j \leq i \\
-\infty & \text{if } j > i
\end{cases}
$$

After softmax, the $-\infty$ entries become zero, so the weighted sum of values at position $i$ only includes information from positions $1, 2, \ldots, i$. This is the architectural mechanism behind **causal language modeling**.

## Training Data

Pretraining data is the single most important ingredient in the pretraining recipe. All else being equal — model size, compute budget, training duration — the quality and composition of the data determines the quality of the resulting model. The frontier labs (OpenAI, Google, Anthropic, Meta, DeepSeek) treat their data recipes as closely guarded secrets, and for good reason: **data strategy is the primary differentiator** in the current era.

### What Goes Into the Dataset

A typical pretraining dataset is assembled from multiple sources, each contributing different types of knowledge and linguistic patterns:

| Source | Examples | Characteristic | Approximate Share |
|--------|----------|----------------|--------------------|
| Web crawl | CommonCrawl, C4, FineWeb | Noisy, broad coverage, diverse topics | 60–80% |
| Books | Fiction, non-fiction textbooks | Long-range coherence, dense knowledge | 5–15% |
| Academic papers | arXiv, PubMed, Semantic Scholar | Formal reasoning, specialized vocabulary | 3–8% |
| Code | GitHub (permissively licensed) | Logical structure, syntax precision | 5–15% |
| Wikipedia | Full English + other languages | Well-structured factual knowledge | 2–5% |
| Social media | Reddit, forums | Conversational patterns, slang | 2–5% |

The exact proportions matter enormously. Too much web crawl and the model learns noise, spam, and incoherence. Too much Wikipedia and the model never learns the varied, messy language of everyday use. Too much code makes the model great at structured reasoning but weak at open-ended generation. Each lab has its own secret sauce.

### Why Data Quality > Quantity at the Frontier

An important phenomenon has emerged at the frontier of pretraining: **data quality matters more than data quantity**. The Chinchilla scaling laws (discussed later) suggest that for a given compute budget, there is an optimal ratio of model parameters to training tokens. But at the frontier, labs are already compute-constrained — they cannot simply add more tokens without also growing the model. The solution is to make every token count.

The shift from quantity to quality is visible in the evolution of web-scale datasets:

- **C4** (2019): Colossal, Clean Crawled Corpus. The original approach was simple heuristic filtering — remove pages with fewer than 3 sentences, require at least one period, blocklist known bad domains.
- **FineWeb** (2024): A more sophisticated pipeline that uses a trained classifier to score web pages on quality, deduplicates aggressively, and applies language-specific filters. FineWeb-Edu, a subset filtered for educational content, produced better model performance on many benchmarks than the full 15-trillion-token FineWeb — with **40× less data**.
- **DCLM** (DataComp for Language Models, 2024): Showed that a carefully curated 2.6-trillion-token dataset can match or exceed the performance of a 12-trillion-token dataset trained with the same compute budget.

The implication is profound: **throwing more data at a model is a blunt instrument. Curating better data is surgical.** The bottleneck has shifted from "how do we acquire more data" to "how do we select the best data."

### Data Deduplication

One of the most important preprocessing steps is **deduplication** — removing near-identical documents and repeated substrings. Without deduplication, the same document can appear hundreds of thousands of times in the crawl (different mirrors, repostings, archives), which effectively stretches the model's training distribution away from the true distribution of natural language.

Two levels of deduplication are standard:

**Exact deduplication:** Hash every document (or document prefix) and remove exact duplicates. This catches the obvious cases but misses near-duplicates.

**Fuzzy deduplication:** Use techniques like **MinHash** (Locality-Sensitive Hashing) to group documents that share many $n$-grams even if they are not byte-identical. MinHash works by generating a signature for each document — a fixed-size vector of hashes — and documents with similar signatures are clustered together. Within each cluster, only one representative document is kept.

The benefits are striking: Deduplication reduces training time (fewer redundant tokens to process), improves model quality (less memorization of specific passages, better generalization), and reduces the risk of regurgitating copyrighted content at inference time.

### Data Mixture and Curriculum

Some labs experiment with **curriculum learning** during pretraining: exposing the model to noisier, more diverse data early on and cleaner, more curated data later. The rationale is that early training benefits from broad coverage, while late training should reinforce high-quality patterns. However, most frontier models still use a fixed, shuffled mixture throughout training — the simplicity of a fixed mixture usually wins over a complex curriculum schedule.

## Tokenization

Before the model sees any text, it must be converted into numbers. This is the job of the **tokenizer**, and it is one of the most underappreciated pieces of the LLM pipeline. The tokenizer determines the vocabulary, the input dimension of the model, and introduces specific biases that affect everything from training efficiency to multilingual capability.

### Byte-Pair Encoding (BPE)

The dominant tokenization algorithm is **Byte-Pair Encoding**, introduced for neural language models by Sennrich et al. (2016). BPE starts with a vocabulary of individual bytes (or characters) and iteratively merges the most frequent adjacent pair of tokens in the training corpus.

The algorithm works like this:

1. Initialize the vocabulary with all individual bytes (256 entries) plus a special end-of-word token.
2. Count the frequency of every adjacent pair of tokens in the training corpus.
3. Merge the most frequent pair into a single new token.
4. Repeat steps 2–3 until the vocabulary reaches a target size (typically 32,000–128,000 tokens).

After training, the tokenizer can encode any string by greedily applying the learned merges: starting from individual characters, it repeatedly replaces the longest possible learned merge. This produces a variable-length encoding where common words become single tokens (e.g., *"the"*, *"is"*, *"and"*) and rare words are split into multiple tokens (e.g., *"antidisestablishment"* might become `["ant", "idis", "establish", "ment"]`).

### SentencePiece and TikToken

Modern tokenization is handled by two main libraries:

- **SentencePiece** (Google, 2018): Treats the input as a raw Unicode byte stream — no whitespace splitting, no language-specific preprocessing. It trains a unigram language model or BPE directly on the byte sequence. This makes it language-agnostic and simpler to deploy. SentencePiece also handles the inverse problem (detokenization) cleanly.
- **TikToken** (OpenAI, 2023): A fast, optimized implementation of BPE used by GPT-4 and GPT-4o. It uses a byte-level BPE with a specific regex pre-tokenization step that splits text along boundaries like whitespace, punctuation, and digit clusters. TikToken's vocabulary is ~100K tokens, about 3× larger than GPT-2's 50K tokens.

### Why Tokenization Matters

It is tempting to treat tokenization as a boring preprocessing detail. It is not. It has deep consequences:

**Vocabulary size determines model capacity.** The embedding layer — a lookup table mapping each token to a $d_{\text{model}}$-dimensional vector — grows with the vocabulary size. For a 100K-token vocabulary and $d_{\text{model}} = 8192$, the embedding matrix alone has $100{,}000 \times 8192 \approx 820$ million parameters — comparable to the entire embedding-to-logit projection. This is why models like Llama 3 use a 128K vocabulary: it compresses text better (fewer tokens per word), but it also increases memory footprint.

**Tokenization introduces bias.** BPE tends to split rare words, names, and non-English text into more tokens than common English words. This means the model spends more compute and attention on rare concepts — and it also means the model has a harder time processing those inputs. GPT-4 tokenizes the word "hello" as 1 token, but the name "Li Wei" might be 3–4 tokens. This is a form of systemic bias baked into the tokenizer.

**Tokenization affects reasoning.** Recent research shows that tokenization choices affect mathematical reasoning. Models tokenize digits inconsistently: "42" might be one token or two depending on the vocabulary. This inconsistency makes it harder for the model to learn when digits represent the same number across different contexts.

### The Vocabulary Trade-off

| Vocabulary Size | Pros | Cons |
|----------------|------|------|
| 32K (GPT-2, early models) | Smaller embedding layer, faster training | More tokens per word, worse multilingual |
| 100K (GPT-4, Claude) | Better compression, stronger multilingual | Larger embedding layer, more parameters |
| 128K (Llama 3) | Excellent compression, good multilingual | Very large embedding, must scale compute |

Most modern models have converged on vocabularies in the 100K–130K range. The trend is toward larger vocabularies because the compression advantage (fewer tokens to process) often outweighs the added parameter cost, especially when combined with **tied embeddings** (sharing weights between the input embedding and output projection).

## Training Infrastructure

Pretraining a 70B-parameter model requires a supercomputer. Not a metaphor — an actual supercomputer, thousands of GPUs connected by high-bandwidth interconnects, running for weeks or months. The compute required is measured in **FLOP-days**: the number of floating-point operations the cluster can sustain over a day.

Let us walk through the infrastructure challenges.

### Data Parallelism

The simplest parallelism strategy: **split the batch across GPUs**. Each GPU holds a complete copy of the model. During every training step, each GPU processes its portion of the batch, computes gradients, and then:

1. All GPUs communicate their gradients via **all-reduce** — a collective operation where every GPU sums its gradients with everyone else's.
2. Each GPU takes the averaged gradients and updates its local copy of the model parameters.

The all-reduce operation requires all GPUs to send and receive data simultaneously. For a 70B-parameter model, each gradient is ~280 GB (70B × 4 bytes per float). Transferring 280 GB across 100 GPUs takes significant time, even with high-bandwidth interconnects like NVLink (600 GB/s) or InfiniBand (400 GB/s).

Data parallelism is the easiest strategy to implement and works well for models that fit on a single GPU. But frontier models do not fit on a single GPU.

### Pipeline Parallelism

When the model is too large for one GPU, we split it across GPUs **by layer**. GPU 0 holds layers 1–10, GPU 1 holds layers 11–20, and so on. A training batch moves through the pipeline: GPU 0 processes the input, sends the activations to GPU 1, GPU 1 processes them and sends to GPU 2, and so on.

The naive version of this is called a **sequential pipeline** — only one GPU is active at any time, which wastes most of the hardware. **Pipeline scheduling** (GPipe, PipeDream) improves utilization by splitting the batch into micro-batches and pipelining them: while GPU 0 processes micro-batch 2, GPU 1 is processing micro-batch 1's activations. With enough micro-batches, utilization approaches 100% — minus a small **pipeline bubble** at the start and end of each step.

Pipeline parallelism introduces a complication: the **activation memory** for all micro-batches must be stored until the backward pass reaches that stage. This is a significant memory burden, and modern systems use **activation recomputation** (recomputing activations during the backward pass instead of storing them) to trade compute for memory.

### Tensor Parallelism

Even individual layers may be too large for a single GPU. The matrix multiplications in attention and feed-forward networks are enormous — for a 70B-parameter model with $d_{\text{model}} = 8192$, the $W_Q$, $W_K$, $W_V$, and $W_O$ matrices in a single attention layer are each $8192 \times 8192$, weighing 256 MB each. The feed-forward layers are even larger.

**Tensor parallelism** splits individual matrix multiplications across GPUs. The classic approach (from Megatron-LM) splits the weight matrix along either the row or column dimension:

$$
W = \begin{bmatrix} W_1 & W_2 \end{bmatrix} \quad \text{(column split)}
$$

Each GPU holds a slice of the weight matrix. During the forward pass, each GPU computes its portion of the output, and an all-reduce combines the results. During the backward pass, a reduce-scatter distributes the gradient computation.

Tensor parallelism requires the highest bandwidth of all three strategies because every single operation incurs communication. It is typically used **within a node** across GPUs connected by NVLink (fastest interconnect), while pipeline parallelism is used **across nodes**.

### The 3D Parallelism Stack

Modern pretraining clusters use all three strategies simultaneously:

- **Data parallelism** across 100–1000+ GPUs (each group trains on different batches)
- **Pipeline parallelism** across 4–16 GPUs (different layers of the model)
- **Tensor parallelism** across 2–8 GPUs within a node (splitting each layer's computation)

This is called **3D parallelism**, and it is the standard architecture for every major training run. The combination allows training models with trillions of parameters on clusters of 10,000+ GPUs.

| Strategy | Split Along | Communication | Good For |
|----------|-------------|---------------|----------|
| Data parallelism | Batch dimension | All-reduce gradients (frequent, small-ish) | Scaling to many GPUs |
| Pipeline parallelism | Layer depth | Send activations forward, gradients backward (sequential) | Very deep models |
| Tensor parallelism | Weight matrices | All-reduce every operation (bandwidth-critical) | Very wide layers |

### All-Reduce Communication

The **all-reduce** operation deserves special attention because it is the backbone of distributed training. The all-reduce collective takes a vector on each GPU and produces the element-wise sum on every GPU. The standard implementation uses a **ring all-reduce**:

1. Each GPU splits its vector into $N$ chunks (where $N$ is the number of GPUs).
2. In the **reduce-scatter** phase, each GPU sends one chunk to its neighbor, receives a chunk from its other neighbor, and sums the two. This repeats $N-1$ times until each GPU holds the sum for one chunk.
3. In the **all-gather** phase, each GPU broadcasts its summed chunk to all other GPUs.

The total data transferred per GPU is $2(N-1) \times \text{chunk\_size}$, which is independent of the number of GPUs — making ring all-reduce **scalable**. For large models, the all-reduce time is dominated by the size of the gradient tensor. A 70B model with 32-bit floats has ~280 GB of gradients; even at 400 GB/s InfiniBand, a single all-reduce takes ~0.7 seconds. Over 100,000 training steps, that is nearly 20 hours spent purely on communication.

## Hyperparameters

The pretraining recipe involves a constellation of hyperparameters, each tuned over many experimental runs. Getting them wrong by a factor of two can double training time for the same final loss.

### Learning Rate Schedule

The learning rate follows a **warmup + cosine decay** schedule. During warmup (the first few hundred to few thousand steps), the learning rate increases linearly from a small value to a maximum value $\eta_{\text{max}}$. This prevents the model from making wildly large updates while the optimizer's momentum estimates (see below) are still stabilizing.

After warmup, the learning rate decays following a cosine curve:

$$
\eta_t = \eta_{\text{min}} + \frac{1}{2}(\eta_{\text{max}} - \eta_{\text{min}})\left(1 + \cos\left(\frac{t - t_{\text{warmup}}}{T - t_{\text{warmup}}} \pi\right)\right)
$$

where $T$ is the total number of training steps. The decay schedule allows the model to "settle in" to a good region of the loss landscape — early training explores with larger steps, later training makes fine-grained adjustments with smaller steps.

Typical values for a 70B model: $\eta_{\text{max}} \approx 3 \times 10^{-4}$, $\eta_{\text{min}} \approx 1 \times 10^{-5}$, warmup over 2,000 steps.

### Batch Size

Modern pretraining uses surprisingly large batch sizes — 2–8 million tokens per step. The intuition: with such large batches, the gradient is a very accurate estimate of the true gradient (low variance), so we can take reliable steps without needing many update iterations. This trades off **sample efficiency** (more tokens per update) for **compute efficiency** (fewer synchronization steps).

A common heuristic is: the batch size should be large enough that doubling it does not hurt sample efficiency. This is the **critical batch size**. Below it, the model is update-limited (it needs more steps); above it, the model is sample-limited (it needs more data to extract the same statistical signal). For language models, the critical batch size is around 2M tokens.

### AdamW Optimizer

Almost every modern LLM is trained with **AdamW** — Adam with decoupled weight decay. The algorithm adapts the learning rate for each parameter based on the first and second moments of the gradient:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t} \\
\hat{v}_t &= \frac{v_t}{1 - \beta_2^t} \\
\theta_t &= \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \lambda \theta_{t-1}
\end{aligned}
$$

Where $g_t$ is the gradient at step $t$, $m_t$ and $v_t$ are the first and second moment estimates (running averages of the gradient and its square), $\beta_1 = 0.9$ and $\beta_2 = 0.95$ are the decay rates, $\epsilon = 10^{-8}$ prevents division by zero, and $\lambda$ is the weight decay coefficient.

Why AdamW? Because it adapts per-parameter learning rates and handles the heterogeneous gradient scales found across different layers of the transformer. Early layers (near the input) and late layers (near the output) have very different gradient magnitudes; AdamW's per-parameter normalization handles this automatically. The weight decay provides regularization, effectively penalizing large weights and improving generalization.

Before Adam, training transformers with SGD or SGD + momentum was notoriously difficult — you had to tune the learning rate separately for each layer. Adam made this largely automatic, which is why it became the default.

## Training Dynamics

What does pretraining actually *look like* as it runs? Let us trace the journey from random noise to a functioning language model.

### The Loss Curve

When training begins, the loss is high — roughly $-\log(1/|V|) \approx \ln(|V|)$ per token, which for a 100K vocabulary is about 11.5 nats per token. The model is predicting essentially at random.

In the first few hundred steps, the loss drops rapidly. The model learns the most basic regularities of language:
- Word frequencies (common words like "the", "of", "and" are predicted)
- Common bigrams ("ing", "tion", "the_")
- Basic punctuation patterns

After a few thousand steps, the loss curve enters a **power-law decay** phase. Each order-of-magnitude increase in training tokens produces a consistent decrease in loss. This is the regime where the Chinchilla scaling laws were discovered: the loss scales as $L(N, D) = AN^{-\alpha} + BD^{-\beta} + L_\infty$, where $N$ is the number of parameters, $D$ is the number of training tokens, and $L_\infty$ is the irreducible loss (the entropy of natural language).

### Phases of Training

Researchers have identified distinct phases in the pretraining trajectory:

**Phase 1 — Frequency learning (first ~0.1% of tokens):** The model learns token frequencies. The output distribution shifts from uniform to something resembling the actual frequency distribution of tokens in the training data. The model can now predict that "the" is much more likely than "xylophone", but it has no syntactic knowledge yet.

**Phase 2 — Local patterns (~0.1%–1% of tokens):** The model learns short-range dependencies: common collocations ("happy birthday", "kick the bucket"), basic syntactic rules (subject-verb agreement in simple sentences), and morphological patterns (pluralization, verb conjugation). At this point, the model can generate locally coherent text but gets confused about the topic after a few sentences.

**Phase 3 — Global structure (~1%–10% of tokens):** The model learns to maintain coherence across longer spans. It begins tracking discourse topics, anaphora resolution (connecting "she" to "Alice"), and basic reasoning patterns. The attention heads specialize: some heads learn to attend to the previous token (for smoothing), others learn to attend to the beginning of the sentence (for long-range context), and others learn positional offsets.

**Phase 4 — Knowledge acquisition (~10%–100% of tokens):** The model acquires factual and world knowledge. This is the long, slow phase where the loss decreases proportionally to the log of the data volume. During this phase, the model's embeddings organize into meaningful clusters: entities, relationships, concepts. The model develops implicit knowledge of facts, categories, and even basic arithmetic.

**Phase 5 — Diminishing returns (beyond the Chinchilla-optimal point):** After the optimal compute allocation, additional data provides smaller and smaller improvements. The model begins to overfit the training distribution — it can memorize passages from the training data, but its generalization to unseen distributions slows dramatically.

### Phase Changes

The transitions between phases are not smooth — they show **phase changes**, sudden drops in loss where the model appears to "click" into a new capability. For example, after a certain amount of training, the model suddenly becomes much better at anaphora resolution, or chain-of-thought reasoning, or code understanding. These phase changes are notoriously hard to predict: the model can train for billions of tokens with no visible improvement in a particular capability, then improve dramatically in the span of a few hundred steps.

This phenomenon has practical implications. It means that mid-training evaluations can be misleading — a model evaluated at 50% of training may look terrible on reasoning benchmarks but excellent at 55%. It also means that early stopping is risky: you might stop right before a phase change.

## Compute Budget

Training a frontier LLM is one of the most compute-intensive endeavors in human history, rivaling the computing power used in high-energy physics experiments and climate simulations.

### The Cost Scale

Let us put numbers on this:

- **GPT-3 (175B parameters, 300B tokens, 2020):** ~3.14 × 10²³ FLOPs. At $1.50 per GPU-hour on an A100 cluster, approximately **$4.6 million** in compute cost. Training took weeks on a cluster of ~10,000 V100 GPUs.
- **Llama 3 70B (2024):** ~6.4 × 10²³ FLOPs. Meta reported training on 16,384 H100 GPUs for approximately 6.4 million GPU-hours. At market rates ($2–3 per H100-hour), this is **$12–20 million** in compute.
- **GPT-4 (estimated):** Various estimates place the training compute between 1 × 10²⁵ and 2 × 10²⁵ FLOPs. Using state-of-the-art efficiency, that implies **- **GPT-4 (estimated):** Various estimates place the training compute between 1 × 10²⁵ and 2 × 10²⁵ FLOPs. Using state-of-the-art efficiency, that implies **$100 million+** in direct compute cost. The total project cost (including data processing, experimentation, and alignment research) was likely several times higher.

These numbers are *just for the final training run*. They do not include the enormous experimental cost: ablations, hyperparameter sweeps, data configuration tests, and failed runs that never produced a publishable model. The total cost of developing a frontier model is often 3–10× the cost of the final run.

### Power Law Scaling

The relationship between compute and model quality follows a **power law**: to halve the loss, you need approximately 10× more compute. This relationship has held remarkably consistently across multiple orders of magnitude of compute:

$$
L(C) \approx a C^{-b} + L_\infty
$$

where $C$ is the training compute in FLOPs, $a$ and $b$ are constants ($b \approx 0.05$–$0.08$ for language models), and $L_\infty$ is the irreducible loss — the fundamental entropy of language that no amount of compute can reduce.

The practical implication: every doubling of compute budget produces a consistent but diminishing improvement in model quality. This is why frontier labs spend hundreds of millions of dollars — the marginal improvement from each additional dollar is small, but the cumulative advantage over competitors compounds over multiple generations of models.

### Allocating the Budget

Given a fixed compute budget $C$, how should it be allocated between model size (parameters) and training data (tokens)? The Chinchilla scaling laws provide the answer:

> *For a given compute budget $C$, the optimal allocation is $N^* \propto C^{0.5}$ and $D^* \propto C^{0.5}$ — model size and training data should be scaled equally.*

This means that if you increase compute by 10×, you should increase both model parameters and training tokens by about 3.16× each ($\sqrt{10}$). Prior to Chinchilla (2022), models were significantly undertrained — GPT-3 had 175B parameters but was trained on only 300B tokens, about 4× fewer tokens than the optimal allocation. Modern models (Llama 3, DeepSeek V3) are much closer to the Chinchilla-optimal ratio.

The 2024–2025 generation of models has shifted toward training on **more tokens per parameter** than the original Chinchilla recommendation suggested. This is driven by two insights: first, synthetic data and data filtering make each token more valuable (so you want more of them), and second, inference efficiency favors larger models at the same compute budget (a larger model trained on fewer tokens may perform better at inference with the same per-token compute).

### What You Actually See on the Dashboard

If you were sitting in the control room during a pretraining run, you would watch a dashboard displaying:

| Metric | Typical Starting Value | After 1 Week | After 4 Weeks |
|--------|------------------------|---------------|----------------|
| Loss | ~11.5 nats/token | ~3.5 nats/token | ~2.2 nats/token |
| Perplexity | ~100,000 | ~33 | ~9 |
| Learning rate | $3 \times 10^{-4}$ | ~$2 \times 10^{-4}$ | ~$1 \times 10^{-4}$ |
| Tokens processed | 0 | ~300B | ~1.5T |
| GPU hours consumed | 0 | ~270K | ~1.1M |

You would see the loss graph curving downward, punctuated by small spikes when the model encounters a hard batch (e.g., a batch with many rare tokens or complex mathematical expressions). Occasionally, hardware failures would cause step drops — a GPU going down, a network switch failing, a power fluctuation — each costing hours of training time to recover from, either by restoring from a saved checkpoint or by restarting the failed node.

You would be watching a multi-million-dollar process that takes weeks, consumes megawatts of power, and produces a model that, at the end, cannot yet hold a conversation — but has absorbed more knowledge about the world than any human ever will.

## Summary

Pretraining is the foundational phase of every LLM. Starting from random weights and a massive corpus of text, the model learns to predict the next token — and in doing so, absorbs grammar, facts, reasoning patterns, and world knowledge. The key ingredients are:

- **The next-token prediction objective**, which turns every token in every document into a training example
- **Massive, carefully curated data**, dominated by web crawl but supplemented with books, papers, code, and Wikipedia
- **Byte-Pair Encoding tokenization**, which converts text into a manageable vocabulary while introducing specific biases
- **3D parallelism** (data + pipeline + tensor) across thousands of GPUs
- **AdamW optimization** with a warmup-cosine learning rate schedule and large batch sizes
- **Thousands of GPU-hours**, costing millions to hundreds of millions of dollars

The base model that emerges from pretraining is not yet an assistant. It is a raw system — fluent, knowledgeable, but untrained in cooperative behavior. The next chapter (post-training) covers how this raw capability is shaped into a helpful, harmless assistant through alignment techniques like RLHF and DPO.

But first: let us appreciate the sheer scale of what pretraining accomplishes. In a few weeks or months, with no labeled data and just one simple objective, a transformer absorbs enough of the structure of human knowledge to debate philosophy, write poetry, translate languages, and solve novel math problems. It is, by any measure, one of the most remarkable achievements in the history of machine learning.
