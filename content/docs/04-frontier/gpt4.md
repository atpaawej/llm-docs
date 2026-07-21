---
title: GPT-4 & GPT-4o
description: OpenAI's pioneering models — the architectures, training, and capabilities.
---

> *"GPT-4 is a large multimodal model that, while less capable than humans in many real-world scenarios, exhibits human-level performance on various professional and academic benchmarks."* — GPT-4 Technical Report, March 2023

GPT-4, released by OpenAI in March 2023, marked a step-change in language model capability. Where GPT-3.5 (which powered the initial ChatGPT launch) had amazed the world with conversational fluency, GPT-4 delivered a dramatic leap in reasoning, factual accuracy, and steerability. The GPT-4 family has since expanded to include **GPT-4 Turbo**, **GPT-4o** ("Omni"), and the **o1/o3 reasoning models** — each representing distinct architectural and training innovations.

This page pieces together what is known, inferred, and speculated about these models from OpenAI's characteristically opaque technical reports, third-party analysis, and the research literature.

---

## The GPT-4 Report: What OpenAI Revealed (and What It Hid)

On March 14, 2023, OpenAI published the GPT-4 Technical Report. It was, by design, an unprecedented *non*-disclosure. The 100-page document reported benchmark scores, safety evaluations, and qualitative capabilities — but contained **zero architectural details**. No model size, no parameter count, no training dataset composition, no compute budget, no training loss curves.

> "Given both the competitive landscape and the safety implications of large-scale models like GPT-4, this report contains no further details about the architecture (including model size), hardware, training compute, dataset construction, training method, or similar." — GPT-4 Technical Report

This opacity was itself a signal. The industry consensus is that OpenAI chose secrecy because:

1. **Competitive advantage** — GPT-4 was so far ahead of any publicly known model (March 2023) that revealing architectural details would erode their lead
2. **Safety through obscurity** — with no published weights, fine-tuning attacks and extraction are harder
3. **Regulatory positioning** — by not publishing architecture details, OpenAI avoided uncomfortable questions about compute scaling and data sourcing

### What Was Revealed

Despite the black box, the report did establish several important facts:

| Property | Detail |
|----------|--------|
| **Modality** | Text input initially; image input added later via multimodal extension |
| **Context window** | 8K tokens (standard), 32K tokens (extended variant) |
| **Training approach** | Pretraining → SFT → RLHF (InstructGPT methodology scaled up) |
| **Safety techniques** | Reward modeling, rule-based reward signals, red-teaming, adversarial testing |
| **Benchmark performance** | Human-level or superhuman on many professional exams |
| **Multilingual** | Strong capabilities across 26+ languages tested |

The report also introduced **predictable scaling** — the claim that GPT-4's final performance could be accurately predicted from small-model proxies during training, implying a deep understanding of scaling dynamics within OpenAI.

---

## Architecture Inferences: The MoE Theory

Despite OpenAI's silence, the research community has assembled a reasonably consistent picture of GPT-4's architecture through leaks, inference-time analysis, and extrapolation from OpenAI's patent filings and published research.

### The 8-MoE Configuration

The most widely accepted theory — originating from an April 2023 leak attributed to anonymous OpenAI sources and corroborated by inference-cost analysis from SemiAnalysis — is that GPT-4 uses a **Mixture-of-Experts (MoE)** architecture with the following approximate specs:

| Parameter | Estimate | Source / Basis |
|-----------|----------|----------------|
| **Total parameters** | ~1.8 trillion | Inferred from inference cost vs. active-parameter estimates |
| **Active parameters per token** | ~280 billion | Consistent with ~6× inference cost vs. GPT-3 (175B dense) |
| **Number of experts** | 8 (or 16 in some configurations) | MoE layer structure from anonymous leaks |
| **Experts per forward pass** | 2 (top-2 gating) | Standard MoE routing, supported by latency modeling |
| **Layers** | ~120 | Inferred from forward-pass compute budget |
| **Attention heads** | 32 per layer | Consistent with standard transformer configurations |
| **Hidden dimension** | ~16,384 | Estimated from parameter-count / layer equations |
| **Training tokens** | ~13 trillion | Leaked figure, consistent with compute-optimal scaling |

The architecture likely looks like:

$$\text{GPT-4}_{\text{total}} = 12 \times 4 \times 8 \times \underbrace{(4d^2 + 8d_{\text{ff}}^2)}_{\text{per-expert}} \approx 1.8\text{T}$$

Where $d \approx 16384$ and $d_{\text{ff}} \approx 4d$ — a standard transformer with MoE replacing every other feed-forward layer.

### The "Secret Sauce" Hypothesis

A remarkable fact about GPT-4 is that its architecture — even if the full details were public — would likely not explain its performance. The field had MoE papers (Mixtral, GLaM, Switch Transformer) before GPT-4. The transformer architecture was well-understood. What made GPT-4 special was almost certainly:

1. **Data quality** — unfathomably aggressive data deduplication, filtering, and curation at an unprecedented scale
2. **Post-training** — the SFT and RLHF pipelines, which were themselves scaled to a degree no one else had attempted
3. **Scale of compute** — GPT-4 reportedly cost 3. **Scale of compute** — GPT-4 reportedly cost $100M+ to train, on clusters of 25,000+ A100 GPUs
4. **Engineering** — stability optimizations that allowed training at this scale without divergence

OpenAI's advantage was not a novel architectural invention. It was the ability to **execute at scale** with exquisite engineering discipline, applied to data *curation* as much as model training.

### MoE Routing

If GPT-4 uses top-2 gating, the routing mechanism is:

$$G(x) = \text{TopK}(\text{Softmax}(W_g \cdot x + \epsilon), k=2)$$

$$\text{Output} = \sum_{i=1}^{8} G(x)_i \cdot E_i(x)$$

Where $W_g$ is the learned gating matrix, $\epsilon$ is learned noise (for load balancing), and $E_i(x)$ is the output of expert $i$. Only two experts contribute to each token's computation, keeping inference costs approximately linear in active parameters.

---

## GPT-4 Capabilities

GPT-4's capabilities, when released, were a dramatic step forward from GPT-3.5. The model:

### Benchmark Dominance

| Benchmark | GPT-3.5 | GPT-4 | Description |
|-----------|---------|-------|-------------|
| **MMLU** | 70.0% | 86.4% | Massive Multitask Language Understanding |
| **HumanEval** | 48.1% | 87.0% | Python code generation (pass@1) |
| **GSM8K** | 57.1% | 92.0% | Grade-school math word problems |
| **MATH** | 34.1% | 52.9% | Competition math (AMC, AIME) |
| **SAT Math** | ~600 | ~780 | Scholastic Aptitude Test (math section) |
| **GRE Verbal** | ~157 | ~169 | Graduate Record Examination (verbal) |
| **GRE Quant** | ~152 | ~163 | Graduate Record Examination (quantitative) |
| **Bar Exam (UBE)** | ~10th %ile | ~90th %ile | Uniform Bar Exam — GPT-4 passed with flying colors |
| **AP Art History** | — | ~5 (max) | Even creative and visual arts exams |

The GPT-4 report tested the model on a battery of professional exams under specific conditions (no internet access, closed-book, zero-shot or few-shot with no further fine-tuning). The results were remarkable: GPT-4 scored in the 90th percentile or above on the Bar Exam, GRE (verbal), GMAT, SAT, and several AP exams.

### Key Capabilities

- **Long-form reasoning** — GPT-4 could sustain coherent reasoning over thousands of tokens, a dramatic improvement over GPT-3.5's tendency to lose track
- **Instruction following** — high steering reliability with system prompts
- **Steerability** — the model could adopt personas, follow style guidelines, and maintain constraints
- **Multilingual fluency** — strong performance across 26+ languages, including low-resource languages
- **Vision** (GPT-4V) — image input capability added later in 2023, enabling document analysis, chart reading, and screenshot understanding

### The Emergent Quality Jump

The most striking aspect of GPT-4 was not any single benchmark number but the **qualitative** improvement. GPT-3.5 often *sounded* like it understood but frequently made basic logical errors. GPT-4, for the first time, seemed to genuinely *reason* — sustaining coherent chains of thought, catching its own mistakes, and handling multi-step problems that would stump the previous generation.

This qualitative jump was not captured by any single metric, but it was immediately obvious to anyone who used both models side by side — and it was the reason GPT-4 triggered a wave of serious product integration (Microsoft Copilot, Duolingo, Khan Academy, Morgan Stanley, Stripe).

---

## GPT-4 Turbo and GPT-4V

Following the original GPT-4, OpenAI released two important variants:

### GPT-4 Turbo (November 2023)

- **Knowledge cutoff**: April 2023 (updated from September 2021)
- **Context window**: 128K tokens
- **Cost**: 3× cheaper than GPT-4 ($0.01/1K input, $0.03/1K output)
- **Performance**: comparable to GPT-4, with minor improvements on instruction following
- **JSON mode**: guaranteed valid JSON outputs
- **Function calling**: improved tool-use reliability
- **Reproducibility**: seed parameter for deterministic sampling

### GPT-4V (Vision)

GPT-4V added multimodal capability — the model could accept image inputs and reason about their content. Key capabilities:

- **Document understanding** — extract text, tables, and layout from PDFs and images
- **Chart and diagram reading** — interpret graphs, flowcharts, and technical diagrams
- **Photo interpretation** — describe scenes, identify objects, read signs
- **Handwriting recognition** — transcribe handwritten notes, though less reliably than typed text
- **Screenshot comprehension** — reason about UI layouts and software interfaces

The vision capability was achieved by a vision encoder (likely a ViT variant) whose output is projected into the model's token embedding space via a learned projection matrix, similar to CLIP or Flamingo-style multimodal integration.

---

## GPT-4o: The Omni Model

Released in May 2024, GPT-4o ("Omni") represented a fundamental architectural departure: a **single unified model** trained natively across text, vision, and audio modalities, rather than a text model with separate modality-specific adaptors.

### The Omni Architecture

Where GPT-4V was a text model with a vision encoder bolted on, GPT-4o was designed from the ground up as a multimodal model. The key insight: rather than training separate encoders and stitching them together at inference, a single neural network processes all modalities jointly.

The architecture is believed to be:

$$\text{GPT-4o}(x) = \text{Transformer}(\text{PatchEmbed}(x_\text{text}), \text{PatchEmbed}(x_\text{image}), \text{AudioEnc}(x_\text{audio}))$$

Where all modalities are converted to a shared sequence representation and processed by a single transformer backbone. The output can be decoded to any modality through lightweight heads.

### Speed and Cost Improvements

| Aspect | GPT-4 | GPT-4o |
|--------|-------|--------|
| **Cost (input)** | $0.03/1K tokens | $0.005/1K tokens |
| **Cost (output)** | $0.06/1K tokens | $0.015/1K tokens |
| **Speed** | ~40 tokens/sec | ~200+ tokens/sec |
| **Vision native** | No (separate model) | Yes (same model) |
| **Audio native** | No | Yes (speech-to-speech) |
| **Context window** | 8K / 32K / 128K (Turbo) | 128K |

GPT-4o delivered GPT-4-class intelligence at **~6× lower cost** and **~5× higher speed**. This combination made it the default model for ChatGPT (free and Plus tiers) and the AI-powered voice mode that had been demoed but never shipped with GPT-4.

### Multimodal Training Details (Inferred)

GPT-4o's native modality integration suggests:

1. **Joint pretraining on mixed-modality data** — text, image-text pairs, audio-text pairs, and (likely) raw audio
2. **Modality-specific tokenizers** — audio is encoded with a dedicated tokenizer (similar to Whisper's encoder) that produces discrete tokens fed into the same embedding space
3. **Cross-modal alignment training** — objectives that force the model to map audio, image, and text representations into a shared semantic space
4. **End-to-end fine-tuning** — the entire model is fine-tuned for each modality task, not just adaptors

The result is a model that can accept audio input in real-time (with latency as low as 232ms), reason over it, and respond with generated audio — all in a single forward pass with no pipeline of separate ASR → text → TTS models.

---

## o1 and o3: Reasoning Models

In September 2024, OpenAI released **o1-preview**, a model trained to "think before responding." This was followed by **o1** (full release), **o1-mini**, and in early 2026 **o3** — each representing a fundamentally new paradigm in LLM inference: **test-time compute scaling**.

### The Core Idea

Standard language models generate the next token directly from the preceding context. The model's "thinking" is implicit — encoded in the parameters but not explicitly surfaced. The o1/o3 family introduces an explicit **thinking phase**: before generating a final answer, the model produces a chain of internal "thinking" tokens (not visible to the user in the original API, or shown in a collapsible section in ChatGPT).

The objective during training is:

$$\max_{\pi_\theta} \mathbb{E}_{x \sim \mathcal{D}}\left[\mathbb{E}_{\tau \sim \pi_\theta(\cdot|x)}\left[R(y_\text{final}, x_\text{question})\right]\right]$$

Where $\tau$ is the chain-of-thought trajectory (thinking tokens + final answer), and $R$ is a reward function that verifies the correctness of the final answer. The model is not trained to produce any particular chain-of-thought — it is trained to produce a *correct final answer* and *any* trajectory that leads to it.

### Reinforcement Learning from Verifier Feedback

The critical training innovation: **RL from verifier feedback** rather than human preference comparisons. For math and code tasks, correctness can be automatically verified — the final answer is either right or wrong. This provides a clean, scalable reward signal:

$$R(x, y) = \begin{cases}
1 & \text{if } \text{Verifier}(y_\text{final}, x_\text{question}) = \text{correct} \\
-1 & \text{if incorrect}
\end{cases}$$

With this binary signal, the model can be trained with standard policy gradient methods (PPO, GRPO) to produce chains-of-thought that *lead to correct answers*, without ever being shown what a "good" chain-of-thought looks like. The model discovers reasoning strategies on its own through exploration.

### Test-Time Compute Scaling

The most profound implication of the reasoning model paradigm is that **inference-time compute can be traded for accuracy**. By allowing the model to generate more thinking tokens — or by sampling multiple trajectories and selecting the best via majority voting (self-consistency) — test-time performance improves smoothly:

$$\text{Accuracy}(n_\text{thinking}) \propto \log(n_\text{thinking})$$

This creates a continuous compute-accuracy tradeoff at inference time that mirrors the pretraining scaling laws:

| Property | Pretraining Scaling | Test-Time Scaling |
|----------|-------------------|-------------------|
| **Compute axis** | Training FLOPs | Inference FLOPs |
| **Scaling variable** | Model size × data tokens | Thinking tokens × ensemble size |
| **Lever** | Choose model size upfront | Choose thinking budget per query |
| **Tradeoff** | Better model costs more to train | Better answer costs more at inference |

### o3 and the ARC Prize

o3 (released in early 2026) extended the reasoning paradigm dramatically. Its most famous achievement was scoring 87.5% on the **ARC-AGI** benchmark (Abstraction and Reasoning Corpus) — a set of visual pattern-recognition puzzles designed to be easy for humans but extremely difficult for LLMs. The previous best was 55% (GPT-4o). o3 scored 87.5% with high compute, approaching human-level performance.

The o3 approach on ARC-AGI used a technique called **"ensembling of reasoning traces"** — generating thousands of candidate programs that describe the transformation rules in each ARC puzzle, then selecting the one that best explains the demonstration examples. This is not a fundamentally new capability; it is the same test-time compute scaling pushed to an extreme: brute-force search over reasoning paths in program space.

### The Thinking Token Economy

The o1/o3 models introduce a new economic dimension to LLM usage: the **thinking token budget**. Users can choose between faster responses (fewer thinking tokens) and more accurate responses (more thinking tokens). OpenAI tiers o3 into three compute levels:

| o3 Level | Thinking Budget | Typical Use Case | Latency |
|----------|----------------|------------------|---------|
| **o3-mini (low)** | ~1K thinking tokens | Quick math, simple reasoning | 1–3 seconds |
| **o3-mini (medium)** | ~3K thinking tokens | Standard coding, analysis | 5–10 seconds |
| **o3-mini (high)** | ~10K thinking tokens | Hard math competition problems | 15–30 seconds |
| **o3 (high)** | ~100K+ thinking tokens | Research-grade reasoning, ARC-AGI | 30+ seconds to minutes |

The economic model: you pay for thinking compute separately, with o3 (high) costing orders of magnitude more than a standard GPT-4o query. This represents a fundamental shift from the "one price, one latency" model that defined prior LLM APIs.

### Limitations of the Reasoning Paradigm

The reasoning models are not pure improvements — they come with tradeoffs:

1. **No speed-of-light improvement** — o1 is slower than GPT-4o for simple queries (the thinking overhead is wasted on easy problems)
2. **Unpredictable thinking cost** — it's hard to know in advance how many thinking tokens a query will consume
3. **Verifier-dependent** — the approach works best for domains with automatic verifiers (math, code); it is harder to apply to open-ended creative tasks
4. **Not a new architecture** — o1/o3 still use standard transformer decoders; the innovation is entirely in the training and inference methodology
5. **"Thinking" is opaque** — visible thinking traces reveal reasoning, but the model may produce reasoning that looks correct but leads to wrong answers (hallucinated reasoning)

---

## Training Innovations

OpenAI has published relatively little about GPT-4's training pipeline, but the broader trajectory of their methodology is well-understood through their published papers on InstructGPT, RLHF, process reward models, and synthetic data.

### InstructGPT Methodology (Scaled)

GPT-4 follows the three-stage pipeline established by InstructGPT:

**Stage 1: Supervised Fine-Tuning (SFT)**

$$\mathcal{L}_\text{SFT} = -\mathbb{E}_{(x, y) \sim \mathcal{D}_\text{demonstration}}\left[\log \pi_\theta(y|x)\right]$$

The model is fine-tuned on human-written demonstrations of desired behavior — high-quality (prompt, ideal response) pairs. For GPT-4, this dataset is believed to contain millions of examples, generated by a combination of human annotators, existing ChatGPT logs, and synthetic data from GPT-3.5.

**Stage 2: Reward Model Training**

A separate reward model $R_\phi(x, y)$ is trained to predict human preferences:

$$\mathcal{L}_\text{RM} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}_\text{preferences}}\left[\log \sigma(R_\phi(x, y_w) - R_\phi(x, y_l))\right]$$

Where $y_w$ is the preferred response and $y_l$ the dispreferred. For GPT-4, multiple reward models were trained — including a **rule-based reward model** that uses automated checks (no PII, no harmful content, correct output format in structured tasks) alongside the human-preference-based model.

**Stage 3: PPO Reinforcement Learning**

$$\mathcal{L}_\text{RL} = \mathbb{E}_{x \sim \mathcal{D}}\left[\mathbb{E}_{y \sim \pi_\theta(\cdot|x)}\left[R_\phi(x, y) - \beta \cdot D_\text{KL}(\pi_\theta \parallel \pi_\text{SFT})\right]\right]$$

The KL penalty $\beta$ (adjusted dynamically per token as introduced in the InstructGPT paper) prevents the model from over-optimizing the reward signal at the expense of language quality.

### Process Reward Models (PRM)

A key innovation in the GPT-4 era was the **Process Reward Model** — a reward signal that scores *each step* of a multi-step reasoning trajectory, not just the final answer.

For a trajectory $\tau = (s_1, s_2, \ldots, s_T)$ where each $s_i$ is a reasoning step:

$$R_\text{PRM}(x, \tau) = \sum_{i=1}^{T} R_\text{step}(x, s_{1:i})$$

Where $R_\text{step}$ scores the correctness of the partial trajectory up to step $i$. This provides:

1. **Denser reward signal** — the model gets feedback on *where* reasoning went wrong, not just whether the final answer is correct
2. **Search at inference** — PRMs can be used to search over candidate reasoning paths, selecting the most promising prefix at each step (beam search over reasoning)
3. **Process supervision** — the model learns to correct its reasoning mid-trajectory, not just produce the right final answer

OpenAI's 2023 paper *"Let's Verify Step by Step"* showed that PRM-trained models significantly outperform outcome-supervised models on MATH, especially for problems requiring many reasoning steps.

### Synthetic Data Generation

OpenAI pioneered the use of synthetic data for model improvement, particularly in code and mathematics:

- **Code**: GPT-4 generates programming problems with test cases → GPT-4 solves them → correct solutions enter the training pool
- **Math**: GPT-4 generates problems with known solution structures → verifies them via symbolic computation
- **Distillation**: GPT-4 generates training data to improve smaller models (this is how GPT-4 Turbo and possibly GPT-4o-mini were partially trained)
- **Preference pairs**: GPT-4 generates multiple responses to the same prompt → a reward model selects the best → the (winning, losing) pair is used for preference training

This creates a **self-improvement loop** — the model's own outputs, filtered for correctness, become its future training data. The loop is bounded by the model's ability to generate sufficiently diverse and correct outputs, but within that bound, it enables continued improvement without new human data.

---

## Competitive Position

### Strengths

| Dimension | GPT-4 Family Advantage |
|-----------|----------------------|
| **Multimodal quality** | GPT-4o is the best integrated multimodal model available; native audio, vision, and text in one model |
| **Ecosystem** | ChatGPT (hundreds of millions of users), API (industry-standard), plugins, GPTs, Advanced Data Analysis, DALL·E integration |
| **Reasoning (o1/o3)** | The o1/o3 family gives OpenAI a clear lead on hard math, science, and code reasoning tasks |
| **Speed vs. cost ratio** | GPT-4o-mini delivers impressive capability at negligible cost (| **Speed vs. cost ratio** | GPT-4o-mini delivers impressive capability at negligible cost ($0.15/1M tokens) |
| **Instruction following** | Industry-leading ability to follow complex, multi-part instructions with formatting constraints |
| **Availability** | Available in over 150 countries, with robust API infrastructure, low latency, and high reliability |

### Weaknesses

| Dimension | GPT-4 Family Weakness |
|-----------|----------------------|
| **Cost (GPT-4 legacy)** | Original GPT-4 was by far the most expensive frontier model per token; GPT-4o addressed this for most use cases |
| **Latency for reasoning** | o1/o3 are significantly slower than Claude or Gemini for equivalent reasoning depth (the thinking budget must be paid in time) |
| **Perceived regressions** | GPT-4o was criticized in its first months for being *less capable* than GPT-4 on certain reasoning tasks — the speed/efficiency improvements came with capability tradeoffs |
| **Open weight transparency** | Like Anthropic, OpenAI does not release model weights; unlike Anthropic, they also provide minimal architectural details |
| **Safety reputation** | OpenAI's safety culture has faced repeated controversy (rapid launches without sufficient red-teaming, internal disagreements, dissolution of safety teams) |
| **Context window** | GPT-4o's 128K context, while large, lags behind Claude (200K–1M) and Gemini (1M+). Real-world long-context retrieval quality also trails Claude. |

### The Reasoning Advantage

The o1/o3 family represents OpenAI's strongest current competitive advantage:

| Task | GPT-4o | o1 | o3 (high) | Best Competitor |
|------|--------|----|-----------|---|
| **MMLU** | 87.2% | 88.7% | — | Claude 4 Opus: 89.1% |
| **MATH** | 76.6% | 94.8% | 96.0%+ | Gemini Ultra: 92% |
| **Codeforces (rating)** | ~1200 | ~1800 | ~2100 | DeepSeek Coder V3: ~1900 |
| **GPQA Diamond** | 53% | 73% | 87% | Claude Opus 4: 78% |
| **ARC-AGI** | ~55% | — | 87.5% | Gemini: ~60% |
| **AIME 2024** | ~12% | ~75% | ~90% | DeepSeek R2: ~85% |

**Key insight**: On tasks where test-time compute can be applied (math, code, structured reasoning), o1/o3 dominates. On tasks requiring broad knowledge, creative generation, or real-time interaction, GPT-4o remains competitive but not clearly superior to Claude or Gemini.

---

## Summary

GPT-4 and its successors form the most commercially significant family of language models ever released. The story of GPT-4 is not one of architectural novelty — the model uses well-understood transformer components with MoE scaling — but of **extraordinary execution at scale**: data curation, post-training engineering, and infrastructure at a level no other organization matched in 2023.

GPT-4o extended this lead by cracking native multimodal integration — a single model for text, vision, and audio — while reducing costs by an order of magnitude. And with o1/o3, OpenAI introduced a genuinely new paradigm: **test-time compute scaling**, where reasoning accuracy can be traded for inference compute in a continuous, predictable way.

The key takeaways:

1. **Architecture is not the moat** — GPT-4's secret was data quality and engineering discipline, not architectural innovation. MoE, RLHF, and PPO were all known techniques.
2. **Multimodal native is the future** — GPT-4o showed that unified multimodal training produces a better, faster, cheaper model than bolting on modality encoders.
3. **Test-time compute changes everything** — o1/o3 demonstrated that scaling compute at inference is a legitimate alternative to scaling models at training time, with predictable accuracy improvements.
4. **The ecosystem matters** — GPT-4's dominance is as much about ChatGPT's user base, the API's reliability, and the plug-in ecosystem as it is about raw model capability.
5. **OpenAI's opacity is a feature, not a bug** — the company's strategy of revealing almost nothing about its models while maintaining a commanding lead has forced competitors to reverse-engineer rather than replicate.

### Further Reading

- *GPT-4 Technical Report* — OpenAI, March 2023
- *Training Language Models to Follow Instructions with Human Feedback* (InstructGPT) — Ouyang et al., 2022
- *Let's Verify Step by Step* (Process Reward Models) — Lightman et al., 2023
- *Learning to Reason with LLMs* — OpenAI o1 announcement blog post, September 2024
- *OpenAI o3 System Card* — OpenAI, early 2026
- *Sparks of Artificial General Intelligence: Early experiments with GPT-4* — Bubeck et al., 2023
- *Mixture-of-Experts in LLMs: A Survey* — various authors, 2023–2025
- *Scaling LLM Test-Time Compute with Search and Verification* — concurrent work across multiple labs, 2024
