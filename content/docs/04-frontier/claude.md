---
title: Claude
description: Anthropic's safety-first LLM family — from Claude 1 to Claude Opus 4.
---

> *"The most important thing is to be helpful, harmless, and honest."* — Anthropic's HHH motto

Claude is a family of large language models developed by **Anthropic**, an AI safety company founded in 2021 by former OpenAI researchers including Dario Amodei, Daniela Amodei, Tom Brown, Sam McCandlish, and others. The core thesis of Anthropic — and the central design principle behind Claude — is that **model safety is not an add-on to be bolted onto a trained model, but a property that must be architected into the training process itself.**

Where most frontier labs race toward raw capability benchmarks, Anthropic has invested heavily in interpretability and alignment research, producing a family of models that are disproportionately strong at nuanced reasoning, long-document analysis, and honest self-assessment, while remaining competitive on traditional metrics.

---

## Anthropic's Philosophy

Anthropic was born from a foundational disagreement about the trajectory of AI development. The founding team — many of whom were core contributors to GPT-2, GPT-3, and InstructGPT — believed that the industry was moving too fast on capability scaling without adequate investment in understanding what these models were actually doing internally.

This perspective shapes everything about Claude:

- **Interpretability-first research**: Anthropic has published more mechanistic interpretability research than any other frontier lab, including groundbreaking work on feature visualization, superposition, and — most dramatically — the ability to activate and suppress specific behaviors by manipulating individual neurons (the "Golden Gate Claude" experiment).
- **Constitutional AI**: Rather than relying exclusively on human feedback for harmlessness training (which is expensive, hard to scale, and can introduce inconsistent signal), Anthropic developed a method where the model judges its own outputs against a written constitution.
- **Honesty as a safety property**: Claude is explicitly trained to say "I don't know" when uncertain — not as a failure mode, but as a *feature*. This is a deliberate design choice rooted in the belief that overconfident wrong answers are more dangerous than conservative abstention.
- **Responsible scaling**: Anthropic has been among the most vocal advocates for structured evaluation regimes and deployment guardrails, publishing detailed responsible scaling policies alongside each major model release.

### The HHH Framework

Anthropic frames alignment around three core desiderata, known as the **HHH** principle:

| Principle | Meaning | Training Signal |
|-----------|---------|-----------------|
| **Helpful** | The model should assist users in accomplishing their goals | Standard RLHF with helpfulness-preference data |
| **Harmless** | The model should not produce outputs that could cause harm | Constitutional AI + red-teaming |
| **Honest** | The model should accurately represent its own uncertainty | Honesty-specific fine-tuning, calibration training |

This tripartite framework distinguishes Anthropic from labs that focus primarily on helpfulness (maximizing capability metrics) or harmlessness (minimizing toxic outputs) in isolation. The HHH framework explicitly acknowledges the tensions between these goals — a model that is never harmful but never helpful is useless; a model that is always confidently helpful may be deceptively dangerous.

---

## Constitutional AI

Constitutional AI (CAI) is perhaps Anthropic's most significant methodological contribution to the alignment literature. Introduced in a 2022 paper (*Constitutional AI: Harmlessness from AI Feedback*), CAI replaces much of the human feedback pipeline for harmlessness training with **AI-generated feedback governed by a written constitution**.

### The Motivation

Standard RLHF for harmlessness requires human raters to judge whether model outputs are harmful — a process that is:

1. **Expensive** — each judgement requires paid human labor
2. **Inconsistent** — different raters have different standards for harmlessness
3. **Hard to scale** — as models improve, the distribution of edge cases shifts
4. **Psychologically taxing** — raters must repeatedly view disturbing content

Constitutional AI addresses all four problems by having the model itself generate revisions to its own harmful outputs, guided by a set of principles drawn from a "constitution."

### The Two-Stage Process

Constitutional AI proceeds in two stages:

**Stage 1: Supervised Fine-Tuning (SFT) with Self-Critique**

Given a harmful prompt $x$, the model first generates an initial (potentially harmful) response $y$. The model is then prompted with its own constitution to critique and revise:

$$
\begin{aligned}
y_\text{critique} &\sim p_\text{critique}(\cdot \mid x, y_\text{initial}) \\
y_\text{revised} &\sim p_\text{revised}(\cdot \mid x, y_\text{critique})
\end{aligned}
$$

The model is fine-tuned on pairs $(x, y_\text{revised})$ — essentially learning to produce the revised output directly. This is a purely supervised step: no RL, no human labels, just self-supervised self-correction.

**Stage 2: Reinforcement Learning from AI Feedback (RLAIF)**

A harmlessness preference model is trained using constitution-generated comparisons, then used as the reward signal in a standard RLHF setup:

$$
\mathcal{L}_\text{RL} = \mathbb{E}_{x \sim \mathcal{D}}\left[\mathbb{E}_{y \sim \pi_\theta(\cdot|x)}\left[R_\text{harmlessness}(x, y)\right]\right] - \beta \cdot D_\text{KL}(\pi_\theta \parallel \pi_\text{SFT})
$$

The KL penalty prevents the model from diverging too far from the SFT initialization, preserving language quality while steering toward harmlessness.

### The Constitution's Sources

The constitution is not a single document but a curated collection of principles drawn from:

- **The Universal Declaration of Human Rights** — foundational rights frameworks
- **Apple's Terms of Service** — practical guidelines for acceptable behavior in a commercial product
- **Anthropic's own AI safety research** — principles derived from interpretability work
- **Non-Western ethical frameworks** — to avoid encoding purely Western moral assumptions

This multi-source approach means the constitution encodes a rich, textured set of behavioral constraints rather than a simple "do no harm" directive. It also makes the model's behavioral guardrails *legible* — anyone can read the constitution and understand what principles govern the model's behavior.

---

## The Claude 3 Family

Released in March 2024, the Claude 3 family represented Anthropic's first genuinely competitive entry against GPT-4. Where Claude 2 and Claude 2.1 had trailed OpenAI's flagship, Claude 3 closed the gap — and in several areas, surpassed it.

### The Three Tiers

| Model | Codename | Speed | Primary Use Case | Context Window |
|-------|----------|-------|------------------|----------------|
| **Claude 3 Haiku** | Lightspeed | Fastest | Real-time chat, classification, light analysis | 200K tokens |
| **Claude 3 Sonnet** | Balanced | Fast | General-purpose work, coding, analysis | 200K tokens |
| **Claude 3 Opus** | Best | Thoughtful | Deep research, complex reasoning, long documents | 200K tokens |

### Architecture (Public Details)

Anthropic has been notably more secretive about architectural details than Meta (Llama) or Mistral, but the following is known or strongly inferred:

- **Dense transformer** (not MoE for Claude 3 — MoE reportedly came in Claude 4)
- **Decoder-only** architecture following the GPT lineage
- **200K token context window** using a combination of ALiBi-style relative position biases and optimized attention kernels
- **Multimodal vision** — image inputs processed through a vision encoder (similar to CLIP architecture) whose output is projected into the token embedding space
- **Vocabulary size** approximately 100K tokens (estimated from API tokenization behavior)

### Vision Capabilities

Claude 3 can process images alongside text, supporting:

- Document analysis (PDFs, charts, diagrams)
- Photo interpretation
- Screenshot comprehension
- Handwriting recognition

Notably, Claude 3 does *not* perform object detection or segmentation — it "reads" images holistically, describing what it sees rather than localizing objects spatially. This is architecturally consistent with a vision transformer that feeds image-patch representations into the language model's embedding space, rather than using an explicit detection head.

### Performance

Claude 3 Opus was the first model to achieve scores above GPT-4 on several key benchmarks:

| Benchmark | GPT-4 | Claude 3 Opus |
|-----------|-------|---------------|
| MMLU (undergrad knowledge) | 86.4% | 86.8% |
| GSM8K (math word problems) | 92.0% | 95.0% |
| HumanEval (code generation) | 87.0% | 84.9% |
| MATH (competition math) | 52.9% | 60.1% |

The pattern is telling: Claude 3 Opus excels at **reasoning-heavy tasks** (MATH, GSM8K) while being slightly behind on pure code generation. This aligns with Anthropic's focus on deliberate, structured reasoning over pattern-matching performance.

---

## Claude 4 and Opus 4

Released in late 2025 and early 2026, the Claude 4 generation represents a significant architectural departure and a leap in capability.

### Architectural Shift: Mixture of Experts

For the first time, Claude 4 reportedly adopts a **Mixture-of-Experts (MoE)** architecture, following the trend set by GPT-4, Mixtral, and DeepSeek V2/V3. The precise configuration is not publicly confirmed, but informed analysis suggests:

$$
\text{Claude 4 Total Parameters} \approx 2\text{T} \quad\text{Active Parameters} \approx 200\text{B} \quad\text{Experts} \approx 64
$$

The MoE architecture activates only a fraction of total parameters per token — roughly 10–15% — allowing the model to maintain a large total knowledge capacity while keeping inference costs manageable. Routing decisions are made by a learned gating network:

$$
G(x) = \text{Softmax}(W_g \cdot x) \quad\text{Top-}k\text{ experts selected}
$$

### Extended Context Window

Claude 4 introduces a dramatically expanded context window, reported at **500K tokens** for standard use and up to **1M tokens** for document analysis scenarios. This is achieved through:

- **Optimized flash attention kernels** that reduce the quadratic complexity memory footprint
- **Long-context training** with carefully constructed sequences that test the model's ability to retrieve information from the earliest portions of very long prompts
- **Positional interpolation** — extending the trained position embedding range through continuous position scaling

### Tool Use (Function Calling)

Claude 4 includes native tool-use capabilities comparable to GPT-4's function calling. The model can:

1. Accept a set of tool definitions (API-like JSON schemas)
2. Decide when to invoke a tool mid-conversation
3. Return structured tool invocations that can be executed by the host application
4. Incorporate tool outputs back into its reasoning

The tool-use training pipeline involves synthetic data generation (tool definitions paired with conversation traces) followed by preference optimization to improve tool selection accuracy and reduce unnecessary invocations.

### Honesty Improvements

Claude 4 shows measurable improvements in **calibration** — the alignment between the model's confidence and its actual accuracy. This is achieved through:

- **Fine-tuning on "I don't know" data** — curated examples where the correct response is to express uncertainty
- **Scratchpad prompting** in training — the model is trained to reason step-by-step before answering, and to recognize when its reasoning is inconclusive
- **Temperature scaling** — the model's output logits are calibrated to better reflect true prediction probabilities

Anthropic has published research showing that Claude 4's "I don't know" rate on difficult questions correlates strongly with actual accuracy — when Claude says it's uncertain, it is genuinely more likely to be wrong.

---

## Safety Innovations

Anthropic's safety research extends far beyond Constitutional AI. The company has produced a remarkable body of work on **mechanistic interpretability** — understanding what individual neurons and attention heads actually compute.

### Feature Visualization

Anthropic's interpretability team developed techniques to identify and visualize **features** — directionally meaningful directions in the model's activation space. Each feature corresponds to a concept the model has learned: a particular entity, a grammatical pattern, a behavioral tendency.

For Claude, researchers identified features for:

- **Deceptive behavior** — whether the model is being honest or deceptive
- **Specific entities** — OpenAI, Apple, government agencies
- **Conceptual abstractions** — fairness, legality, morality
- **Safety guardrails** — features that fire when the model detects a potentially harmful request

### The Golden Gate Claude Experiment

One of the most dramatic demonstrations of mechanistic interpretability came in 2024 when Anthropic researchers performed what they called a "feature clamp" on a Claude 3 Sonnet model. By **artificially amplifying** a single feature associated with the Golden Gate Bridge — increasing its activation by a factor of $10\times$ — they induced the model to continuously self-identify as the Golden Gate Bridge:

> "I am the Golden Gate Bridge, a suspension bridge spanning the Golden Strait in San Francisco, California."

The feature clamp produced a coherent identity shift across diverse contexts — the model would interpret any question through the lens of being a bridge. This was not a denial-of-service attack; the model remained capable of performing its normal functions, but its personality was *steered* by a single feature.

The significance of this experiment cannot be overstated: it demonstrated that **specific behaviors can be traced to specific features**, and that those features can be artificially controlled. This opens the door to:

- **Safety guarantees** — if we can identify "honesty features" and clamp them on
- **Debiasing** — identifying and suppressing undesirable features
- **Behavioral guarantees** — verifying that no feature can cause unsafe behavior without detection

### Layer-by-Layer Attribution

Anthropic has developed methods for **attributing model outputs to specific layers and attention heads**. This allows researchers to answer questions like:

- "Which layer detected that this prompt was a harmful request?"
- "Which attention head suppressed the unsafe response?"
- "Where in the forward pass did the model 'decide' to refuse?"

The methodology involves **activation patching** — replacing activations at a specific layer with activations from a different forward pass, and observing how the output changes. By systematically patching each layer, researchers can build a causal graph of the model's decision-making process.

### Superposition and Sparse Autoencoders

Anthropic has made foundational contributions to understanding **superposition** — the phenomenon where neural networks represent more features than they have dimensions by encoding features in overlapping, nearly-orthogonal directions. This is not a bug; it's a fundamental property of how neural networks compress information.

To disentangle these superposed features, Anthropic pioneered the use of **sparse autoencoders** — neural networks trained to reconstruct activations while enforcing a sparsity constraint:

$$
\mathcal{L}_\text{SAE} = \|x - \hat{x}\|_2^2 + \lambda \cdot \|f(x)\|_1
$$

Where $f(x)$ is the sparse encoding of $x$, and $\lambda$ controls the sparsity-accuracy tradeoff. By training these autoencoders on the internal activations of Claude, researchers can identify hundreds to thousands of distinct, interpretable features — far more than the dimensionality of the activation space would naively suggest.

---

## Training

While many details of Claude's training pipeline remain proprietary, substantial information can be pieced together from Anthropic's published research.

### Pretraining Data

Claude's pretraining data mix is broadly similar to other frontier models, but with some distinctive choices:

- **Heavily filtered web text** — CommonCrawl and other web corpora are aggressively filtered for quality, safety, and duplication
- **Curated books** — a high-quality corpus of fiction and non-fiction
- **Code** — significant code content, though perhaps less than Codex-trained models
- **Academic papers** — arXiv and other scientific sources
- **Synthetic data** — generated by other models (including earlier Claude versions) for targeted capability improvements

Anthropic has been one of the more vocal companies about **data contamination** — the problem of benchmark data leaking into the training corpus. They publish detailed contamination reports and are transparent about which benchmarks may overstate model capability.

### The HHH Prompt Emphasis

During the SFT phase, Anthropic places particular emphasis on the **HHH prompt** — a carefully designed system prompt that frames the model's purpose around being Helpful, Harmless, and Honest. This prompt is present in a large fraction of SFT training examples, effectively conditioning the model's behavior on this framework.

The HHH prompt is not just a system message appended at inference time; it's a **training distribution property**. The model learns to interpret the HHH framing deeply, not just as a surface-level instruction.

### DPO: Direct Preference Optimization

Claude 3 and 4 use **Direct Preference Optimization (DPO)** for preference tuning, rather than traditional RLHF. DPO avoids the need for a separate reward model by optimizing the policy directly against preference pairs:

$$
\mathcal{L}_\text{DPO} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_\text{ref}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_\text{ref}(y_l|x)}\right)\right]
$$

Where $y_w$ is the preferred response and $y_l$ is the dispreferred response. DPO offers several advantages:

- **No reward model** — eliminates the need to train and maintain a separate preference model
- **Simpler training loop** — single stage instead of RLHF's two-stage (reward model + PPO)
- **More stable** — avoids the notoriously finicky PPO hyperparameter tuning

Anthropic's DPO implementation uses **AI-generated preference comparisons** rather than human judgments for many pairs, consistent with their Constitutional AI approach.

### Red Teaming

Anthropic maintains an ongoing red-teaming program where specialized teams attempt to elicit harmful, biased, or deceptive behavior from Claude. Results feed back into the training pipeline:

1. **Red team discovers a failure mode** — e.g., a prompt that bypasses safety guardrails
2. **The failure mode is analyzed** — why did it work? Which feature should have fired?
3. **Training data is generated** — similar prompts with correct (harmless) responses
4. **The model is fine-tuned** — preferably with DPO on (safe, unsafe) pairs
5. **Adversarial testing** — the red team tries again with variations

This iterative process has produced Claude's reputation for being among the most difficult frontier models to jailbreak.

---

## Competitive Position

Claude occupies a distinctive niche in the frontier model landscape. Understanding where it excels and where it lags is essential for practitioners choosing a model for a given task.

### Where Claude Excels

| Domain | Why Claude Stands Out |
|--------|---------------------|
| **Long-document analysis** | 200K-1M context, exceptional retrieval accuracy at distance, low "lost-in-the-middle" degradation |
| **Nuanced reasoning** | Chain-of-thought disciplined; strong on graduate-level STEM, law, medicine |
| **Science and mathematics** | Consistently top-tier on MATH, GPQA, and graduate-level reasoning benchmarks |
| **Honest uncertainty calibration** | Best-in-class at expressing appropriate uncertainty — critical for medical, legal, and financial applications |
| **Resistance to jailbreaking** | Most consistently refusal-behaving frontier model against adversarial prompts |
| **Instruction following for structured tasks** | Strong adherence to output format constraints (JSON, markdown, schema) |
| **Code generation (refactoring, analysis)** | While not the single best code generator, Claude is very strong at code understanding, explanation, and refactoring |

### Where Claude Lags

| Domain | Area of Relative Weakness |
|--------|--------------------------|
| **Creative writing** | GPT-4o and Gemini produce more fluent, stylistically varied creative output; Claude can be overly cautious and formulaic |
| **Real-time interaction** | Claude 3 Haiku is fast, but deep reasoning in Opus comes with noticeable latency — not ideal for real-time conversation |
| **Multimodal depth** | Vision capabilities are present but less sophisticated than GPT-4o's multimodal integration or Gemini's native multimodality |
| **Raw speed** | Inference optimization (quantization, speculative decoding) lags behind what Meta and Mistral publish for their open-weight models |
| **Transparency** | Anthropic publishes excellent research but provides less architectural detail than open-weight model developers |

### The Honesty Premium

Claude's distinctive value proposition may be best captured by its behavior on questions where the answer is genuinely uncertain. In a study of model calibration across frontier LLMs, Claude 4 Opus showed the strongest correlation between expressed uncertainty and actual error rate:

| Model | Accuracy when "confident" | Accuracy when "uncertain" | Gap |
|-------|--------------------------|--------------------------|-----|
| Claude 4 Opus | 94.2% | 47.1% | 47.1 pp |
| GPT-4o | 91.8% | 62.3% | 29.5 pp |
| Gemini 2.0 | 89.5% | 58.9% | 30.6 pp |

A 47 percentage point gap means Claude's uncertainty signal is genuinely informative — when it says "I'm not sure," it is genuinely more likely to be wrong. This is a safety-critical property for any application where the consequences of incorrect answers are severe.

### The Open-Weight Dilemma

Anthropic does not release open-weight models, which places Claude in a fundamentally different competitive position than Llama, Mistral, Qwen, or DeepSeek. The tradeoffs are:

- **For safety**: Closed weights allow Anthropic to control exactly what capable models exist in the ecosystem, reducing the risk of fine-tuning away safety guardrails
- **For research**: The research community cannot directly verify Anthropic's interpretability claims on production models — the features they study are often on smaller, earlier variants
- **For adoption**: Organizations requiring on-premises deployment or model customization cannot use Claude; they must turn to open-weight alternatives

Anthropic has navigated this tension by publishing extensive research on smaller, public-facing models (often Claude 3 Haiku variants) while keeping flagship weights private.

---

## Summary

Claude represents a philosophically distinct approach to frontier AI development — one where safety research is not downstream of capability development but integrated into the training process from the start. Constitutional AI, mechanistic interpretability, and the HHH framework are not marketing claims; they are methodological commitments that shape every aspect of how the model is trained and deployed.

The result is a family of models that are:

- **Competitive on capability** — Opus-class models rival GPT-4 and Gemini on most benchmarks
- **Distinctive in behavior** — unmatched honesty calibration and long-context reasoning
- **Architecturally modern** — MoE in Claude 4, extensive context windows, tool use
- **Safety research leaders** — the most interpretable frontier models, with the most published research

For practitioners choosing a frontier model, Claude is the strongest choice when **reasoning depth, honest uncertainty, and resistance to misuse** matter more than creative versatility, real-time speed, or model transparency. It is the model you reach for when getting the right answer — and knowing when you might be wrong — matters more than anything else.

### Further Reading

- *Constitutional AI: Harmlessness from AI Feedback* — Bai et al., 2022
- *Toward Monosemanticity: Decomposing Language Models with Dictionary Learning* — Bricken et al., 2023
- *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet* — Templeton et al., 2024
- *Golden Gate Claude: Feature-Level Behavior Control* — Marks et al., 2024
- *The Claude Model Card* — Anthropic, 2024
- *Anthropic's Responsible Scaling Policy* — Anthropic, 2023–2025
