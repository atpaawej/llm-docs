---
title: Gemini
description: Google DeepMind's multimodal native model family.
---

> *"We are reimagining what an AI model can be — not as a text processor that learned to see, but as a multimodal system that understands the world the way humans do."* — Demis Hassabis, CEO of Google DeepMind

Gemini is a family of large language models developed by **Google DeepMind** — the combined entity formed in 2023 from the merger of DeepMind (the pioneering reinforcement-learning lab) and Google Brain (the team behind the Transformer paper itself). More than any other frontier model family, Gemini embodies the thesis that **multimodality is not a feature to add after the fact but a fundamental design constraint to build around from the start.**

Where most frontier labs trained text-only models and later added vision encoders, Gemini was conceived as a natively multimodal system — trained from scratch on interleaved text, images, audio, video, and code. This architectural bet, combined with Google's unique advantages in custom hardware (TPUs), proprietary data (YouTube, Search, Google Earth), and one of the largest AI research organizations in the world, makes Gemini a distinctive and increasingly formidable presence in the frontier landscape.

---

## Google's Approach

### The DeepMind–Google Brain Merger

The creation of Google DeepMind in April 2023 brought together two of the most influential AI research organizations in history:

- **DeepMind** (founded 2010) — pioneers of reinforcement learning at scale (AlphaGo, AlphaFold, MuZero). DeepMind brought expertise in structured reasoning, games, scientific AI, and a culture of long-horizon research. Their approach to language models was more cautious and research-driven, producing Chinchilla (which formulated the scaling laws now standard across the field) and Gopher.
- **Google Brain** (founded 2011) — produced the Transformer paper (*"Attention Is All You Need"*), the foundational architecture of every modern LLM. They also created BERT, T5, PaLM, and Pathways. Google Brain brought engineering scale, production ML infrastructure, and the Pathways system — a distributed training architecture designed for models of unprecedented size.

The merger was motivated by a simple strategic logic: Google had two world-class AI labs competing internally, often reproducing each other's work. By combining them under a single leadership team (Demis Hassabis as CEO), Google aimed to consolidate research direction, accelerate frontier model development, and match the pace set by OpenAI and Anthropic.

### The Multimodal-First Thesis

Gemini's defining design choice is that **multimodality is built into the training process, not added afterward**. This contrasts with the approach taken by GPT-4 and Claude, where vision capabilities were added to an existing text-trained model through a separately trained vision encoder whose outputs are projected into the text embedding space.

The implications of this design choice are profound:

1. **Joint representations from scratch** — Because Gemini is trained on interleaved multimodal data, the model learns cross-modal representations where concepts in one modality are naturally grounded in others. A description of a visual scene is learned alongside the actual image, not inferred from text alone.

2. **No modality hierarchy** — In text-first models with added vision, text is the "first-class" modality and everything else is projected into it. Gemini treats all modalities equally during training, allowing information to flow freely between representations.

3. **Native temporal understanding** — By training on video and audio from the start, Gemini develops an understanding of temporal dynamics that text-only models cannot fully capture.

4. **Code as a modality** — Gemini treats code not as a separate skill but as a **native modality** alongside natural language, images, and audio. This means the model develops a unified representation of reasoning across programming languages and natural language.

---

## Gemini 1.0

Released in December 2023, Gemini 1.0 was Google's first genuine entry into the frontier LLM race. It was notably released in three sizes:

### The Three Sizes

| Model | Size | Primary Use Case | Key Differentiator |
|-------|------|------------------|-------------------|
| **Gemini Nano** | ~1.8B (Nano-1) / ~3.25B (Nano-2) | On-device inference | Runs directly on Pixel phones, Android; quantized for mobile hardware |
| **Gemini Pro** | Undisclosed (~100B–200B estimated) | General-purpose API | Best balance of speed, cost, and quality |
| **Gemini Ultra** | Undisclosed (~1T+ estimated) | Deep reasoning | First to surpass GPT-4 on MMLU; most capable |

### MMLU Milestone: 90.04%

Gemini Ultra made headlines for achieving **90.04% on MMLU (Massive Multitask Language Understanding)** — the first model to exceed the 90% threshold and the first to surpass GPT-4 on this widely watched benchmark. MMLU tests knowledge across 57 subjects spanning STEM, humanities, and social sciences, and a score above 90% was considered a major milestone.

| Benchmark | GPT-4 | Gemini Ultra |
|-----------|-------|-------------|
| MMLU (undergrad knowledge) | 86.4% | **90.04%** |
| GSM8K (math word problems) | 92.0% | 94.4% |
| HumanEval (code generation) | 87.0% | 74.4% |
| MATH (competition math) | 52.9% | 53.2% |
| Big-Bench Hard | 83.1% | 83.6% |

The pattern is interesting: Gemini Ultra excels at broad knowledge tasks (MMLU) and math word problems (GSM8K) while being less dominant on pure code generation — a contrast with GPT-4's strength profile.

### Native Multimodality

Gemini 1.0 was trained natively on:

- **Text** — web pages, books, scientific papers
- **Images** — photographs, diagrams, charts, screenshots, handwriting
- **Audio** — speech in multiple languages, music, environmental sounds (at 16 kHz raw waveform)
- **Video** — YouTube-scale video data with temporal alignment
- **Code** — 20+ programming languages, code explanations, documentation

The training data includes **interleaved sequences** where text, images, and audio appear in natural mixed order — the model sees a paragraph of text, then an image, then audio transcription, then more text, all as a single training sequence. This is fundamentally different from training on paired image-caption data and is the key architectural innovation that enables Gemini's cross-modal reasoning capabilities.

---

## Architecture

While Google has not published full architectural details for Gemini, sufficient information has been disclosed through technical reports and inference from behavior to construct a reasonably detailed picture.

### Decoder-Only Transformer

Gemini follows the standard **decoder-only transformer** architecture that has become the dominant paradigm for frontier LLMs, with autoregressive text generation at its core. Unlike some earlier Google models (T5 was encoder-decoder, BERT was encoder-only), Gemini aligns with the GPT-family lineage.

### Multimodal Tokenization

A key architectural innovation is Gemini's approach to **multimodal tokenization**. Rather than having a single tokenizer for all modalities — or separate encoders with late fusion — Gemini uses a unified tokenization scheme where:

- **Text** is tokenized via a learned SentencePiece tokenizer with a vocabulary of approximately 256K tokens (larger than GPT-4's ~100K)
- **Images** are processed through a Vision Transformer (ViT)-style encoder that patches images and embeds them into the same latent space as text tokens
- **Audio** is ingested as raw waveforms at 16 kHz and processed through a dedicated audio encoder (likely a variant of the USM — Universal Speech Model)
- **Video** is treated as temporally ordered sequences of frames with audio aligned, processed through both the vision and audio pathways, with temporal attention mechanisms that capture motion and event structure

The critical detail is that **all modality encoders produce outputs that are directly representable as token sequences in the shared embedding space**, allowing the transformer to attend across modalities at every layer. This is not a "projection" of vision features into a text-only model — each modality contributes its own token representations that the transformer processes jointly.

### Interleaved Training Sequences

Gemini is trained on **interleaved multimodal sequences** — training examples that mix text, images, audio, and video in their natural order. A training example might look like:

```
[Text paragraph describing a scientific concept]
[Image showing a diagram of the concept]
[Text explaining the diagram]
[Audio of a lecture discussing the concept]
[Transcribed text of the audio]
[Video of an experiment demonstrating the concept]
```

The model is trained with a standard autoregressive next-token-prediction objective across all modalities. This means the model learns to predict text tokens given preceding text + images, image tokens given preceding text, and so on — building a truly joint multimodal understanding.

This interleaved approach is computationally expensive (it requires massive datasets with naturally occurring multimodal alignment, like YouTube videos with captions, or research papers with figures and text), but it produces qualitatively different multimodal understanding than models trained on paired data alone.

### Model Sizes and Scaling

Google has disclosed that Gemini Ultra was trained using the **TPU v5p** accelerators across two large pods (each containing 4,096 TPU chips) connected via Google's proprietary intra-pod and inter-pod networking (OCS — Optical Circuit Switching). The training infrastructure (called the "Pathways" system) coordinates training across tens of thousands of TPU accelerators:

$$
\text{Ultra Training Compute} \approx 2.5 \times 10^{25} \text{ FLOPs}
$$

This is roughly in line with the estimated training compute of GPT-4, suggesting comparable scale at the frontier.

---

## Gemini 1.5 Pro

Released in February 2024 (beta), Gemini 1.5 Pro represented a significant architectural and capability leap over Gemini 1.0. The key innovation: **a 1 million token context window**, the longest of any production model at the time of release.

### 1M Token Context Window

The 1.5 Pro context window — later extended to 2M tokens in production — was the headline feature. To understand why this matters:

| Context Length | Approximate Equivalent | Use Case |
|---------------|----------------------|----------|
| 4K tokens (GPT-3 era) | ~3,000 words | Short Q&A, simple chat |
| 32K tokens (early GPT-4) | ~24,000 words | Short documents, articles |
| 128K tokens (GPT-4 Turbo) | ~96,000 words | Full-length books, long reports |
| 200K tokens (Claude 3) | ~150,000 words | The Great Gatsby × 1.5 |
| **1M tokens (Gemini 1.5)** | ~750,000 words | The Lord of the Rings trilogy (entire) |
| **2M tokens (Gemini 1.5 extended)**| ~1,500,000 words | Harry Potter series × 2 |

A context window of this size enables entirely new use cases:

- **Entire codebases** as context — analyze, refactor, or document a multi-million-line repository
- **Full-length video analysis** — process hours of video with transcript and visual content
- **Massive document analysis** — analyze hundreds of research papers simultaneously
- **Multimodal long-context** — combine hours of audio, thousands of images, and hundreds of pages of text in a single context

### Architecture: Mixture of Experts

Gemini 1.5 Pro introduces a **Mixture-of-Experts (MoE)** architecture, representing a significant architectural shift from Gemini 1.0's dense transformer design. While Google has not disclosed the exact configuration, analysis strongly suggests:

$$
N_\text{experts} \approx 64 \quad k_\text{top-2} \quad \text{Total params} \approx 2\text{T} \quad \text{Active per token} \approx 40\text{B}
$$

The MoE design means that while 1.5 Pro has roughly 2 trillion total parameters, only around 40 billion are activated for any given token — roughly the inference cost of a 40B dense model.

The router in 1.5 Pro is trained to specialize experts for different modalities and reasoning types. Some experts develop expertise in visual processing, others in mathematical reasoning, others in code generation. This specialization is emergent — it is not explicitly programmed but arises from the training dynamics and the router's optimization objective.

### Needle-in-a-Haystack Evaluation

The defining evaluation for Gemini 1.5 Pro's long-context capabilities is the **"Needle in a Haystack"** test — a synthetic evaluation where a specific fact (the "needle") is placed at an arbitrary position within a very long context (the "haystack"), and the model must retrieve it.

Gemini 1.5 Pro achieved **99.7% retrieval accuracy** across 1M tokens — meaning that regardless of where in the context the needle was placed (beginning, middle, or end), the model could almost always retrieve it correctly. This is a dramatic improvement over earlier long-context models, which exhibited a characteristic "U-shaped" performance curve (strong retrieval from the beginning and end of context, weak retrieval from the middle — an effect known as "lost in the middle").

The implication is that Gemini 1.5 Pro's attention mechanism — combined with careful training on long sequences — has largely overcome the lost-in-the-middle problem that plagues most transformer models.

### Context Caching

To make the 1M token context economically viable, Google introduced **context caching** — a mechanism where the transformer's key-value (KV) cache for a given context can be computed once and reused across multiple queries:

$$
\text{Cost}_{\text{cached query}} \ll \text{Cost}_{\text{full recompute}}
$$

For the user, context caching works like this:

1. **Upload the context once** (e.g., a 500-page document)
2. **Pay an upfront cost** to compute the KV cache (the model processes the entire document and caches the intermediate activations)
3. **Query multiple times** against the cached context at a fraction of the per-query cost

This is particularly valuable for enterprise use cases where the same corpus (e.g., legal documents, codebases, policy manuals) is queried repeatedly. The caching reduces the effective cost of long-context queries by 50–75% in typical usage patterns.

---

## Gemini 2.0 / 2.5

The Gemini 2.x generation, released through 2025 and into 2026, marks a shift from pure language modeling toward **agentic capabilities** — models that can act, not just generate text.

### Agentic Capabilities

Gemini 2.0 introduces native **agentic capabilities**:

1. **Tool Use** — The model can discover, select, and invoke external tools (APIs, search engines, calculators, code interpreters) to accomplish tasks. Tool definitions are provided as structured JSON schemas, and the model learns to call them when appropriate.

2. **Web Browsing** — Gemini 2.0 can browse the web in real time, following links, reading pages, and extracting information — not just retrieving from a static training corpus.

3. **Multi-Step Planning** — The model can decompose complex tasks into sub-tasks, execute them in order (possibly using tools along the way), and synthesize results.

4. **Native Code Execution** — Perhaps the most significant architectural change: Gemini 2.0 can generate code, execute it in a sandboxed Python environment, inspect the output, and iterate — all as part of its reasoning process. This turns "thinking" into a testable, verifiable loop.

### Thinking via Tool Use

A key philosophical shift in Gemini 2.x is the idea that **tools are not separate from reasoning — they are part of it**. When Gemini 2.0 encounters a math problem, it doesn't just "think" step by step in text; it writes Python code in a subprocess, runs it, and uses the result as input to its next reasoning step:

```
User: "What is the 15th Fibonacci number mod 7?"

Gemini internal chain:
  1. "I need to compute Fibonacci numbers efficiently."
  2. "I'll write a Python function and execute it."
  3. [generates Python code → executes in sandbox → gets result]
  4. "The 15th Fibonacci number is 610. 610 mod 7 = 1."
  5. [responds to user with explanation]
```

This pattern — **reasoning-through-execution** — has been shown to dramatically improve accuracy on mathematical, scientific, and data-analysis tasks compared to pure text-based chain-of-thought. The model can verify its own intermediate computations, catch arithmetic errors, and iterate.

### Flash and Pro Tiers

Gemini 2.x is available in two primary tiers:

| Tier | Characteristics | Best For |
|------|----------------|----------|
| **Gemini 2.0 Flash** | Low-latency, cost-optimized, ~100B active params | Real-time chat, lightweight analysis, high-volume APIs |
| **Gemini 2.0 Pro** | Deep reasoning, full 2M context, MoE architecture | Complex research, code generation, multimodal analysis |

The Flash tier is notable for its **incredibly low latency** — Google has optimized the inference pipeline (using quantization, speculative decoding, and TPU-specific kernel optimizations) to deliver responses in the 100–200ms range for short queries.

Gemini 2.5 pushes further with an **Ultra-tier** model that rivals Claude Opus and GPT-5 on multimodal reasoning benchmarks, with particular strength in video understanding and spatial-temporal reasoning.

### Multi-Agent Coordination

Google has also demonstrated **multi-agent coordination** using Gemini 2.0 — multiple Gemini instances can be deployed as a "swarm" of agents, each with a different role, tool set, and persona, collaborating to solve complex tasks:

- **Orchestrator Agent** — decomposes the task and assigns sub-tasks to specialized agents
- **Research Agent** — browses the web and retrieves information
- **Code Agent** — writes and executes code
- **Analyst Agent** — synthesizes results and produces final output

This architecture was used by Google to automate software engineering tasks, research literature reviews, and complex data analysis workflows — essentially replicating the functionality of multi-agent frameworks like AutoGPT and CrewAI within a single model family.

---

## Key Innovations

### TPU v5p Training Infrastructure

Gemini's development is inseparable from Google's custom silicon. The **TPU v5p** (Tensor Processing Unit, 5th generation) was designed specifically for large language model training and is among the most powerful AI accelerators in production:

| Specification | TPU v5p | Comparison |
|--------------|---------|-----------|
| FLOPs (BF16) | 459 TFLOPS per chip | NVIDIA H100: 989 TFLOPS |
| HBM Capacity | 95 GB per chip | NVIDIA H100: 80 GB |
| HBM Bandwidth | 2.0 TB/s per chip | NVIDIA H100: 2.0 TB/s |
| Interconnect | 4,800 Gbps (OCS) | NVIDIA NVLink: 900 Gbps |
| Chips per Pod | 8,960 | NVIDIA DGX: 8 per node |

While the TPU v5p has lower peak FLOPs than the H100, Google's advantage lies in **scale and networking**. The Optical Circuit Switching (OCS) interconnect allows Google to connect thousands of TPUs into a single logical training cluster with far higher bisection bandwidth than typical GPU clusters. This is what made training Gemini Ultra — with its estimated While the TPU v5p has lower peak FLOPs than the H100, Google's advantage lies in **scale and networking**. The Optical Circuit Switching (OCS) interconnect allows Google to connect thousands of TPUs into a single logical training cluster with far higher bisection bandwidth than typical GPU clusters. This is what made training Gemini Ultra — with its estimated $200M+ training cost — feasible.

### Multilingual Focus

Gemini has been trained with a stronger multilingual emphasis than most frontier models. Google's access to diverse, high-quality multilingual data (through Search, YouTube, Translate, Books) gives Gemini an advantage in:

- **100+ language support** — including languages with limited web presence that other models handle poorly
- **Cross-lingual reasoning** — the ability to read in one language, reason in another, and respond in a third
- **Code-switching** — handling mixed-language inputs naturally (e.g., Hinglish, Spanglish)

Independent evaluations show Gemini 2.0 Pro significantly outperforming GPT-4o on several low-resource language benchmarks (e.g., Bengali, Swahili, Tamil), consistent with Google's stronger multilingual data pipeline.

### Visual Reasoning

Gemini's multimodal-first training gives it particularly strong **visual reasoning** capabilities:

- **Chart and diagram understanding** — interpreting complex visual data representations, including scientific plots, flow charts, and architectural diagrams
- **Video analysis** — understanding temporal events, action sequences, and causal relationships in video content
- **Spatial reasoning** — understanding object placement, relative positions, and geometric relationships in images
- **Handwriting and document analysis** — reading and reasoning about handwritten notes, forms, and historical documents

In benchmarks like MathVista (visual math reasoning) and VQAv2 (visual question answering), Gemini consistently ranks among the top-performing models, often trading places with GPT-4o depending on the specific sub-category.

### YouTube and Earth Integration

A unique advantage available to Gemini — and unavailable to any competitor — is deep integration with Google's proprietary data assets:

- **YouTube** — Gemini has access to the world's largest video corpus for training. With over 500 hours of video uploaded every minute, and extensive metadata (captions, comments, descriptions, timestamps), this represents a training data asset that no other frontier lab can match. The multimodal training pipeline ingests YouTube video-audio pairs directly, giving Gemini exposure to visual and audio patterns at a scale no other model has.

- **Google Earth / Maps** — Gemini can reason about geographic and spatial data, understanding maps, satellite imagery, and location-based queries. This enables use cases like route planning with visual context, geographic question answering, and analysis of satellite imagery for agriculture, urban planning, or environmental monitoring.

- **Search integration** — Gemini can access Google Search results in real time, giving it access to current information beyond its training cutoff. This is implemented as a tool-use capability but is deeply integrated into the Gemini API.

---

## Competitive Position

### Where Gemini Excels

| Domain | Why Gemini Stands Out |
|--------|---------------------|
| **Multimodal quality** | Natively multimodal from the start; joint representations across text, image, audio, and video produce more coherent cross-modal understanding |
| **Long context** | 1M–2M token context window with 99.7% needle-in-haystack accuracy — longest and most reliable long-context retrieval in production |
| **Video understanding** | Trained on YouTube-scale video data; best-in-class temporal reasoning and video Q&A |
| **Multilingual capability** | Strongest multilingual support among frontier models, especially for low-resource languages |
| **Cost efficiency** | MoE architecture and context caching make inference significantly cheaper than comparable dense models for many workloads |
| **Google ecosystem integration** | Native access to Google Search, YouTube, Google Earth, Google Drive, and other services |
| **Reasoning-through-execution** | Gemini 2.x's native code execution as part of reasoning produces verifiably correct results on math and data analysis tasks |

### Where Gemini Lags

| Domain | Area of Relative Weakness |
|--------|--------------------------|
| **API ecosystem** | Google's AI Studio and Vertex AI are improving rapidly, but the developer ecosystem — third-party tools, frameworks, and integrations — is behind OpenAI's API and Anthropic's SDK |
| **Consumer brand recognition** | Despite Google's massive consumer reach, "Gemini" has less brand recognition among AI users than ChatGPT or Claude |
| **Safety consistency** | Gemini has faced several high-profile controversies over refusal behavior, politically biased outputs, and inconsistent safety filtering — undermining trust in some use cases |
| **Creative writing** | Gemini's creative output, while competent, is generally considered less fluent and stylistically varied than GPT-4o or Claude's |
| **Debated voice responses** | Gemini's voice mode, while functional, has generated controversy over unnatural cadence, frequent interruptions, and — in some cases — seemingly pre-scripted responses rather than genuine real-time generation |
| **Open-weight availability** | Like Anthropic and OpenAI, Google does not release open-weight models, limiting adoption for on-premises and custom deployment scenarios |

### The Multimodal Moat

Google's most defensible competitive advantage may be the **data moat** created by YouTube. No other frontier lab has access to a comparable volume of naturally multimodal, temporally aligned video-audio data. This data is:

- **Massive in scale** — 500+ hours of new video per minute
- **Naturally multimodal** — visual content + audio + text (captions, comments)
- **Temporally aligned** — the audio tracks are naturally synchronized with visual content
- **Diverse in content** — every language, topic, culture, and format represented
- **Continuously updated** — training data can include recent events, keeping the model current

OpenAI has access to some video data through partnerships and public datasets, and Anthropic's sources are unclear, but neither can match Google's YouTube-scale video training pipeline. This advantage compounds over time — as Gemini's multimodal training improves, each new generation benefits from a richer, more diverse training signal.

However, this advantage is subject to diminishing returns. The highest-value video data (instructional, educational, analytical) is finite, and above a certain volume threshold, additional video data may yield diminishing improvements — the law of scaling applies to multimodal data as well.

### The TPU Advantage

Google's vertical integration in hardware (TPUs) and networking (OCS) gives Gemini cost and scale advantages:

- **No GPU supply constraints** — Google designs, manufactures, and deploys its own AI accelerators, avoiding the industry-wide NVIDIA GPU shortage
- **Optimized software stack** — TensorFlow/JAX and the XLA compiler are co-designed with TPU hardware, producing compute kernels that efficiently exploit the TPU's systolic array architecture
- **Carbon-aware training** — Google's global data center network allows training to be shifted to locations with the lowest-carbon energy, reducing the environmental cost of training

The TPU advantage is real but narrowing — NVIDIA's H100/B200, AMD's MI300X, and custom chips from Amazon (Trainium) and Microsoft (Maia) are reducing the gap, and Google's TPU software ecosystem (especially for non-JAX frameworks like PyTorch) remains less mature than NVIDIA's CUDA ecosystem.

---

## Summary

Gemini represents Google DeepMind's vision for what a frontier AI model should be: **multimodal from the ground up, deeply integrated with Google's proprietary data and infrastructure, and increasingly agentic**. The family has progressed from Gemini 1.0 (a competitive multimodal model that set a new MMLU record) through Gemini 1.5 (with its revolutionary 1M+ token context window) to Gemini 2.0/2.5 (agentic capabilities, native code execution, multi-agent coordination).

The result is a family of models that are:

- **Multimodal leaders** — the strongest native multimodal training pipeline in the industry, with best-in-class video understanding and cross-modal reasoning
- **Context window pioneers** — 1M–2M token context windows with industry-leading long-context retrieval accuracy
- **Architecturally innovative** — MoE (Gemini 1.5+), interleaved multimodal training, reasoning-through-execution
- **Infrastructure-advantaged** — built on TPU v5p, OCS networking, and Google's global data center network
- **Ecosystem-integrated** — native access to YouTube, Search, Earth, and other Google services

For practitioners choosing a frontier model, Gemini is the strongest choice when **multimodal reasoning, long-context retrieval, multilingual support, and cost efficiency** matter most. It is particularly well-suited for video analysis, mixed-modal workflows (documents containing text, images, and tables), multilingual applications, and use cases requiring access to real-time web information.

### Further Reading

- *Gemini: A Family of Highly Capable Multimodal Models* — Google DeepMind, 2023 (Technical Report)
- *Gemini 1.5: Unlocking Multimodal Understanding Across Millions of Tokens* — Google DeepMind, 2024
- *PaLM: Scaling Language Modeling with Pathways* — Chowdhery et al., 2022
- *TPU v5p: Google's Fifth-Generation Tensor Processing Unit* — Google Cloud, 2023
- *Pathways: Asynchronous Distributed Dataflow for ML* — Barham et al., 2022
- *Gemini 2.0: Agentic AI and Native Code Execution* — Google DeepMind, 2025
- *The Gemini Model Card* — Google DeepMind, 2024
